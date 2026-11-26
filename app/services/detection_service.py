"""
Singleton de detección de objetos (YOLO / Ultralytics) con Lazy Loading.

Responsabilidades:
- Cargar el detector YOLO bajo demanda (solo si se usa el endpoint de imagen completa).
- Analizar una imagen completa y devolver bounding boxes de personas.
- NO genera embeddings: solo localiza objetos y los devuelve como cajas.
"""
import os
import threading
from dataclasses import dataclass
from typing import Optional

from PIL import Image, ImageOps

from app.core.config import settings
from app.core.logger import get_logger
from app.services.inference_backends import (
    BackendConfig,
    LoadedModel,
    create_backend,
    resolve_backend_config,
)

logger = get_logger(__name__)

_lock = threading.Lock()


@dataclass(frozen=True)
class Detection:
    """Una detección individual en coordenadas absolutas de la imagen."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int

    @property
    def object_type(self) -> str:
        """Retorna 'person' o 'vehicle' según la clase COCO detectada."""
        if self.class_id == settings.detection_person_class:
            return "person"
        return "vehicle"


class DetectionService:
    """Wrapper singleton sobre el detector YOLO de Ultralytics con carga perezosa."""

    _instance: Optional["DetectionService"] = None

    def __init__(self) -> None:
        self._model: Optional[LoadedModel] = None

    @classmethod
    def get_instance(cls) -> "DetectionService":
        if cls._instance is None:
            with _lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _resolve_config(self) -> BackendConfig:
        provider = (
            os.getenv("DETECTION_INFERENCE_BACKEND")
            or os.getenv("YOLO_V8_INFERENCE_BACKEND")
            or settings.detection_inference_backend
        )
        axelera_path = (
            os.getenv("DETECTION_AXELERA_MODEL_PATH")
            or os.getenv("YOLO_V8_AXELERA_MODEL_PATH")
            or settings.detection_axelera_model_path
        )
        device = "cuda" if settings.enable_gpu else "cpu"
        return resolve_backend_config(
            model_id="yolo-v8",
            default_model_path=settings.detection_model_path,
            provider=provider,
            axelera_model_path=axelera_path,
            device=device,
        )

    @property
    def provider(self) -> str:
        """Retorna el backend de inferencia activo ('cpu' o 'axelera-ultralytics')."""
        if self._model is not None:
            return self._model.provider
        try:
            return self._resolve_config().provider
        except ValueError:
            return settings.detection_inference_backend

    @property
    def model(self) -> Optional[LoadedModel]:
        """Carga perezosa del modelo YOLO la primera vez que se solicita."""
        if self._model is None:
            with _lock:
                if self._model is None:
                    self._load_model()
        return self._model

    @property
    def model_loaded(self) -> bool:
        """Indica si el modelo de detección está cargado en memoria o si los pesos existen en el disco."""
        if self._model is not None:
            return True
        try:
            config = self._resolve_config()
        except ValueError:
            return False
        if config.provider == "axelera-ultralytics":
            return config.model_path.is_dir() and any(config.model_path.glob("*.axm"))
        return config.model_path.is_file()

    def _load_model(self) -> None:
        """Carga el detector YOLO mediante el backend configurado (CPU/GPU o Axelera AIPU)."""
        if "YOLO_CONFIG_DIR" not in os.environ:
            os.environ["YOLO_CONFIG_DIR"] = "/tmp"

        try:
            config = self._resolve_config()
        except ValueError as exc:
            logger.error("detection_backend_config_error", error=str(exc))
            self._model = None
            return

        if config.provider == "axelera-ultralytics":
            if not config.model_path.is_dir() or not any(config.model_path.glob("*.axm")):
                logger.error(
                    "detection_weights_missing",
                    provider=config.provider,
                    weights_path=str(config.model_path),
                    hint=(
                        f"No se encontró el directorio del modelo Axelera (.axm) en: {config.model_path}. "
                        f"Expórtalo con: python scripts/export_axelera_model.py {settings.detection_model_path}"
                    ),
                )
                self._model = None
                return
        elif not config.model_path.is_file():
            logger.error(
                "detection_weights_missing",
                provider=config.provider,
                weights_path=str(config.model_path),
                hint=(
                    f"Falta el archivo de pesos local. Por favor colócalo manualmente "
                    f"en la ruta: {config.model_path}"
                ),
            )
            self._model = None
            return

        try:
            logger.info(
                "lazy_loading_yolo_started",
                provider=config.provider,
                weights=str(config.model_path),
            )
            backend = create_backend(config)
            self._model = backend.load(config)
            logger.info(
                "detection_model_loaded",
                provider=config.provider,
                weights=str(config.model_path),
            )

        except ImportError as exc:
            logger.warning(
                "ultralytics_or_axelera_not_installed",
                provider=config.provider,
                error=str(exc),
                hint="Instalar detector: pip install ultralytics (y requirements.axelera.txt para Axelera)",
            )
            self._model = None
        except Exception as exc:
            logger.error("yolo_load_error", provider=config.provider, error=str(exc))
            self._model = None

    # ------------------------------------------------------------------
    # Detección pública
    # ------------------------------------------------------------------

    def detect_persons(self, image: Image.Image) -> list[Detection]:
        """Detecta personas (cuerpo completo) en la imagen."""
        return self._detect(image, allowed_classes={settings.detection_person_class})

    def detect_vehicles(self, image: Image.Image) -> list[Detection]:
        """Detecta vehículos (car, motorcycle, bus, truck) en la imagen."""
        return self._detect(image, allowed_classes=settings.vehicle_class_ids)

    def detect_persons_and_vehicles(
        self,
        image: Image.Image,
        enable_crop_fallback: bool = True,
    ) -> list[Detection]:
        """
        Detecta tanto personas como vehículos en una sola pasada de YOLO.
        Si no detecta ningún objeto (p. ej. el usuario subió un crop muy cerrado
        donde el sujeto toca los bordes de la imagen), aplica un segundo intento
        con 20% de padding negro y umbral reducido (`detection_fallback_confidence`).
        """
        allowed_classes = {settings.detection_person_class} | settings.vehicle_class_ids
        detections = self._detect(
            image,
            allowed_classes=allowed_classes,
            conf=settings.detection_confidence,
            imgsz=640,
        )
        if detections or not enable_crop_fallback:
            return detections

        # Fallback para crops cerrados: añadir 20% de margen negro y bajar umbral
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        width, height = rgb.size
        pad_x = max(8, int(width * 0.20))
        pad_y = max(8, int(height * 0.20))
        padded = ImageOps.expand(rgb, border=(pad_x, pad_y, pad_x, pad_y), fill=(0, 0, 0))

        retry_detections = self._detect(
            padded,
            allowed_classes=allowed_classes,
            conf=settings.detection_fallback_confidence,
            imgsz=640,
        )
        if not retry_detections:
            return []

        best = max(retry_detections, key=lambda d: d.confidence)
        logger.info(
            "detection_crop_fallback_matched",
            object_type=best.object_type,
            confidence=round(best.confidence, 4),
            original_size=f"{width}x{height}",
        )
        return [
            Detection(
                x1=0,
                y1=0,
                x2=width,
                y2=height,
                confidence=best.confidence,
                class_id=best.class_id,
            )
        ]

    # ------------------------------------------------------------------
    # Lógica interna
    # ------------------------------------------------------------------

    def _detect(
        self,
        image: Image.Image,
        allowed_classes: set[int],
        conf: Optional[float] = None,
        imgsz: int = 320,
    ) -> list[Detection]:
        yolo_model = self.model
        if yolo_model is None:
            raise RuntimeError("Detector YOLO no disponible — modelo no cargado o pesos faltantes")

        rgb = image.convert("RGB") if image.mode != "RGB" else image
        effective_conf = settings.detection_confidence if conf is None else conf
        effective_imgsz = 640 if yolo_model.provider == "axelera-ultralytics" else imgsz

        results = yolo_model.predict(
            source=rgb,
            conf=effective_conf,
            iou=settings.detection_iou,
            classes=list(allowed_classes),
            imgsz=effective_imgsz,
            verbose=False,
        )

        detections: list[Detection] = []
        width, height = rgb.size

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                if cls_id not in allowed_classes:
                    continue
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                # Clamp a los límites de la imagen
                ix1 = max(0, int(x1))
                iy1 = max(0, int(y1))
                ix2 = min(width, int(x2))
                iy2 = min(height, int(y2))
                
                # Descartar objetos diminutos (p. ej. autos lejanos de 10x6 px): su embedding
                # es ruido y Perceiver tampoco enrola crops por debajo de este tamaño.
                if (ix2 - ix1) < settings.min_image_width or (iy2 - iy1) < settings.min_image_height:
                    continue
                detections.append(
                    Detection(
                        x1=ix1,
                        y1=iy1,
                        x2=ix2,
                        y2=iy2,
                        confidence=conf,
                        class_id=cls_id,
                    )
                )

        return detections
