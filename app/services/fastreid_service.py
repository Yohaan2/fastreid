"""
Singleton de inferencia FastReID con backend único (ONNX Runtime CPU o PyTorch)
y micro-batching dinámico.

Responsabilidades:
- Cargar modelos UNA SOLA VEZ al inicio del servicio (o bajo demanda si no son requeridos).
- Usar exactamente UN backend (`INFERENCE_BACKEND=onnx|pytorch`): nunca se cae de
  uno a otro en silencio, para que todos los embeddings de pgvector sean comparables.
- Con `STRICT_MODELS=true`, abortar el arranque si los pesos faltan, no corresponden
  al .yml o el warmup falla (el contenedor no llega a healthy).
- Exponer métodos de inferencia individual, micro-batch y detección completa (persona + vehículo).
- Normalizar embeddings L2.
- Retornar el vector como list[float] + tiempo de procesamiento.

NO conoce: cámaras, eventos, usuarios, zonas, base de datos.
"""
import os
import time
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from app.core.config import settings
from app.core.logger import get_logger
from app.services.batching import BatchProcessor
from app.services.detection_service import Detection, DetectionService
from app.services.fastreid_loader import (
    PARITY_MIN_COSINE,
    ModelLoadError,
    check_parity,
    create_onnx_session,
    export_fastreid_onnx,
    flush_onnx_denormal_initializers,
    load_fastreid_model,
    random_normalized_inputs,
    sha256_file,
    verify_onnx_session,
    write_sha256_sidecar,
)
from app.services.preprocessing import (
    PERSON_HEIGHT,
    PERSON_TRANSFORM,
    PERSON_WIDTH,
    VEHICLE_HEIGHT,
    VEHICLE_TRANSFORM,
    VEHICLE_WIDTH,
    preprocess_image,
)

logger = get_logger(__name__)

_lock = threading.Lock()

ModelLabel = Literal["person", "vehicle"]
MODEL_LABELS: tuple[ModelLabel, ...] = ("person", "vehicle")


@dataclass(frozen=True)
class _ModelSpec:
    label: ModelLabel
    config_path: str
    weights_path: str
    onnx_path: str
    height: int
    width: int


def _model_spec(label: ModelLabel) -> _ModelSpec:
    if label == "person":
        return _ModelSpec(
            label="person",
            config_path=settings.fastreid_config_person,
            weights_path=settings.model_path_person,
            onnx_path=settings.model_onnx_path_person,
            height=PERSON_HEIGHT,
            width=PERSON_WIDTH,
        )
    return _ModelSpec(
        label="vehicle",
        config_path=settings.fastreid_config_vehicle,
        weights_path=settings.model_path_vehicle,
        onnx_path=settings.model_onnx_path_vehicle,
        height=VEHICLE_HEIGHT,
        width=VEHICLE_WIDTH,
    )


@dataclass
class DetectedEmbedding:
    """Resultado de detectar + recortar + embeber un único objeto."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    embedding: list[float]
    object_type: Literal["person", "vehicle"] = "person"
    model: str = ""


class FastReIDService:
    """Wrapper singleton sobre los modelos FastReID de persona y vehículo."""

    _instance: Optional["FastReIDService"] = None

    def __init__(self) -> None:
        self._backend: Literal["onnx", "pytorch"] = settings.inference_backend
        self._device = self._resolve_device()

        # Hilos intra-op por proceso (1 proceso por réplica, N réplicas por host)
        threads = max(1, settings.cpu_threads)
        if self._device.type == "cpu":
            torch.set_num_threads(threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
            logger.info("pytorch_threads_optimized", num_threads=threads, num_interop_threads=1)

        if self._backend == "pytorch":
            # Flush-to-zero de activaciones denormales (los pesos ya se limpian al cargar)
            if not torch.set_flush_denormal(True):
                logger.warning(
                    "flush_denormal_unsupported",
                    hint="La CPU no soporta FTZ/DAZ (SSE3): activaciones denormales irán por el camino lento",
                )

        self._models: dict[str, Optional[torch.nn.Module]] = {label: None for label in MODEL_LABELS}
        self._onnx_sessions: dict[str, Optional[Any]] = {label: None for label in MODEL_LABELS}
        self._load_attempted: dict[str, bool] = {label: False for label in MODEL_LABELS}
        self._load_errors: dict[str, str] = {}

        logger.info(
            "inference_backend_selected",
            backend=self._backend,
            strict_models=settings.strict_models,
            required_models=sorted(settings.required_model_set),
            onnx_auto_export=settings.onnx_auto_export,
            cpu_threads=threads,
        )

        self._batch_processor = BatchProcessor(
            batch_infer_fn=self._run_batch_inference_by_type,
            max_batch_size=settings.batch_max_size,
            window_ms=settings.batch_window_ms,
        )

    # ------------------------------------------------------------------
    # Singleton thread-safe
    # ------------------------------------------------------------------

    @classmethod
    def get_instance(cls) -> "FastReIDService":
        if cls._instance is None:
            with _lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------
    # Device
    # ------------------------------------------------------------------

    def _resolve_device(self) -> torch.device:
        if self._backend == "onnx":
            # ONNX Runtime usa siempre CPUExecutionProvider
            if settings.enable_gpu:
                logger.warning("gpu_ignored_with_onnx_backend", backend="onnx")
            logger.info("device_selected", device="cpu", backend="onnx")
            return torch.device("cpu")
        if settings.enable_gpu and torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info("device_selected", device="cuda", gpu_name=torch.cuda.get_device_name(0))
        else:
            device = torch.device("cpu")
            if settings.enable_gpu:
                logger.warning("gpu_requested_but_unavailable", fallback="cpu")
            else:
                logger.info("device_selected", device="cpu")
        return device

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def inference_backend(self) -> str:
        return self._backend

    # ------------------------------------------------------------------
    # Carga de modelos (un único backend, sin fallback)
    # ------------------------------------------------------------------

    def _ensure_loaded(self, label: ModelLabel) -> None:
        """
        Carga el modelo `label` con el backend configurado, una sola vez.
        Con STRICT_MODELS=true propaga `ModelLoadError`; si no, deja el modelo
        como no disponible (los endpoints responden 503).
        """
        if self._load_attempted[label]:
            return
        with _lock:
            if self._load_attempted[label]:
                return
            spec = _model_spec(label)
            try:
                if self._backend == "onnx":
                    self._onnx_sessions[label] = self._load_onnx_session(spec)
                else:
                    self._models[label] = self._load_single_model(
                        config_path=spec.config_path,
                        weights_path=spec.weights_path,
                        label=label,
                    )
            except Exception as exc:
                self._load_errors[label] = str(exc)
                if settings.strict_models:
                    logger.error("model_load_failed", label=label, backend=self._backend, error=str(exc))
                    if isinstance(exc, ModelLoadError):
                        raise
                    raise ModelLoadError(f"[{label}] {exc}") from exc
                logger.error(
                    "model_unavailable_non_strict",
                    label=label,
                    backend=self._backend,
                    error=str(exc),
                )
            finally:
                self._load_attempted[label] = True

    def _load_single_model(
        self,
        config_path: str,
        weights_path: str,
        label: str,
    ) -> Optional[torch.nn.Module]:
        """
        Carga un modelo FastReID desde .yml + .pth (ver `load_fastreid_model`).

        - STRICT_MODELS=true: si faltan los pesos, el .yml no corresponde al .pth
          o hay missing/unexpected keys (salvo el clasificador) → `ModelLoadError`.
        - STRICT_MODELS=false: registra el error y retorna None (endpoint → 503).
        """
        try:
            model, _info = load_fastreid_model(
                config_path=config_path,
                weights_path=weights_path,
                label=label,
                device=self._device,
                strict=settings.strict_models,
            )
            return model
        except ModelLoadError as exc:
            if settings.strict_models:
                raise
            logger.error("model_load_error", label=label, error=str(exc))
            return None

    def _load_onnx_session(self, spec: _ModelSpec) -> Any:
        """
        Carga SOLO el .onnx. Si no existe:
        - ONNX_AUTO_EXPORT=true: exporta desde el .pth (carga estricta + paridad).
        - si no: `ModelLoadError` (nunca se usa PyTorch como sustituto).
        """
        onnx_path = spec.onnx_path
        if not os.path.isfile(onnx_path):
            tmp_fallback = os.path.join("/tmp", f"{spec.label}_model.onnx")
            if settings.onnx_auto_export and os.path.isfile(tmp_fallback):
                onnx_path = tmp_fallback
            elif settings.onnx_auto_export:
                onnx_path = self._auto_export_onnx(spec)
            else:
                raise ModelLoadError(
                    f"[{spec.label}] no existe {spec.onnx_path} e INFERENCE_BACKEND=onnx. "
                    f"Exportarlo con: python scripts/export_onnx.py --label {spec.label} "
                    f"--config {spec.config_path} --weights {spec.weights_path} --out {spec.onnx_path}"
                )

        session = create_onnx_session(onnx_path, settings.cpu_threads)
        verify_onnx_session(
            session,
            onnx_path=onnx_path,
            label=spec.label,
            height=spec.height,
            width=spec.width,
            weights_path=spec.weights_path,
            strict=settings.strict_models,
        )
        return session

    def _auto_export_onnx(self, spec: _ModelSpec) -> str:
        """
        Exportación en runtime (solo con ONNX_AUTO_EXPORT=true; pensada para
        desarrollo con una réplica). Misma validación que scripts/export_onnx.py.
        Si /app/weights es de solo lectura, exporta a /tmp.
        """
        parent = os.path.dirname(os.path.abspath(spec.onnx_path)) or "."
        target = (
            spec.onnx_path
            if os.path.isdir(parent) and os.access(parent, os.W_OK)
            else os.path.join("/tmp", f"{spec.label}_model.onnx")
        )
        tmp_target = f"{target}.tmp.{uuid.uuid4().hex}"
        logger.info("onnx_auto_export_started", label=spec.label, target_path=target)

        model, info = load_fastreid_model(
            config_path=spec.config_path,
            weights_path=spec.weights_path,
            label=spec.label,
            device="cpu",
            strict=settings.strict_models,
        )
        try:
            export_fastreid_onnx(model, tmp_target, spec.height, spec.width, info)
            flushed, _ = flush_onnx_denormal_initializers(tmp_target)
            logger.info("onnx_denormal_initializers_flushed", label=spec.label, count=flushed)
            session = create_onnx_session(tmp_target, settings.cpu_threads)
            inputs = random_normalized_inputs(16, spec.height, spec.width)
            reports = check_parity(model, session, inputs, batch_sizes=(1, 8))
            worst = min(r.min_cosine for r in reports)
            if worst < PARITY_MIN_COSINE:
                raise ModelLoadError(
                    f"[{spec.label}] paridad PyTorch/ONNX insuficiente: "
                    f"min coseno {worst:.6f} < {PARITY_MIN_COSINE}"
                )
            del session
            os.replace(tmp_target, target)
            write_sha256_sidecar(target, sha256_file(target))
            logger.info("onnx_auto_export_completed", label=spec.label, onnx_path=target, min_cosine=worst)
            return target
        finally:
            if os.path.exists(tmp_target):
                try:
                    os.remove(tmp_target)
                except OSError:
                    pass
            del model

    def is_loaded(self, label: ModelLabel) -> bool:
        """True solo si el modelo está realmente en memoria con el backend activo."""
        if self._backend == "onnx":
            return self._onnx_sessions[label] is not None
        return self._models[label] is not None

    def load_error(self, label: ModelLabel) -> Optional[str]:
        return self._load_errors.get(label)

    @property
    def person_onnx_session(self) -> Optional[Any]:
        self._ensure_loaded("person")
        return self._onnx_sessions["person"]

    @property
    def vehicle_onnx_session(self) -> Optional[Any]:
        self._ensure_loaded("vehicle")
        return self._onnx_sessions["vehicle"]

    @property
    def person_model(self) -> Optional[torch.nn.Module]:
        self._ensure_loaded("person")
        return self._models["person"]

    @property
    def vehicle_model(self) -> Optional[torch.nn.Module]:
        self._ensure_loaded("vehicle")
        return self._models["vehicle"]

    def warmup(self) -> None:
        """
        Carga los modelos de REQUIRED_MODELS y ejecuta un forward con batch 1 y
        batch=BATCH_MAX_SIZE para validar backend, forma y valores del embedding.
        Con STRICT_MODELS=true cualquier fallo se propaga: el lifespan aborta y
        el contenedor nunca queda healthy. Los modelos no requeridos se cargan
        bajo demanda.
        """
        required = sorted(settings.required_model_set)
        logger.info(
            "warmup_started",
            backend=self._backend,
            required_models=required,
            strict_models=settings.strict_models,
        )
        for label in required:
            try:
                self._ensure_loaded(label)
                if not self.is_loaded(label):
                    raise ModelLoadError(
                        f"[{label}] modelo no cargado: {self._load_errors.get(label, 'desconocido')}"
                    )
                spec = _model_spec(label)
                for batch_size in sorted({1, max(1, settings.batch_max_size)}):
                    inputs = random_normalized_inputs(batch_size, spec.height, spec.width)
                    t0 = time.perf_counter()
                    features = self._forward_batch_tensor(
                        batch_tensor=inputs,
                        model=self._models[label],
                        onnx_session=self._onnx_sessions[label],
                        label=label,
                    )
                    elapsed_ms = int((time.perf_counter() - t0) * 1000)
                    expected = (batch_size, settings.embedding_dimension)
                    if tuple(features.shape) != expected:
                        raise ModelLoadError(
                            f"[{label}] warmup: salida {tuple(features.shape)} != {expected} "
                            "(revisar EMBEDDING_DIMENSION / modelo)"
                        )
                    if not bool(torch.isfinite(features).all()):
                        raise ModelLoadError(f"[{label}] warmup: embedding con NaN/Inf")
                    logger.info(
                        "warmup_forward_ok",
                        label=label,
                        backend=self._backend,
                        batch_size=batch_size,
                        elapsed_ms=elapsed_ms,
                    )
            except Exception as exc:
                self._load_errors.setdefault(label, str(exc))
                if settings.strict_models:
                    logger.error("warmup_failed", label=label, backend=self._backend, error=str(exc))
                    raise
                # Sin modo estricto: el modelo queda fuera de servicio (503), nunca a medias
                self._models[label] = None
                self._onnx_sessions[label] = None
                logger.error(
                    "warmup_failed_non_strict", label=label, backend=self._backend, error=str(exc)
                )
        logger.info("warmup_completed", backend=self._backend, required_models=required)

    # ------------------------------------------------------------------
    # Estado del servicio
    # ------------------------------------------------------------------

    def _model_available(self, label: ModelLabel) -> bool:
        if self.is_loaded(label):
            return True
        if self._load_attempted[label]:
            return False
        # Modelo no requerido aún sin cargar: disponible si existe su artefacto
        spec = _model_spec(label)
        if self._backend == "onnx":
            return os.path.isfile(spec.onnx_path) or (
                settings.onnx_auto_export and os.path.isfile(spec.weights_path)
            )
        return os.path.isfile(spec.weights_path)

    @property
    def person_model_loaded(self) -> bool:
        return self._model_available("person")

    @property
    def vehicle_model_loaded(self) -> bool:
        return self._model_available("vehicle")

    @property
    def gpu_available(self) -> bool:
        return torch.cuda.is_available()

    # ------------------------------------------------------------------
    # Inferencia pública (crops directos + micro-batching asíncrono)
    # ------------------------------------------------------------------

    def embed_person(self, image: Image.Image) -> tuple[list[float], int]:
        """Genera embedding síncrono para un crop de persona."""
        return self._run_inference(
            image=image,
            model=self.person_model,
            onnx_session=self.person_onnx_session,
            transform=PERSON_TRANSFORM,
            label="person",
        )

    def embed_vehicle(self, image: Image.Image) -> tuple[list[float], int]:
        """Genera embedding síncrono para un crop de vehículo."""
        return self._run_inference(
            image=image,
            model=self.vehicle_model,
            onnx_session=self.vehicle_onnx_session,
            transform=VEHICLE_TRANSFORM,
            label="vehicle",
        )

    async def embed_person_batched(self, image: Image.Image) -> tuple[list[float], int]:
        """Genera embedding de persona agrupando peticiones concurrentes en micro-batch."""
        return await self._batch_processor.submit(image, "person")

    async def embed_vehicle_batched(self, image: Image.Image) -> tuple[list[float], int]:
        """Genera embedding de vehículo agrupando peticiones concurrentes en micro-batch."""
        return await self._batch_processor.submit(image, "vehicle")

    # ------------------------------------------------------------------
    # Detección + crop temporal + embedding (imagen completa o query forense)
    # ------------------------------------------------------------------

    def embed_persons_from_image(self, image: Image.Image) -> tuple[list[DetectedEmbedding], int]:
        """
        Analiza una imagen completa, detecta personas, recorta cada una
        (crop temporal) y genera su embedding en un único batch optimizado.
        """
        t_total = time.perf_counter()
        detector = DetectionService.get_instance()

        t_det = time.perf_counter()
        detections = detector.detect_persons(image)
        det_ms = int((time.perf_counter() - t_det) * 1000)
        logger.info("detection_stage", label="person", count=len(detections), detection_ms=det_ms)

        results, embed_ms = self._detect_crop_embed(
            image=image,
            detections=detections,
            model=self.person_model,
            onnx_session=self.person_onnx_session,
            transform=PERSON_TRANSFORM,
            label="person",
            model_name=settings.model_name_person,
        )

        total_ms = int((time.perf_counter() - t_total) * 1000)
        logger.info(
            "pipeline_total",
            label="person",
            detection_ms=det_ms,
            embedding_ms=embed_ms,
            total_ms=total_ms,
        )
        return results, total_ms

    def embed_vehicles_from_image(self, image: Image.Image) -> tuple[list[DetectedEmbedding], int]:
        """
        Analiza una imagen completa, detecta vehículos (car, motorcycle, bus, truck),
        recorta cada uno y genera su embedding en un único batch optimizado.
        """
        t_total = time.perf_counter()
        detector = DetectionService.get_instance()

        t_det = time.perf_counter()
        detections = detector.detect_vehicles(image)
        det_ms = int((time.perf_counter() - t_det) * 1000)
        logger.info("detection_stage", label="vehicle", count=len(detections), detection_ms=det_ms)

        results, embed_ms = self._detect_crop_embed(
            image=image,
            detections=detections,
            model=self.vehicle_model,
            onnx_session=self.vehicle_onnx_session,
            transform=VEHICLE_TRANSFORM,
            label="vehicle",
            model_name=settings.model_name_vehicle,
        )

        total_ms = int((time.perf_counter() - t_total) * 1000)
        logger.info(
            "pipeline_total",
            label="vehicle",
            detection_ms=det_ms,
            embedding_ms=embed_ms,
            total_ms=total_ms,
        )
        return results, total_ms

    def embed_query_from_image(self, image: Image.Image) -> tuple[list[DetectedEmbedding], int]:
        """
        Pipeline unificado para búsqueda forense (`/embed/query`):
        1. Ejecuta YOLO una sola vez detectando tanto `person` como `vehicle`.
        2. Si no detecta objetos en el primer intento (ej. el usuario subió un crop
           muy cerrado al borde), aplica el fallback con padding de 20% y conf=0.15.
        3. Separa las detecciones de personas y vehículos, genera sus embeddings en
           batch con su modelo respectivo (`person_model` / `vehicle_model`) y
           retorna la lista unificada ordenada por área/confianza.
        """
        t_total = time.perf_counter()
        detector = DetectionService.get_instance()

        t_det = time.perf_counter()
        detections = detector.detect_persons_and_vehicles(image, enable_crop_fallback=True)
        det_ms = int((time.perf_counter() - t_det) * 1000)

        person_dets = [d for d in detections if d.object_type == "person"]
        vehicle_dets = [d for d in detections if d.object_type == "vehicle"]

        logger.info(
            "detection_stage_query",
            total_count=len(detections),
            person_count=len(person_dets),
            vehicle_count=len(vehicle_dets),
            detection_ms=det_ms,
        )

        combined_results: list[DetectedEmbedding] = []

        if person_dets:
            if not self.person_model_loaded:
                raise RuntimeError("Modelo person no disponible — pesos no cargados")
            person_results, _ = self._detect_crop_embed(
                image=image,
                detections=person_dets,
                model=self.person_model,
                onnx_session=self.person_onnx_session,
                transform=PERSON_TRANSFORM,
                label="person",
                model_name=settings.model_name_person,
            )
            combined_results.extend(person_results)

        if vehicle_dets:
            if not self.vehicle_model_loaded:
                raise RuntimeError("Modelo vehicle no disponible — pesos no cargados")
            vehicle_results, _ = self._detect_crop_embed(
                image=image,
                detections=vehicle_dets,
                model=self.vehicle_model,
                onnx_session=self.vehicle_onnx_session,
                transform=VEHICLE_TRANSFORM,
                label="vehicle",
                model_name=settings.model_name_vehicle,
            )
            combined_results.extend(vehicle_results)

        # Ordenar por confianza descendente para que el sujeto más relevante vaya primero
        combined_results.sort(key=lambda item: item.confidence, reverse=True)

        total_ms = int((time.perf_counter() - t_total) * 1000)
        logger.info(
            "pipeline_query_total",
            count=len(combined_results),
            detection_ms=det_ms,
            total_ms=total_ms,
        )
        return combined_results, total_ms

    # ------------------------------------------------------------------
    # Inferencia en batch e individual (PyTorch / ONNX Runtime)
    # ------------------------------------------------------------------

    def _forward_batch_tensor(
        self,
        batch_tensor: torch.Tensor,
        model: Optional[torch.nn.Module],
        onnx_session: Optional[Any],
        label: str,
    ) -> torch.Tensor:
        # El backend lo fija INFERENCE_BACKEND: nunca se usa el otro aunque esté presente.
        if self._backend == "onnx":
            if onnx_session is None:
                raise RuntimeError(f"Modelo {label} (onnx) no disponible — .onnx no cargado")
            input_name = onnx_session.get_inputs()[0].name
            ort_inputs = {input_name: batch_tensor.detach().cpu().numpy()}
            ort_outs = onnx_session.run(None, ort_inputs)
            raw_np = ort_outs[0]
            features = torch.from_numpy(np.asarray(raw_np, dtype=np.float32))
        else:
            if model is None:
                raise RuntimeError(f"Modelo {label} (pytorch) no disponible — pesos no cargados")
            # El tensor ya viene normalizado con ImageNet mean/std; se omite
            # Baseline.preprocess_image para no normalizarlo dos veces.
            with torch.inference_mode():
                x = batch_tensor.to(self._device)
                if hasattr(model, "backbone") and hasattr(model, "heads"):
                    output = model.heads(model.backbone(x))
                else:
                    output = model(x)
            features = output["features"] if isinstance(output, dict) else output
            features = features.detach().cpu()

        return F.normalize(features, p=2, dim=1)

    def _run_batch_inference_by_type(
        self,
        images: list[Image.Image],
        object_type: Literal["person", "vehicle"],
    ) -> tuple[list[list[float]], int]:
        if object_type == "person":
            transform = PERSON_TRANSFORM
            model = self.person_model
            onnx_session = self.person_onnx_session
        else:
            transform = VEHICLE_TRANSFORM
            model = self.vehicle_model
            onnx_session = self.vehicle_onnx_session

        t_start = time.perf_counter()
        tensors = []
        for img in images:
            rgb = img.convert("RGB") if img.mode != "RGB" else img
            tensors.append(transform(rgb))

        batch_tensor = torch.stack(tensors)
        features = self._forward_batch_tensor(
            batch_tensor=batch_tensor,
            model=model,
            onnx_session=onnx_session,
            label=object_type,
        )
        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        return features.tolist(), elapsed_ms

    def _detect_crop_embed(
        self,
        image: Image.Image,
        detections: list[Detection],
        model: Optional[torch.nn.Module],
        onnx_session: Optional[Any],
        transform,
        label: Literal["person", "vehicle"],
        model_name: str,
    ) -> tuple[list[DetectedEmbedding], int]:
        if model is None and onnx_session is None:
            raise RuntimeError(f"Modelo {label} no disponible — pesos no cargados")

        t_start = time.perf_counter()
        rgb = image.convert("RGB") if image.mode != "RGB" else image

        if not detections:
            return [], 0

        t_crop = time.perf_counter()
        crops = [rgb.crop((det.x1, det.y1, det.x2, det.y2)) for det in detections]
        crop_ms = int((time.perf_counter() - t_crop) * 1000)

        tensors = []
        for crop in crops:
            if crop.mode != "RGB":
                crop = crop.convert("RGB")
            tensors.append(transform(crop))

        batch_tensor = torch.stack(tensors)
        preprocess_ms = int((time.perf_counter() - t_crop) * 1000)

        t_inference = time.perf_counter()
        features = self._forward_batch_tensor(
            batch_tensor=batch_tensor,
            model=model,
            onnx_session=onnx_session,
            label=label,
        )
        inference_ms = int((time.perf_counter() - t_inference) * 1000)

        embeddings_list = features.tolist()

        results: list[DetectedEmbedding] = []
        for det, embedding in zip(detections, embeddings_list):
            results.append(
                DetectedEmbedding(
                    bbox=(det.x1, det.y1, det.x2, det.y2),
                    confidence=det.confidence,
                    embedding=embedding,
                    object_type=label,
                    model=model_name,
                )
            )

        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        logger.info(
            "detect_crop_embed_ok",
            label=label,
            count=len(results),
            crop_ms=crop_ms,
            preprocess_ms=preprocess_ms,
            inference_ms=inference_ms,
            total_ms=elapsed_ms,
        )
        return results, elapsed_ms

    def _run_inference(
        self,
        image: Image.Image,
        model: Optional[torch.nn.Module],
        onnx_session: Optional[Any],
        transform,
        label: str,
    ) -> tuple[list[float], int]:
        if model is None and onnx_session is None:
            raise RuntimeError(f"Modelo {label} no disponible — pesos no cargados")

        t_start = time.perf_counter()
        tensor = preprocess_image(image, transform, torch.device("cpu"))
        features = self._forward_batch_tensor(
            batch_tensor=tensor,
            model=model,
            onnx_session=onnx_session,
            label=label,
        )

        embedding: list[float] = features.squeeze(0).tolist()
        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        return embedding, elapsed_ms
