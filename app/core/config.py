from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from functools import lru_cache
from typing import Literal, Optional


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        protected_namespaces=(),
        # El .env también contiene variables de compose/OTEL (FASTREID_REPLICAS,
        # OTEL_SDK_DISABLED, ...) que no son campos de Settings: ignorarlas.
        extra="ignore",
    )

    # Application
    app_env: str = Field(default="production", description="Entorno: development | production")
    log_level: str = Field(default="INFO", description="Nivel de logging")

    # Security
    api_key: str = Field(..., description="API Key interna requerida")

    # Model paths
    model_path_person: str = Field(default="weights/person_model.pth")
    model_path_vehicle: str = Field(default="weights/vehicle_model.pth")
    model_onnx_path_person: str = Field(default="weights/person_model.onnx")
    model_onnx_path_vehicle: str = Field(default="weights/vehicle_model.onnx")
    enable_onnx: bool = Field(
        default=True,
        description="OBSOLETO: el backend se elige con INFERENCE_BACKEND. Se mantiene por compatibilidad del .env",
    )

    # Carga estricta y backend de inferencia (los embeddings se comparan entre sí
    # en pgvector: nunca pueden salir de pesos incorrectos ni mezclar backends)
    strict_models: bool = Field(
        default=True,
        description="Abortar el arranque si los pesos faltan, no coinciden con el .yml o el warmup falla",
    )
    required_models: str = Field(
        default="person,vehicle",
        description="CSV de modelos que se exigen (carga + warmup) al arrancar: person,vehicle",
    )
    inference_backend: Literal["onnx", "pytorch"] = Field(
        default="onnx",
        description="onnx: solo .onnx con ONNX Runtime CPU | pytorch: solo .pth. Nunca se mezclan",
    )
    onnx_auto_export: bool = Field(
        default=False,
        description="Exportar .pth→.onnx en runtime si falta el .onnx (en producción usar scripts/export_onnx.py)",
    )
    fastreid_config_person: str = Field(default="configs/msmt17_sbs_R101ibn_person.yml")
    fastreid_config_vehicle: str = Field(default="configs/sbs_R50ibn_vehicle.yml")
    model_name_person: str = Field(default="msmt17_sbs_R101-ibn")
    model_name_vehicle: str = Field(default="sbs_R50-ibn_vehicle")
    embedding_dimension: int = Field(default=2048)

    # Micro-batching dinámico para alto volumen en CPU (1000 cámaras)
    batch_max_size: int = Field(default=12, description="Tamaño máximo de micro-batch de crops")
    batch_window_ms: int = Field(default=15, description="Ventana de agrupación de crops en milisegundos")
    cpu_threads: int = Field(default=4, description="Hilos intra-op de CPU por proceso para PyTorch/ONNX")

    # Detección de objetos (YOLO)
    detection_inference_backend: str = Field(
        default="cpu",
        description="Backend de inferencia para el detector YOLO: cpu | axelera-ultralytics",
    )
    detection_model_path: str = Field(
        default="weights/yolov8n.pt",
        description="Pesos del detector YOLO (.pt para CPU/CUDA).",
    )
    detection_axelera_model_path: Optional[str] = Field(
        default=None,
        description="Directorio del modelo YOLO compilado para chips Axelera (.axm).",
    )
    detection_confidence: float = Field(
        default=0.4, description="Confianza mínima para aceptar una detección"
    )
    detection_fallback_confidence: float = Field(
        default=0.15,
        description="Confianza mínima en segundo intento con padding para crops cerrados",
    )
    detection_iou: float = Field(default=0.45, description="Umbral IoU para NMS")
    detection_person_class: int = Field(default=0, description="Clase COCO de persona")
    detection_vehicle_classes: str = Field(
        default="2,3,5,7",
        description="Clases COCO de vehículo (car, motorcycle, bus, truck)",
    )

    # Image validation
    max_image_mb: float = Field(default=5.0, description="Tamaño máximo de imagen en MB")
    min_image_width: int = Field(default=32, description="Ancho mínimo en píxeles")
    min_image_height: int = Field(default=32, description="Alto mínimo en píxeles")

    # Performance
    enable_gpu: bool = Field(default=False, description="Activar inferencia GPU (CUDA)")
    request_timeout: int = Field(default=30, description="Timeout máximo por request en segundos")

    # Rate limiting (slowapi). Con N réplicas detrás de Nginx el límite es por
    # réplica y por IP de Nginx, así que en producción se desactiva.
    rate_limit_enabled: bool = Field(
        default=False, description="Aplicar los decoradores de slowapi en /embed/*"
    )
    rate_limit_embed: str = Field(default="6000/minute", description="Rate limit para endpoints /embed/*")
    rate_limit_health: str = Field(
        default="240/minute",
        description="SIN USO: /health nunca tiene rate limit. Se mantiene por compatibilidad del .env",
    )

    @property
    def max_image_bytes(self) -> int:
        return int(self.max_image_mb * 1024 * 1024)

    @property
    def required_model_set(self) -> set[str]:
        """Parsea REQUIRED_MODELS (CSV). Falla si contiene un modelo desconocido."""
        names = {m.strip().lower() for m in self.required_models.split(",") if m.strip()}
        unknown = names - {"person", "vehicle"}
        if unknown:
            raise ValueError(
                f"REQUIRED_MODELS contiene modelos desconocidos: {sorted(unknown)} "
                "(válidos: person, vehicle)"
            )
        return names

    @property
    def vehicle_class_ids(self) -> set[int]:
        """Parsea la lista CSV de clases de vehículo a un set de enteros."""
        try:
            return {
                int(c.strip())
                for c in self.detection_vehicle_classes.split(",")
                if c.strip()
            }
        except Exception:
            return {2, 3, 5, 7}  # Clases COCO por defecto si falla el parseo


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
