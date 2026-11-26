import os
from pathlib import Path
from typing import Optional

from .axelera_ultralytics_backend import AxeleraUltralyticsBackend
from .base import BackendConfig, InferenceBackend
from .ultralytics_backend import UltralyticsBackend


BACKENDS: dict[str, type[InferenceBackend]] = {
    "cpu": UltralyticsBackend,
    "axelera-ultralytics": AxeleraUltralyticsBackend,
}

ALLOWED_PROVIDERS: dict[str, set[str]] = {
    "yolo-v8": {"cpu", "axelera-ultralytics"},
}


def model_env_prefix(model_id: str) -> str:
    return model_id.upper().replace("-", "_")


def resolve_backend_config(
    model_id: str,
    default_model_path: str,
    provider: Optional[str] = None,
    axelera_model_path: Optional[str] = None,
    device: str = "cpu",
) -> BackendConfig:
    prefix = model_env_prefix(model_id)
    raw_provider = (
        provider
        if provider is not None
        else os.getenv(
            "DETECTION_INFERENCE_BACKEND",
            os.getenv(f"{prefix}_INFERENCE_BACKEND", "cpu"),
        )
    )
    resolved_provider = raw_provider.strip().lower()

    allowed = ALLOWED_PROVIDERS.get(model_id)
    if not allowed:
        raise ValueError(f"Unsupported model type: {model_id}")
    if resolved_provider not in allowed:
        raise ValueError(
            f"Backend {resolved_provider!r} is not supported for {model_id}; expected one of {sorted(allowed)}"
        )

    configured_path: Optional[str] = None
    if resolved_provider != "cpu":
        raw_axelera_path = (
            axelera_model_path
            if axelera_model_path is not None
            else os.getenv(
                "DETECTION_AXELERA_MODEL_PATH",
                os.getenv(f"{prefix}_AXELERA_MODEL_PATH"),
            )
        )
        configured_path = raw_axelera_path.strip() if raw_axelera_path else None
        if not configured_path:
            raise ValueError(
                f"DETECTION_AXELERA_MODEL_PATH (or {prefix}_AXELERA_MODEL_PATH) is required when backend={resolved_provider}"
            )

    model_path = Path(configured_path or default_model_path).expanduser()
    if not model_path.is_absolute():
        model_path = Path.cwd() / model_path
    return BackendConfig(
        model_id=model_id,
        provider=resolved_provider,
        model_path=model_path.resolve(),
        device=device if resolved_provider == "cpu" else "axelera",
    )


def create_backend(config: BackendConfig) -> InferenceBackend:
    return BACKENDS[config.provider]()
