from .base import BackendConfig, InferenceBackend, LoadedModel


class AxeleraUltralyticsBackend(InferenceBackend):
    provider = "axelera-ultralytics"

    def load(self, config: BackendConfig) -> LoadedModel:
        if not config.model_path.is_dir():
            raise ValueError(f"Axelera model directory not found: {config.model_path}")
        if not any(config.model_path.glob("*.axm")):
            raise ValueError(f"No .axm file found in Axelera model directory: {config.model_path}")

        from ultralytics import YOLO

        return LoadedModel(config, YOLO(str(config.model_path)))
