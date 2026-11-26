from .base import BackendConfig, InferenceBackend, LoadedModel


class UltralyticsBackend(InferenceBackend):
    provider = "cpu"

    def load(self, config: BackendConfig) -> LoadedModel:
        if not config.model_path.is_file():
            raise ValueError(f"Ultralytics model file not found: {config.model_path}")

        from ultralytics import YOLO

        runtime = YOLO(str(config.model_path))
        if config.model_path.suffix.lower() == ".pt" and config.device:
            runtime.to(config.device)
        return LoadedModel(config, runtime)
