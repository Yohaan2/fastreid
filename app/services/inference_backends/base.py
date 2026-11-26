from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BackendConfig:
    model_id: str
    provider: str
    model_path: Path
    device: str = "cpu"


@dataclass
class LoadedModel:
    config: BackendConfig
    runtime: Any

    @property
    def provider(self) -> str:
        return self.config.provider

    @property
    def model_id(self) -> str:
        return self.config.model_id

    def __call__(self, *args, **kwargs):
        return self.runtime(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self.runtime, name)


class InferenceBackend(ABC):
    provider: str

    @abstractmethod
    def load(self, config: BackendConfig) -> LoadedModel:
        raise NotImplementedError
