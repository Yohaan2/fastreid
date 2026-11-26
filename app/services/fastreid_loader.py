"""
Carga estricta de modelos FastReID, exportación a ONNX y verificación de paridad.

Este módulo NO importa `app.core.config.settings`: lo usan tanto el servicio
(`FastReIDService`) como el CLI `scripts/export_onnx.py`, que debe poder correr
sin `API_KEY` ni `.env`.

Garantías (los embeddings se guardan en pgvector y se comparan entre sí):
- Con `strict=True`, cualquier discrepancia entre el `.yml` y el `.pth`
  (claves faltantes, sobrantes o con otra forma) es un error. Solo se ignora
  el clasificador de entrenamiento (`heads.weight` / `heads.classifier.*`),
  que no participa en el cálculo del embedding. Si el checkpoint trae
  `pixel_mean`/`pixel_std` (FastReID v0.1) se verifican contra la normalización
  del preprocesado: si difieren, error.
- El `.onnx` lleva en sus metadatos la etiqueta (person/vehicle), el sha256 del
  `.pth` de origen y la forma de entrada, para detectar en el arranque un ONNX
  cruzado o desactualizado.
"""
from __future__ import annotations

import gc
import hashlib
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

from app.core.logger import get_logger
from app.services.preprocessing import IMAGENET_MEAN, IMAGENET_STD

logger = get_logger(__name__)

ONNX_META_PREFIX = "fastreid."
ONNX_INPUT_NAME = "input"
ONNX_OUTPUT_NAME = "features"
DEFAULT_OPSET = 17
PARITY_MIN_COSINE = 0.999


class ModelLoadError(RuntimeError):
    """Los pesos/ONNX no existen, no corresponden a la arquitectura o no pasan el warmup."""


def is_classifier_key(key: str) -> bool:
    """Clasificador de entrenamiento: no interviene en el embedding (se ignora)."""
    return key == "heads.weight" or key.startswith("heads.classifier.")


def sha256_file(path: str, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_sha256_sidecar(path: str) -> Optional[str]:
    """Lee `<path>.sha256` (formato `sha256sum`: '<hash>  <archivo>'). None si no existe."""
    sidecar = f"{path}.sha256"
    if not os.path.exists(sidecar):
        return None
    with open(sidecar, "r", encoding="utf-8") as fh:
        content = fh.read().strip()
    return content.split()[0].lower() if content else None


def write_sha256_sidecar(path: str, digest: str) -> str:
    sidecar = f"{path}.sha256"
    with open(sidecar, "w", encoding="utf-8") as fh:
        fh.write(f"{digest}  {os.path.basename(path)}\n")
    return sidecar


@dataclass
class LoadedModelInfo:
    label: str
    config_path: str
    weights_path: str
    weights_sha256: str
    backbone: str
    depth: str
    with_ibn: bool
    with_nl: bool
    ignored_keys: list[str] = field(default_factory=list)


class FastReIDFeatureWrapper(torch.nn.Module):
    """
    Envuelve el modelo FastReID para que reciba un tensor `(N, 3, H, W)` ya
    normalizado (ImageNet mean/std) y retorne directamente las features `(N, D)`.

    `Baseline.forward` llama a `preprocess_image`, que vuelve a restar
    pixel_mean / dividir por pixel_std; como `PERSON_TRANSFORM`/`VEHICLE_TRANSFORM`
    ya normalizan, se llama directamente a backbone + heads (misma ruta que el
    backend PyTorch del servicio), así PyTorch y ONNX calculan exactamente lo mismo.
    """

    def __init__(self, base_model: torch.nn.Module) -> None:
        super().__init__()
        self.base_model = base_model
        self._has_backbone_heads = hasattr(base_model, "backbone") and hasattr(base_model, "heads")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._has_backbone_heads:
            out = self.base_model.heads(self.base_model.backbone(x))
        else:
            out = self.base_model(x)
        if isinstance(out, dict):
            return out["features"]
        return out


# ---------------------------------------------------------------------------
# Carga estricta de .pth
# ---------------------------------------------------------------------------

_NORMALIZATION_KEYS = {
    "pixel_mean": [m * 255.0 for m in IMAGENET_MEAN],
    "pixel_std": [s * 255.0 for s in IMAGENET_STD],
}


def _verify_checkpoint_normalization(state_dict: dict, label: str, weights_path: str) -> None:
    """Saca pixel_mean/pixel_std del state_dict si coinciden con el preprocesado; si no, lanza."""
    verified = {}
    for key, expected in _NORMALIZATION_KEYS.items():
        if key not in state_dict:
            continue
        value = torch.as_tensor(state_dict.pop(key), dtype=torch.float32).flatten()
        expected_t = torch.tensor(expected, dtype=torch.float32)
        if value.shape != expected_t.shape or not torch.allclose(value, expected_t, atol=1e-3):
            raise ModelLoadError(
                f"[{label}] {key} del checkpoint {weights_path} = {value.tolist()} no coincide con "
                f"la normalización del preprocesado {expected}: los embeddings serían incorrectos"
            )
        verified[key] = [round(v, 3) for v in value.tolist()]
    if verified:
        logger.info("checkpoint_normalization_verified", label=label, **verified)



def load_fastreid_model(
    config_path: str,
    weights_path: str,
    label: str,
    device: torch.device | str = "cpu",
    strict: bool = True,
) -> tuple[torch.nn.Module, LoadedModelInfo]:
    """
    Construye el modelo desde `config_path` y carga `weights_path`.

    Lanza `ModelLoadError` si faltan archivos, FastReID no está instalado o hay
    claves con forma distinta. Con `strict=True` también lanza si hay
    `missing_keys` / `unexpected_keys` (salvo el clasificador).
    """
    if not os.path.isfile(config_path):
        raise ModelLoadError(f"[{label}] config FastReID no encontrado: {config_path}")
    if not os.path.isfile(weights_path):
        raise ModelLoadError(f"[{label}] pesos no encontrados: {weights_path}")

    try:
        from fastreid.config import get_cfg
        from fastreid.modeling.meta_arch import build_model
    except ImportError as exc:
        raise ModelLoadError(
            f"[{label}] FastReID no está instalado (PYTHONPATH=/opt/fast-reid): {exc}"
        ) from exc

    cfg = get_cfg()
    cfg.merge_from_file(config_path)
    cfg.MODEL.WEIGHTS = weights_path
    cfg.MODEL.BACKBONE.PRETRAIN = False
    cfg.MODEL.DEVICE = str(device)
    cfg.CUDNN_BENCHMARK = False
    cfg.freeze()

    weights_sha256 = sha256_file(weights_path)
    info = LoadedModelInfo(
        label=label,
        config_path=config_path,
        weights_path=weights_path,
        weights_sha256=weights_sha256,
        backbone=str(cfg.MODEL.BACKBONE.NAME),
        depth=str(cfg.MODEL.BACKBONE.DEPTH),
        with_ibn=bool(cfg.MODEL.BACKBONE.WITH_IBN),
        with_nl=bool(cfg.MODEL.BACKBONE.WITH_NL),
    )
    logger.info(
        "model_loading",
        label=label,
        backbone=info.backbone,
        depth=info.depth,
        with_ibn=info.with_ibn,
        with_nl=info.with_nl,
        config=config_path,
        weights=weights_path,
        weights_sha256=weights_sha256,
        strict=strict,
    )

    model = build_model(cfg)

    # Liberar el optimizer/scheduler del checkpoint: solo interesa "model"
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt.pop("model")
        ckpt.clear()
    else:
        state_dict = ckpt
    del ckpt

    if not isinstance(state_dict, dict):
        raise ModelLoadError(
            f"[{label}] el checkpoint {weights_path} no contiene un state_dict "
            f"(tipo {type(state_dict).__name__})"
        )

    model_state = model.state_dict()

    # Compatibilidad FastReID v0.1 (`heads.bnneck.*`) → master (`heads.bottleneck.0.*`).
    # Es un renombrado 1:1 de las mismas tensores, no una pérdida de pesos.
    remapped = []
    for suffix in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
        old_key, new_key = f"heads.bnneck.{suffix}", f"heads.bottleneck.0.{suffix}"
        if old_key in state_dict and new_key in model_state and new_key not in state_dict:
            state_dict[new_key] = state_dict.pop(old_key)
            remapped.append(old_key)
    if remapped:
        logger.info("checkpoint_bnneck_remapped", label=label, keys=remapped)

    # El clasificador depende del nº de identidades del dataset de entrenamiento
    # (no del cfg de inferencia): se descarta para evitar 'size mismatch'.
    ignored = sorted(k for k in state_dict if is_classifier_key(k))
    for k in ignored:
        state_dict.pop(k)
    info.ignored_keys = ignored

    # Checkpoints FastReID v0.1 guardan pixel_mean/pixel_std (en master son buffers
    # no persistentes). No son pesos, pero definen la normalización con la que se
    # entrenó: se VERIFICAN contra la del preprocesado (ImageNet x255) en vez de
    # ignorarlos. Si difieren, los embeddings saldrían mal normalizados → error.
    _verify_checkpoint_normalization(state_dict, label, weights_path)

    mismatched = sorted(
        f"{k}: checkpoint{tuple(state_dict[k].shape)} != modelo{tuple(model_state[k].shape)}"
        for k in state_dict
        if k in model_state
        and hasattr(state_dict[k], "shape")
        and tuple(state_dict[k].shape) != tuple(model_state[k].shape)
    )
    if mismatched:
        raise ModelLoadError(
            f"[{label}] el .yml ({config_path}) no corresponde al .pth ({weights_path}): "
            f"{len(mismatched)} claves con forma distinta: {mismatched}"
        )

    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = sorted(k for k in incompatible.missing_keys if not is_classifier_key(k))
    unexpected = sorted(k for k in incompatible.unexpected_keys if not is_classifier_key(k))
    state_dict.clear()
    del state_dict, model_state
    gc.collect()

    if missing or unexpected:
        msg = (
            f"[{label}] el .yml ({config_path}) no corresponde al .pth ({weights_path}): "
            f"missing_keys={missing} unexpected_keys={unexpected}"
        )
        if strict:
            raise ModelLoadError(msg)
        logger.warning(
            "checkpoint_keys_mismatch_non_strict",
            label=label,
            missing_keys=missing,
            unexpected_keys=unexpected,
        )

    model.eval()
    model.to(device)
    logger.info(
        "model_loaded",
        label=label,
        backbone=info.backbone,
        depth=info.depth,
        weights=weights_path,
        weights_sha256=weights_sha256,
        ignored_classifier_keys=ignored,
        device=str(device),
    )
    return model, info


# ---------------------------------------------------------------------------
# ONNX: exportación, sesión y metadatos
# ---------------------------------------------------------------------------


def create_onnx_session(onnx_path: str, cpu_threads: int) -> Any:
    import onnxruntime as ort

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.intra_op_num_threads = max(1, int(cpu_threads))
    sess_options.inter_op_num_threads = 1
    return ort.InferenceSession(
        onnx_path,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )


def onnx_metadata(session: Any) -> dict[str, str]:
    """Metadatos `fastreid.*` embebidos por `export_fastreid_onnx` (sin prefijo)."""
    custom = session.get_modelmeta().custom_metadata_map or {}
    return {
        k[len(ONNX_META_PREFIX):]: v for k, v in custom.items() if k.startswith(ONNX_META_PREFIX)
    }


def export_fastreid_onnx(
    model: torch.nn.Module,
    out_path: str,
    height: int,
    width: int,
    info: LoadedModelInfo,
    opset: int = DEFAULT_OPSET,
) -> None:
    """
    Exporta `model` (vía `FastReIDFeatureWrapper`) a `out_path` con eje batch
    dinámico y metadatos de trazabilidad. Escribe directamente en `out_path`:
    el llamador decide si es un archivo temporal.
    """
    import onnx

    wrapper = FastReIDFeatureWrapper(model).eval().to("cpu")
    dummy = torch.randn(1, 3, height, width, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy,
            out_path,
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=[ONNX_INPUT_NAME],
            output_names=[ONNX_OUTPUT_NAME],
            dynamic_axes={
                ONNX_INPUT_NAME: {0: "batch_size"},
                ONNX_OUTPUT_NAME: {0: "batch_size"},
            },
        )

    proto = onnx.load(out_path)
    meta = {
        "label": info.label,
        "config": os.path.basename(info.config_path),
        "weights": os.path.basename(info.weights_path),
        "weights_sha256": info.weights_sha256,
        "backbone": info.backbone,
        "depth": info.depth,
        "input_shape": f"3x{height}x{width}",
        "opset": str(opset),
    }
    del proto.metadata_props[:]
    for key, value in meta.items():
        entry = proto.metadata_props.add()
        entry.key = f"{ONNX_META_PREFIX}{key}"
        entry.value = value
    onnx.checker.check_model(proto)
    onnx.save(proto, out_path)


def verify_onnx_session(
    session: Any,
    onnx_path: str,
    label: str,
    height: int,
    width: int,
    weights_path: Optional[str],
    strict: bool,
) -> dict[str, str]:
    """
    Comprueba que el ONNX corresponde a `label`, a la resolución de entrada del
    preprocesado y (si el .pth está disponible) al .pth configurado.
    Con `strict=True` cualquier discrepancia lanza `ModelLoadError`.
    """
    problems: list[str] = []

    shape = list(session.get_inputs()[0].shape)
    if len(shape) != 4 or shape[1:] != [3, height, width]:
        problems.append(f"forma de entrada {shape} != [N, 3, {height}, {width}]")

    meta = onnx_metadata(session)
    if not meta:
        problems.append(
            "sin metadatos fastreid.* (exportado con una versión anterior): "
            "re-exportar con scripts/export_onnx.py"
        )
    else:
        if meta.get("label") != label:
            problems.append(f"etiqueta del ONNX '{meta.get('label')}' != '{label}'")
        if weights_path and os.path.isfile(weights_path):
            current = sha256_file(weights_path)
            if meta.get("weights_sha256") != current:
                problems.append(
                    f"ONNX exportado desde un .pth distinto (sha256 {meta.get('weights_sha256')}) "
                    f"al configurado {weights_path} (sha256 {current}): re-exportar"
                )
        else:
            logger.warning(
                "onnx_source_weights_not_verifiable",
                label=label,
                weights_path=weights_path,
                onnx_weights_sha256=meta.get("weights_sha256"),
            )

    onnx_sha = sha256_file(onnx_path)
    expected_sha = read_sha256_sidecar(onnx_path)
    if expected_sha is None:
        logger.warning("onnx_sha256_sidecar_missing", label=label, onnx_path=onnx_path)
    elif expected_sha != onnx_sha:
        problems.append(f"sha256 del ONNX {onnx_sha} != {onnx_path}.sha256 ({expected_sha})")

    if problems:
        msg = f"[{label}] ONNX inválido {onnx_path}: " + "; ".join(problems)
        if strict:
            raise ModelLoadError(msg)
        logger.error("onnx_verification_failed_non_strict", label=label, problems=problems)

    logger.info(
        "onnx_model_loaded",
        label=label,
        onnx_path=onnx_path,
        onnx_sha256=onnx_sha,
        source_weights_sha256=meta.get("weights_sha256"),
        backbone=meta.get("backbone"),
        depth=meta.get("depth"),
        input_shape=meta.get("input_shape"),
    )
    return meta


# ---------------------------------------------------------------------------
# Paridad PyTorch vs ONNX
# ---------------------------------------------------------------------------


def random_normalized_inputs(n: int, height: int, width: int, seed: int = 0) -> torch.Tensor:
    """`n` imágenes aleatorias en [0,1] normalizadas con ImageNet mean/std (como el preprocesado)."""
    gen = torch.Generator().manual_seed(seed)
    pixels = torch.rand(n, 3, height, width, generator=gen)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (pixels - mean) / std


@dataclass
class ParityReport:
    batch_size: int
    min_cosine: float
    mean_cosine: float
    pytorch_ms_per_batch: float
    onnx_ms_per_batch: float
    n_batches: int


def check_parity(
    model: torch.nn.Module,
    session: Any,
    inputs: torch.Tensor,
    batch_sizes: tuple[int, ...] = (1, 8),
) -> list[ParityReport]:
    """Compara embeddings L2-normalizados PyTorch vs ONNX, batch a batch."""
    wrapper = FastReIDFeatureWrapper(model).eval().to("cpu")
    input_name = session.get_inputs()[0].name
    reports: list[ParityReport] = []

    for bs in batch_sizes:
        cosines: list[float] = []
        pt_times: list[float] = []
        ort_times: list[float] = []
        for start in range(0, inputs.shape[0], bs):
            chunk = inputs[start:start + bs]

            t0 = time.perf_counter()
            with torch.inference_mode():
                pt = wrapper(chunk)
            pt_times.append((time.perf_counter() - t0) * 1000)

            t0 = time.perf_counter()
            ort_out = session.run(None, {input_name: chunk.numpy()})[0]
            ort_times.append((time.perf_counter() - t0) * 1000)

            ort = torch.from_numpy(np.asarray(ort_out, dtype=np.float32))
            if pt.shape != ort.shape:
                raise ModelLoadError(
                    f"forma de salida distinta PyTorch {tuple(pt.shape)} vs ONNX {tuple(ort.shape)}"
                )
            cos = (F.normalize(pt, p=2, dim=1) * F.normalize(ort, p=2, dim=1)).sum(dim=1)
            # NaN/Inf cuentan como discrepancia total (nunca pasan el umbral)
            cosines.extend(torch.nan_to_num(cos, nan=-1.0, posinf=-1.0, neginf=-1.0).tolist())

        reports.append(
            ParityReport(
                batch_size=bs,
                min_cosine=float(min(cosines)),
                mean_cosine=float(sum(cosines) / len(cosines)),
                pytorch_ms_per_batch=float(sum(pt_times) / len(pt_times)),
                onnx_ms_per_batch=float(sum(ort_times) / len(ort_times)),
                n_batches=len(pt_times),
            )
        )
    return reports
