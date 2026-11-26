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
- Los pesos denormales (0 < |w| < finfo.tiny) se ponen SIEMPRE en 0 al cargar
  el .pth y se limpian también en el .onnx exportado: con denormales las
  convoluciones van por el camino lento de la CPU (~10x más lentas).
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


# Denormal = exponente 0 y mantisa != 0, equivalente a 0 < |w| < finfo(dtype).tiny.
# Se detecta POR BITS y no con comparaciones float: si el hilo tiene DAZ activo
# (torch.set_flush_denormal(True), o ONNX Runtime con session.set_denormal_as_zero),
# la CPU lee los denormales como 0 y `w != 0` daría False → no se limpiarían.
_DENORMAL_BITS = {
    torch.float32: (torch.int32, 0x7F800000, 0x007FFFFF),
    torch.float64: (torch.int64, 0x7FF0000000000000, 0x000FFFFFFFFFFFFF),
    torch.float16: (torch.int16, 0x7C00, 0x03FF),
    torch.bfloat16: (torch.int16, 0x7F80, 0x007F),
}


def _torch_denormal_mask(value: torch.Tensor) -> torch.Tensor:
    int_dtype, exp_mask, mant_mask = _DENORMAL_BITS[value.dtype]
    bits = value.contiguous().view(int_dtype)
    return ((bits & exp_mask) == 0) & ((bits & mant_mask) != 0)


def _np_float32_denormal_mask(arr: np.ndarray) -> np.ndarray:
    bits = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    return ((bits & 0x7F800000) == 0) & ((bits & 0x007FFFFF) != 0)


def flush_denormal_weights(state_dict: dict) -> int:
    """
    Pone en 0.0 los valores denormales (0 < |w| < finfo(dtype).tiny) de cada tensor
    de punto flotante del state_dict, in-place. Devuelve cuántos valores cambió.

    Las convoluciones con pesos denormales van por el camino lento de la CPU
    (msmt17 sbs R101-ibn: 7.8M de 42.5M pesos, 244 → 21 ms/recorte) y su aporte
    al embedding es despreciable (coseno 0.9999999 contra el original).
    """
    flushed = 0
    for key, value in state_dict.items():
        if not torch.is_tensor(value) or not value.is_floating_point():
            continue
        mask = _torch_denormal_mask(value)
        count = int(mask.sum())
        if count:
            state_dict[key] = value.masked_fill(mask, 0.0)
            flushed += count
    return flushed


def _count_float_weights(state_dict: dict) -> int:
    return sum(
        v.numel() for v in state_dict.values() if torch.is_tensor(v) and v.is_floating_point()
    )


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

    # SIEMPRE (no configurable): PyTorch y ONNX parten de los mismos pesos sin
    # denormales y siguen siendo idénticos entre sí.
    total_float = _count_float_weights(state_dict)
    flushed = flush_denormal_weights(state_dict)
    logger.info(
        "denormal_weights_flushed",
        label=label,
        count=flushed,
        percent=round(100.0 * flushed / total_float, 3) if total_float else 0.0,
        total_float_weights=total_float,
    )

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
    # Flush-to-zero de activaciones. NO afecta a los pesos (ORT los preempaqueta):
    # esos deben venir limpios del export (ver flush_onnx_denormal_initializers).
    sess_options.add_session_config_entry("session.set_denormal_as_zero", "1")
    return ort.InferenceSession(
        onnx_path,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )


def _onnx_float_tensors(proto: Any):
    """Initializers float32 del grafo y tensores float32 de nodos Constant (pesos plegados)."""
    from onnx import TensorProto

    for init in proto.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            yield init
    for node in proto.graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT:
                    yield attr.t


def count_onnx_denormal_initializers(proto: Any) -> tuple[int, int]:
    """(valores float32 denormales, total de valores float32) en los pesos del ONNX."""
    from onnx import numpy_helper

    denormal = total = 0
    for tensor in _onnx_float_tensors(proto):
        arr = numpy_helper.to_array(tensor)
        total += arr.size
        denormal += int(np.count_nonzero(_np_float32_denormal_mask(arr)))
    return denormal, total


def flush_onnx_denormal_initializers(onnx_path: str) -> tuple[int, int]:
    """
    Pone en 0.0 los pesos float32 denormales del ONNX y lo re-guarda (conserva
    metadatos). El constant folding del export (p. ej. BN plegada en la conv)
    puede generar denormales nuevos aunque el state_dict ya venga limpio.
    Devuelve (valores limpiados, total de valores float32).
    """
    import onnx
    from onnx import numpy_helper

    proto = onnx.load(onnx_path)
    flushed = total = 0
    for tensor in _onnx_float_tensors(proto):
        arr = numpy_helper.to_array(tensor)
        total += arr.size
        mask = _np_float32_denormal_mask(arr)
        count = int(np.count_nonzero(mask))
        if count:
            clean = arr.copy()
            clean[mask] = 0.0
            tensor.CopyFrom(numpy_helper.from_array(clean, tensor.name))
            flushed += count
    if flushed:
        onnx.save(proto, onnx_path)
    return flushed, total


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

    # Pesos denormales → convoluciones por el camino lento de la CPU (~10x).
    # session.set_denormal_as_zero no los cubre: deben venir limpios del export.
    import onnx

    denormal, total_float = count_onnx_denormal_initializers(onnx.load(onnx_path))
    if denormal:
        problems.append(
            f"ONNX con pesos denormales ({denormal} de {total_float}): "
            "re-exportar con scripts/export_onnx.py"
        )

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
        denormal_weights=denormal,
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
