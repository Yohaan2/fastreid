#!/usr/bin/env python
"""
Exporta un modelo FastReID (.yml + .pth) a ONNX y valida la paridad con PyTorch.

Se ejecuta UNA vez por versión de pesos (en producción ONNX_AUTO_EXPORT=false):

    python scripts/export_onnx.py --label person \
        --config configs/msmt17_sbs_R101ibn_person.yml \
        --weights weights/person_model.pth \
        --out weights/person_model.onnx

Pasos:
1. Carga estricta del .pth (misma lógica que el servicio: missing/unexpected keys
   o formas distintas → error; solo se ignora el clasificador).
2. Exporta con el mismo wrapper que usa el backend PyTorch (backbone + heads,
   entrada ya normalizada), eje batch dinámico y metadatos de trazabilidad
   (label, sha256 del .pth, forma de entrada).
   Verifica que el ONNX no tenga pesos float32 denormales; si los hay (el
   constant folding puede generarlos), los pone en 0 y lo re-guarda.
3. Valida con 16 entradas aleatorias normalizadas en batch 1 y batch 8:
   coseno PyTorch vs ONNX >= 0.999 en TODAS. Si no, borra la salida y sale con 1.
4. Escribe <out>.sha256 (formato sha256sum) y loguea tiempos por batch.

La exportación se escribe primero en un temporal y solo se mueve a --out si
pasa la validación: un --out existente nunca queda reemplazado por un ONNX malo.
No necesita API_KEY ni .env.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from pathlib import Path

# Permite `python scripts/export_onnx.py` desde la raíz del repo sin PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import onnx  # noqa: E402
import torch  # noqa: E402

from app.core.logger import get_logger, setup_logging  # noqa: E402
from app.services.fastreid_loader import (  # noqa: E402
    DEFAULT_OPSET,
    PARITY_MIN_COSINE,
    ModelLoadError,
    check_parity,
    count_onnx_denormal_initializers,
    create_onnx_session,
    export_fastreid_onnx,
    flush_onnx_denormal_initializers,
    load_fastreid_model,
    random_normalized_inputs,
    sha256_file,
    write_sha256_sidecar,
)
from app.services.preprocessing import (  # noqa: E402
    PERSON_HEIGHT,
    PERSON_WIDTH,
    VEHICLE_HEIGHT,
    VEHICLE_WIDTH,
)

INPUT_SIZE = {
    "person": (PERSON_HEIGHT, PERSON_WIDTH),
    "vehicle": (VEHICLE_HEIGHT, VEHICLE_WIDTH),
}
N_VALIDATION_INPUTS = 16
VALIDATION_BATCH_SIZES = (1, 8)

logger = get_logger("export_onnx")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exporta FastReID .pth → .onnx con validación de paridad PyTorch/ONNX."
    )
    parser.add_argument("--label", required=True, choices=sorted(INPUT_SIZE))
    parser.add_argument("--config", required=True, help="Config FastReID .yml")
    parser.add_argument("--weights", required=True, help="Pesos FastReID .pth")
    parser.add_argument("--out", required=True, help="Ruta de salida .onnx")
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument(
        "--threads", type=int, default=4, help="Hilos de CPU para PyTorch y ONNX Runtime"
    )
    parser.add_argument("--seed", type=int, default=0, help="Semilla de las entradas de validación")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(os.getenv("LOG_LEVEL", "INFO"))
    torch.set_num_threads(max(1, args.threads))

    height, width = INPUT_SIZE[args.label]
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_path = f"{out_path}.tmp.{uuid.uuid4().hex}"

    try:
        model, info = load_fastreid_model(
            config_path=args.config,
            weights_path=args.weights,
            label=args.label,
            device="cpu",
            strict=True,
        )

        t0 = time.perf_counter()
        export_fastreid_onnx(model, tmp_path, height, width, info, opset=args.opset)
        logger.info(
            "onnx_exported",
            label=args.label,
            opset=args.opset,
            input_shape=f"Nx3x{height}x{width}",
            export_s=round(time.perf_counter() - t0, 2),
        )

        # El constant folding puede generar pesos denormales nuevos (BN plegada
        # en la conv) aunque el state_dict ya venga limpio: dejarlos en 0.
        flushed, total_float = flush_onnx_denormal_initializers(tmp_path)
        remaining, _ = count_onnx_denormal_initializers(onnx.load(tmp_path))
        logger.info(
            "onnx_denormal_initializers_flushed",
            label=args.label,
            count=flushed,
            total_float_weights=total_float,
            remaining=remaining,
        )
        if remaining:
            logger.error("onnx_denormal_flush_failed", label=args.label, remaining=remaining)
            return 1

        session = create_onnx_session(tmp_path, args.threads)
        inputs = random_normalized_inputs(N_VALIDATION_INPUTS, height, width, seed=args.seed)
        reports = check_parity(model, session, inputs, batch_sizes=VALIDATION_BATCH_SIZES)
        del session

        for r in reports:
            logger.info(
                "parity_batch",
                label=args.label,
                batch_size=r.batch_size,
                n_batches=r.n_batches,
                min_cosine=round(r.min_cosine, 7),
                mean_cosine=round(r.mean_cosine, 7),
                pytorch_ms_per_batch=round(r.pytorch_ms_per_batch, 1),
                onnx_ms_per_batch=round(r.onnx_ms_per_batch, 1),
                pytorch_ms_per_crop=round(r.pytorch_ms_per_batch / r.batch_size, 1),
                onnx_ms_per_crop=round(r.onnx_ms_per_batch / r.batch_size, 1),
            )

        worst = min(r.min_cosine for r in reports)
        if worst < PARITY_MIN_COSINE:
            logger.error(
                "parity_failed",
                label=args.label,
                min_cosine=worst,
                threshold=PARITY_MIN_COSINE,
                hint="El ONNX no reproduce los embeddings de PyTorch; no se publica.",
            )
            return 1

        os.replace(tmp_path, out_path)
        digest = sha256_file(out_path)
        sidecar = write_sha256_sidecar(out_path, digest)
        logger.info(
            "export_completed",
            label=args.label,
            onnx_path=out_path,
            onnx_sha256=digest,
            sha256_file=sidecar,
            weights=args.weights,
            weights_sha256=info.weights_sha256,
            backbone=info.backbone,
            depth=info.depth,
            min_cosine=worst,
        )
        return 0

    except ModelLoadError as exc:
        logger.error("export_failed", label=args.label, error=str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI: cualquier fallo → código 1
        logger.error("export_failed", label=args.label, error_type=type(exc).__name__, error=str(exc))
        return 1
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    sys.exit(main())
