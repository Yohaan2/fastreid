from typing import Union

import torch
from fastapi import APIRouter, status
from fastapi.responses import JSONResponse

from app.api.dependencies import get_fastreid_service
from app.core.config import settings
from app.models.schemas import HealthResponse

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Estado del servicio",
    description=(
        "200 si todos los modelos de REQUIRED_MODELS están cargados; "
        "503 {'status': 'degraded'} si falta alguno. Sin rate limit (lo usan "
        "el HEALTHCHECK de Docker y Nginx)."
    ),
    tags=["Observabilidad"],
    responses={503: {"description": "Algún modelo requerido no está cargado"}},
)
async def health() -> Union[HealthResponse, JSONResponse]:
    service = get_fastreid_service()
    required = sorted(settings.required_model_set)
    missing = [label for label in required if not service.is_loaded(label)]

    body = HealthResponse(
        status="degraded" if missing else "ok",
        model_person_loaded=service.person_model_loaded,
        model_vehicle_loaded=service.vehicle_model_loaded,
        gpu_available=torch.cuda.is_available(),
        device=str(service.device),
    )
    if not missing:
        return body

    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            **body.model_dump(),
            "inference_backend": service.inference_backend,
            "required_models": required,
            "missing_models": missing,
        },
    )
