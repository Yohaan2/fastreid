from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.api.routes import embed, health
from app.core.config import settings
from app.core.logger import get_logger, setup_logging
from app.core.rate_limit import limiter
from app.core.tracing import configure_tracing, shutdown_tracing
from app.services.detection_service import DetectionService
from app.services.fastreid_service import FastReIDService

setup_logging(settings.log_level)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Lifespan handler:
    - Startup: carga modelos UNA SOLA VEZ en el singleton FastReIDService y
      ejecuta el warmup. Con STRICT_MODELS=true un fallo aborta el arranque
      (uvicorn sale y el contenedor nunca queda healthy).
    - Shutdown: cierra el tracing si estaba activo.
    """
    logger.info("service_startup", env=settings.app_env)
    reid_service = FastReIDService.get_instance()
    try:
        reid_service.warmup()
    except Exception as exc:
        logger.critical("startup_aborted", error_type=type(exc).__name__, error=str(exc))
        raise
    detector = DetectionService.get_instance()
    logger.info(
        "service_ready",
        person_model=reid_service.person_model_loaded,
        vehicle_model=reid_service.vehicle_model_loaded,
        detector=detector.model_loaded,
        detector_backend=detector.provider,
        device=str(reid_service.device),
        inference_backend=reid_service.inference_backend,
        rate_limit_enabled=settings.rate_limit_enabled,
    )

    try:
        yield
    finally:
        logger.info("service_shutdown")
        shutdown_tracing(app, tracer_provider)


app = FastAPI(
    title="FastReID Embedding Service",
    description=(
        "Microservicio de generación de embeddings visuales para re-identificación "
        "de personas y vehículos. Parte del ecosistema OPTRAX."
    ),
    version="1.0.0",
    docs_url="/docs" if settings.app_env == "development" else None,
    redoc_url="/redoc" if settings.app_env == "development" else None,
    openapi_url="/openapi.json" if settings.app_env == "development" else None,
    lifespan=lifespan,
)

tracer_provider = configure_tracing(app)

# Rate limiting (solo activo con RATE_LIMIT_ENABLED=true)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


# ------------------------------------------------------------------
# Manejo de excepciones genéricas — NO exponer stack traces
# ------------------------------------------------------------------

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "unhandled_exception",
        path=str(request.url.path),
        method=request.method,
        error_type=type(exc).__name__,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Error interno del servidor"},
    )


# ------------------------------------------------------------------
# Routers
# ------------------------------------------------------------------

app.include_router(health.router, prefix="", tags=["Observabilidad"])
app.include_router(embed.router, prefix="", tags=["Embeddings"])
