"""
Tracing OpenTelemetry (OTLP gRPC).

Con OTEL_SDK_DISABLED=true|1|yes las funciones son no-op y NO se importa el
exporter gRPC ni el SDK (evita hilos de exportación y reintentos contra un
collector inexistente en producción).
"""
from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Optional
from urllib.parse import urlparse

from fastapi import FastAPI

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider

logger = logging.getLogger(__name__)


def tracing_disabled() -> bool:
    return os.getenv("OTEL_SDK_DISABLED", "").strip().lower() in {"true", "1", "yes"}


def _exporter_config() -> tuple[str, bool]:
    configured_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
    parsed = urlparse(configured_endpoint)

    if parsed.scheme in {"http", "https"}:
        endpoint = parsed.netloc or parsed.path
        return endpoint, parsed.scheme == "http"

    return configured_endpoint, True


def configure_tracing(app: FastAPI) -> Optional["TracerProvider"]:
    if tracing_disabled():
        logger.info("tracing_disabled", extra={"reason": "OTEL_SDK_DISABLED"})
        return None

    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    endpoint, insecure = _exporter_config()
    service_name = os.getenv("OTEL_SERVICE_NAME", "fastreid")
    provider = TracerProvider(
        resource=Resource.create({"service.name": service_name}),
    )
    provider.add_span_processor(
        BatchSpanProcessor(
            OTLPSpanExporter(endpoint=endpoint, insecure=insecure),
        )
    )
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider)

    logger.info("tracing_configured", extra={"service_name": service_name, "endpoint": endpoint})
    return provider


def shutdown_tracing(app: FastAPI, provider: Optional["TracerProvider"]) -> None:
    if provider is None:
        return

    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.uninstrument_app(app)
    provider.shutdown()
