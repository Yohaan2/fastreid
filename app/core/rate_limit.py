"""
Rate limiting con slowapi, compartido por toda la app.

En producción (N réplicas detrás de Nginx, un único cliente: Perceiver) el
límite por IP no tiene sentido: todas las peticiones llegan con la IP de Nginx
y el contador es por réplica. Con RATE_LIMIT_ENABLED=false los decoradores no
se aplican (cero overhead por request).
"""
from typing import Callable, TypeVar

from slowapi import Limiter
from slowapi.util import get_remote_address

from app.core.config import settings

F = TypeVar("F", bound=Callable)

limiter = Limiter(key_func=get_remote_address, enabled=settings.rate_limit_enabled)


def rate_limit(limit_value: str) -> Callable[[F], F]:
    """`@limiter.limit(...)` si RATE_LIMIT_ENABLED=true; si no, deja el endpoint intacto."""
    if settings.rate_limit_enabled:
        return limiter.limit(limit_value)

    def _identity(func: F) -> F:
        return func

    return _identity
