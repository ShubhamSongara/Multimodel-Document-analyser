"""Redis connectivity and health-check helpers for Phase 12."""

from urllib.parse import urlparse

import redis

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def redact_redis_url(url: str) -> str:
    """Return a credential-free host:port/db summary for safe logging."""
    parsed = urlparse(url)
    host = parsed.hostname or "localhost"
    port = parsed.port or 6379
    db = parsed.path or "/0"
    return f"{parsed.scheme}://{host}:{port}{db}"


def check_redis_connection(settings: Settings | None = None) -> tuple[bool, str | None]:
    """Ping Redis with configured timeout; returns (is_healthy, safe_error)."""
    cfg = settings or get_settings()
    timeout = min(cfg.REDIS_CONNECT_TIMEOUT_SECONDS, 1.0)
    try:
        client = redis.Redis.from_url(
            cfg.REDIS_URL,
            socket_connect_timeout=timeout,
            socket_timeout=timeout,
        )
        try:
            ok = bool(client.ping())
            return ok, None if ok else "Redis ping returned false."
        finally:
            client.close()
    except Exception as exc:
        logger.warning(
            "Redis connectivity check failed for %s (%s).",
            redact_redis_url(cfg.REDIS_URL),
            exc.__class__.__name__,
        )
        return False, f"Redis unavailable ({exc.__class__.__name__})."
