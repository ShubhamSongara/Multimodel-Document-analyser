"""Health check endpoints for liveness and database readiness."""

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.database.dependencies import get_db_engine
from app.database.session import check_database_connection
from app.workers.redis_health import check_redis_connection

logger = get_logger(__name__)

router = APIRouter(prefix="/health", tags=["Health"])


@router.get(
    "",
    status_code=status.HTTP_200_OK,
    summary="Liveness health check",
    description="Confirms that the FastAPI application process is running.",
)
async def health_check() -> dict[str, str]:
    """Return basic application liveness status."""
    return {"status": "ok"}


@router.get(
    "/ready",
    status_code=status.HTTP_200_OK,
    summary="Readiness health check",
    description=(
        "Confirms that the application and PostgreSQL database are ready to serve requests."
    ),
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "Service is not ready because a required dependency is unavailable.",
        }
    },
)
async def readiness_check(
    engine: Engine = Depends(get_db_engine),
    settings: Settings = Depends(get_settings),
) -> JSONResponse:
    """Verify PostgreSQL and Redis connectivity using managed clients."""
    try:
        check_database_connection(engine)
    except (SQLAlchemyError, OSError) as exc:
        logger.error("Database readiness check failed (%s).", exc.__class__.__name__)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unavailable",
                "checks": {"database": "unavailable", "redis": "unknown"},
            },
        )

    redis_ok, _ = check_redis_connection(settings)
    redis_status = "ok" if redis_ok else "unavailable"
    if not redis_ok and settings.REDIS_HEALTHCHECK_REQUIRED:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unavailable",
                "checks": {"database": "ok", "redis": redis_status},
            },
        )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "ready",
            "checks": {"database": "ok", "redis": redis_status},
        },
    )
