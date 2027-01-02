"""Dedicated Celery application configuration for Phase 12 background processing."""

from celery import Celery
from celery.signals import worker_process_shutdown, worker_shutdown

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.database.session import dispose_engine

logger = get_logger(__name__)


def create_celery_app(settings: Settings | None = None) -> Celery:
    """Create and configure the Celery application from centralized Pydantic Settings."""
    cfg = settings or get_settings()
    app = Celery(
        "multimodal_document_analyser",
        broker=cfg.CELERY_BROKER_URL,
        backend=cfg.CELERY_RESULT_BACKEND,
        include=["app.workers.tasks"],
    )
    app.conf.update(
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
        timezone="UTC",
        enable_utc=True,
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        task_track_started=True,
        worker_prefetch_multiplier=1,
        worker_concurrency=cfg.CELERY_WORKER_CONCURRENCY,
        task_soft_time_limit=cfg.CELERY_TASK_SOFT_TIME_LIMIT_SECONDS,
        task_time_limit=cfg.CELERY_TASK_TIME_LIMIT_SECONDS,
        task_always_eager=cfg.CELERY_TASK_ALWAYS_EAGER,
        task_eager_propagates=True,
        broker_connection_retry_on_startup=False,
        broker_connection_max_retries=0,
        broker_connection_timeout=min(cfg.REDIS_CONNECT_TIMEOUT_SECONDS, 0.5),
        broker_transport_options={
            "visibility_timeout": max(cfg.CELERY_TASK_TIME_LIMIT_SECONDS + 60, 420),
            "socket_connect_timeout": min(cfg.REDIS_CONNECT_TIMEOUT_SECONDS, 0.5),
            "socket_timeout": min(cfg.REDIS_CONNECT_TIMEOUT_SECONDS, 0.5),
            "retry_on_timeout": False,
        },
        result_expires=3600,
    )
    return app


celery_app = create_celery_app()


@worker_process_shutdown.connect
def _on_worker_process_shutdown(**_kwargs: object) -> None:
    """Dispose SQLAlchemy connection pools cleanly when a worker process exits."""
    dispose_engine()


@worker_shutdown.connect
def _on_worker_shutdown(**_kwargs: object) -> None:
    """Dispose SQLAlchemy engine on graceful Celery worker shutdown."""
    dispose_engine()
    logger.info("Celery worker shutdown completed; database engine disposed.")
