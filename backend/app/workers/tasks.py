"""Celery task definitions for Phase 12 background document processing."""

import uuid

from celery import Task

from app.core.logging import get_logger
from app.database.session import get_session_factory
from app.workers.celery_app import celery_app
from app.workers.pipeline import BackgroundDocumentPipeline

logger = get_logger(__name__)


@celery_app.task(
    bind=True,
    name="app.workers.tasks.process_document_task",
    acks_late=True,
    reject_on_worker_lost=True,
)
def process_document_task(
    self: Task,
    *,
    document_id: str,
    workspace_id: str,
    user_id: str,
    job_id: str,
) -> dict[str, str]:
    """Process an uploaded or reprocessed document asynchronously."""
    parsed_job_id = uuid.UUID(job_id)
    hostname = getattr(self.request, "hostname", None) or "celery-worker"

    db = get_session_factory()()
    try:
        pipeline = BackgroundDocumentPipeline(db)
        outcome = pipeline.execute_job(
            job_id=parsed_job_id,
            worker_hostname=hostname,
        )
    finally:
        db.close()

    if outcome.should_retry:
        raise self.retry(
            countdown=max(1, int(outcome.retry_countdown_seconds)),
            max_retries=None,
        )

    return {
        "job_id": str(outcome.job_id),
        "document_id": str(outcome.document_id),
        "status": outcome.status.value,
        "stage": outcome.stage.value,
    }


@celery_app.task(name="app.workers.tasks.recover_jobs_task")
def recover_jobs_task() -> dict[str, int]:
    """Recover unpublished outbox jobs, stale running leases, and due retries."""
    from app.services.processing_job_service import ProcessingJobService

    db = get_session_factory()()
    try:
        summary = ProcessingJobService(db).recover_pending_and_stale_jobs()
        return summary
    finally:
        db.close()


@celery_app.task(name="app.workers.tasks.worker_health_task")
def worker_health_task() -> dict[str, str]:
    """Lightweight ping task for verifying Celery worker responsiveness."""
    return {"status": "ok"}
