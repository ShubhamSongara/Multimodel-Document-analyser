"""Phase 12 job creation, transactional outbox dispatch, reprocessing, and recovery."""

import threading
import uuid
from collections.abc import Callable

from kombu.exceptions import OperationalError as KombuOperationalError
from redis.exceptions import RedisError
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import ConflictError, ResourceNotFoundError
from app.core.logging import get_logger
from app.database.session import get_session_factory
from app.models.document import Document
from app.models.processing_job import (
    DocumentProcessingJob,
    ProcessingJobStatus,
    ProcessingJobType,
    ProcessingStage,
)
from app.repositories.document_repository import DocumentRepository
from app.repositories.processing_job_repository import ProcessingJobRepository
from app.workers.redis_health import check_redis_connection
from app.workers.tasks import process_document_task

logger = get_logger(__name__)

TaskPublisher = Callable[..., str]


def _default_celery_publisher(
    *,
    document_id: str,
    workspace_id: str,
    user_id: str,
    job_id: str,
    countdown: int | None = None,
) -> str:
    kwargs = {
        "document_id": document_id,
        "workspace_id": workspace_id,
        "user_id": user_id,
        "job_id": job_id,
    }
    async_res = process_document_task.apply_async(
        kwargs=kwargs,
        countdown=countdown,
        retry=False,
    )
    return str(async_res.id)


def _run_local_fallback_job(job_id: uuid.UUID) -> None:
    """Execute a queued job in a daemon thread when Redis/Celery is unavailable in dev."""
    from app.workers.pipeline import BackgroundDocumentPipeline

    db = get_session_factory()()
    try:
        BackgroundDocumentPipeline(db).execute_job(
            job_id=job_id,
            worker_hostname="local-fallback-thread",
        )
    except Exception as exc:
        logger.warning(
            "Local fallback processing failed for job_id=%s (%s).",
            job_id,
            exc.__class__.__name__,
        )
    finally:
        db.close()


def _start_local_fallback_thread(job_id: uuid.UUID) -> None:
    """Log and launch a daemon thread to process a queued job locally in dev."""
    logger.info(
        "Redis/Celery unavailable in development; running job_id=%s in local background thread.",
        job_id,
    )
    thread = threading.Thread(
        target=_run_local_fallback_job,
        args=(job_id,),
        daemon=True,
    )
    thread.start()


class ProcessingJobService:
    """Manages job lifecycle, reliable dispatch, duplicate protection, and recovery."""

    def __init__(
        self,
        db: Session,
        *,
        settings: Settings | None = None,
        publisher: TaskPublisher | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._docs = DocumentRepository(db)
        self._jobs = ProcessingJobRepository(db)
        self._publisher = publisher or _default_celery_publisher

    def stage_ingest_job(
        self,
        *,
        document: Document,
        idempotency_key: str | None = None,
    ) -> DocumentProcessingJob:
        """Create an ingest job inside the caller's DB transaction before commit."""
        existing_active = self._jobs.get_active_by_document(document.id)
        if existing_active is not None:
            return existing_active

        key = idempotency_key or f"ingest:{document.id}:{document.processing_generation}"
        existing_by_key = self._jobs.get_by_idempotency_key(key)
        if existing_by_key is not None:
            return existing_by_key

        return self._jobs.create_job(
            document_id=document.id,
            workspace_id=document.workspace_id,
            user_id=document.user_id,
            job_type=ProcessingJobType.INGEST,
            max_attempts=self._settings.PROCESSING_MAX_ATTEMPTS,
            idempotency_key=key,
        )

    def dispatch_job(
        self,
        job: DocumentProcessingJob,
        *,
        countdown: int | None = None,
    ) -> DocumentProcessingJob:
        """Publish a committed job to Celery and persist outbox dispatch status."""
        if (
            not self._settings.CELERY_AUTO_DISPATCH_ON_UPLOAD
            and not self._settings.CELERY_TASK_ALWAYS_EAGER
        ):
            return job

        if (
            self._settings.APP_ENV == "development"
            and not self._settings.CELERY_TASK_ALWAYS_EAGER
            and self._publisher is _default_celery_publisher
        ):
            redis_ok, _ = check_redis_connection(self._settings)
            if not redis_ok:
                _start_local_fallback_thread(job.id)
                return job

        try:
            task_id = self._publisher(
                document_id=str(job.document_id),
                workspace_id=str(job.workspace_id),
                user_id=str(job.user_id),
                job_id=str(job.id),
                countdown=countdown,
            )
            # Re-fetch in case eager execution updated the same DB row
            refreshed = self._jobs.get_by_id(job.id) or job
            if refreshed.status == ProcessingJobStatus.QUEUED.value:
                self._jobs.mark_dispatched(refreshed, task_id=task_id)
                self._db.commit()
                self._db.refresh(refreshed)
            return refreshed
        except Exception as exc:
            self._db.rollback()
            refreshed = self._jobs.get_by_id(job.id)
            if refreshed is not None and refreshed.status == ProcessingJobStatus.QUEUED.value:
                self._jobs.mark_dispatch_failed(
                    refreshed,
                    safe_error=f"Queue dispatch failed ({exc.__class__.__name__}).",
                )
                self._db.commit()
                self._db.refresh(refreshed)
            logger.warning(
                "Failed to dispatch processing job_id=%s (%s); kept in outbox for recovery.",
                job.id,
                exc.__class__.__name__,
            )
            is_connection_err = isinstance(
                exc,
                (OSError, ConnectionError, TimeoutError, RedisError, KombuOperationalError),
            ) or (
                isinstance(exc, RuntimeError)
                and isinstance(
                    exc.__cause__,
                    (OSError, ConnectionError, TimeoutError, RedisError, KombuOperationalError),
                )
            )
            if (
                is_connection_err
                and refreshed is not None
                and refreshed.status == ProcessingJobStatus.QUEUED.value
                and self._settings.APP_ENV == "development"
                and self._publisher is _default_celery_publisher
            ):
                _start_local_fallback_thread(job.id)
            return refreshed or job

    def get_document_status(
        self, *, document_id: uuid.UUID, user_id: uuid.UUID
    ) -> tuple[Document, DocumentProcessingJob | None]:
        """Return an owned document and its latest processing job."""
        doc = self._docs.get_by_id_and_user(document_id=document_id, user_id=user_id)
        if doc is None:
            raise ResourceNotFoundError("Document not found.")
        latest_job = self._jobs.get_latest_by_document_and_user(
            document_id=doc.id,
            user_id=user_id,
        )
        return doc, latest_job

    def reprocess_document(
        self,
        *,
        document_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> tuple[Document, DocumentProcessingJob]:
        """Queue a safe reprocessing job for a completed or failed document."""
        doc = self._docs.get_by_id_and_user(document_id=document_id, user_id=user_id)
        if doc is None:
            raise ResourceNotFoundError("Document not found.")

        active = self._jobs.get_active_by_document(doc.id)
        if active is not None:
            raise ConflictError("Document already has an active processing job in progress.")

        idempotency_key = f"reprocess:{doc.id}:{uuid.uuid4().hex}"
        try:
            job = self._jobs.create_job(
                document_id=doc.id,
                workspace_id=doc.workspace_id,
                user_id=doc.user_id,
                job_type=ProcessingJobType.REPROCESS,
                max_attempts=self._settings.PROCESSING_MAX_ATTEMPTS,
                idempotency_key=idempotency_key,
            )
            doc.status = DocumentStatus.PENDING_PROCESSING.value
            self._db.commit()
            self._db.refresh(doc)
            self._db.refresh(job)
        except IntegrityError as exc:
            self._db.rollback()
            raise ConflictError(
                "Document already has an active processing job in progress."
            ) from exc

        job = self.dispatch_job(job)
        self._db.refresh(doc)
        return doc, job

    def recover_pending_and_stale_jobs(self) -> dict[str, int]:
        """Recover expired leases, unpublished outbox events, and due retries."""
        recovered_stale = 0
        dispatched_outbox = 0
        dispatched_retries = 0

        # 1. Recover stale RUNNING jobs whose worker crashed / timed out
        for stale_job in self._jobs.list_stale_running_jobs():
            doc = self._docs.get_by_id_and_user(
                document_id=stale_job.document_id,
                user_id=stale_job.user_id,
            )
            if stale_job.attempt_count < stale_job.max_attempts:
                self._jobs.mark_retrying(
                    stale_job,
                    error_code="WORKER_LEASE_EXPIRED",
                    safe_error_message="Worker lease expired before completion; rescheduling.",
                    next_retry_at=stale_job.updated_at,
                )
                if doc is not None:
                    doc.status = DocumentStatus.PENDING_PROCESSING.value
            else:
                self._jobs.mark_failed(
                    stale_job,
                    error_code="WORKER_LEASE_EXPIRED",
                    safe_error_message="Document processing timed out after maximum attempts.",
                )
                if doc is not None:
                    doc.status = DocumentStatus.FAILED.value
            self._db.commit()
            recovered_stale += 1

        # 2. Re-dispatch pending/failed outbox jobs
        for pending_job in self._jobs.list_pending_dispatches():
            res = self.dispatch_job(pending_job)
            if res.current_stage != ProcessingStage.QUEUED.value or res.task_id is not None:
                dispatched_outbox += 1

        # 3. Re-dispatch due retries
        for retry_job in self._jobs.list_due_retries():
            self.dispatch_job(retry_job)
            dispatched_retries += 1

        return {
            "recovered_stale": recovered_stale,
            "dispatched_outbox": dispatched_outbox,
            "dispatched_retries": dispatched_retries,
        }
