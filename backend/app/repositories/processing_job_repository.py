"""Repository for Phase 12 DocumentProcessingJob persistence, leasing, and outbox."""

import uuid
from datetime import datetime, timedelta

from sqlalchemy import and_, or_, select, update
from sqlalchemy.orm import Session

from app.core.security import utc_now
from app.models.processing_job import (
    ACTIVE_JOB_STATUSES,
    DispatchStatus,
    DocumentProcessingJob,
    ProcessingJobStatus,
    ProcessingJobType,
    ProcessingStage,
)


class ProcessingJobRepository:
    """Data-access operations for DocumentProcessingJob records."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def create_job(
        self,
        *,
        document_id: uuid.UUID,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
        job_type: ProcessingJobType,
        max_attempts: int,
        idempotency_key: str,
    ) -> DocumentProcessingJob:
        """Stage a new queued processing job inside the caller's transaction."""
        now = utc_now()
        job = DocumentProcessingJob(
            document_id=document_id,
            workspace_id=workspace_id,
            user_id=user_id,
            job_type=job_type.value,
            status=ProcessingJobStatus.QUEUED.value,
            current_stage=ProcessingStage.QUEUED.value,
            progress_percentage=0,
            attempt_count=0,
            max_attempts=max_attempts,
            idempotency_key=idempotency_key,
            dispatch_status=DispatchStatus.PENDING.value,
            dispatch_attempts=0,
            queued_at=now,
        )
        self._db.add(job)
        self._db.flush()
        return job

    def get_by_id(self, job_id: uuid.UUID) -> DocumentProcessingJob | None:
        return self._db.scalar(
            select(DocumentProcessingJob).where(DocumentProcessingJob.id == job_id)
        )

    def get_by_id_and_user(
        self, *, job_id: uuid.UUID, user_id: uuid.UUID
    ) -> DocumentProcessingJob | None:
        return self._db.scalar(
            select(DocumentProcessingJob).where(
                DocumentProcessingJob.id == job_id,
                DocumentProcessingJob.user_id == user_id,
            )
        )

    def get_by_idempotency_key(self, idempotency_key: str) -> DocumentProcessingJob | None:
        return self._db.scalar(
            select(DocumentProcessingJob).where(
                DocumentProcessingJob.idempotency_key == idempotency_key
            )
        )

    def get_active_by_document(self, document_id: uuid.UUID) -> DocumentProcessingJob | None:
        return self._db.scalar(
            select(DocumentProcessingJob)
            .where(
                DocumentProcessingJob.document_id == document_id,
                DocumentProcessingJob.status.in_(ACTIVE_JOB_STATUSES),
            )
            .order_by(DocumentProcessingJob.created_at.desc())
            .limit(1)
        )

    def get_latest_by_document_and_user(
        self, *, document_id: uuid.UUID, user_id: uuid.UUID
    ) -> DocumentProcessingJob | None:
        return self._db.scalar(
            select(DocumentProcessingJob)
            .where(
                DocumentProcessingJob.document_id == document_id,
                DocumentProcessingJob.user_id == user_id,
            )
            .order_by(DocumentProcessingJob.created_at.desc())
            .limit(1)
        )

    def list_latest_by_document_ids(
        self, *, document_ids: list[uuid.UUID], user_id: uuid.UUID
    ) -> dict[uuid.UUID, DocumentProcessingJob]:
        if not document_ids:
            return {}
        rows = list(
            self._db.scalars(
                select(DocumentProcessingJob)
                .where(
                    DocumentProcessingJob.document_id.in_(document_ids),
                    DocumentProcessingJob.user_id == user_id,
                )
                .order_by(DocumentProcessingJob.created_at.desc())
            ).all()
        )
        latest: dict[uuid.UUID, DocumentProcessingJob] = {}
        for row in rows:
            if row.document_id not in latest:
                latest[row.document_id] = row
        return latest

    def claim_job_lease(
        self,
        job_id: uuid.UUID,
        *,
        worker_hostname: str,
        lease_seconds: int,
    ) -> DocumentProcessingJob | None:
        """Atomically claim a job lease if queued, due for retry, or expired."""
        now = utc_now()
        lease_until = now + timedelta(seconds=lease_seconds)

        stmt = (
            update(DocumentProcessingJob)
            .where(
                DocumentProcessingJob.id == job_id,
                or_(
                    DocumentProcessingJob.status.in_(
                        (ProcessingJobStatus.QUEUED.value, ProcessingJobStatus.RETRYING.value)
                    ),
                    and_(
                        DocumentProcessingJob.status == ProcessingJobStatus.RUNNING.value,
                        DocumentProcessingJob.lease_expires_at.is_not(None),
                        DocumentProcessingJob.lease_expires_at < now,
                    ),
                ),
            )
            .values(
                status=ProcessingJobStatus.RUNNING.value,
                attempt_count=DocumentProcessingJob.attempt_count + 1,
                worker_hostname=worker_hostname[:128],
                lease_expires_at=lease_until,
                started_at=now,
                updated_at=now,
                next_retry_at=None,
            )
        )
        res = self._db.execute(stmt)
        if res.rowcount != 1:
            return None
        self._db.flush()
        return self.get_by_id(job_id)

    def update_stage(
        self,
        job: DocumentProcessingJob,
        *,
        stage: ProcessingStage,
        progress_percentage: int,
        lease_seconds: int | None = None,
    ) -> None:
        now = utc_now()
        job.current_stage = stage.value
        job.progress_percentage = max(0, min(100, progress_percentage))
        job.updated_at = now
        if lease_seconds is not None:
            job.lease_expires_at = now + timedelta(seconds=lease_seconds)
        self._db.flush()

    def mark_dispatched(
        self,
        job: DocumentProcessingJob,
        *,
        task_id: str,
    ) -> None:
        now = utc_now()
        job.task_id = task_id
        job.dispatch_status = DispatchStatus.DISPATCHED.value
        job.dispatch_attempts += 1
        job.updated_at = now
        self._db.flush()

    def mark_dispatch_failed(
        self,
        job: DocumentProcessingJob,
        *,
        safe_error: str,
    ) -> None:
        now = utc_now()
        job.dispatch_status = DispatchStatus.FAILED.value
        job.dispatch_attempts += 1
        job.last_error_code = "DISPATCH_ERROR"
        job.safe_error_message = safe_error[:500]
        job.updated_at = now
        self._db.flush()

    def mark_retrying(
        self,
        job: DocumentProcessingJob,
        *,
        error_code: str,
        safe_error_message: str,
        next_retry_at: datetime,
    ) -> None:
        now = utc_now()
        job.status = ProcessingJobStatus.RETRYING.value
        job.current_stage = ProcessingStage.RETRYING.value
        job.last_error_code = error_code[:64]
        job.safe_error_message = safe_error_message[:500]
        job.next_retry_at = next_retry_at
        job.lease_expires_at = None
        job.updated_at = now
        self._db.flush()

    def mark_completed(self, job: DocumentProcessingJob) -> None:
        now = utc_now()
        job.status = ProcessingJobStatus.COMPLETED.value
        job.current_stage = ProcessingStage.COMPLETED.value
        job.progress_percentage = 100
        job.lease_expires_at = None
        job.next_retry_at = None
        job.last_error_code = None
        job.safe_error_message = None
        job.finished_at = now
        job.updated_at = now
        self._db.flush()

    def mark_failed(
        self,
        job: DocumentProcessingJob,
        *,
        error_code: str,
        safe_error_message: str,
    ) -> None:
        now = utc_now()
        job.status = ProcessingJobStatus.FAILED.value
        job.current_stage = ProcessingStage.FAILED.value
        job.lease_expires_at = None
        job.next_retry_at = None
        job.last_error_code = error_code[:64]
        job.safe_error_message = safe_error_message[:500]
        job.finished_at = now
        job.updated_at = now
        self._db.flush()

    def list_pending_dispatches(self, *, limit: int = 50) -> list[DocumentProcessingJob]:
        return list(
            self._db.scalars(
                select(DocumentProcessingJob)
                .where(
                    DocumentProcessingJob.status == ProcessingJobStatus.QUEUED.value,
                    DocumentProcessingJob.dispatch_status.in_(
                        (DispatchStatus.PENDING.value, DispatchStatus.FAILED.value)
                    ),
                )
                .order_by(DocumentProcessingJob.created_at.asc())
                .limit(limit)
            ).all()
        )

    def list_stale_running_jobs(
        self, *, now: datetime | None = None, limit: int = 50
    ) -> list[DocumentProcessingJob]:
        ref = now or utc_now()
        return list(
            self._db.scalars(
                select(DocumentProcessingJob)
                .where(
                    DocumentProcessingJob.status == ProcessingJobStatus.RUNNING.value,
                    DocumentProcessingJob.lease_expires_at.is_not(None),
                    DocumentProcessingJob.lease_expires_at < ref,
                )
                .order_by(DocumentProcessingJob.lease_expires_at.asc())
                .limit(limit)
            ).all()
        )

    def list_due_retries(
        self, *, now: datetime | None = None, limit: int = 50
    ) -> list[DocumentProcessingJob]:
        ref = now or utc_now()
        return list(
            self._db.scalars(
                select(DocumentProcessingJob)
                .where(
                    DocumentProcessingJob.status == ProcessingJobStatus.RETRYING.value,
                    or_(
                        DocumentProcessingJob.next_retry_at.is_(None),
                        DocumentProcessingJob.next_retry_at <= ref,
                    ),
                )
                .order_by(DocumentProcessingJob.updated_at.asc())
                .limit(limit)
            ).all()
        )
