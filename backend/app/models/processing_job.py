"""SQLAlchemy model and enums for Phase 12 asynchronous document processing jobs."""

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.security import utc_now
from app.database.base import Base


class ProcessingJobType(StrEnum):
    """Reason a processing job was created."""

    INGEST = "INGEST"
    REPROCESS = "REPROCESS"


class ProcessingJobStatus(StrEnum):
    """Lifecycle status of an individual processing attempt/job."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    RETRYING = "RETRYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class ProcessingStage(StrEnum):
    """Fine-grained pipeline stage persisted for progress tracking."""

    QUEUED = "QUEUED"
    VALIDATING = "VALIDATING"
    EXTRACTING = "EXTRACTING"
    CLEANING = "CLEANING"
    CHUNKING = "CHUNKING"
    EMBEDDING = "EMBEDDING"
    INDEXING = "INDEXING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    RETRYING = "RETRYING"


STAGE_PROGRESS_MAP: dict[ProcessingStage, int] = {
    ProcessingStage.QUEUED: 0,
    ProcessingStage.VALIDATING: 10,
    ProcessingStage.EXTRACTING: 25,
    ProcessingStage.CLEANING: 40,
    ProcessingStage.CHUNKING: 55,
    ProcessingStage.EMBEDDING: 70,
    ProcessingStage.INDEXING: 85,
    ProcessingStage.VERIFYING: 95,
    ProcessingStage.COMPLETED: 100,
}


class DispatchStatus(StrEnum):
    """Transactional outbox dispatch status for Celery publication."""

    PENDING = "PENDING"
    DISPATCHED = "DISPATCHED"
    FAILED = "FAILED"


ACTIVE_JOB_STATUSES = (
    ProcessingJobStatus.QUEUED.value,
    ProcessingJobStatus.RUNNING.value,
    ProcessingJobStatus.RETRYING.value,
)


class DocumentProcessingJob(Base):
    """Persistent PostgreSQL record for background document ingestion & reprocessing jobs."""

    __tablename__ = "document_processing_jobs"
    __table_args__ = (
        ForeignKeyConstraint(
            ["document_id", "workspace_id", "user_id"],
            ["documents.id", "documents.workspace_id", "documents.user_id"],
            ondelete="CASCADE",
            name="fk_processing_jobs_document_owner",
        ),
        CheckConstraint(
            "job_type IN ('INGEST', 'REPROCESS')",
            name="valid_processing_job_type",
        ),
        CheckConstraint(
            "status IN ('QUEUED', 'RUNNING', 'RETRYING', 'COMPLETED', 'FAILED')",
            name="valid_processing_job_status",
        ),
        CheckConstraint(
            "current_stage IN ("
            "'QUEUED', 'VALIDATING', 'EXTRACTING', 'CLEANING', 'CHUNKING', "
            "'EMBEDDING', 'INDEXING', 'VERIFYING', 'COMPLETED', 'FAILED', 'RETRYING'"
            ")",
            name="valid_processing_job_stage",
        ),
        CheckConstraint(
            "dispatch_status IN ('PENDING', 'DISPATCHED', 'FAILED')",
            name="valid_processing_dispatch_status",
        ),
        CheckConstraint(
            "progress_percentage >= 0 AND progress_percentage <= 100",
            name="valid_processing_progress_range",
        ),
        CheckConstraint("attempt_count >= 0", name="processing_attempt_count_non_negative"),
        CheckConstraint("max_attempts >= 1", name="processing_max_attempts_positive"),
        Index(
            "uq_doc_active_processing_job",
            "document_id",
            unique=True,
            postgresql_where=text("status IN ('QUEUED', 'RUNNING', 'RETRYING')"),
            sqlite_where=text("status IN ('QUEUED', 'RUNNING', 'RETRYING')"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
        index=True,
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
        index=True,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
        index=True,
    )
    task_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    job_type: Mapped[str] = mapped_column(
        String(24),
        nullable=False,
        default=ProcessingJobType.INGEST.value,
    )
    status: Mapped[str] = mapped_column(
        String(24),
        nullable=False,
        default=ProcessingJobStatus.QUEUED.value,
        index=True,
    )
    current_stage: Mapped[str] = mapped_column(
        String(24),
        nullable=False,
        default=ProcessingStage.QUEUED.value,
    )
    progress_percentage: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )
    attempt_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )
    max_attempts: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=4,
    )
    idempotency_key: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        unique=True,
        index=True,
    )
    dispatch_status: Mapped[str] = mapped_column(
        String(24),
        nullable=False,
        default=DispatchStatus.PENDING.value,
        index=True,
    )
    dispatch_attempts: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )
    worker_hostname: Mapped[str | None] = mapped_column(String(128), nullable=True)
    next_retry_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )
    last_error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    safe_error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        server_default=func.now(),
    )
    queued_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        server_default=func.now(),
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        server_default=func.now(),
        onupdate=utc_now,
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
