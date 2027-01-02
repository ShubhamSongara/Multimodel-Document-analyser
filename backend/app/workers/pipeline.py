"""Background document processing pipeline reusing Phases 4, 5, and 6 services."""

import random
import socket
import uuid
from dataclasses import dataclass
from datetime import timedelta

from celery.exceptions import SoftTimeLimitExceeded
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.chunking.metadata_service import ChunkMetadataGenerator
from app.chunking.processor import DocumentChunker
from app.cleaning.service import DocumentCleaner
from app.core.config import Settings, get_settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingValidationError,
    ExtractionError,
    ResourceNotFoundError,
    StorageError,
    VectorStoreError,
    VectorStoreValidationError,
)
from app.core.logging import get_logger
from app.core.security import utc_now
from app.embeddings.service import GeminiEmbeddingService
from app.extraction.schemas import ExtractionStatus
from app.models.processing_job import (
    STAGE_PROGRESS_MAP,
    ProcessingJobStatus,
    ProcessingStage,
)
from app.repositories.document_repository import DocumentRepository
from app.repositories.processing_job_repository import ProcessingJobRepository
from app.services.document_processor_service import DocumentProcessor
from app.vector_store.client import ChromaClientManager
from app.vector_store.service import ChromaVectorStoreService
from app.vector_store.sync_service import VectorSyncService

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class PipelineExecutionOutcome:
    """Result returned by BackgroundDocumentPipeline.execute_job."""

    job_id: uuid.UUID
    document_id: uuid.UUID
    status: ProcessingJobStatus
    stage: ProcessingStage
    should_retry: bool = False
    retry_countdown_seconds: float = 0.0
    error_code: str | None = None
    safe_error_message: str | None = None


def _is_transient_error(exc: Exception) -> tuple[bool, str, str]:
    """Classify an exception into (is_retryable, error_code, safe_message)."""
    if isinstance(exc, SoftTimeLimitExceeded):
        return (
            False,
            "TASK_TIMEOUT",
            "Document processing exceeded the configured time limit.",
        )
    if isinstance(
        exc,
        (
            StorageError,
            ResourceNotFoundError,
            EmbeddingConfigurationError,
            EmbeddingValidationError,
            VectorStoreValidationError,
        ),
    ):
        return (
            False,
            exc.__class__.__name__.upper(),
            getattr(exc, "message", "Document processing failed validation."),
        )
    if isinstance(exc, ExtractionError):
        msg = getattr(exc, "message", str(exc))
        lowered = msg.lower()
        if any(
            k in lowered
            for k in (
                "corrupted",
                "encrypted",
                "password",
                "unsupported",
                "empty",
                "missing",
                "invalid",
            )
        ):
            return False, "EXTRACTION_PERMANENT_ERROR", msg
        return True, "EXTRACTION_TRANSIENT_ERROR", msg
    if isinstance(exc, EmbeddingError):
        return (
            True,
            "EMBEDDING_TRANSIENT_ERROR",
            "Temporary embedding service failure; retrying.",
        )
    if isinstance(exc, VectorStoreError):
        return (
            True,
            "VECTOR_STORE_TRANSIENT_ERROR",
            "Temporary vector store failure; retrying.",
        )
    if isinstance(exc, (OperationalError, ConnectionError, TimeoutError)):
        return (
            True,
            "TRANSIENT_INFRA_ERROR",
            "Temporary database or network interruption; retrying.",
        )
    if isinstance(exc, SQLAlchemyError):
        return (
            False,
            "DATABASE_ERROR",
            "Database persistence error during document processing.",
        )
    return (
        False,
        "PROCESSING_ERROR",
        "Document processing failed due to an unexpected internal error.",
    )


class BackgroundDocumentPipeline:
    """Executes extraction -> cleaning -> chunking -> metadata -> embedding -> ChromaDB sync."""

    def __init__(
        self,
        db: Session,
        *,
        settings: Settings | None = None,
        processor: DocumentProcessor | None = None,
        cleaner: DocumentCleaner | None = None,
        chunker: DocumentChunker | None = None,
        metadata_generator: ChunkMetadataGenerator | None = None,
        embedding_service: GeminiEmbeddingService | None = None,
        vector_store: ChromaVectorStoreService | None = None,
        vector_sync: VectorSyncService | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._docs = DocumentRepository(db)
        self._jobs = ProcessingJobRepository(db)
        self._processor = processor or DocumentProcessor(db, settings=self._settings)
        self._cleaner = cleaner or DocumentCleaner()
        self._chunker = chunker or DocumentChunker()
        self._meta_gen = metadata_generator or ChunkMetadataGenerator()

        if vector_sync is not None:
            self._sync = vector_sync
        else:
            emb = embedding_service or GeminiEmbeddingService(settings=self._settings)
            vs = vector_store or ChromaVectorStoreService(
                ChromaClientManager(settings=self._settings)
            )
            self._sync = VectorSyncService(
                db,
                embedding_service=emb,
                vector_store=vs,
                settings=self._settings,
            )

    def _compute_backoff_seconds(self, attempt_count: int) -> float:
        base = self._settings.PROCESSING_RETRY_BASE_SECONDS
        exponent = max(0, attempt_count - 1)
        delay = base * (2**exponent)
        jitter = random.uniform(0.0, 0.25 * base)
        return min(delay + jitter, 300.0)

    def execute_job(
        self,
        *,
        job_id: uuid.UUID,
        worker_hostname: str | None = None,
    ) -> PipelineExecutionOutcome:
        """Claim job lease and execute all pipeline stages with progress & retry handling."""
        host = worker_hostname or socket.gethostname()
        job = self._jobs.claim_job_lease(
            job_id,
            worker_hostname=host,
            lease_seconds=self._settings.PROCESSING_LEASE_SECONDS,
        )
        if job is None:
            existing = self._jobs.get_by_id(job_id)
            if existing is None:
                raise ResourceNotFoundError("Processing job not found.")
            logger.info(
                "Skipping duplicate/active processing job_id=%s status=%s",
                job_id,
                existing.status,
            )
            return PipelineExecutionOutcome(
                job_id=existing.id,
                document_id=existing.document_id,
                status=ProcessingJobStatus(existing.status),
                stage=ProcessingStage(existing.current_stage),
            )
        self._db.commit()

        document = self._docs.get_by_id_and_user(
            document_id=job.document_id,
            user_id=job.user_id,
        )
        if document is None:
            self._jobs.mark_failed(
                job,
                error_code="DOCUMENT_NOT_FOUND",
                safe_error_message="Document no longer exists.",
            )
            self._db.commit()
            return PipelineExecutionOutcome(
                job_id=job.id,
                document_id=job.document_id,
                status=ProcessingJobStatus.FAILED,
                stage=ProcessingStage.FAILED,
                error_code="DOCUMENT_NOT_FOUND",
                safe_error_message="Document no longer exists.",
            )

        try:
            # Stage 1: VALIDATING
            self._jobs.update_stage(
                job,
                stage=ProcessingStage.VALIDATING,
                progress_percentage=STAGE_PROGRESS_MAP[ProcessingStage.VALIDATING],
                lease_seconds=self._settings.PROCESSING_LEASE_SECONDS,
            )
            if document.status in {
                DocumentStatus.PENDING_PROCESSING.value,
                DocumentStatus.FAILED.value,
                DocumentStatus.COMPLETED.value,
            }:
                document.status = DocumentStatus.PROCESSING.value
            self._db.commit()

            # Stage 2: EXTRACTING
            self._jobs.update_stage(
                job,
                stage=ProcessingStage.EXTRACTING,
                progress_percentage=STAGE_PROGRESS_MAP[ProcessingStage.EXTRACTING],
                lease_seconds=self._settings.PROCESSING_LEASE_SECONDS,
            )
            self._db.commit()
            extraction_result = self._processor.process_document(
                document_id=document.id,
                user_id=document.user_id,
                update_document_status=False,
            )
            if extraction_result.status == ExtractionStatus.FAILED:
                warn_msg = (
                    extraction_result.warnings[0]
                    if extraction_result.warnings
                    else "Document extraction failed."
                )
                raise ExtractionError(warn_msg)

            # Stage 3: CLEANING
            self._jobs.update_stage(
                job,
                stage=ProcessingStage.CLEANING,
                progress_percentage=STAGE_PROGRESS_MAP[ProcessingStage.CLEANING],
                lease_seconds=self._settings.PROCESSING_LEASE_SECONDS,
            )
            self._db.commit()
            cleaned = self._cleaner.clean(extraction_result)

            # Stage 4: CHUNKING + METADATA
            self._jobs.update_stage(
                job,
                stage=ProcessingStage.CHUNKING,
                progress_percentage=STAGE_PROGRESS_MAP[ProcessingStage.CHUNKING],
                lease_seconds=self._settings.PROCESSING_LEASE_SECONDS,
            )
            self._db.commit()
            chunked = self._chunker.chunk(cleaned)
            meta_result = self._meta_gen.generate(
                chunked,
                workspace_id=document.workspace_id,
                user_id=document.user_id,
                source_file=document.original_filename,
            )
            if not meta_result.chunks:
                raise ExtractionError("Document produced no indexable text or visual chunks.")

            # Stage 5-7: EMBEDDING -> INDEXING -> VERIFYING via Phase 6.3 VectorSyncService
            self._jobs.update_stage(
                job,
                stage=ProcessingStage.EMBEDDING,
                progress_percentage=STAGE_PROGRESS_MAP[ProcessingStage.EMBEDDING],
                lease_seconds=self._settings.PROCESSING_LEASE_SECONDS,
            )
            self._db.commit()

            sync_res = self._sync.index_document_chunks(
                document=document,
                metadata_result=meta_result,
            )

            self._jobs.update_stage(
                job,
                stage=ProcessingStage.VERIFYING,
                progress_percentage=STAGE_PROGRESS_MAP[ProcessingStage.VERIFYING],
                lease_seconds=self._settings.PROCESSING_LEASE_SECONDS,
            )
            if sync_res.verified_count == 0:
                raise VectorStoreError("Vector synchronization did not verify any indexed chunks.")

            # Stage 8: COMPLETED (only after all stages succeed)
            document.status = DocumentStatus.COMPLETED.value
            self._jobs.mark_completed(job)
            self._db.commit()

            logger.info(
                "Completed background processing document_id=%s job_id=%s chunks=%s",
                document.id,
                job.id,
                sync_res.verified_count,
            )
            return PipelineExecutionOutcome(
                job_id=job.id,
                document_id=document.id,
                status=ProcessingJobStatus.COMPLETED,
                stage=ProcessingStage.COMPLETED,
            )

        except Exception as exc:
            self._db.rollback()
            # Re-fetch ORM instances cleanly after rollback
            job = self._jobs.get_by_id(job_id)
            document = self._docs.get_by_id_and_user(
                document_id=job.document_id if job else document.id,
                user_id=job.user_id if job else document.user_id,
            )
            is_retryable, error_code, safe_msg = _is_transient_error(exc)

            if job is not None and is_retryable and job.attempt_count < job.max_attempts:
                countdown = self._compute_backoff_seconds(job.attempt_count)
                next_retry = utc_now() + timedelta(seconds=countdown)
                self._jobs.mark_retrying(
                    job,
                    error_code=error_code,
                    safe_error_message=safe_msg,
                    next_retry_at=next_retry,
                )
                if document is not None:
                    document.status = DocumentStatus.PENDING_PROCESSING.value
                self._db.commit()
                logger.warning(
                    "Transient failure on document_id=%s job_id=%s attempt=%s/%s code=%s; "
                    "retrying in %.1fs",
                    job.document_id,
                    job.id,
                    job.attempt_count,
                    job.max_attempts,
                    error_code,
                    countdown,
                )
                return PipelineExecutionOutcome(
                    job_id=job.id,
                    document_id=job.document_id,
                    status=ProcessingJobStatus.RETRYING,
                    stage=ProcessingStage.RETRYING,
                    should_retry=True,
                    retry_countdown_seconds=countdown,
                    error_code=error_code,
                    safe_error_message=safe_msg,
                )

            if job is not None:
                self._jobs.mark_failed(
                    job,
                    error_code=error_code,
                    safe_error_message=safe_msg,
                )
            if document is not None:
                document.status = DocumentStatus.FAILED.value
            self._db.commit()
            logger.error(
                "Permanent/max-attempt failure on document_id=%s job_id=%s code=%s",
                job.document_id if job else document.id if document else None,
                job_id,
                error_code,
            )
            return PipelineExecutionOutcome(
                job_id=job_id,
                document_id=document.id if document else uuid.UUID(int=0),
                status=ProcessingJobStatus.FAILED,
                stage=ProcessingStage.FAILED,
                should_retry=False,
                error_code=error_code,
                safe_error_message=safe_msg,
            )
