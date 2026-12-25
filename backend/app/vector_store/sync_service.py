"""Phase 6.3 durable PostgreSQL <-> ChromaDB synchronization and recovery service."""

import hashlib
import random
import uuid
from datetime import timedelta

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.chunking.metadata_schemas import ChunkMetadata, ChunkMetadataResult, ChunkType
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    EmbeddingConfigurationError,
    EmbeddingValidationError,
    ResourceNotFoundError,
    VectorStoreError,
    VectorStoreValidationError,
)
from app.core.logging import get_logger
from app.core.security import utc_now
from app.embeddings.service import GeminiEmbeddingService
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.vector_sync_operation import VectorSyncOperation
from app.repositories.document_chunk_repository import DocumentChunkRepository
from app.repositories.document_repository import DocumentRepository
from app.repositories.vector_sync_repository import VectorSyncRepository
from app.vector_store.service import ChromaVectorStoreService
from app.vector_store.sync_status import (
    SyncErrorCategory,
    SyncOperationStatus,
    SyncOperationType,
    VectorSyncStatus,
)

logger = get_logger(__name__)


class VectorSyncResult(BaseModel):
    """Structured outcome of a Phase 6.3 synchronization or recovery operation."""

    model_config = ConfigDict(extra="forbid")

    operation_id: uuid.UUID
    document_id: uuid.UUID | None = None
    workspace_id: uuid.UUID
    operation_type: SyncOperationType
    operation_status: SyncOperationStatus
    vector_sync_status: VectorSyncStatus | None = None
    expected_count: int = Field(default=0, ge=0)
    verified_count: int = Field(default=0, ge=0)
    stale_deleted_count: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)


def _hash_content(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _orm_chunks_to_metadata(
    orm_chunks: list[DocumentChunk],
    *,
    fallback_source_file: str = "unknown",
) -> list[ChunkMetadata]:
    items: list[ChunkMetadata] = []
    for row in orm_chunks:
        meta_dict = row.chunk_metadata or {}
        source_file = str(meta_dict.get("source_file") or fallback_source_file)
        items.append(
            ChunkMetadata(
                chunk_id=row.id,
                document_id=row.document_id,
                workspace_id=row.workspace_id,
                user_id=row.user_id,
                chunk_index=row.chunk_index,
                content=row.content,
                source_file=source_file,
                page_number=row.page_number,
                sheet_name=row.sheet_name,
                row_start=row.row_start,
                row_end=row.row_end,
                section_heading=row.section_heading,
                chunk_type=ChunkType(row.chunk_type or ChunkType.TEXT.value),
                token_count=row.token_count or 0,
            )
        )
    return items


class VectorSyncService:
    """Coordinates PostgreSQL source-of-truth state with ChromaDB vector storage."""

    def __init__(
        self,
        db: Session,
        *,
        embedding_service: GeminiEmbeddingService,
        vector_store: ChromaVectorStoreService,
        settings: Settings | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._embeddings = embedding_service
        self._vector_store = vector_store
        self._documents = DocumentRepository(db)
        self._chunks = DocumentChunkRepository(db)
        self._sync_repo = VectorSyncRepository(db)

    def _compute_next_retry_at(self, retry_count: int):
        base = self._settings.VECTOR_SYNC_RETRY_BASE_SECONDS
        delay = base * (2**retry_count) + random.uniform(0.0, 0.25 * base)
        return utc_now() + timedelta(seconds=delay)

    def index_document_chunks(
        self,
        *,
        document: Document,
        metadata_result: ChunkMetadataResult,
    ) -> VectorSyncResult:
        """Persist canonical chunks + outbox op in PostgreSQL, then sync to ChromaDB."""
        if metadata_result.document_id != document.id:
            raise VectorStoreValidationError(
                "ChunkMetadataResult document_id does not match Document."
            )

        existing_chunks = self._chunks.list_by_document_and_user(
            document_id=document.id,
            user_id=document.user_id,
        )
        new_generation = document.processing_generation + 1
        expected_ids = [str(c.chunk_id) for c in metadata_result.chunks]
        expected_set = set(expected_ids)
        stale_ids = [str(old.id) for old in existing_chunks if str(old.id) not in expected_set]

        extra_meta = {
            c.chunk_index: {
                "content_hash": _hash_content(c.content),
                "processing_generation": new_generation,
            }
            for c in metadata_result.chunks
        }
        self._chunks.replace_document_chunks(
            document=document,
            chunks=metadata_result.chunks,
            extra_metadata_by_index=extra_meta,
        )
        document.processing_generation = new_generation
        document.vector_sync_status = VectorSyncStatus.PROCESSING.value

        op = self._sync_repo.create_operation(
            document_id=document.id,
            workspace_id=document.workspace_id,
            user_id=document.user_id,
            operation_type=SyncOperationType.INDEX,
            processing_generation=new_generation,
            expected_chunk_ids=expected_ids,
            stale_chunk_ids=stale_ids,
            max_retries=self._settings.VECTOR_SYNC_MAX_RETRIES,
        )
        self._db.commit()
        self._db.refresh(document)
        from app.retrieval.bm25_manager import get_bm25_index_manager

        get_bm25_index_manager(self._settings).invalidate_workspace(document.workspace_id)

        return self.execute_operation(op.id)

    def execute_operation(self, operation_id: uuid.UUID) -> VectorSyncResult:
        """Claim and execute a durable VectorSyncOperation idempotently."""
        op = self._sync_repo.claim_operation(
            operation_id,
            lease_seconds=self._settings.VECTOR_SYNC_LEASE_SECONDS,
        )
        if op is None:
            existing = self._sync_repo.get_by_id(operation_id)
            if existing is None:
                raise ResourceNotFoundError("Vector sync operation not found.")
            return VectorSyncResult(
                operation_id=existing.id,
                document_id=existing.document_id,
                workspace_id=existing.workspace_id,
                operation_type=SyncOperationType(existing.operation_type),
                operation_status=SyncOperationStatus(existing.operation_status),
                warnings=["Operation is already completed or currently leased."],
            )
        self._db.commit()

        op_type = SyncOperationType(op.operation_type)
        if op_type == SyncOperationType.INDEX:
            return self._execute_index_operation(op)
        if op_type == SyncOperationType.DELETE_DOCUMENT:
            return self._execute_delete_document_operation(op)
        return self._execute_delete_workspace_operation(op)

    def _execute_index_operation(self, op: VectorSyncOperation) -> VectorSyncResult:
        assert op.document_id is not None
        document = self._documents.get_by_id_and_user(
            document_id=op.document_id,
            user_id=op.user_id,
        )
        if document is None:
            self._sync_repo.mark_failure(
                op,
                status=SyncOperationStatus.PERMANENT_FAILED,
                error_category=SyncErrorCategory.PERMANENT,
                error_message="Source document no longer exists.",
            )
            self._db.commit()
            return VectorSyncResult(
                operation_id=op.id,
                document_id=op.document_id,
                workspace_id=op.workspace_id,
                operation_type=SyncOperationType.INDEX,
                operation_status=SyncOperationStatus.PERMANENT_FAILED,
                warnings=["Source document missing; operation marked PERMANENT_FAILED."],
            )

        orm_chunks = self._chunks.list_by_document_and_user(
            document_id=document.id,
            user_id=document.user_id,
        )
        expected_ids = op.expected_chunk_ids or [str(c.id) for c in orm_chunks]
        expected_uuids = [uuid.UUID(cid) for cid in expected_ids]
        warnings: list[str] = []

        # Step 1: Check what already exists in ChromaDB (crash-recovery idempotency)
        try:
            existing_records = self._vector_store.get_by_ids(
                chunk_ids=expected_uuids,
                include_embeddings=False,
            )
            existing_id_set = {rec.chunk_id for rec in existing_records}
        except Exception as exc:
            return self._handle_transient_index_failure(
                op=op,
                document=document,
                expected_count=len(expected_uuids),
                verified_count=0,
                error_message=f"ChromaDB verification failed ({exc.__class__.__name__}).",
            )

        # If this is a retry/recovery and all expected chunks are already in ChromaDB, skip API call
        is_retry_or_recovery = op.retry_count > 0 or len(existing_id_set) == len(expected_uuids)
        missing_uuids = [cid for cid in expected_uuids if str(cid) not in existing_id_set]

        if is_retry_or_recovery and not missing_uuids and expected_uuids:
            chunks_to_process: list[ChunkMetadata] = []
        elif is_retry_or_recovery and missing_uuids:
            missing_set = set(missing_uuids)
            chunks_to_process = _orm_chunks_to_metadata(
                [c for c in orm_chunks if c.id in missing_set],
                fallback_source_file=document.original_filename,
            )
        else:
            chunks_to_process = _orm_chunks_to_metadata(
                orm_chunks,
                fallback_source_file=document.original_filename,
            )

        # Step 2: Generate embeddings & upsert only needed chunks
        if chunks_to_process:
            meta_result = ChunkMetadataResult(
                document_id=document.id,
                workspace_id=document.workspace_id,
                user_id=document.user_id,
                file_type=chunks_to_process[0].chunk_type.value  # type: ignore[arg-type]
                if False
                else "txt",  # placeholder replaced below
                source_file=document.original_filename,
                chunks=chunks_to_process,
            )
            # Preserve exact DocumentType via Document.file_extension
            from app.extraction.types import get_document_type_for_extension

            resolved_type = get_document_type_for_extension(document.file_extension)
            if resolved_type is not None:
                meta_result = meta_result.model_copy(update={"file_type": resolved_type})

            try:
                emb_result = self._embeddings.embed_document_chunks(meta_result)
            except (EmbeddingConfigurationError, EmbeddingValidationError) as exc:
                self._sync_repo.mark_failure(
                    op,
                    status=SyncOperationStatus.PERMANENT_FAILED,
                    error_category=SyncErrorCategory.PERMANENT,
                    error_message=str(exc),
                )
                document.vector_sync_status = VectorSyncStatus.FAILED.value
                self._db.commit()
                return VectorSyncResult(
                    operation_id=op.id,
                    document_id=document.id,
                    workspace_id=document.workspace_id,
                    operation_type=SyncOperationType.INDEX,
                    operation_status=SyncOperationStatus.PERMANENT_FAILED,
                    vector_sync_status=VectorSyncStatus.FAILED,
                    expected_count=len(expected_uuids),
                    verified_count=len(existing_id_set),
                    warnings=[str(exc)],
                )
            except Exception as exc:
                return self._handle_transient_index_failure(
                    op=op,
                    document=document,
                    expected_count=len(expected_uuids),
                    verified_count=len(existing_id_set),
                    error_message=f"Embedding failed ({exc.__class__.__name__}).",
                )

            try:
                upsert_res = self._vector_store.upsert_from_embeddings(
                    metadata_result=meta_result,
                    embedding_result=emb_result,
                )
                warnings.extend(upsert_res.warnings)
            except VectorStoreValidationError as exc:
                self._sync_repo.mark_failure(
                    op,
                    status=SyncOperationStatus.PERMANENT_FAILED,
                    error_category=SyncErrorCategory.PERMANENT,
                    error_message=str(exc),
                )
                document.vector_sync_status = VectorSyncStatus.FAILED.value
                self._db.commit()
                return VectorSyncResult(
                    operation_id=op.id,
                    document_id=document.id,
                    workspace_id=document.workspace_id,
                    operation_type=SyncOperationType.INDEX,
                    operation_status=SyncOperationStatus.PERMANENT_FAILED,
                    vector_sync_status=VectorSyncStatus.FAILED,
                    expected_count=len(expected_uuids),
                    verified_count=len(existing_id_set),
                    warnings=[str(exc)],
                )
            except Exception as exc:
                return self._handle_transient_index_failure(
                    op=op,
                    document=document,
                    expected_count=len(expected_uuids),
                    verified_count=len(existing_id_set),
                    error_message=f"ChromaDB upsert failed ({exc.__class__.__name__}).",
                )

        # Step 3: Verify all expected vectors exist in ChromaDB before marking SYNCED
        try:
            verified_records = self._vector_store.get_by_ids(
                chunk_ids=expected_uuids,
                include_embeddings=False,
            )
            verified_ids = {rec.chunk_id for rec in verified_records}
        except Exception as exc:
            return self._handle_transient_index_failure(
                op=op,
                document=document,
                expected_count=len(expected_uuids),
                verified_count=0,
                error_message=f"Post-upsert verification failed ({exc.__class__.__name__}).",
            )

        missing_after = [cid for cid in expected_ids if cid not in verified_ids]
        if missing_after:
            is_partial = len(verified_ids) > 0
            op_status = (
                SyncOperationStatus.PERMANENT_FAILED
                if op.retry_count >= op.max_retries
                else (SyncOperationStatus.PARTIAL if is_partial else SyncOperationStatus.FAILED)
            )
            doc_status = (
                VectorSyncStatus.PARTIAL if is_partial else VectorSyncStatus.FAILED
            )
            self._sync_repo.mark_failure(
                op,
                status=op_status,
                error_category=(
                    SyncErrorCategory.PARTIAL if is_partial else SyncErrorCategory.TRANSIENT
                ),
                error_message=f"{len(missing_after)} expected vector(s) missing after upsert.",
                next_retry_at=self._compute_next_retry_at(op.retry_count),
            )
            document.vector_sync_status = doc_status.value
            self._db.commit()
            return VectorSyncResult(
                operation_id=op.id,
                document_id=document.id,
                workspace_id=document.workspace_id,
                operation_type=SyncOperationType.INDEX,
                operation_status=op_status,
                vector_sync_status=doc_status,
                expected_count=len(expected_uuids),
                verified_count=len(verified_ids),
                warnings=warnings
                + [f"{len(missing_after)} expected vector(s) remain unverified in ChromaDB."],
            )

        # Step 4: Clean up obsolete vectors from previous generations ONLY after verification!
        stale_deleted = 0
        if op.stale_chunk_ids:
            stale_uuids = [uuid.UUID(sid) for sid in op.stale_chunk_ids]
            try:
                del_res = self._vector_store.delete_by_chunk_ids(
                    chunk_ids=stale_uuids,
                    user_id=document.user_id,
                    workspace_id=document.workspace_id,
                )
                stale_deleted = del_res.deleted_count or 0
            except Exception as exc:
                warnings.append(
                    f"Current vectors synced, but stale cleanup failed ({exc.__class__.__name__})."
                )

        self._sync_repo.mark_completed(op)
        document.vector_sync_status = VectorSyncStatus.SYNCED.value
        self._db.commit()

        return VectorSyncResult(
            operation_id=op.id,
            document_id=document.id,
            workspace_id=document.workspace_id,
            operation_type=SyncOperationType.INDEX,
            operation_status=SyncOperationStatus.COMPLETED,
            vector_sync_status=VectorSyncStatus.SYNCED,
            expected_count=len(expected_uuids),
            verified_count=len(verified_ids),
            stale_deleted_count=stale_deleted,
            warnings=warnings,
        )

    def _handle_transient_index_failure(
        self,
        *,
        op: VectorSyncOperation,
        document: Document,
        expected_count: int,
        verified_count: int,
        error_message: str,
    ) -> VectorSyncResult:
        exhausted = op.retry_count >= op.max_retries
        op_status = (
            SyncOperationStatus.PERMANENT_FAILED if exhausted else SyncOperationStatus.FAILED
        )
        doc_status = VectorSyncStatus.PARTIAL if verified_count > 0 else VectorSyncStatus.FAILED
        self._sync_repo.mark_failure(
            op,
            status=op_status,
            error_category=SyncErrorCategory.TRANSIENT,
            error_message=error_message,
            next_retry_at=None if exhausted else self._compute_next_retry_at(op.retry_count),
        )
        document.vector_sync_status = doc_status.value
        self._db.commit()
        return VectorSyncResult(
            operation_id=op.id,
            document_id=document.id,
            workspace_id=document.workspace_id,
            operation_type=SyncOperationType.INDEX,
            operation_status=op_status,
            vector_sync_status=doc_status,
            expected_count=expected_count,
            verified_count=verified_count,
            warnings=[error_message],
        )

    def schedule_document_deletion(self, *, document: Document) -> VectorSyncOperation:
        """Mark document DELETE_PENDING and record a durable DELETE outbox operation."""
        chunks = self._chunks.list_by_document_and_user(
            document_id=document.id,
            user_id=document.user_id,
        )
        document.vector_sync_status = VectorSyncStatus.DELETE_PENDING.value
        op = self._sync_repo.create_operation(
            document_id=document.id,
            workspace_id=document.workspace_id,
            user_id=document.user_id,
            operation_type=SyncOperationType.DELETE_DOCUMENT,
            processing_generation=document.processing_generation,
            expected_chunk_ids=[str(c.id) for c in chunks],
            max_retries=self._settings.VECTOR_SYNC_MAX_RETRIES,
        )
        self._db.commit()
        return op

    def _execute_delete_document_operation(self, op: VectorSyncOperation) -> VectorSyncResult:
        assert op.document_id is not None
        try:
            del_res = self._vector_store.delete_document_chunks(
                document_id=op.document_id,
                workspace_id=op.workspace_id,
                user_id=op.user_id,
            )
            self._sync_repo.mark_completed(op)
            self._db.commit()
            return VectorSyncResult(
                operation_id=op.id,
                document_id=op.document_id,
                workspace_id=op.workspace_id,
                operation_type=SyncOperationType.DELETE_DOCUMENT,
                operation_status=SyncOperationStatus.COMPLETED,
                stale_deleted_count=del_res.deleted_count or 0,
            )
        except Exception as exc:
            exhausted = op.retry_count >= op.max_retries
            op_status = (
                SyncOperationStatus.PERMANENT_FAILED if exhausted else SyncOperationStatus.FAILED
            )
            self._sync_repo.mark_failure(
                op,
                status=op_status,
                error_category=SyncErrorCategory.TRANSIENT,
                error_message=f"ChromaDB delete failed ({exc.__class__.__name__}).",
                next_retry_at=None if exhausted else self._compute_next_retry_at(op.retry_count),
            )
            self._db.commit()
            raise VectorStoreError(
                "Document vector cleanup failed; pending delete operation preserved for recovery."
            ) from exc

    def _execute_delete_workspace_operation(self, op: VectorSyncOperation) -> VectorSyncResult:
        try:
            del_res = self._vector_store.delete_workspace_chunks(
                workspace_id=op.workspace_id,
                user_id=op.user_id,
            )
            self._sync_repo.mark_completed(op)
            self._db.commit()
            return VectorSyncResult(
                operation_id=op.id,
                document_id=None,
                workspace_id=op.workspace_id,
                operation_type=SyncOperationType.DELETE_WORKSPACE,
                operation_status=SyncOperationStatus.COMPLETED,
                stale_deleted_count=del_res.deleted_count or 0,
            )
        except Exception as exc:
            exhausted = op.retry_count >= op.max_retries
            op_status = (
                SyncOperationStatus.PERMANENT_FAILED if exhausted else SyncOperationStatus.FAILED
            )
            self._sync_repo.mark_failure(
                op,
                status=op_status,
                error_category=SyncErrorCategory.TRANSIENT,
                error_message=f"ChromaDB workspace delete failed ({exc.__class__.__name__}).",
                next_retry_at=None if exhausted else self._compute_next_retry_at(op.retry_count),
            )
            self._db.commit()
            raise VectorStoreError(
                "Workspace vector cleanup failed; pending delete operation preserved."
            ) from exc

    def recover_pending_operations(self, *, limit: int | None = None) -> list[VectorSyncResult]:
        """Recover pending, retryable-failed, partial, and stale-PROCESSING operations."""
        batch_limit = limit or self._settings.VECTOR_SYNC_RECOVERY_BATCH_SIZE
        ops = self._sync_repo.list_recoverable_operations(limit=batch_limit)
        results: list[VectorSyncResult] = []
        for op in ops:
            try:
                results.append(self.execute_operation(op.id))
            except VectorStoreError as exc:
                logger.warning(
                    "Recovery for operation id=%s deferred (%s).",
                    op.id,
                    exc.__class__.__name__,
                )
        return results
