"""Phase 6.3 reconciliation service comparing PostgreSQL truth against ChromaDB."""

import uuid

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import ResourceNotFoundError
from app.core.logging import get_logger
from app.repositories.document_chunk_repository import DocumentChunkRepository
from app.repositories.document_repository import DocumentRepository
from app.repositories.vector_sync_repository import VectorSyncRepository
from app.vector_store.filters import build_document_in_workspace_filter
from app.vector_store.service import ChromaVectorStoreService
from app.vector_store.sync_service import VectorSyncService
from app.vector_store.sync_status import (
    SyncOperationStatus,
    SyncOperationType,
    VectorSyncStatus,
)

logger = get_logger(__name__)


class ReconciliationReport(BaseModel):
    """Structured outcome of a PostgreSQL <-> ChromaDB reconciliation pass."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID
    workspace_id: uuid.UUID
    missing_vector_ids: list[str] = Field(default_factory=list)
    orphaned_vector_ids: list[str] = Field(default_factory=list)
    status_corrected: bool = False
    recovery_scheduled: bool = False
    orphans_deleted: int = Field(default=0, ge=0)
    chroma_read_failed: bool = False
    warnings: list[str] = Field(default_factory=list)


class VectorReconciliationService:
    """Safely detects and repairs drift between PostgreSQL and ChromaDB."""

    def __init__(
        self,
        db: Session,
        *,
        vector_store: ChromaVectorStoreService,
        sync_service: VectorSyncService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._vector_store = vector_store
        self._sync_service = sync_service
        self._documents = DocumentRepository(db)
        self._chunks = DocumentChunkRepository(db)
        self._sync_repo = VectorSyncRepository(db)

    def reconcile_document(
        self,
        *,
        document_id: uuid.UUID,
        user_id: uuid.UUID,
        execute_recovery: bool = True,
    ) -> ReconciliationReport:
        """Compare canonical PostgreSQL chunks with ChromaDB vectors for an owned document."""
        document = self._documents.get_by_id_and_user(
            document_id=document_id,
            user_id=user_id,
        )
        if document is None:
            raise ResourceNotFoundError("Document not found.")

        canonical_chunks = self._chunks.list_by_document_and_user(
            document_id=document.id,
            user_id=user_id,
        )
        expected_ids = {str(c.id) for c in canonical_chunks}

        # Read ChromaDB safely; never delete or mutate on a failed read!
        try:
            stored = self._vector_store.get_by_filter(
                where=build_document_in_workspace_filter(document.id, document.workspace_id),
                include_embeddings=False,
            )
        except Exception as exc:
            logger.warning(
                "Reconciliation aborted for document_id=%s: ChromaDB read failed (%s).",
                document.id,
                exc.__class__.__name__,
            )
            return ReconciliationReport(
                document_id=document.id,
                workspace_id=document.workspace_id,
                chroma_read_failed=True,
                warnings=[
                    f"ChromaDB read failed ({exc.__class__.__name__}); no changes applied."
                ],
            )

        stored_ids = {rec.chunk_id for rec in stored}
        missing = sorted(expected_ids - stored_ids)
        orphaned = sorted(stored_ids - expected_ids)

        status_corrected = False
        recovery_scheduled = False
        orphans_deleted = 0
        warnings: list[str] = []

        # Case D: Pending DELETE operation for this document
        existing_ops = self._sync_repo.list_by_document(document.id)
        pending_deletes = [
            op
            for op in existing_ops
            if op.operation_type == SyncOperationType.DELETE_DOCUMENT.value
            and op.operation_status
            in {
                SyncOperationStatus.PENDING.value,
                SyncOperationStatus.FAILED.value,
                SyncOperationStatus.PARTIAL.value,
            }
        ]
        if pending_deletes and self._sync_service is not None and execute_recovery:
            for del_op in pending_deletes:
                self._sync_service.execute_operation(del_op.id)
            return ReconciliationReport(
                document_id=document.id,
                workspace_id=document.workspace_id,
                orphaned_vector_ids=sorted(stored_ids),
                orphans_deleted=len(stored_ids),
                recovery_scheduled=True,
                warnings=["Executed pending DELETE_DOCUMENT operation."],
            )

        # Case B / F: Orphaned/stale vectors in ChromaDB not present in PostgreSQL
        if orphaned:
            orphan_uuids = [uuid.UUID(oid) for oid in orphaned]
            del_res = self._vector_store.delete_by_chunk_ids(
                chunk_ids=orphan_uuids,
                user_id=user_id,
                workspace_id=document.workspace_id,
            )
            orphans_deleted = del_res.deleted_count or 0

        # Case A / C: Missing vectors for canonical PostgreSQL chunks
        if missing:
            if document.vector_sync_status == VectorSyncStatus.SYNCED.value:
                document.vector_sync_status = (
                    VectorSyncStatus.PARTIAL.value
                    if len(stored_ids & expected_ids) > 0
                    else VectorSyncStatus.PENDING.value
                )
                status_corrected = True

            op = self._sync_repo.create_operation(
                document_id=document.id,
                workspace_id=document.workspace_id,
                user_id=user_id,
                operation_type=SyncOperationType.INDEX,
                processing_generation=max(1, document.processing_generation),
                expected_chunk_ids=sorted(expected_ids),
                max_retries=self._settings.VECTOR_SYNC_MAX_RETRIES,
            )
            self._db.commit()
            recovery_scheduled = True

            if execute_recovery and self._sync_service is not None:
                self._sync_service.execute_operation(op.id)
        else:
            if status_corrected:
                self._db.commit()

        return ReconciliationReport(
            document_id=document.id,
            workspace_id=document.workspace_id,
            missing_vector_ids=missing,
            orphaned_vector_ids=orphaned,
            status_corrected=status_corrected,
            recovery_scheduled=recovery_scheduled,
            orphans_deleted=orphans_deleted,
            warnings=warnings,
        )
