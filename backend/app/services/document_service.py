"""Document upload, status tracking, and deletion orchestration service."""

import uuid

from fastapi import UploadFile
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.document_status import DocumentStatus, validate_status_transition
from app.core.exceptions import ResourceNotFoundError, StorageError
from app.core.logging import get_logger
from app.models.document import Document
from app.repositories.document_repository import DocumentRepository
from app.repositories.workspace_repository import WorkspaceRepository
from app.services.file_validation_service import FileValidationService
from app.services.processing_job_service import ProcessingJobService
from app.services.storage_service import StorageService
from app.vector_store.client import ChromaClientManager
from app.vector_store.service import ChromaVectorStoreService

logger = get_logger(__name__)


class DocumentService:
    """Coordinates document upload validation, storage, metadata persistence, and deletion."""

    def __init__(
        self,
        db: Session,
        settings: Settings | None = None,
        vector_store: ChromaVectorStoreService | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._workspaces = WorkspaceRepository(db)
        self._documents = DocumentRepository(db)
        self._validator = FileValidationService(self._settings)
        self._storage = StorageService(self._settings)
        self._vector_store = vector_store

    async def upload_document(
        self,
        *,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
        upload_file: UploadFile,
    ) -> Document:
        """Validate, store, and persist metadata for an uploaded document."""
        workspace = self._workspaces.get_by_id_and_user(
            workspace_id=workspace_id,
            user_id=user_id,
        )
        if workspace is None:
            raise ResourceNotFoundError("Workspace not found.")

        validated = await self._validator.stage_and_validate(upload_file)
        stored = self._storage.store_staged_file(validated.staged_path, validated.extension)

        # Follow explicit upload status lifecycle: UPLOADED -> VALIDATING -> PENDING_PROCESSING
        status = validate_status_transition(DocumentStatus.UPLOADED, DocumentStatus.VALIDATING)
        status = validate_status_transition(status, DocumentStatus.PENDING_PROCESSING)

        try:
            document = self._documents.create(
                workspace_id=workspace.id,
                user_id=user_id,
                original_filename=validated.original_filename,
                stored_filename=stored.stored_filename,
                file_extension=validated.extension.lstrip("."),
                mime_type=validated.verified_mime_type,
                file_size_bytes=validated.file_size_bytes,
                storage_path=stored.storage_key,
                checksum=validated.checksum_sha256,
                status=status,
            )
            job_service = ProcessingJobService(self._db, settings=self._settings)
            job = job_service.stage_ingest_job(document=document)
            self._db.commit()
            self._db.refresh(document)
            self._db.refresh(job)
        except SQLAlchemyError:
            self._db.rollback()
            self._storage.delete_stored_file_quietly(stored.storage_key)
            raise

        # Dispatch asynchronously via outbox after PostgreSQL commit
        job_service.dispatch_job(job)
        self._db.refresh(document)

        logger.info(
            "Uploaded document id=%s workspace_id=%s user_id=%s status=%s",
            document.id,
            workspace.id,
            user_id,
            document.status,
        )
        return document

    def delete_document(
        self,
        *,
        document_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> None:
        """Delete an owned document's physical file and PostgreSQL metadata with recovery."""
        document = self._documents.get_by_id_and_user(
            document_id=document_id,
            user_id=user_id,
        )
        if document is None:
            raise ResourceNotFoundError("Document not found.")

        if not document.storage_path:
            logger.error("Document id=%s has no storage_path recorded.", document.id)
            raise StorageError("Document storage reference is missing.")

        try:
            original_path, trash_path = self._storage.stage_delete_file(document.storage_path)
        except FileNotFoundError as exc:
            logger.error("Physical file missing during deletion of document id=%s.", document.id)
            raise StorageError("Stored document file is missing.") from exc

        try:
            self._documents.delete(document)
            self._db.commit()
        except SQLAlchemyError:
            self._db.rollback()
            self._storage.restore_staged_delete(original_path, trash_path)
            raise

        self._storage.finalize_staged_delete(trash_path)
        from app.retrieval.bm25_manager import get_bm25_index_manager

        get_bm25_index_manager(self._settings).invalidate_workspace(document.workspace_id)
        self._cleanup_document_vectors(
            document_id=document_id,
            workspace_id=document.workspace_id,
            user_id=user_id,
        )
        logger.info("Deleted document id=%s user_id=%s", document_id, user_id)

    def _cleanup_document_vectors(
        self,
        *,
        document_id: uuid.UUID,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> None:
        """Delete associated ChromaDB vectors with durable outbox tracking."""
        store = self._vector_store
        if store is None and self._settings.CHROMA_PERSIST_DIRECTORY.exists():
            store = ChromaVectorStoreService(ChromaClientManager(settings=self._settings))
        if store is None:
            return

        from app.repositories.vector_sync_repository import VectorSyncRepository
        from app.vector_store.sync_status import (
            SyncErrorCategory,
            SyncOperationStatus,
            SyncOperationType,
        )

        sync_repo = VectorSyncRepository(self._db)
        op = sync_repo.create_operation(
            document_id=document_id,
            workspace_id=workspace_id,
            user_id=user_id,
            operation_type=SyncOperationType.DELETE_DOCUMENT,
            processing_generation=0,
            max_retries=self._settings.VECTOR_SYNC_MAX_RETRIES,
        )
        self._db.commit()

        try:
            store.delete_document_chunks(
                document_id=document_id,
                workspace_id=workspace_id,
                user_id=user_id,
            )
            sync_repo.mark_completed(op)
            self._db.commit()
        except Exception as exc:
            sync_repo.mark_failure(
                op,
                status=SyncOperationStatus.FAILED,
                error_category=SyncErrorCategory.TRANSIENT,
                error_message=f"ChromaDB cleanup failed ({exc.__class__.__name__}).",
            )
            self._db.commit()
            logger.error(
                "PostgreSQL document deleted; ChromaDB vector cleanup queued in op_id=%s "
                "(document_id=%s, workspace_id=%s, user_id=%s).",
                op.id,
                document_id,
                workspace_id,
                user_id,
            )
            raise
