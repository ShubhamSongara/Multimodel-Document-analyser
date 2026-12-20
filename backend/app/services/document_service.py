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
from app.services.storage_service import StorageService

logger = get_logger(__name__)


class DocumentService:
    """Coordinates document upload validation, storage, metadata persistence, and deletion."""

    def __init__(self, db: Session, settings: Settings | None = None) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._workspaces = WorkspaceRepository(db)
        self._documents = DocumentRepository(db)
        self._validator = FileValidationService(self._settings)
        self._storage = StorageService(self._settings)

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
            self._db.commit()
            self._db.refresh(document)
        except SQLAlchemyError:
            self._db.rollback()
            self._storage.delete_stored_file_quietly(stored.storage_key)
            raise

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
        logger.info("Deleted document id=%s user_id=%s", document_id, user_id)
