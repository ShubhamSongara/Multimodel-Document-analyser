"""Repository for Document metadata CRUD and ownership queries."""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.document_status import DocumentStatus, validate_status_transition
from app.core.security import utc_now
from app.models.document import Document


class DocumentRepository:
    """Encapsulates SQLAlchemy queries for Document metadata records."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def create(
        self,
        *,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
        original_filename: str,
        stored_filename: str,
        file_extension: str,
        mime_type: str,
        file_size_bytes: int,
        storage_path: str,
        checksum: str,
        status: DocumentStatus,
    ) -> Document:
        """Persist a new document metadata record."""
        document = Document(
            workspace_id=workspace_id,
            user_id=user_id,
            original_filename=original_filename,
            stored_filename=stored_filename,
            file_extension=file_extension,
            mime_type=mime_type,
            file_size_bytes=file_size_bytes,
            storage_path=storage_path,
            checksum=checksum,
            status=status.value,
        )
        self._db.add(document)
        self._db.flush()
        return document

    def list_by_workspace_and_user(
        self,
        *,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> list[Document]:
        """Return documents in workspace_id owned by user_id, newest first."""
        stmt = (
            select(Document)
            .where(
                Document.workspace_id == workspace_id,
                Document.user_id == user_id,
            )
            .order_by(Document.created_at.desc())
        )
        return list(self._db.scalars(stmt).all())

    def get_by_id_and_user(
        self,
        *,
        document_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> Document | None:
        """Return a single document only if owned by user_id."""
        stmt = select(Document).where(
            Document.id == document_id,
            Document.user_id == user_id,
        )
        return self._db.scalar(stmt)

    def update_status(self, document: Document, target_status: DocumentStatus) -> Document:
        """Transition a document's status using the controlled lifecycle rules."""
        validated = validate_status_transition(document.status, target_status)
        document.status = validated.value
        document.updated_at = utc_now()
        self._db.flush()
        return document

    def delete(self, document: Document) -> None:
        """Delete a document record from the session."""
        self._db.delete(document)
        self._db.flush()
