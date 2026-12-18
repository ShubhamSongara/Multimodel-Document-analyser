"""Repository for read-only Document metadata queries."""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import Document


class DocumentRepository:
    """Encapsulates SQLAlchemy queries for Document metadata records."""

    def __init__(self, db: Session) -> None:
        self._db = db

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
