"""Workspace business logic with strict ownership enforcement."""

import uuid

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import ResourceNotFoundError
from app.core.logging import get_logger
from app.models.document import Document
from app.models.workspace import Workspace
from app.repositories.document_repository import DocumentRepository
from app.repositories.workspace_repository import WorkspaceRepository
from app.schemas.workspace import WorkspaceCreate, WorkspaceUpdate
from app.vector_store.client import ChromaClientManager
from app.vector_store.service import ChromaVectorStoreService

logger = get_logger(__name__)


class WorkspaceService:
    """Coordinates workspace CRUD operations with user-level isolation."""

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
        self._vector_store = vector_store

    def create_workspace(
        self,
        user_id: uuid.UUID,
        payload: WorkspaceCreate,
    ) -> Workspace:
        """Create a workspace owned by user_id."""
        try:
            workspace = self._workspaces.create(
                user_id=user_id,
                name=payload.name,
                description=payload.description,
            )
            self._db.commit()
            self._db.refresh(workspace)
        except SQLAlchemyError:
            self._db.rollback()
            raise

        logger.info("Created workspace id=%s for user_id=%s", workspace.id, user_id)
        return workspace

    def get_user_workspaces(self, user_id: uuid.UUID) -> list[Workspace]:
        """List all workspaces owned by user_id."""
        return self._workspaces.list_by_user(user_id)

    def get_workspace_by_id(
        self,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> Workspace:
        """Retrieve an owned workspace or raise 404 without leaking existence."""
        workspace = self._workspaces.get_by_id_and_user(
            workspace_id=workspace_id,
            user_id=user_id,
        )
        if workspace is None:
            raise ResourceNotFoundError("Workspace not found.")
        return workspace

    def update_workspace(
        self,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
        payload: WorkspaceUpdate,
    ) -> Workspace:
        """Update an owned workspace's name and/or description."""
        workspace = self.get_workspace_by_id(workspace_id, user_id)

        update_description = "description" in payload.model_fields_set
        try:
            self._workspaces.update(
                workspace,
                name=payload.name if "name" in payload.model_fields_set else None,
                description=payload.description,
                update_description=update_description,
            )
            self._db.commit()
            self._db.refresh(workspace)
        except SQLAlchemyError:
            self._db.rollback()
            raise

        logger.info("Updated workspace id=%s for user_id=%s", workspace.id, user_id)
        return workspace

    def delete_workspace(
        self,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> None:
        """Delete an owned workspace and its cascaded dependent records."""
        workspace = self.get_workspace_by_id(workspace_id, user_id)
        try:
            self._workspaces.delete(workspace)
            self._db.commit()
        except SQLAlchemyError:
            self._db.rollback()
            raise

        from app.retrieval.bm25_manager import get_bm25_index_manager

        get_bm25_index_manager(self._settings).invalidate_workspace(workspace_id)
        self._cleanup_workspace_vectors(workspace_id=workspace_id, user_id=user_id)
        logger.info("Deleted workspace id=%s for user_id=%s", workspace_id, user_id)

    def _cleanup_workspace_vectors(
        self,
        *,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> None:
        """Delete associated ChromaDB vectors when a vector store is active."""
        store = self._vector_store
        if store is None and self._settings.CHROMA_PERSIST_DIRECTORY.exists():
            store = ChromaVectorStoreService(ChromaClientManager(settings=self._settings))
        if store is None:
            return
        try:
            store.delete_workspace_chunks(workspace_id=workspace_id, user_id=user_id)
        except Exception:
            logger.error(
                "PostgreSQL workspace deleted but ChromaDB vector cleanup failed "
                "(workspace_id=%s, user_id=%s).",
                workspace_id,
                user_id,
            )
            raise

    def list_workspace_documents(
        self,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> list[Document]:
        """List document metadata for an owned workspace (raises 404 if missing/unowned)."""
        self.get_workspace_by_id(workspace_id, user_id)
        return self._documents.list_by_workspace_and_user(
            workspace_id=workspace_id,
            user_id=user_id,
        )
