"""Repository for Workspace database operations."""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import utc_now
from app.models.workspace import Workspace


class WorkspaceRepository:
    """Encapsulates SQLAlchemy queries for Workspace records."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def create(
        self,
        *,
        user_id: uuid.UUID,
        name: str,
        description: str | None = None,
    ) -> Workspace:
        """Persist a new workspace owned by user_id."""
        workspace = Workspace(
            user_id=user_id,
            name=name,
            description=description,
        )
        self._db.add(workspace)
        self._db.flush()
        return workspace

    def list_by_user(self, user_id: uuid.UUID) -> list[Workspace]:
        """Return all workspaces owned by user_id ordered by most recently updated."""
        stmt = (
            select(Workspace)
            .where(Workspace.user_id == user_id)
            .order_by(Workspace.updated_at.desc(), Workspace.created_at.desc())
        )
        return list(self._db.scalars(stmt).all())

    def get_by_id_and_user(
        self,
        *,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> Workspace | None:
        """Fetch a single workspace only if owned by user_id."""
        stmt = select(Workspace).where(
            Workspace.id == workspace_id,
            Workspace.user_id == user_id,
        )
        return self._db.scalar(stmt)

    def update(
        self,
        workspace: Workspace,
        *,
        name: str | None = None,
        description: str | None = None,
        update_description: bool = False,
    ) -> Workspace:
        """Update allowed workspace fields and refresh updated_at."""
        if name is not None:
            workspace.name = name
        if update_description:
            workspace.description = description
        workspace.updated_at = utc_now()
        self._db.flush()
        return workspace

    def delete(self, workspace: Workspace) -> None:
        """Delete the given workspace instance."""
        self._db.delete(workspace)
        self._db.flush()
