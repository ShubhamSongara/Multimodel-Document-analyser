"""Repository for RefreshToken database operations."""

import uuid
from datetime import datetime

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.models.refresh_token import RefreshToken


class RefreshTokenRepository:
    """Encapsulates SQLAlchemy queries and atomic updates for RefreshToken records."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def create(
        self,
        *,
        user_id: uuid.UUID,
        token_hash: str,
        token_family_id: uuid.UUID,
        expires_at: datetime,
    ) -> RefreshToken:
        """Create and flush a new hashed refresh token record."""
        record = RefreshToken(
            user_id=user_id,
            token_hash=token_hash,
            token_family_id=token_family_id,
            expires_at=expires_at,
        )
        self._db.add(record)
        self._db.flush()
        return record

    def get_by_token_hash(
        self,
        token_hash: str,
        *,
        for_update: bool = False,
    ) -> RefreshToken | None:
        """Fetch a refresh token record by its SHA-256 hash."""
        stmt = select(RefreshToken).where(RefreshToken.token_hash == token_hash)
        if for_update:
            stmt = stmt.with_for_update()
        return self._db.scalar(stmt)

    def mark_revoked_if_active(
        self,
        *,
        token_id: uuid.UUID,
        revoked_at: datetime,
        replaced_by_token_id: uuid.UUID | None = None,
    ) -> bool:
        """Atomically revoke a token only if it has not already been revoked."""
        stmt = (
            update(RefreshToken)
            .where(RefreshToken.id == token_id, RefreshToken.revoked_at.is_(None))
            .values(revoked_at=revoked_at, replaced_by_token_id=replaced_by_token_id)
        )
        result = self._db.execute(stmt)
        return (result.rowcount or 0) == 1

    def revoke_family(self, *, token_family_id: uuid.UUID, revoked_at: datetime) -> int:
        """Revoke all active refresh tokens belonging to a token family."""
        stmt = (
            update(RefreshToken)
            .where(
                RefreshToken.token_family_id == token_family_id,
                RefreshToken.revoked_at.is_(None),
            )
            .values(revoked_at=revoked_at)
        )
        result = self._db.execute(stmt)
        return int(result.rowcount or 0)
