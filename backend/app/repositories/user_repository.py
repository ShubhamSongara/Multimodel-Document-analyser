"""Repository for User database operations."""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import normalize_email
from app.models.user import User


class UserRepository:
    """Encapsulates SQLAlchemy queries for User records."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def get_by_id(self, user_id: uuid.UUID) -> User | None:
        """Return a user by primary key UUID, or None."""
        return self._db.get(User, user_id)

    def get_by_email(self, email: str) -> User | None:
        """Return a user by case-normalized email address, or None."""
        normalized = normalize_email(email)
        stmt = select(User).where(User.email == normalized)
        return self._db.scalar(stmt)

    def create(self, *, full_name: str, email: str, hashed_password: str) -> User:
        """Persist a new user record and flush to obtain generated fields."""
        user = User(
            full_name=full_name,
            email=normalize_email(email),
            hashed_password=hashed_password,
        )
        self._db.add(user)
        self._db.flush()
        self._db.refresh(user)
        return user
