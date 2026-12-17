"""FastAPI database dependency providers."""

from collections.abc import Generator

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.database.session import get_engine, get_session_factory


def get_db() -> Generator[Session]:
    """Yield a managed SQLAlchemy session and close it after the request."""
    session_factory = get_session_factory()
    db = session_factory()
    try:
        yield db
    finally:
        db.close()


def get_db_engine() -> Engine:
    """Provide the managed SQLAlchemy engine for lightweight checks."""
    return get_engine()
