"""SQLAlchemy 2.x engine and session management."""

from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create and cache a single SQLAlchemy engine with pooling and timeout settings."""
    settings = get_settings()
    return create_engine(
        settings.DATABASE_URL,
        pool_size=5,
        max_overflow=10,
        pool_timeout=30,
        pool_pre_ping=True,
        pool_recycle=1800,
        connect_args={"connect_timeout": 5},
    )


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    """Create and cache the SQLAlchemy session factory."""
    return sessionmaker(
        bind=get_engine(),
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )


def check_database_connection(engine: Engine | None = None) -> None:
    """Execute a lightweight connectivity check against PostgreSQL."""
    target_engine = engine or get_engine()
    with target_engine.connect() as connection:
        connection.execute(text("SELECT 1"))


def dispose_engine() -> None:
    """Dispose the cached SQLAlchemy engine and clear session factory cache."""
    if get_engine.cache_info().currsize > 0:
        get_engine().dispose()
    get_session_factory.cache_clear()
    get_engine.cache_clear()
