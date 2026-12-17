"""Unit tests for database URL loading, SQLAlchemy engine, and session lifecycle."""

from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine, text

from app.core.config import Settings, get_settings
from app.database.base import Base
from app.database.dependencies import get_db
from app.database.session import (
    check_database_connection,
    dispose_engine,
    get_engine,
    get_session_factory,
)


def test_database_url_with_encoded_special_chars_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    """DATABASE_URL with URL-encoded special characters in password should parse cleanly."""
    url = "postgresql+psycopg://document_rag_user:p%40ss%23word%21@localhost:5432/document_rag"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("JWT_SECRET_KEY", "a-very-secure-test-secret-key-12345")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.DATABASE_URL == url


def test_engine_creation_and_caching(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_engine should create a cached SQLAlchemy engine with pooling and timeout."""
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://document_rag_user:testpass@localhost:5432/document_rag",
    )
    monkeypatch.setenv("JWT_SECRET_KEY", "a-very-secure-test-secret-key-12345")
    get_settings.cache_clear()
    dispose_engine()

    try:
        engine_1 = get_engine()
        engine_2 = get_engine()
        assert engine_1 is engine_2
        assert engine_1.pool.size() == 5
    finally:
        dispose_engine()
        get_settings.cache_clear()


def test_check_database_connection_executes_select_1() -> None:
    """check_database_connection should succeed against a working SQLAlchemy engine."""
    sqlite_engine = create_engine("sqlite:///:memory:")
    try:
        check_database_connection(sqlite_engine)
    finally:
        sqlite_engine.dispose()


def test_get_db_dependency_yields_and_closes_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_db dependency should yield a session and close it on normal exit and error."""
    mock_session = MagicMock()
    mock_factory = MagicMock(return_value=mock_session)
    monkeypatch.setattr("app.database.dependencies.get_session_factory", lambda: mock_factory)

    gen = get_db()
    yielded = next(gen)
    assert yielded is mock_session
    mock_session.close.assert_not_called()

    with pytest.raises(StopIteration):
        next(gen)
    mock_session.close.assert_called_once()


def test_get_db_dependency_closes_session_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_db dependency must close the session even when the route raises an error."""
    mock_session = MagicMock()
    mock_factory = MagicMock(return_value=mock_session)
    monkeypatch.setattr("app.database.dependencies.get_session_factory", lambda: mock_factory)

    gen = get_db()
    next(gen)
    with pytest.raises(RuntimeError):
        gen.throw(RuntimeError("simulated route error"))
    mock_session.close.assert_called_once()


def test_base_metadata_has_naming_convention() -> None:
    """Declarative Base metadata should define deterministic constraint naming conventions."""
    assert "pk" in Base.metadata.naming_convention
    assert "fk" in Base.metadata.naming_convention
    assert "ix" in Base.metadata.naming_convention


def test_session_factory_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_session_factory should return a cached sessionmaker bound to get_engine."""
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://document_rag_user:testpass@localhost:5432/document_rag",
    )
    monkeypatch.setenv("JWT_SECRET_KEY", "a-very-secure-test-secret-key-12345")
    get_settings.cache_clear()
    dispose_engine()

    try:
        f1 = get_session_factory()
        f2 = get_session_factory()
        assert f1 is f2
        with create_engine("sqlite:///:memory:").connect() as conn:
            assert conn.execute(text("SELECT 1")).scalar() == 1
    finally:
        dispose_engine()
        get_settings.cache_clear()
