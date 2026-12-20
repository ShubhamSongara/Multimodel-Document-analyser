"""Integration tests for Phase 3.4 document status lifecycle and DB persistence."""

import uuid
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.core.document_status import DocumentStatus
from app.database.base import Base
from app.database.dependencies import get_db
from app.main import create_app
from app.models import Document
from app.repositories.document_repository import DocumentRepository

SAMPLE_PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


@pytest.fixture
def lifecycle_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[FastAPI, sessionmaker[Session], Path]]:
    """Isolated SQLite DB with FK/Check constraints and temporary storage root."""
    db_file = tmp_path / "lifecycle_test.db"
    storage_root = tmp_path / "storage"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fk(dbapi_connection: object, _connection_record: object) -> None:
        cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )

    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
    )
    monkeypatch.setenv("JWT_SECRET_KEY", "lifecycle-test-jwt-secret-key-at-least-32-chars")
    monkeypatch.setenv("FRONTEND_ORIGINS", "http://localhost:5173")
    monkeypatch.setenv("STORAGE_ROOT", str(storage_root))
    get_settings.cache_clear()

    app = create_app()

    def override_get_db() -> Generator[Session]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    try:
        yield app, session_factory, storage_root
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
        get_settings.cache_clear()


def test_upload_persists_pending_processing_and_lifecycle_transitions_persist(
    lifecycle_env: tuple[FastAPI, sessionmaker[Session], Path],
) -> None:
    """Upload persists PENDING_PROCESSING; valid transitions persist and invalid ones fail."""
    app, session_factory, _ = lifecycle_env

    with TestClient(app, raise_server_exceptions=False) as client:
        client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Lifecycle User",
                "email": "lifecycle@example.com",
                "password": "StrongPassword123!",
            },
        )
        login = client.post(
            "/api/v1/auth/login",
            json={"email": "lifecycle@example.com", "password": "StrongPassword123!"},
        )
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        ws_id = client.post(
            "/api/v1/workspaces",
            headers=headers,
            json={"name": "Lifecycle WS"},
        ).json()["id"]

        up = client.post(
            f"/api/v1/workspaces/{ws_id}/documents",
            headers=headers,
            files={"file": ("spec.pdf", SAMPLE_PDF, "application/pdf")},
        )
        assert up.status_code == 201
        doc_id = uuid.UUID(up.json()["id"])
        assert up.json()["status"] == DocumentStatus.PENDING_PROCESSING.value

        # Listing endpoint returns exact persisted status
        listed = client.get(f"/api/v1/workspaces/{ws_id}/documents", headers=headers)
        assert listed.status_code == 200
        assert listed.json()[0]["status"] == DocumentStatus.PENDING_PROCESSING.value

    # Verify fresh DB session reload & valid/invalid transitions via DocumentRepository
    with session_factory() as db:
        repo = DocumentRepository(db)
        doc = db.get(Document, doc_id)
        assert doc is not None
        assert doc.status == DocumentStatus.PENDING_PROCESSING.value

        # Invalid jump PENDING_PROCESSING -> COMPLETED must fail without mutating DB
        with pytest.raises(ValueError, match="Invalid document status transition"):
            repo.update_status(doc, DocumentStatus.COMPLETED)
        db.rollback()

        # Valid transitions: PENDING_PROCESSING -> PROCESSING -> FAILED
        doc = db.get(Document, doc_id)
        assert doc is not None
        repo.update_status(doc, DocumentStatus.PROCESSING)
        db.commit()

        doc = db.get(Document, doc_id)
        assert doc is not None
        assert doc.status == DocumentStatus.PROCESSING.value

        repo.update_status(doc, DocumentStatus.FAILED)
        db.commit()

    with session_factory() as fresh_db:
        reloaded = fresh_db.get(Document, doc_id)
        assert reloaded is not None
        assert reloaded.status == DocumentStatus.FAILED.value

        # DB CheckConstraint rejects arbitrary invalid status
        reloaded.status = "INVALID_STATUS"
        with pytest.raises(IntegrityError):
            fresh_db.commit()
        fresh_db.rollback()
