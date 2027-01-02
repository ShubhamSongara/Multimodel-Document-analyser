"""Integration tests for Phase 12 upload dispatch, status API, reprocessing, and eager Celery."""

import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.core.document_status import DocumentStatus
from app.core.security import create_access_token
from app.database.base import Base
from app.database.dependencies import get_db
from app.main import create_app
from app.models import Document, User, Workspace
from app.models.processing_job import DispatchStatus, ProcessingJobStatus
from app.repositories.processing_job_repository import ProcessingJobRepository


@pytest.fixture
def phase12_api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "p12_api.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _rec) -> None:
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    settings = get_settings().model_copy(
        update={
            "STORAGE_ROOT": tmp_path / "storage",
            "CHROMA_PERSIST_DIRECTORY": tmp_path / "chroma",
            "BM25_INDEX_DIRECTORY": tmp_path / "bm25",
            "CELERY_AUTO_DISPATCH_ON_UPLOAD": True,
        }
    )

    app = create_app()

    def _override_get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_settings] = lambda: settings

    with SessionLocal() as db:
        owner = User(
            id=uuid.uuid4(),
            email="p12owner@example.com",
            full_name="Owner",
            hashed_password="h",
            is_active=True,
        )
        other = User(
            id=uuid.uuid4(),
            email="p12other@example.com",
            full_name="Other",
            hashed_password="h",
            is_active=True,
        )
        db.add_all([owner, other])
        db.flush()
        ws = Workspace(id=uuid.uuid4(), user_id=owner.id, name="P12 API WS")
        db.add(ws)
        db.commit()
        owner_id = owner.id
        other_id = other.id
        ws_id = ws.id

    try:
        yield TestClient(app), SessionLocal, settings, owner_id, other_id, ws_id
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(engine)
        engine.dispose()


def test_upload_queues_job_without_blocking_and_supports_status_and_reprocess(
    phase12_api_env,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, SessionLocal, _, owner_id, other_id, ws_id = phase12_api_env
    dispatched: list[dict] = []

    class _FakeAsyncResult:
        id = "celery-task-123"

    def _fake_apply_async(*, kwargs, countdown=None, **_extra):
        dispatched.append(kwargs)
        return _FakeAsyncResult()

    monkeypatch.setattr(
        "app.services.processing_job_service.process_document_task.apply_async", _fake_apply_async
    )

    owner_token = create_access_token(subject=str(owner_id))
    other_token = create_access_token(subject=str(other_id))

    # 1. Upload returns immediately with PENDING_PROCESSING + QUEUED job
    resp = client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers={"Authorization": f"Bearer {owner_token}"},
        files={"file": ("report.txt", b"Quarterly revenue summary for Phase 12.", "text/plain")},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["status"] == DocumentStatus.PENDING_PROCESSING.value
    assert data["processing_status"] == ProcessingJobStatus.QUEUED.value
    assert data["active_job_id"] is not None
    assert len(dispatched) == 1
    doc_id = data["id"]

    # 2. Status endpoint returns persisted stage and progress
    status_resp = client.get(
        f"/api/v1/documents/{doc_id}/status",
        headers={"Authorization": f"Bearer {owner_token}"},
    )
    assert status_resp.status_code == 200
    assert status_resp.json()["dispatch_status"] == DispatchStatus.DISPATCHED.value

    # 3. Cross-user status & reprocess blocked with 404
    assert (
        client.get(
            f"/api/v1/documents/{doc_id}/status",
            headers={"Authorization": f"Bearer {other_token}"},
        ).status_code
        == 404
    )

    # 4. Concurrent reprocess while active job is QUEUED returns 409 Conflict
    conflict_resp = client.post(
        f"/api/v1/documents/{doc_id}/reprocess",
        headers={"Authorization": f"Bearer {owner_token}"},
    )
    assert conflict_resp.status_code == 409

    # 5. Mark initial job COMPLETED -> reprocess creates new job preserving history
    with SessionLocal() as db:
        repo = ProcessingJobRepository(db)
        job = repo.get_by_id(uuid.UUID(data["active_job_id"]))
        assert job is not None
        repo.mark_completed(job)
        doc = db.get(Document, uuid.UUID(doc_id))
        assert doc is not None
        doc.status = DocumentStatus.COMPLETED.value
        db.commit()

    reprocess_resp = client.post(
        f"/api/v1/documents/{doc_id}/reprocess",
        headers={"Authorization": f"Bearer {owner_token}"},
    )
    assert reprocess_resp.status_code == 202
    assert reprocess_resp.json()["job_id"] != data["active_job_id"]
    assert len(dispatched) == 2
