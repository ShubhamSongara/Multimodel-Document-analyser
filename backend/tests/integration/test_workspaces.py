"""Integration tests for Phase 2.2 workspace management endpoints and ownership isolation."""

import uuid
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.database.base import Base
from app.database.dependencies import get_db
from app.main import create_app
from app.models import Chat, Document, DocumentChunk, Message


@pytest.fixture
def ws_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[FastAPI, sessionmaker[Session]]]:
    """Isolated SQLite DB (with foreign keys enabled) and FastAPI app for workspace tests."""
    db_file = tmp_path / "workspace_test.db"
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
    monkeypatch.setenv("JWT_SECRET_KEY", "workspace-test-jwt-secret-key-at-least-32-chars")
    monkeypatch.setenv("FRONTEND_ORIGINS", "http://localhost:5173")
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
        yield app, session_factory
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
        get_settings.cache_clear()


@pytest.fixture
def ws_client(ws_env: tuple[FastAPI, sessionmaker[Session]]) -> Generator[TestClient]:
    """Provide TestClient bound to the isolated workspace app."""
    app, _ = ws_env
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def _register_and_get_headers(
    client: TestClient,
    email: str,
    full_name: str = "User",
) -> tuple[dict[str, str], str]:
    reg = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": full_name,
            "email": email,
            "password": "StrongPassword123!",
        },
    )
    assert reg.status_code == 201
    user_id = reg.json()["id"]

    login = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "StrongPassword123!"},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}, user_id


def test_create_workspace_success_validation_and_auth(ws_client: TestClient) -> None:
    """Authenticated user can create workspace; invalid names and unauth are rejected."""
    # Missing authentication rejected
    unauth = ws_client.post("/api/v1/workspaces", json={"name": "No Auth"})
    assert unauth.status_code == 401

    headers, user_id = _register_and_get_headers(ws_client, "creator@example.com")

    # Empty and whitespace-only names rejected
    assert (
        ws_client.post("/api/v1/workspaces", headers=headers, json={"name": ""}).status_code == 422
    )
    assert (
        ws_client.post("/api/v1/workspaces", headers=headers, json={"name": "   "}).status_code
        == 422
    )
    assert (
        ws_client.post(
            "/api/v1/workspaces",
            headers=headers,
            json={"name": "x" * 121},
        ).status_code
        == 422
    )

    # Valid creation trims whitespace and ignores client-supplied protected fields
    fake_id = str(uuid.uuid4())
    fake_user_id = str(uuid.uuid4())
    res = ws_client.post(
        "/api/v1/workspaces",
        headers=headers,
        json={
            "id": fake_id,
            "user_id": fake_user_id,
            "name": "  Research Docs  ",
            "description": "  Quarterly reports  ",
        },
    )
    assert res.status_code == 201
    body = res.json()
    assert body["name"] == "Research Docs"
    assert body["description"] == "Quarterly reports"
    assert body["user_id"] == user_id
    assert body["id"] != fake_id
    assert "created_at" in body
    assert "updated_at" in body


def test_list_workspaces_isolated_by_user(ws_client: TestClient) -> None:
    """Users only see their own workspaces; empty list works; auth is required."""
    assert ws_client.get("/api/v1/workspaces").status_code == 401

    headers_a, _ = _register_and_get_headers(ws_client, "alice@example.com", "Alice")
    headers_b, _ = _register_and_get_headers(ws_client, "bob@example.com", "Bob")

    # Empty list initially
    empty_res = ws_client.get("/api/v1/workspaces", headers=headers_a)
    assert empty_res.status_code == 200
    assert empty_res.json() == []

    ws_client.post("/api/v1/workspaces", headers=headers_a, json={"name": "Alice WS 1"})
    ws_client.post("/api/v1/workspaces", headers=headers_a, json={"name": "Alice WS 2"})
    ws_client.post("/api/v1/workspaces", headers=headers_b, json={"name": "Bob WS 1"})

    list_a = ws_client.get("/api/v1/workspaces", headers=headers_a)
    assert list_a.status_code == 200
    names_a = {item["name"] for item in list_a.json()}
    assert names_a == {"Alice WS 1", "Alice WS 2"}

    list_b = ws_client.get("/api/v1/workspaces", headers=headers_b)
    assert list_b.status_code == 200
    assert [item["name"] for item in list_b.json()] == ["Bob WS 1"]


def test_retrieve_workspace_ownership_and_404(ws_client: TestClient) -> None:
    """Owner retrieves workspace; non-owner, nonexistent, and invalid UUIDs fail properly."""
    headers_a, _ = _register_and_get_headers(ws_client, "owner@example.com")
    headers_b, _ = _register_and_get_headers(ws_client, "other@example.com")

    created = ws_client.post(
        "/api/v1/workspaces",
        headers=headers_a,
        json={"name": "Private Workspace"},
    ).json()
    ws_id = created["id"]

    # Owner succeeds
    ok = ws_client.get(f"/api/v1/workspaces/{ws_id}", headers=headers_a)
    assert ok.status_code == 200
    assert ok.json()["id"] == ws_id

    # Non-owner gets 404
    non_owner = ws_client.get(f"/api/v1/workspaces/{ws_id}", headers=headers_b)
    assert non_owner.status_code == 404

    # Nonexistent UUID gets 404
    missing = ws_client.get(f"/api/v1/workspaces/{uuid.uuid4()}", headers=headers_a)
    assert missing.status_code == 404

    # Invalid UUID gets 422
    invalid = ws_client.get("/api/v1/workspaces/not-a-uuid", headers=headers_a)
    assert invalid.status_code == 422


def test_update_workspace_persists_and_protects_ownership(ws_client: TestClient) -> None:
    """Owner can rename/update; non-owner gets 404; empty name rejected; protected fields safe."""
    headers_a, user_a_id = _register_and_get_headers(ws_client, "up_owner@example.com")
    headers_b, user_b_id = _register_and_get_headers(ws_client, "up_other@example.com")

    created = ws_client.post(
        "/api/v1/workspaces",
        headers=headers_a,
        json={"name": "Initial Name", "description": "Initial desc"},
    ).json()
    ws_id = created["id"]

    # Non-owner cannot update
    non_owner = ws_client.patch(
        f"/api/v1/workspaces/{ws_id}",
        headers=headers_b,
        json={"name": "Hijacked"},
    )
    assert non_owner.status_code == 404

    # Empty / null name rejected
    assert (
        ws_client.patch(
            f"/api/v1/workspaces/{ws_id}",
            headers=headers_a,
            json={"name": "   "},
        ).status_code
        == 422
    )
    assert (
        ws_client.patch(
            f"/api/v1/workspaces/{ws_id}",
            headers=headers_a,
            json={"name": None},
        ).status_code
        == 422
    )

    # Owner renames and attempts to overwrite protected fields
    updated = ws_client.patch(
        f"/api/v1/workspaces/{ws_id}",
        headers=headers_a,
        json={
            "id": str(uuid.uuid4()),
            "user_id": user_b_id,
            "created_at": "2000-01-01T00:00:00Z",
            "name": "  Renamed Workspace  ",
            "description": "Updated desc",
        },
    )
    assert updated.status_code == 200
    body = updated.json()
    assert body["id"] == ws_id
    assert body["user_id"] == user_a_id
    assert body["created_at"] == created["created_at"]
    assert body["name"] == "Renamed Workspace"
    assert body["description"] == "Updated desc"
    assert body["updated_at"] >= created["updated_at"]

    # Verify persistence via GET
    fetched = ws_client.get(f"/api/v1/workspaces/{ws_id}", headers=headers_a)
    assert fetched.status_code == 200
    assert fetched.json()["name"] == "Renamed Workspace"


def test_delete_workspace_and_cascade_behavior(
    ws_client: TestClient,
    ws_env: tuple[FastAPI, sessionmaker[Session]],
) -> None:
    """Owner can delete workspace; non-owner gets 404; dependent records cascade-delete."""
    _, session_factory = ws_env
    headers_a, user_a_id = _register_and_get_headers(ws_client, "del_owner@example.com")
    headers_b, _ = _register_and_get_headers(ws_client, "del_other@example.com")

    created = ws_client.post(
        "/api/v1/workspaces",
        headers=headers_a,
        json={"name": "To Delete"},
    ).json()
    ws_id = uuid.UUID(created["id"])
    owner_uuid = uuid.UUID(user_a_id)

    # Attach Stage 2.1 dependent records to verify cascade behavior
    with session_factory() as db:
        doc = Document(
            workspace_id=ws_id,
            user_id=owner_uuid,
            original_filename="file.pdf",
            file_extension="pdf",
            mime_type="application/pdf",
            file_size_bytes=100,
        )
        chat = Chat(workspace_id=ws_id, user_id=owner_uuid, title="Chat")
        db.add_all([doc, chat])
        db.flush()
        db.add(
            DocumentChunk(
                document_id=doc.id,
                workspace_id=ws_id,
                user_id=owner_uuid,
                chunk_index=0,
                content="chunk",
            )
        )
        db.add(Message(chat_id=chat.id, user_id=owner_uuid, role="user", content="hi"))
        db.commit()

    # Non-owner cannot delete
    assert ws_client.delete(f"/api/v1/workspaces/{ws_id}", headers=headers_b).status_code == 404

    # Nonexistent workspace returns 404
    assert (
        ws_client.delete(f"/api/v1/workspaces/{uuid.uuid4()}", headers=headers_a).status_code
        == 404
    )

    # Owner deletes workspace
    del_res = ws_client.delete(f"/api/v1/workspaces/{ws_id}", headers=headers_a)
    assert del_res.status_code == 204

    # Deleted workspace is no longer retrievable
    assert ws_client.get(f"/api/v1/workspaces/{ws_id}", headers=headers_a).status_code == 404

    # Dependent records were cascade-deleted
    with session_factory() as db:
        assert db.scalars(select(Document)).all() == []
        assert db.scalars(select(DocumentChunk)).all() == []
        assert db.scalars(select(Chat)).all() == []
        assert db.scalars(select(Message)).all() == []


def test_list_workspace_documents_contract_and_ownership(
    ws_client: TestClient,
    ws_env: tuple[FastAPI, sessionmaker[Session]],
) -> None:
    """GET /workspaces/{id}/documents returns workspace-scoped docs and enforces ownership."""
    _, session_factory = ws_env
    headers_a, user_a_id = _register_and_get_headers(ws_client, "doc_owner@example.com")
    headers_b, _ = _register_and_get_headers(ws_client, "doc_other@example.com")

    ws1 = ws_client.post(
        "/api/v1/workspaces",
        headers=headers_a,
        json={"name": "WS One"},
    ).json()
    ws2 = ws_client.post(
        "/api/v1/workspaces",
        headers=headers_a,
        json={"name": "WS Two"},
    ).json()
    ws1_id = uuid.UUID(ws1["id"])
    ws2_id = uuid.UUID(ws2["id"])
    owner_uuid = uuid.UUID(user_a_id)

    # Unauthenticated request rejected
    assert ws_client.get(f"/api/v1/workspaces/{ws1_id}/documents").status_code == 401

    # Empty workspace returns []
    empty = ws_client.get(f"/api/v1/workspaces/{ws1_id}/documents", headers=headers_a)
    assert empty.status_code == 200
    assert empty.json() == []

    # Add one document to ws1 and one to ws2
    with session_factory() as db:
        db.add_all(
            [
                Document(
                    workspace_id=ws1_id,
                    user_id=owner_uuid,
                    original_filename="ws1-doc.pdf",
                    file_extension="pdf",
                    mime_type="application/pdf",
                    file_size_bytes=512,
                    status="COMPLETED",
                ),
                Document(
                    workspace_id=ws2_id,
                    user_id=owner_uuid,
                    original_filename="ws2-doc.docx",
                    file_extension="docx",
                    mime_type=(
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                    ),
                    file_size_bytes=1024,
                    status="PENDING_PROCESSING",
                ),
            ]
        )
        db.commit()

    # Owner gets only ws1 documents
    res1 = ws_client.get(f"/api/v1/workspaces/{ws1_id}/documents", headers=headers_a)
    assert res1.status_code == 200
    docs1 = res1.json()
    assert len(docs1) == 1
    assert docs1[0]["original_filename"] == "ws1-doc.pdf"
    assert docs1[0]["workspace_id"] == str(ws1_id)
    assert docs1[0]["status"] == "COMPLETED"

    # Non-owner gets 404
    assert (
        ws_client.get(f"/api/v1/workspaces/{ws1_id}/documents", headers=headers_b).status_code
        == 404
    )

    # Nonexistent workspace gets 404
    assert (
        ws_client.get(f"/api/v1/workspaces/{uuid.uuid4()}/documents", headers=headers_a).status_code
        == 404
    )
