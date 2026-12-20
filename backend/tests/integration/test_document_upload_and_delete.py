"""Integration tests for Phase 3 Stage 2 upload, storage security, deletion, and recovery."""

import hashlib
import io
import uuid
import zipfile
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.core.exceptions import StorageError
from app.database.base import Base
from app.database.dependencies import get_db
from app.main import create_app
from app.models import Document
from app.services.storage_service import StorageService


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


SAMPLE_PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"
SAMPLE_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
)
SAMPLE_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
SAMPLE_DOCX = _zip_bytes(
    {
        "[Content_Types].xml": b"<Types/>",
        "word/document.xml": b"<w:document/>",
    }
)
SAMPLE_XLSX = _zip_bytes(
    {
        "[Content_Types].xml": b"<Types/>",
        "xl/workbook.xml": b"<workbook/>",
    }
)


@pytest.fixture
def upload_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[FastAPI, sessionmaker[Session], Path]]:
    """Isolated SQLite DB, temporary storage root, and FastAPI app."""
    db_file = tmp_path / "upload_test.db"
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
    monkeypatch.setenv("JWT_SECRET_KEY", "upload-test-jwt-secret-key-at-least-32-chars")
    monkeypatch.setenv("FRONTEND_ORIGINS", "http://localhost:5173")
    monkeypatch.setenv("STORAGE_ROOT", str(storage_root))
    monkeypatch.setenv("MAX_UPLOAD_SIZE_BYTES", "10240")
    monkeypatch.setenv("UPLOAD_CHUNK_SIZE_BYTES", "1024")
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


@pytest.fixture
def upload_client(
    upload_env: tuple[FastAPI, sessionmaker[Session], Path],
) -> Generator[TestClient]:
    """Provide TestClient bound to the isolated upload app."""
    app, _, _ = upload_env
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def _register_login_and_workspace(
    client: TestClient,
    email: str,
) -> tuple[dict[str, str], str]:
    client.post(
        "/api/v1/auth/register",
        json={"full_name": "Tester", "email": email, "password": "StrongPassword123!"},
    )
    login = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "StrongPassword123!"},
    )
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    ws = client.post("/api/v1/workspaces", headers=headers, json={"name": "Upload WS"})
    return headers, ws.json()["id"]


@pytest.mark.parametrize(
    ("filename", "content", "expected_ext", "expected_mime"),
    [
        ("doc.pdf", SAMPLE_PDF, "pdf", "application/pdf"),
        (
            "doc.docx",
            SAMPLE_DOCX,
            "docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
        (
            "sheet.xlsx",
            SAMPLE_XLSX,
            "xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ),
        ("data.csv", b"col1,col2\n1,2\n", "csv", "text/csv"),
        ("notes.txt", b"Plain UTF-8 text", "txt", "text/plain"),
        ("readme.md", b"# Heading\nMarkdown body", "md", "text/markdown"),
        ("guide.markdown", b"# Guide", "markdown", "text/markdown"),
        ("image.png", SAMPLE_PNG, "png", "image/png"),
        ("photo.jpg", SAMPLE_JPEG, "jpg", "image/jpeg"),
        ("photo.JPEG", SAMPLE_JPEG, "jpeg", "image/jpeg"),
    ],
)
def test_upload_all_supported_formats(
    upload_client: TestClient,
    upload_env: tuple[FastAPI, sessionmaker[Session], Path],
    filename: str,
    content: bytes,
    expected_ext: str,
    expected_mime: str,
) -> None:
    """All 9 supported formats upload, validate, store with UUID names, and persist metadata."""
    _, _, storage_root = upload_env
    headers, ws_id = _register_login_and_workspace(
        upload_client,
        f"{expected_ext}_{uuid.uuid4().hex[:6]}@example.com",
    )

    res = upload_client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": (filename, content, "application/octet-stream")},
    )
    assert res.status_code == 201
    body = res.json()
    assert body["original_filename"] == filename
    assert body["file_extension"] == expected_ext
    assert body["mime_type"] == expected_mime
    assert body["file_size_bytes"] == len(content)
    assert body["checksum"] == hashlib.sha256(content).hexdigest()
    assert body["status"] == "PENDING_PROCESSING"
    assert "storage_path" not in body

    stored_files = list((storage_root / "documents").glob(f"*.{expected_ext}"))
    assert len(stored_files) == 1
    assert stored_files[0].read_bytes() == content


def test_upload_rejects_invalid_empty_and_oversized_files(
    upload_client: TestClient,
    upload_env: tuple[FastAPI, sessionmaker[Session], Path],
) -> None:
    """Invalid, empty, mismatched, and oversized files are rejected with no DB/file leftovers."""
    _, session_factory, storage_root = upload_env
    headers, ws_id = _register_login_and_workspace(upload_client, "invalid@example.com")

    # Unsupported extension
    r1 = upload_client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("virus.exe", b"MZ...", "application/octet-stream")},
    )
    assert r1.status_code == 415

    # Empty file
    r2 = upload_client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert r2.status_code == 400

    # Content mismatch
    r3 = upload_client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("fake.pdf", b"not a pdf", "application/pdf")},
    )
    assert r3.status_code == 400

    # Oversized (> 10240 bytes)
    r4 = upload_client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("big.txt", b"a" * 10241, "text/plain")},
    )
    assert r4.status_code == 413

    with session_factory() as db:
        assert db.scalars(select(Document)).all() == []
    docs_dir = storage_root / "documents"
    assert not docs_dir.exists() or list(docs_dir.iterdir()) == []


def test_duplicate_original_filenames_and_storage_containment(
    upload_client: TestClient,
    upload_env: tuple[FastAPI, sessionmaker[Session], Path],
) -> None:
    """Duplicate original filenames never collide; storage paths stay inside storage root."""
    _, _, storage_root = upload_env
    headers, ws_id = _register_login_and_workspace(upload_client, "dup@example.com")

    r1 = upload_client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("report.pdf", SAMPLE_PDF, "application/pdf")},
    )
    r2 = upload_client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("report.pdf", SAMPLE_PDF, "application/pdf")},
    )
    assert r1.status_code == 201 and r2.status_code == 201
    assert r1.json()["id"] != r2.json()["id"]

    stored_files = list((storage_root / "documents").glob("*.pdf"))
    assert len(stored_files) == 2

    # Storage path traversal blocked
    storage = StorageService(get_settings())
    with pytest.raises(StorageError):
        storage.resolve_storage_key("../outside.pdf")
    with pytest.raises(StorageError):
        storage.resolve_storage_key("/etc/passwd")

    # Storage is not publicly mounted on FastAPI
    assert upload_client.get(f"/storage/documents/{stored_files[0].name}").status_code == 404


def test_upload_and_delete_auth_and_ownership(
    upload_client: TestClient,
) -> None:
    """Auth and ownership are strictly enforced on upload and delete."""
    headers_a, ws_a_id = _register_login_and_workspace(upload_client, "owner_u@example.com")
    headers_b, _ = _register_login_and_workspace(upload_client, "other_u@example.com")

    # Unauthenticated upload
    assert (
        upload_client.post(
            f"/api/v1/workspaces/{ws_a_id}/documents",
            files={"file": ("a.txt", b"hello", "text/plain")},
        ).status_code
        == 401
    )

    # Non-owner upload -> 404
    assert (
        upload_client.post(
            f"/api/v1/workspaces/{ws_a_id}/documents",
            headers=headers_b,
            files={"file": ("a.txt", b"hello", "text/plain")},
        ).status_code
        == 404
    )

    # Nonexistent workspace -> 404
    assert (
        upload_client.post(
            f"/api/v1/workspaces/{uuid.uuid4()}/documents",
            headers=headers_a,
            files={"file": ("a.txt", b"hello", "text/plain")},
        ).status_code
        == 404
    )

    # Upload valid doc as owner
    up = upload_client.post(
        f"/api/v1/workspaces/{ws_a_id}/documents",
        headers=headers_a,
        files={"file": ("a.txt", b"hello", "text/plain")},
    )
    doc_id = up.json()["id"]

    # Unauthenticated delete -> 401
    assert upload_client.delete(f"/api/v1/documents/{doc_id}").status_code == 401
    # Non-owner delete -> 404
    assert upload_client.delete(f"/api/v1/documents/{doc_id}", headers=headers_b).status_code == 404
    # Nonexistent doc delete -> 404
    assert (
        upload_client.delete(f"/api/v1/documents/{uuid.uuid4()}", headers=headers_a).status_code
        == 404
    )


def test_db_failure_cleans_up_stored_file_and_delete_recovery(
    upload_client: TestClient,
    upload_env: tuple[FastAPI, sessionmaker[Session], Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify compensation cleanup on DB failure and recovery during document deletion."""
    _, session_factory, storage_root = upload_env
    headers, ws_id = _register_login_and_workspace(upload_client, "recover@example.com")

    # 1. DB commit failure during upload -> stored file must be cleaned up
    with monkeypatch.context() as mp:
        original_commit = Session.commit

        def failing_commit(self: Session) -> None:
            raise SQLAlchemyError("simulated db failure")

        mp.setattr(Session, "commit", failing_commit)
        fail_res = upload_client.post(
            f"/api/v1/workspaces/{ws_id}/documents",
            headers=headers,
            files={"file": ("rollback.txt", b"hello", "text/plain")},
        )
        mp.setattr(Session, "commit", original_commit)

    assert fail_res.status_code == 503
    docs_dir = storage_root / "documents"
    assert not docs_dir.exists() or list(docs_dir.iterdir()) == []

    # 2. Successful upload followed by DB failure during delete -> physical file restored!
    ok_res = upload_client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("keep.txt", b"important", "text/plain")},
    )
    assert ok_res.status_code == 201
    doc_id = ok_res.json()["id"]
    stored_files = list(docs_dir.glob("*.txt"))
    assert len(stored_files) == 1

    with monkeypatch.context() as mp:
        mp.setattr(
            Session,
            "commit",
            lambda _self: (_ for _ in ()).throw(SQLAlchemyError("simulated delete db error")),
        )
        del_fail = upload_client.delete(f"/api/v1/documents/{doc_id}", headers=headers)

    assert del_fail.status_code == 503
    # Physical file must still exist after recovery!
    assert stored_files[0].exists()
    assert stored_files[0].read_bytes() == b"important"

    # 3. Normal delete succeeds and removes both DB record and physical file
    del_ok = upload_client.delete(f"/api/v1/documents/{doc_id}", headers=headers)
    assert del_ok.status_code == 204
    assert not stored_files[0].exists()
    with session_factory() as db:
        assert db.scalars(select(Document)).all() == []


def test_delete_missing_physical_file_is_not_silently_ignored(
    upload_client: TestClient,
    upload_env: tuple[FastAPI, sessionmaker[Session], Path],
) -> None:
    """Deleting a document whose physical file is missing returns 500 StorageError."""
    _, _, storage_root = upload_env
    headers, ws_id = _register_login_and_workspace(upload_client, "missing_file@example.com")

    ok_res = upload_client.post(
        f"/api/v1/workspaces/{ws_id}/documents",
        headers=headers,
        files={"file": ("vanished.txt", b"bye", "text/plain")},
    )
    doc_id = ok_res.json()["id"]

    for f in (storage_root / "documents").glob("*.txt"):
        f.unlink()

    del_res = upload_client.delete(f"/api/v1/documents/{doc_id}", headers=headers)
    assert del_res.status_code == 500
    assert del_res.json()["error"]["code"] == "STORAGE_ERROR"
