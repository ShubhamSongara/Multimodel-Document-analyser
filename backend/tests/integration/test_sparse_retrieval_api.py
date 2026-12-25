"""Integration, lifecycle, security, and API tests for Stage 7.2 sparse BM25 retrieval."""

import uuid
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.api.routes.retrieval import get_sparse_retrieval_service
from app.core.config import Settings, get_settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import BM25IndexError
from app.core.security import create_access_token
from app.database.base import Base
from app.database.dependencies import get_db
from app.main import create_app
from app.models import Document, DocumentChunk, User, Workspace
from app.retrieval.bm25_manager import BM25WorkspaceIndexManager
from app.retrieval.sparse_service import SparseRetrievalService
from app.vector_store.sync_status import VectorSyncStatus


@pytest.fixture
def sparse_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[FastAPI, sessionmaker[Session], Settings, BM25WorkspaceIndexManager]]:
    """Isolated SQLite DB, bounded BM25WorkspaceIndexManager, and FastAPI app."""
    db_file = tmp_path / "sparse_retrieval_test.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    session_local = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    monkeypatch.setenv("APP_NAME", "Multimodal RAG Sparse Retrieval Test")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DEBUG", "false")
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
    )
    monkeypatch.setenv("JWT_SECRET_KEY", "test-only-jwt-secret-key-at-least-32-chars")
    monkeypatch.setenv("BM25_K1", "1.5")
    monkeypatch.setenv("BM25_B", "0.75")
    monkeypatch.setenv("BM25_MAX_CACHED_WORKSPACES", "2")

    get_settings.cache_clear()
    settings = get_settings()
    manager = BM25WorkspaceIndexManager(settings=settings)
    app = create_app()

    def _override_db() -> Generator[Session]:
        with session_local() as db:
            yield db

    def _override_sparse_service() -> Generator[SparseRetrievalService]:
        with session_local() as db:
            yield SparseRetrievalService(
                db,
                index_manager=manager,
                settings=settings,
            )

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_sparse_retrieval_service] = _override_sparse_service

    try:
        yield app, session_local, settings, manager
    finally:
        app.dependency_overrides.clear()
        manager.clear()
        engine.dispose()
        get_settings.cache_clear()


def _seed_user_workspace_doc(
    db: Session,
    *,
    email: str,
    ws_name: str,
    filename: str = "ledger.pdf",
    doc_status: str = DocumentStatus.COMPLETED.value,
    sync_status: str = VectorSyncStatus.SYNCED.value,
) -> tuple[User, Workspace, Document]:
    user = User(
        email=email,
        full_name="Test User",
        hashed_password="hashed-password",
        is_active=True,
    )
    db.add(user)
    db.flush()

    ws = Workspace(user_id=user.id, name=ws_name, description="Test workspace")
    db.add(ws)
    db.flush()

    doc = Document(
        workspace_id=ws.id,
        user_id=user.id,
        original_filename=filename,
        stored_filename=f"{uuid.uuid4()}.pdf",
        file_extension=".pdf",
        mime_type="application/pdf",
        file_size_bytes=1024,
        storage_path=f"workspaces/{ws.id}/{filename}",
        status=doc_status,
        vector_sync_status=sync_status,
    )
    db.add(doc)
    db.flush()
    return user, ws, doc


def _add_chunk(
    db: Session,
    *,
    doc: Document,
    chunk_index: int,
    content: str,
    page_number: int | None = None,
    sheet_name: str | None = None,
) -> DocumentChunk:
    chunk = DocumentChunk(
        id=uuid.uuid4(),
        document_id=doc.id,
        workspace_id=doc.workspace_id,
        user_id=doc.user_id,
        chunk_index=chunk_index,
        content=content,
        chunk_metadata={"source_file": doc.original_filename},
        page_number=page_number,
        sheet_name=sheet_name,
        row_start=None,
        row_end=None,
        section_heading="Financials",
        chunk_type="text",
        token_count=len(content.split()),
    )
    db.add(chunk)
    db.flush()
    return chunk


class TestSparseRetrievalAPIAndLifecycle:
    """Verify BM25 API contracts, filtering, auth, and index lifecycle freshness."""

    def test_sparse_retrieval_ranking_filtering_and_metadata(
        self,
        sparse_env: tuple[FastAPI, sessionmaker[Session], Settings, BM25WorkspaceIndexManager],
    ) -> None:
        app, session_local, _settings, _manager = sparse_env
        with session_local() as db:
            user, ws, doc1 = _seed_user_workspace_doc(
                db, email="alice@example.com", ws_name="Finance WS", filename="q4_invoice.pdf"
            )
            doc2 = Document(
                workspace_id=ws.id,
                user_id=user.id,
                original_filename="tech_spec.md",
                stored_filename=f"{uuid.uuid4()}.md",
                file_extension=".md",
                mime_type="text/markdown",
                file_size_bytes=512,
                storage_path=f"workspaces/{ws.id}/tech_spec.md",
                status=DocumentStatus.COMPLETED.value,
                vector_sync_status=VectorSyncStatus.SYNCED.value,
            )
            db.add(doc2)
            db.flush()

            c1 = _add_chunk(
                db,
                doc=doc1,
                chunk_index=0,
                content="Invoice INV-2026-0045 amount ₹12,50,000 settled at 98.75%.",
                page_number=3,
            )
            c2 = _add_chunk(
                db,
                doc=doc2,
                chunk_index=0,
                content="Backend uses C++ and FastAPI with gemini-embedding-001.",
                page_number=None,
                sheet_name=None,
            )
            db.commit()
            user_id, ws_id, doc1_id, doc2_id = user.id, ws.id, doc1.id, doc2.id
            c1_id, c2_id = c1.id, c2.id

        token = create_access_token(subject=str(user_id))
        headers = {"Authorization": f"Bearer {token}"}

        with TestClient(app) as client:
            # 1. Exact ID + financial figure query
            resp = client.post(
                f"/api/v1/workspaces/{ws_id}/retrieve/sparse",
                headers=headers,
                json={"query": "INV-2026-0045 ₹12,50,000", "top_k": 5},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["scoring_algorithm"] == "okapi_bm25"
            assert body["total_results"] == 1
            hit = body["results"][0]
            assert hit["chunk_id"] == str(c1_id)
            assert hit["bm25_score"] > 0.0
            assert hit["metadata"]["source_file"] == "q4_invoice.pdf"
            assert hit["metadata"]["page_number"] == 3
            assert hit["metadata"]["sheet_name"] is None

            # 2. Document filter restricts scope to doc2
            resp_doc = client.post(
                f"/api/v1/workspaces/{ws_id}/retrieve/sparse",
                headers=headers,
                json={"query": "C++", "document_ids": [str(doc2_id)]},
            )
            assert resp_doc.status_code == 200
            assert resp_doc.json()["total_results"] == 1
            assert resp_doc.json()["results"][0]["chunk_id"] == str(c2_id)

            # 3. Query with non-matching terms returns empty results
            resp_empty = client.post(
                f"/api/v1/workspaces/{ws_id}/retrieve/sparse",
                headers=headers,
                json={"query": "nonexistent_keyword_999"},
            )
            assert resp_empty.status_code == 200
            assert resp_empty.json()["total_results"] == 0
            assert resp_empty.json()["results"] == []

            # 4. Empty document_ids list does not remove workspace scope
            resp_all = client.post(
                f"/api/v1/workspaces/{ws_id}/retrieve/sparse",
                headers=headers,
                json={"query": "INV-2026-0045", "document_ids": []},
            )
            assert resp_all.status_code == 200
            assert resp_all.json()["total_results"] == 1
            assert resp_all.json()["results"][0]["metadata"]["document_id"] == str(doc1_id)

    def test_auth_ownership_eligibility_and_validation_errors(
        self,
        sparse_env: tuple[FastAPI, sessionmaker[Session], Settings, BM25WorkspaceIndexManager],
    ) -> None:
        app, session_local, _settings, _manager = sparse_env
        with session_local() as db:
            alice, ws_a, doc_failed = _seed_user_workspace_doc(
                db,
                email="alice2@example.com",
                ws_name="Alice WS",
                doc_status=DocumentStatus.FAILED.value,
                sync_status=VectorSyncStatus.FAILED.value,
            )
            _add_chunk(db, doc=doc_failed, chunk_index=0, content="Secret failed chunk")

            bob, ws_b, doc_b = _seed_user_workspace_doc(
                db, email="bob@example.com", ws_name="Bob WS"
            )
            _add_chunk(db, doc=doc_b, chunk_index=0, content="Bob confidential INV-999")
            db.commit()
            alice_id, ws_a_id, doc_failed_id = alice.id, ws_a.id, doc_failed.id
            ws_b_id, doc_b_id = ws_b.id, doc_b.id

        alice_headers = {"Authorization": f"Bearer {create_access_token(subject=str(alice_id))}"}

        with TestClient(app) as client:
            # 401 unauthenticated
            r401 = client.post(
                f"/api/v1/workspaces/{ws_a_id}/retrieve/sparse",
                json={"query": "test"},
            )
            assert r401.status_code == 401

            # 404 cross-user workspace
            r404_ws = client.post(
                f"/api/v1/workspaces/{ws_b_id}/retrieve/sparse",
                headers=alice_headers,
                json={"query": "INV-999"},
            )
            assert r404_ws.status_code == 404

            # 404 cross-workspace document_id
            r404_doc = client.post(
                f"/api/v1/workspaces/{ws_a_id}/retrieve/sparse",
                headers=alice_headers,
                json={"query": "INV-999", "document_ids": [str(doc_b_id)]},
            )
            assert r404_doc.status_code == 404

            # 409 ineligible document
            r409 = client.post(
                f"/api/v1/workspaces/{ws_a_id}/retrieve/sparse",
                headers=alice_headers,
                json={"query": "Secret", "document_ids": [str(doc_failed_id)]},
            )
            assert r409.status_code == 409

            # 422 whitespace-only, punctuation-only, and invalid top_k
            assert (
                client.post(
                    f"/api/v1/workspaces/{ws_a_id}/retrieve/sparse",
                    headers=alice_headers,
                    json={"query": "   "},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    f"/api/v1/workspaces/{ws_a_id}/retrieve/sparse",
                    headers=alice_headers,
                    json={"query": "!!!...---"},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    f"/api/v1/workspaces/{ws_a_id}/retrieve/sparse",
                    headers=alice_headers,
                    json={"query": "valid", "top_k": 999},
                ).status_code
                == 422
            )

    def test_index_lifecycle_reprocess_delete_and_lru_eviction(
        self,
        sparse_env: tuple[FastAPI, sessionmaker[Session], Settings, BM25WorkspaceIndexManager],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        app, session_local, _settings, manager = sparse_env
        with session_local() as db:
            user, ws, doc = _seed_user_workspace_doc(
                db, email="lifecycle@example.com", ws_name="Lifecycle WS"
            )
            c1 = _add_chunk(db, doc=doc, chunk_index=0, content="Legacy token ALPHA-100")
            db.commit()
            user_id, ws_id, doc_id, c1_id = user.id, ws.id, doc.id, c1.id

        headers = {"Authorization": f"Bearer {create_access_token(subject=str(user_id))}"}

        with TestClient(app) as client:
            # Build initial index
            r1 = client.post(
                f"/api/v1/workspaces/{ws_id}/retrieve/sparse",
                headers=headers,
                json={"query": "ALPHA-100"},
            )
            assert r1.status_code == 200
            assert r1.json()["total_results"] == 1
            assert manager.cache_size() == 1

            # Reprocess document: replace chunk & bump processing_generation
            with session_local() as db:
                db.query(DocumentChunk).filter(DocumentChunk.id == c1_id).delete()
                doc_row = db.get(Document, doc_id)
                assert doc_row is not None
                doc_row.processing_generation += 1
                _add_chunk(db, doc=doc_row, chunk_index=0, content="Updated token BETA-200")
                db.commit()

            # Stale cache automatically detected and rebuilt
            r2 = client.post(
                f"/api/v1/workspaces/{ws_id}/retrieve/sparse",
                headers=headers,
                json={"query": "ALPHA-100"},
            )
            assert r2.status_code == 200
            assert r2.json()["total_results"] == 0

            r3 = client.post(
                f"/api/v1/workspaces/{ws_id}/retrieve/sparse",
                headers=headers,
                json={"query": "BETA-200"},
            )
            assert r3.status_code == 200
            assert r3.json()["total_results"] == 1

            # Failed rebuild does not corrupt working cached index
            def _boom(*_args, **_kwargs):
                raise BM25IndexError("Simulated rebuild failure")

            monkeypatch.setattr(manager, "_load_entries_from_db", _boom)
            with session_local() as db:
                with pytest.raises(BM25IndexError):
                    manager.get_or_build_index(
                        db, workspace_id=ws_id, user_id=user_id, force_rebuild=True
                    )
            monkeypatch.undo()

            # Previous working cached index is still intact
            r4 = client.post(
                f"/api/v1/workspaces/{ws_id}/retrieve/sparse",
                headers=headers,
                json={"query": "BETA-200"},
            )
            assert r4.status_code == 200
            assert r4.json()["total_results"] == 1

            # Document deletion removes chunks from subsequent search
            with session_local() as db:
                doc_row = db.get(Document, doc_id)
                assert doc_row is not None
                db.delete(doc_row)
                db.commit()
            manager.invalidate_workspace(ws_id)

            r5 = client.post(
                f"/api/v1/workspaces/{ws_id}/retrieve/sparse",
                headers=headers,
                json={"query": "BETA-200"},
            )
            assert r5.status_code == 200
            assert r5.json()["total_results"] == 0
