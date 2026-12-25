"""Integration and API tests for Stage 7.1 dense retrieval."""

import uuid
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.api.routes.retrieval import get_dense_retrieval_service
from app.chunking.metadata_schemas import ChunkMetadata, ChunkType
from app.core.config import Settings, get_settings
from app.core.document_status import DocumentStatus
from app.core.security import create_access_token
from app.database.base import Base
from app.database.dependencies import get_db
from app.embeddings import EmbeddingConfig, GeminiEmbeddingService
from app.embeddings.schemas import ChunkEmbeddingItem, EmbeddingStatus
from app.main import create_app
from app.models import Document, User, Workspace
from app.retrieval import DenseRetrievalService
from app.vector_store import (
    ChromaClientManager,
    ChromaVectorStoreService,
    VectorSyncStatus,
    build_vector_record,
)


def _basis_vec(axis: int, dims: int = 768) -> list[float]:
    v = [0.0] * dims
    v[axis] = 1.0
    return v


@pytest.fixture
def retrieval_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[FastAPI, sessionmaker[Session], Settings, ChromaClientManager]]:
    """Isolated SQLite DB, temp ChromaDB, and FastAPI app with mocked Gemini."""
    db_file = tmp_path / "retrieval_test.db"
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

    monkeypatch.setenv("APP_NAME", "Multimodal RAG Document Analyser Test")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DEBUG", "false")
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
    )
    monkeypatch.setenv("JWT_SECRET_KEY", "test-only-jwt-secret-key-at-least-32-chars")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-retrieval-key")
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path / "chroma"))

    get_settings.cache_clear()
    settings = get_settings()
    manager = ChromaClientManager(settings=settings)
    app = create_app()

    def _override_db() -> Generator[Session]:
        with session_local() as db:
            yield db

    class _FakeQueryModels:
        def embed_content(self, *, model: str, contents: str, config: object) -> object:
            # Query about revenue maps closely to axis 0; security maps to axis 1
            vec = _basis_vec(0) if "revenue" in contents.lower() else _basis_vec(1)
            return SimpleNamespace(embeddings=[SimpleNamespace(values=vec)])

    def _override_retrieval_service() -> Generator[DenseRetrievalService]:
        with session_local() as db:
            emb_svc = GeminiEmbeddingService(
                settings,
                config=EmbeddingConfig.from_settings(settings),
                client_factory=lambda _k, _t: SimpleNamespace(models=_FakeQueryModels()),
            )
            store = ChromaVectorStoreService(manager)
            yield DenseRetrievalService(
                db,
                embedding_service=emb_svc,
                vector_store=store,
                settings=settings,
            )

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_dense_retrieval_service] = _override_retrieval_service

    yield app, session_local, settings, manager

    app.dependency_overrides.clear()
    manager.close()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()
    get_settings.cache_clear()


def _seed_user_ws_doc_and_vector(
    db: Session,
    store: ChromaVectorStoreService,
    manager: ChromaClientManager,
    *,
    email: str,
    ws_name: str,
    filename: str,
    content: str,
    axis: int,
    sync_status: str = VectorSyncStatus.SYNCED.value,
    page_number: int | None = 1,
) -> tuple[User, Workspace, Document, uuid.UUID]:
    user = User(full_name="Tester", email=email, hashed_password="x")
    db.add(user)
    db.flush()

    ws = Workspace(user_id=user.id, name=ws_name)
    db.add(ws)
    db.flush()

    doc = Document(
        workspace_id=ws.id,
        user_id=user.id,
        original_filename=filename,
        stored_filename=f"{uuid.uuid4().hex}.pdf",
        file_extension="pdf",
        mime_type="application/pdf",
        file_size_bytes=100,
        storage_path=f"documents/{uuid.uuid4().hex}.pdf",
        checksum="abc",
        status=DocumentStatus.COMPLETED.value,
        vector_sync_status=sync_status,
        processing_generation=1,
    )
    db.add(doc)
    db.commit()
    db.refresh(user)
    db.refresh(ws)
    db.refresh(doc)

    chunk_id = uuid.uuid4()
    if sync_status in {VectorSyncStatus.SYNCED.value, VectorSyncStatus.PARTIAL.value}:
        meta = ChunkMetadata(
            chunk_id=chunk_id,
            document_id=doc.id,
            workspace_id=ws.id,
            user_id=user.id,
            chunk_index=0,
            content=content,
            source_file=filename,
            page_number=page_number,
            section_heading="Overview",
            chunk_type=ChunkType.PDF_PAGE,
            token_count=6,
        )
        emb = ChunkEmbeddingItem(
            chunk_id=chunk_id,
            document_id=doc.id,
            workspace_id=ws.id,
            user_id=user.id,
            chunk_index=0,
            embedding=_basis_vec(axis),
            model_name="gemini-embedding-001",
            dimensions=768,
            task_type="RETRIEVAL_DOCUMENT",
            status=EmbeddingStatus.SUCCESS,
        )
        rec = build_vector_record(meta, emb, config=manager.config)
        store.upsert_records([rec])

    return user, ws, doc, chunk_id


class TestDenseRetrievalApiAndAuthorization:
    def test_ranks_results_preserves_metadata_and_filters_by_document(
        self,
        retrieval_env: tuple[FastAPI, sessionmaker[Session], Settings, ChromaClientManager],
    ) -> None:
        app, session_local, _, manager = retrieval_env
        store = ChromaVectorStoreService(manager)

        with session_local() as db:
            u1, ws1, doc1, chunk1 = _seed_user_ws_doc_and_vector(
                db,
                store,
                manager,
                email="u1@example.com",
                ws_name="WS1",
                filename="revenue.pdf",
                content="Q1 revenue grew 20 percent.",
                axis=0,
                page_number=2,
            )
            # Add a second document in the same workspace
            doc2 = Document(
                workspace_id=ws1.id,
                user_id=u1.id,
                original_filename="security.pdf",
                stored_filename="sec.pdf",
                file_extension="pdf",
                mime_type="application/pdf",
                file_size_bytes=50,
                storage_path="documents/sec.pdf",
                checksum="def",
                status=DocumentStatus.COMPLETED.value,
                vector_sync_status=VectorSyncStatus.SYNCED.value,
                processing_generation=1,
            )
            db.add(doc2)
            db.commit()
            db.refresh(doc2)
            chunk2 = uuid.uuid4()
            store.upsert_records(
                [
                    build_vector_record(
                        ChunkMetadata(
                            chunk_id=chunk2,
                            document_id=doc2.id,
                            workspace_id=ws1.id,
                            user_id=u1.id,
                            chunk_index=0,
                            content="Argon2 protects passwords.",
                            source_file="security.pdf",
                            page_number=1,
                            chunk_type=ChunkType.PDF_PAGE,
                            token_count=4,
                        ),
                        ChunkEmbeddingItem(
                            chunk_id=chunk2,
                            document_id=doc2.id,
                            workspace_id=ws1.id,
                            user_id=u1.id,
                            chunk_index=0,
                            embedding=_basis_vec(1),
                            model_name="gemini-embedding-001",
                            dimensions=768,
                            task_type="RETRIEVAL_DOCUMENT",
                            status=EmbeddingStatus.SUCCESS,
                        ),
                        config=manager.config,
                    )
                ]
            )
            u1_id, ws1_id, doc1_id, doc2_id = u1.id, ws1.id, doc1.id, doc2.id

        token = create_access_token(str(u1_id))
        headers = {"Authorization": f"Bearer {token}"}

        with TestClient(app, raise_server_exceptions=False) as client:
            # Workspace-wide query for revenue -> doc1 ranks #1 with distance 0.0, similarity 1.0
            resp = client.post(
                f"/api/v1/workspaces/{ws1_id}/retrieve",
                headers=headers,
                json={"query": "Tell me about revenue", "top_k": 5},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["total_results"] == 2
            assert body["distance_metric"] == "cosine"
            assert body["results"][0]["rank"] == 1
            assert body["results"][0]["chunk_id"] == str(chunk1)
            assert body["results"][0]["distance"] == 0.0
            assert body["results"][0]["similarity_score"] == 1.0
            assert body["results"][0]["metadata"]["source_file"] == "revenue.pdf"
            assert body["results"][0]["metadata"]["page_number"] == 2

            # Document-filtered query -> returns only doc2
            filtered = client.post(
                f"/api/v1/workspaces/{ws1_id}/retrieve",
                headers=headers,
                json={
                    "query": "Tell me about revenue",
                    "document_ids": [str(doc2_id)],
                    "top_k": 5,
                },
            )
            assert filtered.status_code == 200
            assert filtered.json()["total_results"] == 1
            assert filtered.json()["results"][0]["chunk_id"] == str(chunk2)

            # Empty document_ids still restricts to workspace
            assert (
                client.post(
                    f"/api/v1/workspaces/{ws1_id}/retrieve",
                    headers=headers,
                    json={"query": "revenue", "document_ids": [], "top_k": 2},
                ).status_code
                == 200
            )
            _ = doc1_id

    def test_enforces_auth_ownership_eligibility_and_validation(
        self,
        retrieval_env: tuple[FastAPI, sessionmaker[Session], Settings, ChromaClientManager],
    ) -> None:
        app, session_local, _, manager = retrieval_env
        store = ChromaVectorStoreService(manager)

        with session_local() as db:
            u1, ws1, doc1, _ = _seed_user_ws_doc_and_vector(
                db,
                store,
                manager,
                email="owner@example.com",
                ws_name="Owner WS",
                filename="owner.pdf",
                content="Owner content.",
                axis=0,
            )
            u2, ws2, doc_pending, _ = _seed_user_ws_doc_and_vector(
                db,
                store,
                manager,
                email="other@example.com",
                ws_name="Other WS",
                filename="pending.pdf",
                content="Pending content.",
                axis=0,
                sync_status=VectorSyncStatus.PENDING.value,
            )
            u1_id, ws1_id, doc1_id = u1.id, ws1.id, doc1.id
            u2_id, ws2_id, pending_id = u2.id, ws2.id, doc_pending.id

        h1 = {"Authorization": f"Bearer {create_access_token(str(u1_id))}"}
        h2 = {"Authorization": f"Bearer {create_access_token(str(u2_id))}"}

        with TestClient(app, raise_server_exceptions=False) as client:
            # Unauthenticated -> 401
            assert (
                client.post(
                    f"/api/v1/workspaces/{ws1_id}/retrieve",
                    json={"query": "hello"},
                ).status_code
                == 401
            )

            # Cross-user workspace -> 404
            assert (
                client.post(
                    f"/api/v1/workspaces/{ws1_id}/retrieve",
                    headers=h2,
                    json={"query": "hello"},
                ).status_code
                == 404
            )

            # Cross-workspace document ID -> 404
            assert (
                client.post(
                    f"/api/v1/workspaces/{ws2_id}/retrieve",
                    headers=h2,
                    json={"query": "hello", "document_ids": [str(doc1_id)]},
                ).status_code
                == 404
            )

            # Pending (not yet indexed) document -> 409 DOCUMENT_NOT_RETRIEVABLE
            assert (
                client.post(
                    f"/api/v1/workspaces/{ws2_id}/retrieve",
                    headers=h2,
                    json={"query": "hello", "document_ids": [str(pending_id)]},
                ).status_code
                == 409
            )

            # Empty query and out-of-range top_k -> 422
            assert (
                client.post(
                    f"/api/v1/workspaces/{ws1_id}/retrieve",
                    headers=h1,
                    json={"query": "   "},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    f"/api/v1/workspaces/{ws1_id}/retrieve",
                    headers=h1,
                    json={"query": "valid", "top_k": 999},
                ).status_code
                == 422
            )
