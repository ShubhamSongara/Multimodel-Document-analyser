"""Integration, security, and evaluation tests for Stages 7.3, 7.4, and 7.5."""

import uuid
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.api.routes.retrieval import get_hybrid_retrieval_service
from app.chunking.metadata_schemas import ChunkMetadata, ChunkType
from app.core.config import Settings, get_settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import VectorStoreError
from app.core.security import create_access_token
from app.database.base import Base
from app.database.dependencies import get_db
from app.embeddings import EmbeddingConfig, GeminiEmbeddingService
from app.embeddings.schemas import ChunkEmbeddingItem, EmbeddingStatus
from app.main import create_app
from app.models import Document, DocumentChunk, User, Workspace
from app.retrieval import (
    BM25WorkspaceIndexManager,
    DenseRetrievalService,
    HybridRetrievalService,
    QueryProcessor,
    ReciprocalRankFuser,
    SparseRetrievalService,
)
from app.retrieval.evaluation import (
    RetrievalEvaluationRunner,
    build_default_evaluation_fixture,
    format_evaluation_markdown,
)
from app.vector_store import (
    ChromaClientManager,
    ChromaVectorStoreService,
    VectorSyncStatus,
    build_vector_record,
)


def _topic_embedding(text: str, dims: int = 768) -> list[float]:
    """Deterministic semantic topic vector for controlled dense/hybrid tests."""
    lowered = text.lower()
    vec = [0.0] * dims
    if any(w in lowered for w in ("revenue", "annual", "enterprise", "compliance", "automation")):
        vec[0] += 1.0
    if any(w in lowered for w in ("invoice", "aarav", "deshmukh", "settled", "infrastructure")):
        vec[1] += 1.0
    if any(w in lowered for w in ("embedding", "vector", "768", "retrieval_query")):
        vec[2] += 1.0
    if any(w in lowered for w in ("c++", "fastapi", "postgresql", "chromadb", "multimodal")):
        vec[3] += 1.0
    if any(w in lowered for w in ("sku", "pricing", "uptime", "ocr")):
        vec[4] += 1.0
    if sum(vec) == 0.0:
        vec[10] = 1.0
    norm = sum(x * x for x in vec) ** 0.5
    return [x / norm for x in vec]


@pytest.fixture
def hybrid_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[
    tuple[
        FastAPI,
        sessionmaker[Session],
        Settings,
        ChromaClientManager,
        BM25WorkspaceIndexManager,
        GeminiEmbeddingService,
    ]
]:
    """Isolated SQLite DB, temp ChromaDB, BM25 manager, and FastAPI app."""
    db_file = tmp_path / "hybrid_test.db"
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

    monkeypatch.setenv("APP_NAME", "Multimodal RAG Hybrid Test")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DEBUG", "false")
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
    )
    monkeypatch.setenv("JWT_SECRET_KEY", "test-only-jwt-secret-key-at-least-32-chars")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-hybrid-key")
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path / "chroma"))
    monkeypatch.setenv("RRF_K", "60")

    get_settings.cache_clear()
    settings = get_settings()
    chroma_manager = ChromaClientManager(settings=settings)
    bm25_manager = BM25WorkspaceIndexManager(settings=settings)

    class _FakeModels:
        def embed_content(self, *, model: str, contents: str, config: object) -> object:
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=_topic_embedding(contents))]
            )

    embedding_service = GeminiEmbeddingService(
        settings,
        config=EmbeddingConfig.from_settings(settings),
        client_factory=lambda _k, _t: SimpleNamespace(models=_FakeModels()),
    )

    app = create_app()

    def _override_db() -> Generator[Session]:
        with session_local() as db:
            yield db

    def _override_hybrid() -> Generator[HybridRetrievalService]:
        with session_local() as db:
            dense = DenseRetrievalService(
                db,
                embedding_service=embedding_service,
                vector_store=ChromaVectorStoreService(chroma_manager),
                settings=settings,
            )
            sparse = SparseRetrievalService(
                db,
                index_manager=bm25_manager,
                settings=settings,
            )
            yield HybridRetrievalService(
                db,
                dense_service=dense,
                sparse_service=sparse,
                rrf=ReciprocalRankFuser(k=settings.RRF_K),
                query_processor=QueryProcessor(settings=settings),
                settings=settings,
            )

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_hybrid_retrieval_service] = _override_hybrid

    try:
        yield app, session_local, settings, chroma_manager, bm25_manager, embedding_service
    finally:
        app.dependency_overrides.clear()
        bm25_manager.clear()
        engine.dispose()
        get_settings.cache_clear()


def _seed_corpus(
    db: Session,
    chroma_manager: ChromaClientManager,
) -> tuple[User, uuid.UUID, list[uuid.UUID], list[uuid.UUID]]:
    fixture = build_default_evaluation_fixture()
    user = User(
        email="eval@example.com",
        full_name="Eval User",
        hashed_password="hashed-password",
        is_active=True,
    )
    db.add(user)
    db.flush()

    ws = Workspace(
        id=fixture.workspace_id,
        user_id=user.id,
        name="Evaluation WS",
        description="Grounded evaluation corpus",
    )
    db.add(ws)
    db.flush()

    docs_by_id: dict[uuid.UUID, Document] = {}
    for chunk in fixture.chunks:
        if chunk.document_id not in docs_by_id:
            doc = Document(
                id=chunk.document_id,
                workspace_id=ws.id,
                user_id=user.id,
                original_filename=chunk.source_file,
                stored_filename=f"{chunk.document_id}.bin",
                file_extension=".pdf",
                mime_type="application/pdf",
                file_size_bytes=1024,
                storage_path=f"workspaces/{ws.id}/{chunk.source_file}",
                status=DocumentStatus.COMPLETED.value,
                vector_sync_status=VectorSyncStatus.SYNCED.value,
            )
            db.add(doc)
            docs_by_id[chunk.document_id] = doc
    db.flush()

    vs = ChromaVectorStoreService(chroma_manager)
    records = []
    for chunk in fixture.chunks:
        orm_chunk = DocumentChunk(
            id=chunk.chunk_id,
            document_id=chunk.document_id,
            workspace_id=ws.id,
            user_id=user.id,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            chunk_metadata={"source_file": chunk.source_file},
            page_number=chunk.page_number,
            sheet_name=chunk.sheet_name,
            row_start=chunk.row_start,
            row_end=chunk.row_end,
            section_heading=chunk.section_heading,
            chunk_type=chunk.chunk_type,
            token_count=len(chunk.content.split()),
        )
        db.add(orm_chunk)

        meta = ChunkMetadata(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            workspace_id=ws.id,
            user_id=user.id,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            source_file=chunk.source_file,
            page_number=chunk.page_number,
            sheet_name=chunk.sheet_name,
            row_start=chunk.row_start,
            row_end=chunk.row_end,
            section_heading=chunk.section_heading,
            chunk_type=ChunkType(chunk.chunk_type),
            token_count=len(chunk.content.split()),
        )
        emb = ChunkEmbeddingItem(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            workspace_id=ws.id,
            user_id=user.id,
            chunk_index=chunk.chunk_index,
            status=EmbeddingStatus.SUCCESS,
            embedding=_topic_embedding(chunk.content),
            model_name="gemini-embedding-001",
            task_type="RETRIEVAL_DOCUMENT",
            dimensions=768,
        )
        records.append(build_vector_record(meta, emb, config=chroma_manager.config))

    db.commit()
    vs.upsert_records(records)
    return user, ws.id, fixture.document_ids, [c.chunk_id for c in fixture.chunks]


class TestHybridRetrievalAndEvaluation:
    """Verify Stage 7.3 Hybrid, Stage 7.4 RRF, Stage 7.5 Evaluation, and security."""

    def test_hybrid_api_deduplication_filtering_security_and_failures(
        self,
        hybrid_env,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        app, session_local, settings, chroma_mgr, bm25_mgr, emb_svc = hybrid_env
        with session_local() as db:
            user, ws_id, doc_ids, _chunk_ids = _seed_corpus(db, chroma_mgr)
            other_user = User(
                email="other@example.com",
                full_name="Other",
                hashed_password="hashed-password",
                is_active=True,
            )
            db.add(other_user)
            db.flush()
            other_ws = Workspace(user_id=other_user.id, name="Other WS", description="Other")
            db.add(other_ws)
            db.commit()
            user_id, other_user_id, other_ws_id = user.id, other_user.id, other_ws.id

        headers = {"Authorization": f"Bearer {create_access_token(subject=str(user_id))}"}
        other_headers = {
            "Authorization": f"Bearer {create_access_token(subject=str(other_user_id))}"
        }

        with TestClient(app) as client:
            # 1. Hybrid search combines dense + sparse and deduplicates by chunk_id
            resp = client.post(
                f"/api/v1/workspaces/{ws_id}/retrieve/hybrid",
                headers=headers,
                json={"query": "INV-2026-0045 ₹12,50,000", "top_k": 3},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["rrf_k"] == 60
            assert body["reranker_enabled"] is False
            assert body["is_partial"] is False
            assert set(body["completed_branches"]) == {"dense", "sparse"}
            assert body["failed_branches"] == []
            returned_ids = [r["chunk_id"] for r in body["results"]]
            assert len(returned_ids) == len(set(returned_ids))
            assert "77000000-0000-0000-0000-000000001002" in returned_ids

            # 2. Document filter restricts both branches to doc_sheet
            resp_doc = client.post(
                f"/api/v1/workspaces/{ws_id}/retrieve/hybrid",
                headers=headers,
                json={
                    "query": "₹12,50,000",
                    "document_ids": [str(doc_ids[2])],
                    "top_k": 5,
                },
            )
            assert resp_doc.status_code == 200
            assert len(resp_doc.json()["results"]) == 1
            assert resp_doc.json()["results"][0]["document_id"] == str(doc_ids[2])

            # 3. Security: other_user cannot access user's workspace (404)
            assert (
                client.post(
                    f"/api/v1/workspaces/{ws_id}/retrieve/hybrid",
                    headers=other_headers,
                    json={"query": "INV-2026-0045"},
                ).status_code
                == 404
            )
            # User cannot pass document from workspace into other_ws (404)
            assert (
                client.post(
                    f"/api/v1/workspaces/{other_ws_id}/retrieve/hybrid",
                    headers=other_headers,
                    json={"query": "INV-2026-0045", "document_ids": [str(doc_ids[0])]},
                ).status_code
                == 404
            )

            # 4. Branch failure policy: strict default fails; allow_partial=True degrades safely
            def _fail_chroma(*_args, **_kwargs):
                raise VectorStoreError("Chroma unavailable")

            monkeypatch.setattr(ChromaVectorStoreService, "query_similar", _fail_chroma)

            r_strict = client.post(
                f"/api/v1/workspaces/{ws_id}/retrieve/hybrid",
                headers=headers,
                json={"query": "INV-2026-0045", "allow_partial": False},
            )
            assert r_strict.status_code == 500

            r_partial = client.post(
                f"/api/v1/workspaces/{ws_id}/retrieve/hybrid",
                headers=headers,
                json={"query": "INV-2026-0045", "allow_partial": True},
            )
            assert r_partial.status_code == 200
            p_body = r_partial.json()
            assert p_body["is_partial"] is True
            assert p_body["completed_branches"] == ["sparse"]
            assert p_body["failed_branches"] == ["dense"]
            assert len(p_body["warnings"]) == 1
            assert p_body["results"][0]["chunk_id"] == "77000000-0000-0000-0000-000000001002"

    def test_stage_7_5_reproducible_evaluation_runner(
        self,
        hybrid_env,
    ) -> None:
        _app, session_local, settings, chroma_mgr, bm25_mgr, emb_svc = hybrid_env
        fixture = build_default_evaluation_fixture()

        with session_local() as db:
            user, _ws_id, _doc_ids, _chunk_ids = _seed_corpus(db, chroma_mgr)
            dense = DenseRetrievalService(
                db,
                embedding_service=emb_svc,
                vector_store=ChromaVectorStoreService(chroma_mgr),
                settings=settings,
            )
            sparse = SparseRetrievalService(
                db,
                index_manager=bm25_mgr,
                settings=settings,
            )
            hybrid = HybridRetrievalService(
                db,
                dense_service=dense,
                sparse_service=sparse,
                rrf=ReciprocalRankFuser(k=settings.RRF_K),
                query_processor=QueryProcessor(settings=settings),
                settings=settings,
            )
            runner = RetrievalEvaluationRunner(
                dense_service=dense,
                sparse_service=sparse,
                hybrid_service=hybrid,
            )
            report = runner.evaluate(
                user_id=user.id,
                dataset=fixture.dataset,
                k_values=[1, 3, 5],
                retrieval_config={"rrf_k": settings.RRF_K, "bm25_k1": settings.BM25_K1},
            )

        assert report.dataset_version == "1.0.0"
        assert report.total_queries == 9
        assert report.failed_or_skipped_queries == []
        assert len(report.method_aggregates) == 3

        by_method = {m.method: m for m in report.method_aggregates}
        assert set(by_method) == {"dense", "bm25", "hybrid_rrf"}
        # Hybrid+RRF must achieve strong MRR across the mixed natural-language + exact-ID queries
        assert by_method["hybrid_rrf"].mrr > 0.7
        assert by_method["bm25"].mrr > 0.6

        md = format_evaluation_markdown(report, k=5)
        assert "| hybrid_rrf |" in md
        assert "| bm25 |" in md
        assert "| dense |" in md
