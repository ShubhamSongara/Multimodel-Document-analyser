"""Integration, multi-turn, security, source-preview, and lifecycle tests for Phase 9."""

import uuid
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker

from app.api.routes.chats import get_chat_service
from app.chunking.metadata_schemas import ChunkMetadata, ChunkType
from app.core.config import Settings, get_settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import GenerationRateLimitError
from app.core.security import create_access_token
from app.database.base import Base
from app.database.dependencies import get_db
from app.embeddings import EmbeddingConfig, GeminiEmbeddingService
from app.embeddings.schemas import ChunkEmbeddingItem, EmbeddingStatus
from app.generation import (
    GeminiGenerationService,
    LLMGenerationResult,
    RAGAnswerPipeline,
    StructuredClaimDraft,
    StructuredLLMAnswer,
)
from app.main import create_app
from app.models import Chat, Document, DocumentChunk, Message, User, Workspace
from app.retrieval import (
    BM25WorkspaceIndexManager,
    DenseRetrievalService,
    HybridRetrievalService,
    QueryProcessor,
    ReciprocalRankFuser,
    SparseRetrievalService,
)
from app.services.chat_service import ChatService
from app.services.conversation_context_service import ConversationContextService
from app.vector_store import (
    ChromaClientManager,
    ChromaVectorStoreService,
    VectorSyncStatus,
    build_vector_record,
)


def _vec(axis: int, dims: int = 768) -> list[float]:
    v = [0.0] * dims
    v[axis] = 1.0
    return v


@pytest.fixture
def chat_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[
    tuple[
        FastAPI,
        sessionmaker[Session],
        Settings,
        ChromaClientManager,
        BM25WorkspaceIndexManager,
        dict[str, object],
    ]
]:
    db_file = tmp_path / "phase9_test.db"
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

    monkeypatch.setenv("APP_NAME", "Multimodal RAG Phase 9 Test")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DEBUG", "false")
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
    )
    monkeypatch.setenv("JWT_SECRET_KEY", "test-only-jwt-secret-key-at-least-32-chars")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-phase9-key")
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path / "chroma"))
    monkeypatch.setenv("CHAT_RECENT_MESSAGES_LIMIT", "2")
    monkeypatch.setenv("CHAT_SUMMARY_TRIGGER_MESSAGES", "4")

    get_settings.cache_clear()
    settings = get_settings()
    chroma_mgr = ChromaClientManager(settings=settings)
    bm25_mgr = BM25WorkspaceIndexManager(settings=settings)

    class _FakeEmbedModels:
        def embed_content(self, *, model: str, contents: str, config: object) -> object:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=_vec(0))])

    emb_svc = GeminiEmbeddingService(
        settings,
        config=EmbeddingConfig.from_settings(settings),
        client_factory=lambda _k, _t: SimpleNamespace(models=_FakeEmbedModels()),
    )

    llm_state: dict[str, object] = {"prompts": [], "handler": None}
    llm_svc = GeminiGenerationService(settings=settings)

    def _fake_generate(**kwargs):
        prompts = llm_state["prompts"]
        assert isinstance(prompts, list)
        prompts.append(kwargs)
        handler = llm_state["handler"]
        assert callable(handler)
        return handler(**kwargs)

    monkeypatch.setattr(llm_svc, "generate", _fake_generate)

    app = create_app()

    def _override_db() -> Generator[Session]:
        with session_local() as db:
            yield db

    def _override_chat_service() -> Generator[ChatService]:
        with session_local() as db:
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
            rag = RAGAnswerPipeline(
                db,
                hybrid_retrieval=hybrid,
                llm_service=llm_svc,
                settings=settings,
            )
            ctx_svc = ConversationContextService(
                db,
                llm_service=llm_svc,
                settings=settings,
            )
            yield ChatService(
                db,
                rag_pipeline=rag,
                context_service=ctx_svc,
                settings=settings,
            )

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_chat_service] = _override_chat_service

    try:
        yield app, session_local, settings, chroma_mgr, bm25_mgr, llm_state
    finally:
        app.dependency_overrides.clear()
        bm25_mgr.clear()
        engine.dispose()
        get_settings.cache_clear()


def _seed_two_docs(db: Session, chroma_mgr: ChromaClientManager):
    user = User(email="u1@example.com", full_name="U1", hashed_password="x", is_active=True)
    other = User(email="u2@example.com", full_name="U2", hashed_password="x", is_active=True)
    db.add_all([user, other])
    db.flush()

    ws = Workspace(user_id=user.id, name="WS1", description="W1")
    db.add(ws)
    db.flush()

    d_a = Document(
        workspace_id=ws.id,
        user_id=user.id,
        original_filename="alpha_report.pdf",
        stored_filename="a.pdf",
        file_extension=".pdf",
        mime_type="application/pdf",
        file_size_bytes=100,
        storage_path="ws/a.pdf",
        status=DocumentStatus.COMPLETED.value,
        vector_sync_status=VectorSyncStatus.SYNCED.value,
    )
    d_b = Document(
        workspace_id=ws.id,
        user_id=user.id,
        original_filename="beta_specs.md",
        stored_filename="b.md",
        file_extension=".md",
        mime_type="text/markdown",
        file_size_bytes=100,
        storage_path="ws/b.md",
        status=DocumentStatus.COMPLETED.value,
        vector_sync_status=VectorSyncStatus.SYNCED.value,
    )
    db.add_all([d_a, d_b])
    db.flush()

    c_a = DocumentChunk(
        id=uuid.uuid4(),
        document_id=d_a.id,
        workspace_id=ws.id,
        user_id=user.id,
        chunk_index=0,
        content="Alpha revenue reached ₹12,50,000 in 2026 with 98.75% SLA compliance.",
        chunk_metadata={"source_file": "alpha_report.pdf"},
        page_number=2,
        section_heading="Alpha Revenue",
        chunk_type="pdf_page",
        token_count=12,
    )
    c_b = DocumentChunk(
        id=uuid.uuid4(),
        document_id=d_b.id,
        workspace_id=ws.id,
        user_id=user.id,
        chunk_index=0,
        content="Beta runtime uses C++ engine and gemini-embedding-001 vectors.",
        chunk_metadata={"source_file": "beta_specs.md"},
        section_heading="Architecture",
        chunk_type="text",
        token_count=10,
    )
    db.add_all([c_a, c_b])
    db.commit()

    vs = ChromaVectorStoreService(chroma_mgr)
    records = []
    for chunk, doc, ctype in (
        (c_a, d_a, ChunkType.PDF_PAGE),
        (c_b, d_b, ChunkType.TEXT),
    ):
        meta = ChunkMetadata(
            chunk_id=chunk.id,
            document_id=doc.id,
            workspace_id=ws.id,
            user_id=user.id,
            chunk_index=0,
            content=chunk.content,
            source_file=doc.original_filename,
            page_number=chunk.page_number,
            section_heading=chunk.section_heading,
            chunk_type=ctype,
            token_count=10,
        )
        emb = ChunkEmbeddingItem(
            chunk_id=chunk.id,
            document_id=doc.id,
            workspace_id=ws.id,
            user_id=user.id,
            chunk_index=0,
            status=EmbeddingStatus.SUCCESS,
            embedding=_vec(0),
            model_name="gemini-embedding-001",
            task_type="RETRIEVAL_DOCUMENT",
            dimensions=768,
        )
        records.append(build_vector_record(meta, emb, config=chroma_mgr.config))
    vs.upsert_records(records)
    return user, other, ws, d_a, d_b, c_a, c_b


class TestPhase9ConversationalChat:
    """Verify Stage 9.1, 9.2 APIs, and 9.3 multi-turn behavior."""

    def test_multiturn_doc_switching_new_chat_isolation_and_summary(self, chat_env) -> None:
        app, session_local, _settings, chroma_mgr, _bm25, llm_state = chat_env
        with session_local() as db:
            user, _other, ws, d_a, d_b, c_a, c_b = _seed_two_docs(db, chroma_mgr)
            u_id, ws_id, da_id, db_id = user.id, ws.id, d_a.id, d_b.id
            ca_id, cb_id = c_a.id, c_b.id

        def _smart_llm(**kwargs) -> LLMGenerationResult:
            sys_inst = kwargs.get("system_instruction", "")
            prompt = kwargs.get("user_prompt", "")
            if "Rewrite the user's follow-up question" in sys_inst:
                return LLMGenerationResult(
                    text="Alpha revenue 98.75% SLA compliance",
                    model="gemini-3.5-flash-lite",
                )
            if "summarize prior conversation turns" in sys_inst:
                return LLMGenerationResult(
                    text="User asked about Alpha revenue and SLA compliance.",
                    model="gemini-3.5-flash-lite",
                )
            if "Beta runtime" in prompt:
                ans = StructuredLLMAnswer(
                    answer="Beta runtime uses C++ engine and gemini-embedding-001.",
                    claims=[
                        StructuredClaimDraft(
                            claim_text="Beta runtime uses C++ engine and gemini-embedding-001.",
                            evidence_ids=["E1"],
                            supporting_quotes=["Beta runtime uses C++ engine"],
                        )
                    ],
                )
            else:
                ans = StructuredLLMAnswer(
                    answer="Alpha revenue reached ₹12,50,000 with 98.75% SLA compliance.",
                    claims=[
                        StructuredClaimDraft(
                            claim_text="Alpha revenue reached ₹12,50,000 with 98.75% SLA.",
                            evidence_ids=["E1"],
                            supporting_quotes=["Alpha revenue reached ₹12,50,000"],
                        )
                    ],
                )
            return LLMGenerationResult(text=ans.model_dump_json(), model="gemini-3.5-flash-lite")

        llm_state["handler"] = _smart_llm
        headers = {"Authorization": f"Bearer {create_access_token(subject=str(u_id))}"}

        with TestClient(app) as client:
            # Create Chat A scoped to Document A
            r_chat = client.post(
                "/api/v1/chats",
                headers=headers,
                json={"workspace_id": str(ws_id), "document_ids": [str(da_id)]},
            )
            assert r_chat.status_code == 201
            chat_a_id = r_chat.json()["id"]

            # Turn 1 (Document A)
            r1 = client.post(
                f"/api/v1/chats/{chat_a_id}/messages",
                headers=headers,
                json={"content": "What is Alpha revenue and SLA?"},
            )
            assert r1.status_code == 201
            assert r1.json()["assistant_message"]["citations"][0]["chunk_id"] == str(ca_id)

            # Turn 2 follow-up ("Explain the second point") receives conversation_history
            r2 = client.post(
                f"/api/v1/chats/{chat_a_id}/messages",
                headers=headers,
                json={"content": "Explain the second point in more detail"},
            )
            assert r2.status_code == 201
            assert r2.json()["assistant_message"]["citations"][0]["document_id"] == str(da_id)

            # Turn 3 switches document scope to Document B
            r3 = client.post(
                f"/api/v1/chats/{chat_a_id}/messages",
                headers=headers,
                json={
                    "content": "What runtime does Beta use?",
                    "document_ids": [str(db_id)],
                },
            )
            assert r3.status_code == 201
            assert r3.json()["assistant_message"]["citations"][0]["chunk_id"] == str(cb_id)
            assert r3.json()["chat"]["summary"] is not None  # summary triggered (>4 msgs)

            # Create Chat B and verify isolation (no Chat A summary/messages)
            r_chat_b = client.post(
                "/api/v1/chats",
                headers=headers,
                json={"workspace_id": str(ws_id)},
            )
            assert r_chat_b.status_code == 201
            assert r_chat_b.json()["summary"] is None
            r_msgs_b = client.get(
                f"/api/v1/chats/{r_chat_b.json()['id']}/messages",
                headers=headers,
            )
            assert r_msgs_b.status_code == 200
            assert r_msgs_b.json()["total"] == 0

            # Preview cited chunk
            r_prev = client.get(
                f"/api/v1/documents/{da_id}/preview",
                headers=headers,
                params={"chunk_id": str(ca_id)},
            )
            assert r_prev.status_code == 200
            assert r_prev.json()["page_number"] == 2
            assert "Alpha revenue reached" in r_prev.json()["content"]

    def test_security_failures_and_deletion_isolation(self, chat_env) -> None:
        app, session_local, _settings, chroma_mgr, _bm25, llm_state = chat_env
        with session_local() as db:
            user, other, ws, d_a, _d_b, c_a, _c_b = _seed_two_docs(db, chroma_mgr)
            u_id, o_id, ws_id, da_id, ca_id = user.id, other.id, ws.id, d_a.id, c_a.id

        u_headers = {"Authorization": f"Bearer {create_access_token(subject=str(u_id))}"}
        o_headers = {"Authorization": f"Bearer {create_access_token(subject=str(o_id))}"}

        with TestClient(app) as client:
            r_chat = client.post(
                "/api/v1/chats",
                headers=u_headers,
                json={"workspace_id": str(ws_id)},
            )
            chat_id = r_chat.json()["id"]

            # Cross-user access rejected (404) & unauthenticated rejected (401)
            assert client.get(f"/api/v1/chats/{chat_id}").status_code == 401
            assert client.get(f"/api/v1/chats/{chat_id}", headers=o_headers).status_code == 404
            assert (
                client.delete(f"/api/v1/chats/{chat_id}", headers=o_headers).status_code == 404
            )
            assert (
                client.get(
                    f"/api/v1/documents/{da_id}/preview",
                    headers=o_headers,
                    params={"chunk_id": str(ca_id)},
                ).status_code
                == 404
            )

            # Gemini failure preserves user message without fake assistant message
            def _fail_429(**_kwargs):
                raise GenerationRateLimitError("429 quota")

            llm_state["handler"] = _fail_429
            r_fail = client.post(
                f"/api/v1/chats/{chat_id}/messages",
                headers=u_headers,
                json={"content": "What is Alpha revenue?"},
            )
            assert r_fail.status_code == 429

            r_hist = client.get(f"/api/v1/chats/{chat_id}/messages", headers=u_headers)
            assert r_hist.status_code == 200
            assert r_hist.json()["total"] == 1
            assert r_hist.json()["items"][0]["role"] == "user"

            # Deleting chat does NOT delete workspace documents
            assert client.delete(f"/api/v1/chats/{chat_id}", headers=u_headers).status_code == 204
            assert client.get(f"/api/v1/chats/{chat_id}", headers=u_headers).status_code == 404

        with session_local() as db:
            assert db.scalar(select(Document).where(Document.id == da_id)) is not None
            assert db.scalars(select(Chat).where(Chat.id == uuid.UUID(chat_id))).all() == []
            assert db.scalars(select(Message)).all() == []
