"""Integration, citation, verification, security, and chat tests for Phase 8."""

import json
import uuid
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker

from app.api.routes.rag import get_rag_pipeline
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
    AnswerStatus,
    ClaimVerificationStatus,
    GeminiGenerationService,
    LLMGenerationResult,
    LLMTokenUsage,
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
def phase8_env(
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
    """Isolated SQLite DB, temp ChromaDB, BM25 manager, and FastAPI app."""
    db_file = tmp_path / "phase8_test.db"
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

    monkeypatch.setenv("APP_NAME", "Multimodal RAG Phase 8 Test")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DEBUG", "false")
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
    )
    monkeypatch.setenv("JWT_SECRET_KEY", "test-only-jwt-secret-key-at-least-32-chars")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-phase8-key")
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path / "chroma"))
    monkeypatch.setenv("GEMINI_GENERATION_MODEL", "gemini-2.5-flash")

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

    llm_state: dict[str, object] = {
        "calls": 0,
        "handler": None,
    }

    llm_svc = GeminiGenerationService(settings=settings)

    def _fake_generate(**kwargs):
        llm_state["calls"] = int(llm_state["calls"]) + 1
        handler = llm_state["handler"]
        assert callable(handler)
        return handler(**kwargs)

    monkeypatch.setattr(llm_svc, "generate", _fake_generate)

    app = create_app()

    def _override_db() -> Generator[Session]:
        with session_local() as db:
            yield db

    def _override_pipeline() -> Generator[RAGAnswerPipeline]:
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
            yield RAGAnswerPipeline(
                db,
                hybrid_retrieval=hybrid,
                llm_service=llm_svc,
                settings=settings,
            )

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_rag_pipeline] = _override_pipeline

    try:
        yield app, session_local, settings, chroma_mgr, bm25_mgr, llm_state
    finally:
        app.dependency_overrides.clear()
        bm25_mgr.clear()
        engine.dispose()
        get_settings.cache_clear()


def _seed_multimodal_workspace(
    db: Session,
    chroma_mgr: ChromaClientManager,
) -> tuple[User, Workspace, dict[str, Document], dict[str, DocumentChunk]]:
    user = User(
        email="rag8@example.com",
        full_name="RAG Tester",
        hashed_password="hashed-password",
        is_active=True,
    )
    db.add(user)
    db.flush()

    ws = Workspace(user_id=user.id, name="Phase 8 WS", description="Multimodal WS")
    db.add(ws)
    db.flush()

    doc_pdf = Document(
        workspace_id=ws.id,
        user_id=user.id,
        original_filename="q4_report.pdf",
        stored_filename="q4.pdf",
        file_extension=".pdf",
        mime_type="application/pdf",
        file_size_bytes=1024,
        storage_path="ws/q4.pdf",
        status=DocumentStatus.COMPLETED.value,
        vector_sync_status=VectorSyncStatus.SYNCED.value,
    )
    doc_xlsx = Document(
        workspace_id=ws.id,
        user_id=user.id,
        original_filename="budget_2026.xlsx",
        stored_filename="budget.xlsx",
        file_extension=".xlsx",
        mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        file_size_bytes=1024,
        storage_path="ws/budget.xlsx",
        status=DocumentStatus.COMPLETED.value,
        vector_sync_status=VectorSyncStatus.SYNCED.value,
    )
    db.add_all([doc_pdf, doc_xlsx])
    db.flush()

    c_pdf = DocumentChunk(
        id=uuid.uuid4(),
        document_id=doc_pdf.id,
        workspace_id=ws.id,
        user_id=user.id,
        chunk_index=0,
        content="Annual revenue reached ₹12,50,000 in FY2026 with 98.75% SLA compliance.",
        chunk_metadata={"source_file": "q4_report.pdf"},
        page_number=4,
        section_heading="Revenue Summary",
        chunk_type="pdf_page",
        token_count=12,
    )
    c_xlsx = DocumentChunk(
        id=uuid.uuid4(),
        document_id=doc_xlsx.id,
        workspace_id=ws.id,
        user_id=user.id,
        chunk_index=0,
        content="Annual revenue was reported as ₹14,00,000 in Q4 ledger adjustment.",
        chunk_metadata={"source_file": "budget_2026.xlsx"},
        sheet_name="Summary",
        row_start=2,
        row_end=10,
        section_heading="Summary",
        chunk_type="excel_sheet",
        token_count=11,
    )
    db.add_all([c_pdf, c_xlsx])
    db.commit()

    vs = ChromaVectorStoreService(chroma_mgr)
    records = []
    for chunk, doc, ctype in (
        (c_pdf, doc_pdf, ChunkType.PDF_PAGE),
        (c_xlsx, doc_xlsx, ChunkType.EXCEL_SHEET),
    ):
        meta = ChunkMetadata(
            chunk_id=chunk.id,
            document_id=doc.id,
            workspace_id=ws.id,
            user_id=user.id,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            source_file=doc.original_filename,
            page_number=chunk.page_number,
            sheet_name=chunk.sheet_name,
            row_start=chunk.row_start,
            row_end=chunk.row_end,
            section_heading=chunk.section_heading,
            chunk_type=ctype,
            token_count=chunk.token_count or 10,
        )
        emb = ChunkEmbeddingItem(
            chunk_id=chunk.id,
            document_id=doc.id,
            workspace_id=ws.id,
            user_id=user.id,
            chunk_index=chunk.chunk_index,
            status=EmbeddingStatus.SUCCESS,
            embedding=_vec(0),
            model_name="gemini-embedding-001",
            task_type="RETRIEVAL_DOCUMENT",
            dimensions=768,
        )
        records.append(build_vector_record(meta, emb, config=chroma_mgr.config))
    vs.upsert_records(records)

    return user, ws, {"pdf": doc_pdf, "xlsx": doc_xlsx}, {"pdf": c_pdf, "xlsx": c_xlsx}


class TestPhase8RAGPipeline:
    """Verify full Phase 8 pipeline, citations, verification, chat persistence, and security."""

    def test_grounded_answer_pdf_and_excel_citations_and_chat_persistence(
        self, phase8_env
    ) -> None:
        app, session_local, _settings, chroma_mgr, _bm25, llm_state = phase8_env
        with session_local() as db:
            user, ws, docs, chunks = _seed_multimodal_workspace(db, chroma_mgr)
            user_id, ws_id = user.id, ws.id
            pdf_doc_id, xlsx_doc_id = docs["pdf"].id, docs["xlsx"].id
            pdf_chunk_id, xlsx_chunk_id = chunks["pdf"].id, chunks["xlsx"].id

        def _respond(**_kwargs) -> LLMGenerationResult:
            payload = StructuredLLMAnswer(
                answer=(
                    "The Q4 report states annual revenue reached ₹12,50,000, while the "
                    "budget spreadsheet lists ₹14,00,000."
                ),
                conflict_detected=True,
                claims=[
                    StructuredClaimDraft(
                        claim_text="Annual revenue reached ₹12,50,000 with 98.75% SLA compliance.",
                        evidence_ids=["E1"],
                        supporting_quotes=["Annual revenue reached ₹12,50,000"],
                    ),
                    StructuredClaimDraft(
                        claim_text="Budget spreadsheet lists annual revenue as ₹14,00,000.",
                        evidence_ids=["E2"],
                        supporting_quotes=["Annual revenue was reported as ₹14,00,000"],
                    ),
                ],
            )
            return LLMGenerationResult(
                text=payload.model_dump_json(),
                model="gemini-2.5-flash",
                finish_reason="STOP",
                token_usage=LLMTokenUsage(prompt_tokens=100, output_tokens=50, total_tokens=150),
            )

        llm_state["handler"] = _respond
        headers = {"Authorization": f"Bearer {create_access_token(subject=str(user_id))}"}

        with TestClient(app) as client:
            resp = client.post(
                f"/api/v1/workspaces/{ws_id}/rag/answer",
                headers=headers,
                json={"question": "What is the annual revenue?", "persist_to_chat": True},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["answer_status"] == AnswerStatus.CONFLICTING_EVIDENCE.value
            assert body["verification_status"] == AnswerStatus.CONFLICTING_EVIDENCE.value
            assert len(body["citations"]) == 2
            assert body["chat_id"] is not None
            assert body["message_id"] is not None

            by_doc = {c["document_id"]: c for c in body["citations"]}
            assert by_doc[str(pdf_doc_id)]["chunk_id"] == str(pdf_chunk_id)
            assert by_doc[str(pdf_doc_id)]["page_number"] == 4
            assert by_doc[str(xlsx_doc_id)]["chunk_id"] == str(xlsx_chunk_id)
            assert by_doc[str(xlsx_doc_id)]["sheet_name"] == "Summary"
            assert by_doc[str(xlsx_doc_id)]["row_start"] == 2
            assert by_doc[str(xlsx_doc_id)]["row_end"] == 10

        with session_local() as db:
            chats = db.scalars(select(Chat).where(Chat.workspace_id == ws_id)).all()
            msgs = db.scalars(select(Message).order_by(Message.created_at.asc())).all()
            assert len(chats) == 1
            assert len(msgs) == 2
            assert msgs[0].role == "user"
            assert msgs[1].role == "assistant"
            assert msgs[1].message_metadata is not None
            assert len(msgs[1].message_metadata["citations"]) == 2

    def test_unsupported_claims_fabricated_citations_and_failed_generation(
        self, phase8_env
    ) -> None:
        app, session_local, _settings, chroma_mgr, _bm25, llm_state = phase8_env
        with session_local() as db:
            user, ws, _docs, _chunks = _seed_multimodal_workspace(db, chroma_mgr)
            user_id, ws_id = user.id, ws.id

        def _hallucinating(**_kwargs) -> LLMGenerationResult:
            payload = StructuredLLMAnswer(
                answer="Revenue was ₹12,50,000 and CEO bonus was ₹50,00,000.",
                claims=[
                    StructuredClaimDraft(
                        claim_text="Annual revenue reached ₹12,50,000.",
                        evidence_ids=["E1"],
                        supporting_quotes=["Annual revenue reached ₹12,50,000"],
                    ),
                    StructuredClaimDraft(
                        claim_text="CEO bonus was ₹50,00,000.",
                        evidence_ids=["E99"],  # fabricated evidence ID
                        supporting_quotes=["CEO bonus ₹50,00,000"],
                    ),
                ],
            )
            return LLMGenerationResult(
                text=payload.model_dump_json(),
                model="gemini-2.5-flash",
            )

        llm_state["handler"] = _hallucinating
        headers = {"Authorization": f"Bearer {create_access_token(subject=str(user_id))}"}

        with TestClient(app) as client:
            resp = client.post(
                f"/api/v1/workspaces/{ws_id}/rag/answer",
                headers=headers,
                json={"question": "What was revenue and CEO bonus?"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["answer_status"] == AnswerStatus.PARTIALLY_SUPPORTED.value
            assert "CEO bonus" not in body["answer"]
            assert len(body["citations"]) == 1
            assert body["claim_verification"][1]["verification_status"] == (
                ClaimVerificationStatus.UNSUPPORTED.value
            )

            # Failed Gemini call must NOT persist chat messages
            def _fail_429(**_kwargs):
                raise GenerationRateLimitError("429 quota")

            llm_state["handler"] = _fail_429
            r_err = client.post(
                f"/api/v1/workspaces/{ws_id}/rag/answer",
                headers=headers,
                json={"question": "What was revenue?", "persist_to_chat": True},
            )
            assert r_err.status_code == 429

        with session_local() as db:
            assert db.scalars(select(Message)).all() == []

    def test_empty_retrieval_skips_gemini_and_security_isolation(
        self, phase8_env
    ) -> None:
        app, session_local, _settings, chroma_mgr, _bm25, llm_state = phase8_env
        with session_local() as db:
            user, ws, _docs, _chunks = _seed_multimodal_workspace(db, chroma_mgr)
            other = User(
                email="other8@example.com",
                full_name="Other",
                hashed_password="x",
                is_active=True,
            )
            db.add(other)
            db.commit()
            user_id, ws_id, other_id = user.id, ws.id, other.id

        # Create empty workspace for user to test 0-retrieval short-circuit
        with session_local() as db:
            empty_ws = Workspace(user_id=user_id, name="Empty WS", description="Empty")
            db.add(empty_ws)
            db.commit()
            empty_ws_id = empty_ws.id

        headers = {"Authorization": f"Bearer {create_access_token(subject=str(user_id))}"}
        other_headers = {"Authorization": f"Bearer {create_access_token(subject=str(other_id))}"}

        with TestClient(app) as client:
            r_empty = client.post(
                f"/api/v1/workspaces/{empty_ws_id}/rag/answer",
                headers=headers,
                json={"question": "What is revenue?"},
            )
            assert r_empty.status_code == 200
            assert r_empty.json()["answer_status"] == AnswerStatus.INSUFFICIENT_EVIDENCE.value
            assert r_empty.json()["citations"] == []
            assert llm_state["calls"] == 0

            # Security: 401 unauthenticated, 404 cross-user workspace
            assert (
                client.post(
                    f"/api/v1/workspaces/{ws_id}/rag/answer",
                    json={"question": "What is revenue?"},
                ).status_code
                == 401
            )
            assert (
                client.post(
                    f"/api/v1/workspaces/{ws_id}/rag/answer",
                    headers=other_headers,
                    json={"question": "What is revenue?"},
                ).status_code
                == 404
            )
            assert isinstance(json.dumps({}), str)
