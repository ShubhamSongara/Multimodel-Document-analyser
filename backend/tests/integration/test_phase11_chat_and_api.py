"""Integration tests for Phase 11 AnalyticalService + ChatService + RAG + Security."""

import json
import uuid
from pathlib import Path

import pytest
from openpyxl import Workbook
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.analytics import AnalyticalService, QueryRouteType, SpreadsheetDataLoader
from app.core.config import get_settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import ResourceNotFoundError
from app.database.base import Base
from app.generation.llm_service import GeminiGenerationService
from app.generation.pipeline import RAGAnswerPipeline
from app.generation.schemas import (
    AnswerStatus,
    CitationItem,
    LLMGenerationResult,
    LLMTokenUsage,
    RAGAnswerResponse,
)
from app.models import Chat, Document, User, Workspace
from app.services.chat_service import ChatService
from app.services.conversation_context_service import ConversationContextService
from app.services.storage_service import StorageService


@pytest.fixture
def phase11_integration_env(tmp_path: Path):
    db_file = tmp_path / "p11_int.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _rec) -> None:
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    settings = get_settings().model_copy(update={"STORAGE_ROOT": tmp_path / "storage"})
    storage = StorageService(settings=settings)
    (tmp_path / "storage" / "documents").mkdir(parents=True, exist_ok=True)
    try:
        yield SessionLocal, settings, storage, tmp_path
    finally:
        Base.metadata.drop_all(engine)
        engine.dispose()


def test_phase11_chat_analytical_mixed_document_and_security(phase11_integration_env) -> None:
    SessionLocal, settings, storage, tmp_path = phase11_integration_env

    xlsx_path = tmp_path / "regional_sales.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["Region", "Revenue"])
    ws.append(["West", 52000])
    ws.append(["West", 48000])
    ws.append(["East", 75000])
    wb.save(xlsx_path)

    with SessionLocal() as db:
        owner = User(
            id=uuid.uuid4(),
            email="p11owner@example.com",
            full_name="Owner",
            hashed_password="h",
            is_active=True,
        )
        other = User(
            id=uuid.uuid4(),
            email="p11other@example.com",
            full_name="Other",
            hashed_password="h",
            is_active=True,
        )
        db.add_all([owner, other])
        db.flush()

        workspace = Workspace(id=uuid.uuid4(), user_id=owner.id, name="P11 WS")
        db.add(workspace)
        db.flush()

        stored_xlsx = storage.store_staged_file(xlsx_path, ".xlsx")
        xlsx_doc = Document(
            id=uuid.uuid4(),
            workspace_id=workspace.id,
            user_id=owner.id,
            original_filename="regional_sales.xlsx",
            stored_filename=stored_xlsx.stored_filename,
            file_extension=".xlsx",
            mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            file_size_bytes=1024,
            storage_path=stored_xlsx.storage_key,
            status=DocumentStatus.COMPLETED,
        )
        pdf_doc = Document(
            id=uuid.uuid4(),
            workspace_id=workspace.id,
            user_id=owner.id,
            original_filename="annual_report.pdf",
            stored_filename=f"{uuid.uuid4().hex}.pdf",
            file_extension=".pdf",
            mime_type="application/pdf",
            file_size_bytes=1024,
            storage_path="documents/fake.pdf",
            status=DocumentStatus.COMPLETED,
        )
        db.add_all([xlsx_doc, pdf_doc])
        db.flush()

        chat = Chat(id=uuid.uuid4(), workspace_id=workspace.id, user_id=owner.id, title="P11 Chat")
        db.add(chat)
        db.commit()

        class _StubRAG(RAGAnswerPipeline):
            def __init__(self) -> None:
                pass

            def answer_question(self, **kwargs) -> RAGAnswerResponse:
                return RAGAnswerResponse(
                    workspace_id=workspace.id,
                    question=kwargs["question"],
                    answer="The annual report notes East outperformed expectations.",
                    answer_status=AnswerStatus.SUPPORTED,
                    verification_status=AnswerStatus.SUPPORTED,
                    citations=[
                        CitationItem(
                            citation_id="C1",
                            evidence_id="E1",
                            chunk_id=uuid.uuid4(),
                            document_id=pdf_doc.id,
                            document_name="annual_report.pdf",
                            source_file="annual_report.pdf",
                            page_number=2,
                            chunk_type="pdf_page",
                            supporting_quote="East outperformed expectations.",
                            is_excerpt=False,
                        )
                    ],
                )

        ana_service = AnalyticalService(
            db,
            loader=SpreadsheetDataLoader(db, storage_service=storage, settings=settings),
            settings=settings,
        )
        chat_service = ChatService(
            db,
            rag_pipeline=_StubRAG(),
            context_service=ConversationContextService(db, settings=settings),
            analytical_service=ana_service,
            settings=settings,
        )

        # 1. Pure analytical question via ChatService
        r1 = chat_service.send_message(
            user_id=owner.id,
            chat_id=chat.id,
            content="What is the average revenue for West in regional_sales.xlsx?",
        )
        assert r1.assistant_message.answer_status == AnswerStatus.SUPPORTED
        assert (
            r1.assistant_message.metadata["analytics_route"]
            == QueryRouteType.DATA_ANALYSIS_QUERY.value
        )
        assert r1.assistant_message.metadata["analytics"]["rows"][0]["mean_Revenue"] == 50000.0
        assert r1.assistant_message.metadata["analytics"]["source_references"]["row_numbers"] == [
            2,
            3,
        ]

        # 2. Mixed question (analytics + RAG)
        r2 = chat_service.send_message(
            user_id=owner.id,
            chat_id=chat.id,
            content=(
                "Compare total revenue by region in regional_sales.xlsx "
                "with the annual report."
            ),
        )
        assert r2.assistant_message.metadata["analytics_route"] == QueryRouteType.MIXED_QUERY.value
        assert "annual report" in r2.assistant_message.content.lower()
        assert len(r2.assistant_message.citations) == 1
        assert "chart_spec" in r2.assistant_message.metadata

        # 3. Normal document question -> DOCUMENT_QUERY
        r3 = chat_service.send_message(
            user_id=owner.id,
            chat_id=chat.id,
            content="What does the annual report say about East?",
        )
        assert (
            r3.assistant_message.metadata["analytics_route"] == QueryRouteType.DOCUMENT_QUERY.value
        )

        # 4. Cross-user isolation
        with pytest.raises(ResourceNotFoundError):
            ana_service.run_query(
                user_id=other.id,
                workspace_id=workspace.id,
                question="What is total revenue?",
                document_id=xlsx_doc.id,
            )

    # Suppress unused-import lint on json/LLMGenerationResult if not needed
    assert (
        json is not None
        and GeminiGenerationService is not None
        and LLMGenerationResult is not None
        and LLMTokenUsage is not None
    )
