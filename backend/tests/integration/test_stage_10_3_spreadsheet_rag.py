"""Integration tests: Stage 10.3 XLSX/CSV -> Phase 5 -> Phase 6 -> Phase 7 sheet retrieval."""

import uuid
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest
from openpyxl import Workbook
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.chunking.metadata_service import ChunkMetadataGenerator
from app.chunking.processor import DocumentChunker
from app.cleaning.service import DocumentCleaner
from app.core.config import Settings, get_settings
from app.core.document_status import DocumentStatus
from app.database.base import Base
from app.embeddings import EmbeddingConfig, GeminiEmbeddingService
from app.embeddings.schemas import ChunkEmbeddingItem, EmbeddingStatus
from app.extraction.extractors.csv_extractor import CsvExtractor
from app.extraction.extractors.xlsx_extractor import XlsxExtractor
from app.extraction.types import DocumentType, ExtractionInput
from app.models import Document, DocumentChunk, User, Workspace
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


def _sheet_vec(text: str, dims: int = 768) -> list[float]:
    lowered = text.lower()
    v = [0.0] * dims
    if any(w in lowered for w in ("employees", "emp_id", "aarav", "engineering", "doj")):
        v[0] += 1.0
    if any(w in lowered for w in ("revenue", "12,50,000", "q4", "forecast")):
        v[1] += 1.0
    if sum(v) == 0.0:
        v[2] = 1.0
    norm = sum(x * x for x in v) ** 0.5
    return [x / norm for x in v]


@pytest.fixture
def spreadsheet_rag_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[
    tuple[
        sessionmaker[Session],
        Settings,
        ChromaClientManager,
        BM25WorkspaceIndexManager,
        GeminiEmbeddingService,
    ]
]:
    db_file = tmp_path / "stage10_3.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _enable_fks(dbapi_connection, _connection_record) -> None:
        cur = dbapi_connection.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(bind=engine)
    session_local = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    monkeypatch.setenv("APP_NAME", "Stage 10.3 Spreadsheet RAG Test")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DEBUG", "false")
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
    )
    monkeypatch.setenv("JWT_SECRET_KEY", "test-only-jwt-secret-key-at-least-32-chars")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path / "chroma"))

    get_settings.cache_clear()
    settings = get_settings()
    chroma_mgr = ChromaClientManager(settings=settings)
    bm25_mgr = BM25WorkspaceIndexManager(settings=settings)

    class _FakeModels:
        def embed_content(self, *, model: str, contents: str, config: object) -> object:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=_sheet_vec(contents))])

    emb_svc = GeminiEmbeddingService(
        settings,
        config=EmbeddingConfig.from_settings(settings),
        client_factory=lambda _k, _t: SimpleNamespace(models=_FakeModels()),
    )

    try:
        yield session_local, settings, chroma_mgr, bm25_mgr, emb_svc
    finally:
        bm25_mgr.clear()
        engine.dispose()
        get_settings.cache_clear()


class TestSpreadsheetUnderstandingEndToEndRAG:
    """Real XLSX & CSV -> Phase 5 -> Phase 6 -> Phase 7 sheet-scoped retrieval."""

    def test_xlsx_sheets_summaries_row_refs_and_sheet_filtering(
        self,
        tmp_path: Path,
        spreadsheet_rag_env,
    ) -> None:
        session_local, settings, chroma_mgr, bm25_mgr, emb_svc = spreadsheet_rag_env

        xlsx_path = tmp_path / "Sales_Report.xlsx"
        wb = Workbook()
        ws_emp = wb.active
        assert ws_emp is not None
        ws_emp.title = "Employees"
        ws_emp.append(["Emp_ID", "Name", "Dept"])
        ws_emp.append(["00101", "Aarav Deshmukh", "Engineering"])
        ws_emp.append(["00102", "Meera Kulkarni", "Finance"])

        ws_rev = wb.create_sheet("Revenue")
        ws_rev.append(["Quarter", "Amount"])
        ws_rev.append(["Q4", "₹12,50,000"])
        wb.save(xlsx_path)

        csv_path = tmp_path / "regions.csv"
        csv_path.write_text("Region,Quota\nPune,95%\n", encoding="utf-8")

        xlsx_doc_id = uuid.uuid4()
        csv_doc_id = uuid.uuid4()

        res_xlsx = XlsxExtractor().extract(
            ExtractionInput(
                document_id=xlsx_doc_id,
                document_type=DocumentType.XLSX,
                file_path=xlsx_path,
                original_filename="Sales_Report.xlsx",
                file_extension=".xlsx",
                mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                file_size_bytes=xlsx_path.stat().st_size,
            )
        )
        res_csv = CsvExtractor().extract(
            ExtractionInput(
                document_id=csv_doc_id,
                document_type=DocumentType.CSV,
                file_path=csv_path,
                original_filename="regions.csv",
                file_extension=".csv",
                mime_type="text/csv",
                file_size_bytes=csv_path.stat().st_size,
            )
        )

        with session_local() as db:
            user = User(
                email="sheet@example.com", full_name="Sheet", hashed_password="x", is_active=True
            )
            other = User(
                email="other_s@example.com", full_name="Oth", hashed_password="x", is_active=True
            )
            db.add_all([user, other])
            db.flush()

            ws = Workspace(user_id=user.id, name="Spreadsheet WS", description="Sheets")
            db.add(ws)
            db.flush()

            d_xlsx = Document(
                id=xlsx_doc_id,
                workspace_id=ws.id,
                user_id=user.id,
                original_filename="Sales_Report.xlsx",
                stored_filename="Sales_Report.xlsx",
                file_extension=".xlsx",
                mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                file_size_bytes=xlsx_path.stat().st_size,
                storage_path="ws/Sales_Report.xlsx",
                status=DocumentStatus.COMPLETED.value,
                vector_sync_status=VectorSyncStatus.SYNCED.value,
            )
            d_csv = Document(
                id=csv_doc_id,
                workspace_id=ws.id,
                user_id=user.id,
                original_filename="regions.csv",
                stored_filename="regions.csv",
                file_extension=".csv",
                mime_type="text/csv",
                file_size_bytes=csv_path.stat().st_size,
                storage_path="ws/regions.csv",
                status=DocumentStatus.COMPLETED.value,
                vector_sync_status=VectorSyncStatus.SYNCED.value,
            )
            db.add_all([d_xlsx, d_csv])
            db.flush()

            vs = ChromaVectorStoreService(chroma_mgr)
            records = []
            for extraction_res, doc_obj, fname in (
                (res_xlsx, d_xlsx, "Sales_Report.xlsx"),
                (res_csv, d_csv, "regions.csv"),
            ):
                cleaned = DocumentCleaner().clean(extraction_res)
                chunked = DocumentChunker().chunk(cleaned)
                meta_res = ChunkMetadataGenerator().generate(
                    chunked,
                    workspace_id=ws.id,
                    user_id=user.id,
                    source_file=fname,
                )
                for cm in meta_res.chunks:
                    db.add(
                        DocumentChunk(
                            id=cm.chunk_id,
                            document_id=doc_obj.id,
                            workspace_id=ws.id,
                            user_id=user.id,
                            chunk_index=cm.chunk_index,
                            content=cm.content,
                            chunk_metadata={"source_file": cm.source_file},
                            sheet_name=cm.sheet_name,
                            row_start=cm.row_start,
                            row_end=cm.row_end,
                            section_heading=cm.section_heading,
                            chunk_type=cm.chunk_type.value,
                            token_count=cm.token_count,
                        )
                    )
                    emb_item = ChunkEmbeddingItem(
                        chunk_id=cm.chunk_id,
                        document_id=doc_obj.id,
                        workspace_id=ws.id,
                        user_id=user.id,
                        chunk_index=cm.chunk_index,
                        status=EmbeddingStatus.SUCCESS,
                        embedding=_sheet_vec(cm.content),
                        model_name="gemini-embedding-001",
                        task_type="RETRIEVAL_DOCUMENT",
                        dimensions=768,
                    )
                    records.append(build_vector_record(cm, emb_item, config=chroma_mgr.config))

            db.commit()
            vs.upsert_records(records)

            dense = DenseRetrievalService(
                db, embedding_service=emb_svc, vector_store=vs, settings=settings
            )
            sparse = SparseRetrievalService(db, index_manager=bm25_mgr, settings=settings)
            hybrid = HybridRetrievalService(
                db,
                dense_service=dense,
                sparse_service=sparse,
                rrf=ReciprocalRankFuser(k=settings.RRF_K),
                query_processor=QueryProcessor(settings=settings),
                settings=settings,
            )

            # 1. Question about Employees sheet retrieves summary/rows from Employees only
            r_emp = hybrid.retrieve(
                user_id=user.id,
                workspace_id=ws.id,
                query="What information is available in the Employees sheet?",
                sheet_name="Employees",
            )
            assert len(r_emp.results) >= 1
            assert all(item.sheet_name == "Employees" for item in r_emp.results)
            assert any(
                item.row_start in {1, 2} and item.row_end == 3 for item in r_emp.results
            )

            # 2. Sheet filter on Revenue isolates Revenue sheet in Dense & BM25
            r_rev_dense = dense.retrieve(
                user_id=user.id,
                workspace_id=ws.id,
                query="Q4 revenue ₹12,50,000",
                sheet_name="Revenue",
            )
            assert len(r_rev_dense.results) >= 1
            assert all(r.metadata.sheet_name == "Revenue" for r in r_rev_dense.results)

            r_rev_bm25 = sparse.retrieve(
                user_id=user.id,
                workspace_id=ws.id,
                query="Q4 ₹12,50,000",
                sheet_name="Revenue",
            )
            assert len(r_rev_bm25.results) >= 1
            assert all(r.metadata.sheet_name == "Revenue" for r in r_rev_bm25.results)
