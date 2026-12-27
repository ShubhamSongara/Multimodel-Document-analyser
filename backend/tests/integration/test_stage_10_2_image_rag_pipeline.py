"""Integration tests: Stage 10.2 Image -> Phase 5 -> Phase 6 -> Phase 7 RAG retrieval."""

import uuid
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw, ImageFont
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
from app.extraction.extractors.image_extractor import ImageExtractor
from app.extraction.schemas import ExtractionStatus
from app.extraction.services.ocr_service import RapidOcrService
from app.extraction.services.vision_service import GeminiVisionService, VisionResult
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


def _ml_vec(text: str, dims: int = 768) -> list[float]:
    lowered = text.lower()
    v = [0.0] * dims
    if any(
        w in lowered
        for w in ("machine", "learning", "pipeline", "train", "ingest", "flowchart")
    ):
        v[0] += 1.0
    else:
        v[1] += 1.0
    norm = sum(x * x for x in v) ** 0.5
    return [x / norm for x in v]


@pytest.fixture
def image_rag_env(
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
    db_file = tmp_path / "stage10_2.db"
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

    monkeypatch.setenv("APP_NAME", "Stage 10.2 Image RAG Test")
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
            return SimpleNamespace(embeddings=[SimpleNamespace(values=_ml_vec(contents))])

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


def _create_flowchart_png(path: Path) -> None:
    img = Image.new("RGB", (1100, 450), color="white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 30)
    except OSError:
        font = ImageFont.load_default()
    draw.rectangle([40, 120, 320, 260], outline="black", width=3)
    draw.text((70, 175), "1. DATA INGEST", fill="black", font=font)
    draw.rectangle([400, 120, 700, 260], outline="black", width=3)
    draw.text((430, 175), "2. MODEL TRAIN", fill="black", font=font)
    draw.rectangle([780, 120, 1050, 260], outline="black", width=3)
    draw.text((810, 175), "3. EVALUATE", fill="black", font=font)
    img.save(path, format="PNG")


class TestImageUnderstandingEndToEndRAG:
    """Real RapidOCR + Phase 5 + Phase 6 + Phase 7 Dense/BM25/Hybrid retrieval."""

    def test_flowchart_image_is_extracted_chunked_indexed_and_retrieved(
        self,
        tmp_path: Path,
        image_rag_env,
    ) -> None:
        session_local, settings, chroma_mgr, bm25_mgr, emb_svc = image_rag_env
        img_path = tmp_path / "ml_pipeline_flowchart.png"
        _create_flowchart_png(img_path)

        vision = GeminiVisionService(settings=settings)
        vision.describe_image = lambda **_kw: VisionResult(  # type: ignore[method-assign]
            description=(
                "Flowchart showing a three-step machine-learning pipeline from left to right: "
                "Data Ingest -> Model Train -> Evaluate."
            ),
            model="gemini-3.5-flash-lite",
        )

        doc_id = uuid.uuid4()
        extraction = ImageExtractor(
            ocr_service=RapidOcrService(min_confidence=0.60),
            vision_service=vision,
        ).extract(
            ExtractionInput(
                document_id=doc_id,
                document_type=DocumentType.IMAGE,
                file_path=img_path,
                original_filename="ml_pipeline_flowchart.png",
                file_extension=".png",
                mime_type="image/png",
                file_size_bytes=img_path.stat().st_size,
            )
        )

        assert extraction.status == ExtractionStatus.SUCCESS
        assert extraction.metadata["width"] == 1100
        assert extraction.metadata["height"] == 450
        assert extraction.metadata["provenance"]["has_ocr"] is True
        assert extraction.metadata["provenance"]["has_vision"] is True

        # Phase 5: Clean -> Chunk -> Metadata
        cleaned = DocumentCleaner().clean(extraction)
        chunked = DocumentChunker().chunk(cleaned)

        with session_local() as db:
            user = User(
                email="img@example.com", full_name="Img", hashed_password="x", is_active=True
            )
            other = User(
                email="other@example.com", full_name="Oth", hashed_password="x", is_active=True
            )
            db.add_all([user, other])
            db.flush()

            ws = Workspace(user_id=user.id, name="Vision WS", description="Images")
            db.add(ws)
            db.flush()

            doc = Document(
                id=doc_id,
                workspace_id=ws.id,
                user_id=user.id,
                original_filename="ml_pipeline_flowchart.png",
                stored_filename="ml_pipeline_flowchart.png",
                file_extension=".png",
                mime_type="image/png",
                file_size_bytes=img_path.stat().st_size,
                storage_path="ws/ml_pipeline_flowchart.png",
                status=DocumentStatus.COMPLETED.value,
                vector_sync_status=VectorSyncStatus.SYNCED.value,
            )
            db.add(doc)
            db.flush()

            meta_res = ChunkMetadataGenerator().generate(
                chunked,
                workspace_id=ws.id,
                user_id=user.id,
                source_file="ml_pipeline_flowchart.png",
            )
            assert len(meta_res.chunks) >= 1
            c_meta = meta_res.chunks[0]
            assert c_meta.chunk_type.value == "image_multimodal"
            assert c_meta.source_file == "ml_pipeline_flowchart.png"

            db.add(
                DocumentChunk(
                    id=c_meta.chunk_id,
                    document_id=doc.id,
                    workspace_id=ws.id,
                    user_id=user.id,
                    chunk_index=c_meta.chunk_index,
                    content=c_meta.content,
                    chunk_metadata={"source_file": c_meta.source_file},
                    chunk_type=c_meta.chunk_type.value,
                    token_count=c_meta.token_count,
                )
            )
            db.commit()

            # Phase 6: Embed + ChromaDB
            emb_item = ChunkEmbeddingItem(
                chunk_id=c_meta.chunk_id,
                document_id=doc.id,
                workspace_id=ws.id,
                user_id=user.id,
                chunk_index=c_meta.chunk_index,
                status=EmbeddingStatus.SUCCESS,
                embedding=_ml_vec(c_meta.content),
                model_name="gemini-embedding-001",
                task_type="RETRIEVAL_DOCUMENT",
                dimensions=768,
            )
            vs = ChromaVectorStoreService(chroma_mgr)
            vs.upsert_records([build_vector_record(c_meta, emb_item, config=chroma_mgr.config)])

            # Phase 7: Dense, BM25, and Hybrid retrieval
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

            q = "Explain the steps shown in the machine-learning pipeline."
            r_dense = dense.retrieve(user_id=user.id, workspace_id=ws.id, query=q)
            r_sparse = sparse.retrieve(user_id=user.id, workspace_id=ws.id, query=q)
            r_hybrid = hybrid.retrieve(user_id=user.id, workspace_id=ws.id, query=q)

            assert len(r_dense.results) == 1
            assert r_dense.results[0].chunk_id == c_meta.chunk_id
            assert r_dense.results[0].metadata.chunk_type == "image_multimodal"

            assert len(r_sparse.results) == 1
            assert r_sparse.results[0].chunk_id == c_meta.chunk_id

            assert len(r_hybrid.results) == 1
            assert r_hybrid.results[0].chunk_id == c_meta.chunk_id
            assert r_hybrid.results[0].source_file == "ml_pipeline_flowchart.png"
            assert set(r_hybrid.results[0].retrieval_sources) == {"dense", "sparse"}
