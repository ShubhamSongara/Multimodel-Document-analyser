"""Integration tests for Phase 5 Stage 5.4 ChunkingEvaluationRunner."""

from collections.abc import Generator
from pathlib import Path

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.chunking.evaluation import (
    ChunkingEvaluationRunner,
    build_synthetic_evaluation_corpus,
)
from app.core.config import Settings
from app.database.base import Base
from app.extraction.extractors import (
    CsvExtractor,
    DocxExtractor,
    ImageExtractor,
    MarkdownExtractor,
    PdfExtractor,
    TxtExtractor,
    XlsxExtractor,
)
from app.extraction.registry import ExtractorRegistry
from app.extraction.services.ocr_service import OcrLine, OcrPageResult, OcrService
from app.extraction.services.vision_service import VisionResult, VisionService
from app.extraction.types import DocumentType
from app.models import User, Workspace


class _EvalStubOcr(OcrService):
    def extract_from_path(self, image_path: Path) -> OcrPageResult:
        label = image_path.stem.upper()
        return OcrPageResult(
            lines=[OcrLine(text=f"SCAN {label} 2026", confidence=0.95, bbox=[10, 10, 120, 30])],
            average_confidence=0.95,
        )

    def extract_from_bytes(self, image_bytes: bytes) -> OcrPageResult:
        return OcrPageResult(
            lines=[OcrLine(text="PDF OCR TEXT", confidence=0.93, bbox=[10, 10, 120, 30])],
            average_confidence=0.93,
        )


class _EvalStubVision(VisionService):
    def describe_image(self, *, image_path: Path, mime_type: str) -> VisionResult:
        return VisionResult(
            description="A scanned chart image showing 2026 metrics.",
            model="stub-vision",
        )


@pytest.fixture
def eval_env(
    tmp_path: Path,
) -> Generator[tuple[Session, Settings, User, Workspace, Path]]:
    """Isolated SQLite DB session, temporary storage root, and corpus directory."""
    db_file = tmp_path / "eval_e2e.db"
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

    settings = Settings(
        DATABASE_URL="postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
        JWT_SECRET_KEY="test-only-jwt-secret-key-at-least-32-chars",
        STORAGE_ROOT=tmp_path / "storage",
    )

    with session_local() as db:
        user = User(
            full_name="Eval Tester",
            email="eval@example.com",
            hashed_password="hashed-password",
        )
        db.add(user)
        db.flush()

        workspace = Workspace(user_id=user.id, name="Eval Workspace")
        db.add(workspace)
        db.commit()
        db.refresh(user)
        db.refresh(workspace)

        yield db, settings, user, workspace, tmp_path / "corpus"

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def _build_offline_extractor_registry() -> ExtractorRegistry:
    ocr = _EvalStubOcr()
    vision = _EvalStubVision()
    registry = ExtractorRegistry()
    registry.register(PdfExtractor(ocr_service=ocr))
    registry.register(DocxExtractor())
    registry.register(XlsxExtractor())
    registry.register(CsvExtractor())
    registry.register(TxtExtractor())
    registry.register(MarkdownExtractor())
    registry.register(ImageExtractor(ocr_service=ocr, vision_service=vision))
    return registry


class TestStage54EvaluationRunner:
    def test_runs_full_multi_format_evaluation_and_generates_markdown_report(
        self,
        eval_env: tuple[Session, Settings, User, Workspace, Path],
    ) -> None:
        db, settings, user, workspace, corpus_dir = eval_env
        specs, eval_cases = build_synthetic_evaluation_corpus(corpus_dir)

        runner = ChunkingEvaluationRunner(
            db=db,
            settings=settings,
            extractor_registry=_build_offline_extractor_registry(),
        )
        report = runner.evaluate(
            user_id=user.id,
            workspace_id=workspace.id,
            specs=specs,
            eval_cases=eval_cases,
        )

        assert set(report.formats_evaluated) == set(DocumentType)
        assert len(report.document_size_results) == len(specs)
        assert report.failed_checks == []
        assert report.metadata_validation.all_required_present is True
        assert report.metadata_validation.sequential_indexes_valid is True
        assert report.metadata_validation.token_counts_consistent is True
        assert report.metadata_validation.source_refs_valid is True
        assert report.table_readability.headers_preserved is True
        assert report.table_readability.row_column_aligned is True
        assert len(report.size_comparisons) == 3
        assert len(report.retrieval_comparisons) == 3
        assert all(rc.retrieval_hit_rate >= 0.7 for rc in report.retrieval_comparisons)

        md = report.to_markdown()
        assert "# Phase 5 — Stage 5.4: Chunking Evaluation Report" in md
        assert "## Retrieval Usefulness (Lexical Baseline Only)" in md
