"""End-to-end integration tests for Phase 4 multimodal document extraction."""

import uuid
from collections.abc import Generator
from pathlib import Path

import pymupdf
import pytest
from docx import Document as create_docx
from openpyxl import Workbook
from PIL import Image, ImageDraw
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.document_status import DocumentStatus
from app.database.base import Base
from app.extraction import (
    DocumentType,
    ExtractionStatus,
    create_default_extractor_registry,
)
from app.models import Document, User, Workspace
from app.services.document_processor_service import DocumentProcessor
from app.services.storage_service import StorageService


@pytest.fixture
def phase4_env(
    tmp_path: Path,
) -> Generator[tuple[Session, Settings, User, Workspace]]:
    """Isolated SQLite DB session and temporary secure storage root."""
    db_file = tmp_path / "phase4_e2e.db"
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
            full_name="Phase4 Tester",
            email="phase4@example.com",
            hashed_password="hashed-password",
        )
        db.add(user)
        db.flush()

        workspace = Workspace(user_id=user.id, name="Phase4 Workspace")
        db.add(workspace)
        db.commit()
        db.refresh(user)
        db.refresh(workspace)

        yield db, settings, user, workspace

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def _store_doc(
    db: Session,
    settings: Settings,
    *,
    user_id: uuid.UUID,
    workspace_id: uuid.UUID,
    original_filename: str,
    ext: str,
    mime: str,
    writer,
) -> Document:
    storage = StorageService(settings)
    storage.documents_dir.mkdir(parents=True, exist_ok=True)
    stored_filename = f"{uuid.uuid4().hex}.{ext}"
    target = storage.documents_dir / stored_filename
    writer(target)

    doc = Document(
        workspace_id=workspace_id,
        user_id=user_id,
        original_filename=original_filename,
        stored_filename=stored_filename,
        file_extension=ext,
        mime_type=mime,
        file_size_bytes=target.stat().st_size,
        storage_path=f"documents/{stored_filename}",
        checksum="sha256-placeholder",
        status=DocumentStatus.PENDING_PROCESSING.value,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc


class TestPhase4EndToEnd:
    def test_default_registry_covers_all_supported_document_types(self) -> None:
        registry = create_default_extractor_registry()
        assert registry.registered_types() == frozenset(DocumentType)

    def test_processes_all_real_formats_end_to_end_and_updates_status(
        self,
        phase4_env: tuple[Session, Settings, User, Workspace],
    ) -> None:
        db, settings, user, workspace = phase4_env
        processor = DocumentProcessor(db, settings=settings)

        def _write_pdf(path: Path) -> None:
            doc = pymupdf.open()
            doc.new_page().insert_text((72, 72), "Phase 4 PDF Content")
            doc.save(path)
            doc.close()

        def _write_docx(path: Path) -> None:
            doc = create_docx()
            doc.add_heading("Section 1", level=1)
            doc.add_paragraph("Phase 4 DOCX paragraph.")
            doc.save(path)

        def _write_xlsx(path: Path) -> None:
            wb = Workbook()
            ws = wb.active
            assert ws is not None
            ws.title = "Metrics"
            ws.append(["Name", "Score"])
            ws.append(["Recall", 0.95])
            wb.save(path)

        def _write_png(path: Path) -> None:
            img = Image.new("RGB", (320, 100), color=(255, 255, 255))
            ImageDraw.Draw(img).text((20, 35), "DOC 2026", fill=(0, 0, 0))
            img.save(path)

        docs = [
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="sample.pdf",
                ext="pdf",
                mime="application/pdf",
                writer=_write_pdf,
            ),
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="sample.docx",
                ext="docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                writer=_write_docx,
            ),
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="sample.xlsx",
                ext="xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                writer=_write_xlsx,
            ),
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="sample.csv",
                ext="csv",
                mime="text/csv",
                writer=lambda p: p.write_text("col1,col2\n10,20\n", encoding="utf-8"),
            ),
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="sample.txt",
                ext="txt",
                mime="text/plain",
                writer=lambda p: p.write_text("Plain text line.", encoding="utf-8"),
            ),
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="sample.md",
                ext="md",
                mime="text/markdown",
                writer=lambda p: p.write_text("# Heading\n\nBody text.", encoding="utf-8"),
            ),
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="sample.png",
                ext="png",
                mime="image/png",
                writer=_write_png,
            ),
        ]

        for doc in docs:
            assert doc.storage_path is not None
            stored_path = StorageService(settings).resolve_storage_key(doc.storage_path)
            before_bytes = stored_path.read_bytes()
            result = processor.process_document(
                document_id=doc.id,
                user_id=user.id,
                update_document_status=True,
            )
            after_bytes = stored_path.read_bytes()

            assert before_bytes == after_bytes
            assert result.document_id == doc.id
            assert result.status in {ExtractionStatus.SUCCESS, ExtractionStatus.PARTIAL}
            db.refresh(doc)
            assert doc.status == DocumentStatus.COMPLETED.value

    def test_failed_extraction_updates_document_status_to_failed(
        self,
        phase4_env: tuple[Session, Settings, User, Workspace],
    ) -> None:
        db, settings, user, workspace = phase4_env
        corrupt_pdf = _store_doc(
            db,
            settings,
            user_id=user.id,
            workspace_id=workspace.id,
            original_filename="corrupt.pdf",
            ext="pdf",
            mime="application/pdf",
            writer=lambda p: p.write_bytes(b"corrupt"),
        )

        result = DocumentProcessor(db, settings=settings).process_document(
            document_id=corrupt_pdf.id,
            user_id=user.id,
            update_document_status=True,
        )
        assert result.status == ExtractionStatus.FAILED
        db.refresh(corrupt_pdf)
        assert corrupt_pdf.status == DocumentStatus.FAILED.value
