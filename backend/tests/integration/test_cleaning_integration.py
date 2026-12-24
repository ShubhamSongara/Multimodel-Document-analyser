"""Integration tests connecting Phase 4 DocumentProcessor with Phase 5.1 DocumentCleaner."""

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

from app.cleaning import DocumentCleaner
from app.core.config import Settings
from app.core.document_status import DocumentStatus
from app.database.base import Base
from app.extraction import DocumentType
from app.models import Document, User, Workspace
from app.services.document_processor_service import DocumentProcessor
from app.services.storage_service import StorageService


@pytest.fixture
def cleaning_env(
    tmp_path: Path,
) -> Generator[tuple[Session, Settings, User, Workspace]]:
    """Isolated SQLite DB session and temporary storage root."""
    db_file = tmp_path / "cleaning_e2e.db"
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
            full_name="Cleaner Tester",
            email="cleaner@example.com",
            hashed_password="hashed-password",
        )
        db.add(user)
        db.flush()

        workspace = Workspace(user_id=user.id, name="Cleaning Workspace")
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
        checksum="sha256-test",
        status=DocumentStatus.PENDING_PROCESSING.value,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc


class TestPhase5CleaningIntegration:
    def test_cleans_all_supported_formats_preserving_document_id_and_locations(
        self,
        cleaning_env: tuple[Session, Settings, User, Workspace],
    ) -> None:
        db, settings, user, workspace = cleaning_env
        processor = DocumentProcessor(db, settings=settings)
        cleaner = DocumentCleaner()

        def _write_pdf(path: Path) -> None:
            doc = pymupdf.open()
            for p in range(1, 5):
                page = doc.new_page()
                page.insert_text(
                    (72, 72),
                    f"Quarterly Report Header\nPage {p} body text wraps\n"
                    f"across lines.\nPage {p} of 4",
                )
            doc.save(path)
            doc.close()

        def _write_docx(path: Path) -> None:
            doc = create_docx()
            doc.add_heading("Executive   Summary", level=1)
            doc.add_paragraph("Key   findings   from   the   audit.")
            tbl = doc.add_table(rows=2, cols=2)
            tbl.cell(0, 0).text = "Item"
            tbl.cell(0, 1).text = "Status"
            tbl.cell(1, 0).text = "Auth"
            tbl.cell(1, 1).text = "Pass"
            doc.save(path)

        def _write_xlsx(path: Path) -> None:
            wb = Workbook()
            ws = wb.active
            assert ws is not None
            ws.title = "Sales"
            ws.append(["Region", "Total"])
            ws.append(["North", 100])
            wb.save(path)

        def _write_png(path: Path) -> None:
            img = Image.new("RGB", (320, 100), color=(255, 255, 255))
            ImageDraw.Draw(img).text((20, 35), "CLEAN 2026", fill=(0, 0, 0))
            img.save(path)

        docs = [
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="report.pdf",
                ext="pdf",
                mime="application/pdf",
                writer=_write_pdf,
            ),
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="spec.docx",
                ext="docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                writer=_write_docx,
            ),
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="metrics.xlsx",
                ext="xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                writer=_write_xlsx,
            ),
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="data.csv",
                ext="csv",
                mime="text/csv",
                writer=lambda p: p.write_text("col1,col2\n10,20\n", encoding="utf-8"),
            ),
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="notes.txt",
                ext="txt",
                mime="text/plain",
                writer=lambda p: p.write_text("Line  one.\r\n\r\n\r\nLine  two.", encoding="utf-8"),
            ),
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="guide.md",
                ext="md",
                mime="text/markdown",
                writer=lambda p: p.write_text(
                    "# Guide\n\n```python\nx =   1\n```\n", encoding="utf-8"
                ),
            ),
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="scan.png",
                ext="png",
                mime="image/png",
                writer=_write_png,
            ),
        ]

        for doc in docs:
            extracted = processor.process_document(document_id=doc.id, user_id=user.id)
            extracted_before = extracted.model_copy(deep=True)
            cleaned = cleaner.clean(extracted)

            assert extracted == extracted_before
            assert cleaned.document_id == doc.id
            assert cleaned.file_type.value == extracted.file_type.value

            if doc.file_extension == "pdf":
                assert cleaned.cleaning_summary.removed_header_footer_count >= 4
                assert "across lines." in cleaned.content.segments[0].text
            elif doc.file_extension == "docx":
                assert cleaned.content.segments[0].text == "Executive Summary"
                assert cleaned.content.tables[0].rows == [["Auth", "Pass"]]
            elif doc.file_extension == "xlsx":
                assert cleaned.content.tables[0].location is not None
                assert cleaned.content.tables[0].location.sheet_name == "Sales"
            elif doc.file_extension == "csv":
                assert cleaned.content.tables[0].rows == [["10", "20"]]
            elif doc.file_extension == "txt":
                assert cleaned.content.segments[0].text == "Line one."
                assert cleaned.content.segments[1].text == "Line two."
            elif doc.file_extension == "md":
                assert cleaned.content.segments[1].segment_type == "code_block"
                assert "x =   1" in cleaned.content.segments[1].text
            elif doc.file_extension == "png":
                assert cleaned.file_type == DocumentType.IMAGE
