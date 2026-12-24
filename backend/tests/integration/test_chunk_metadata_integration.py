"""Integration tests: Phase 4 -> 5.1 -> 5.2 -> 5.3 Metadata & DocumentChunk DB."""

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

from app.chunking import ChunkMetadataGenerator, ChunkType, DocumentChunker
from app.cleaning import DocumentCleaner
from app.core.config import Settings
from app.core.document_status import DocumentStatus
from app.database.base import Base
from app.models import Document, User, Workspace
from app.repositories.document_chunk_repository import DocumentChunkRepository
from app.services.document_processor_service import DocumentProcessor
from app.services.storage_service import StorageService


@pytest.fixture
def metadata_env(
    tmp_path: Path,
) -> Generator[tuple[Session, Settings, User, Workspace]]:
    """Isolated SQLite DB session and temporary storage root."""
    db_file = tmp_path / "metadata_e2e.db"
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
            full_name="Metadata Tester",
            email="metadata@example.com",
            hashed_password="hashed-password",
        )
        db.add(user)
        db.flush()

        workspace = Workspace(user_id=user.id, name="Metadata Workspace")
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


class TestPhase53MetadataIntegration:
    def test_end_to_end_metadata_and_persistence_across_all_formats(
        self,
        metadata_env: tuple[Session, Settings, User, Workspace],
    ) -> None:
        db, settings, user, workspace = metadata_env
        processor = DocumentProcessor(db, settings=settings)
        cleaner = DocumentCleaner()
        chunker = DocumentChunker()
        meta_gen = ChunkMetadataGenerator()
        chunk_repo = DocumentChunkRepository(db)

        def _write_pdf(path: Path) -> None:
            doc = pymupdf.open()
            doc.new_page().insert_text((72, 72), "Page 1 financial overview.")
            doc.save(path)
            doc.close()

        def _write_docx(path: Path) -> None:
            doc = create_docx()
            doc.add_heading("Summary", level=1)
            doc.add_paragraph("Mixed content paragraph.")
            tbl = doc.add_table(rows=2, cols=2)
            tbl.cell(0, 0).text = "Key"
            tbl.cell(0, 1).text = "Value"
            tbl.cell(1, 0).text = "Status"
            tbl.cell(1, 1).text = "OK"
            doc.save(path)

        def _write_xlsx(path: Path) -> None:
            wb = Workbook()
            ws = wb.active
            assert ws is not None
            ws.title = "Metrics"
            ws.append(["Metric", "Score"])
            ws.append(["F1", 0.94])
            wb.save(path)

        def _write_png(path: Path) -> None:
            img = Image.new("RGB", (320, 100), color=(255, 255, 255))
            ImageDraw.Draw(img).text((20, 35), "META 2026", fill=(0, 0, 0))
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
                original_filename="mixed.docx",
                ext="docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                writer=_write_docx,
            ),
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="sheet.xlsx",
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
                writer=lambda p: p.write_text("a,b\n1,2\n", encoding="utf-8"),
            ),
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="notes.txt",
                ext="txt",
                mime="text/plain",
                writer=lambda p: p.write_text("Plain text paragraph.", encoding="utf-8"),
            ),
            _store_doc(
                db,
                settings,
                user_id=user.id,
                workspace_id=workspace.id,
                original_filename="guide.md",
                ext="md",
                mime="text/markdown",
                writer=lambda p: p.write_text("# Guide\n\nBody text.", encoding="utf-8"),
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
            cleaned = cleaner.clean(extracted)
            chunked = chunker.chunk(cleaned)
            meta_res = meta_gen.generate_for_document(chunked, document=doc)

            persisted = chunk_repo.replace_document_chunks(
                document=doc, chunks=meta_res.chunks
            )
            db.commit()

            loaded = chunk_repo.list_by_document_and_user(
                document_id=doc.id, user_id=user.id
            )
            assert len(loaded) == len(persisted) >= 1
            assert [c.chunk_index for c in loaded] == list(range(len(loaded)))
            assert all(c.workspace_id == workspace.id for c in loaded)
            assert all(c.user_id == user.id for c in loaded)
            assert all(
                c.chunk_metadata is not None
                and c.chunk_metadata.get("source_file") == doc.original_filename
                for c in loaded
            )
            # Ownership isolation
            assert (
                chunk_repo.list_by_document_and_user(
                    document_id=doc.id, user_id=uuid.uuid4()
                )
                == []
            )

            if doc.file_extension == "pdf":
                assert loaded[0].page_number == 1
                assert loaded[0].chunk_type == ChunkType.PDF_PAGE.value
            elif doc.file_extension == "docx":
                assert loaded[0].section_heading == "Summary"
                assert loaded[0].chunk_type == ChunkType.HEADING_SECTION.value
                assert loaded[1].chunk_type == ChunkType.TABLE.value
            elif doc.file_extension == "xlsx":
                assert loaded[0].sheet_name == "Metrics"
                assert loaded[0].row_start == 2
                assert loaded[0].row_end == 2
                assert loaded[0].page_number is None
            elif doc.file_extension == "csv":
                assert loaded[0].chunk_type == ChunkType.CSV_ROWS.value
                assert loaded[0].sheet_name is None
                assert loaded[0].row_start == 2
