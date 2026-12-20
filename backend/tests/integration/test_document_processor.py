"""Integration tests for Phase 4 Stage 4.1 central DocumentProcessor routing."""

import uuid
from collections.abc import Generator
from pathlib import Path
from typing import ClassVar

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import (
    DocumentFileMissingError,
    ExtractionError,
    ExtractorNotFoundError,
    ResourceNotFoundError,
)
from app.database.base import Base
from app.extraction import (
    BaseExtractor,
    DocumentType,
    ExtractedContent,
    ExtractedTable,
    ExtractionInput,
    ExtractionResult,
    ExtractionStatus,
    ExtractorRegistry,
    SourceLocation,
    TextSegment,
)
from app.models import Document, User, Workspace
from app.services.document_processor_service import DocumentProcessor
from app.services.storage_service import StorageService


def _make_dummy_extractor(
    extractor_name: str, types: frozenset[DocumentType]
) -> BaseExtractor:
    """Create a test-only dummy extractor for routing verification."""

    class _DummyExtractor(BaseExtractor):
        name: ClassVar[str] = extractor_name
        supported_types: ClassVar[frozenset[DocumentType]] = types

        def extract(self, extraction_input: ExtractionInput) -> ExtractionResult:
            assert extraction_input.file_path.exists()
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=extraction_input.document_type,
                status=ExtractionStatus.SUCCESS,
                content=ExtractedContent(
                    segments=[
                        TextSegment(
                            text=f"dummy:{extractor_name}:{extraction_input.original_filename}",
                            location=SourceLocation(page_number=1),
                        )
                    ],
                    tables=[
                        ExtractedTable(
                            headers=["col"],
                            rows=[["val"]],
                            location=SourceLocation(sheet_name="Sheet1", row_start=1, row_end=1),
                        )
                    ],
                ),
                metadata={"extractor": extractor_name, "test_only": True},
                warnings=[],
            )

    return _DummyExtractor()


@pytest.fixture
def processor_env(
    tmp_path: Path,
) -> Generator[tuple[Session, Settings, User, Workspace]]:
    """Isolated SQLite DB session, temporary storage root, user, and workspace."""
    db_file = tmp_path / "processor_test.db"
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
            full_name="Test User",
            email="processor@example.com",
            hashed_password="hashed-password",
        )
        db.add(user)
        db.flush()

        workspace = Workspace(user_id=user.id, name="Test Workspace")
        db.add(workspace)
        db.commit()
        db.refresh(user)
        db.refresh(workspace)

        yield db, settings, user, workspace

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def _persist_document(
    db: Session,
    settings: Settings,
    *,
    user_id: uuid.UUID,
    workspace_id: uuid.UUID,
    original_filename: str,
    extension: str,
    mime_type: str,
    content: bytes = b"test-payload",
) -> Document:
    storage = StorageService(settings)
    storage.documents_dir.mkdir(parents=True, exist_ok=True)
    stored_filename = f"{uuid.uuid4().hex}.{extension}"
    file_path = storage.documents_dir / stored_filename
    file_path.write_bytes(content)

    doc = Document(
        workspace_id=workspace_id,
        user_id=user_id,
        original_filename=original_filename,
        stored_filename=stored_filename,
        file_extension=extension,
        mime_type=mime_type,
        file_size_bytes=len(content),
        storage_path=f"documents/{stored_filename}",
        checksum="deadbeef",
        status=DocumentStatus.PENDING_PROCESSING.value,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc


def _build_full_dummy_registry() -> ExtractorRegistry:
    registry = ExtractorRegistry()
    registry.register(_make_dummy_extractor("pdf_extractor", frozenset({DocumentType.PDF})))
    registry.register(_make_dummy_extractor("docx_extractor", frozenset({DocumentType.DOCX})))
    registry.register(_make_dummy_extractor("xlsx_extractor", frozenset({DocumentType.XLSX})))
    registry.register(_make_dummy_extractor("csv_extractor", frozenset({DocumentType.CSV})))
    registry.register(_make_dummy_extractor("txt_extractor", frozenset({DocumentType.TXT})))
    registry.register(
        _make_dummy_extractor("markdown_extractor", frozenset({DocumentType.MARKDOWN}))
    )
    registry.register(_make_dummy_extractor("image_extractor", frozenset({DocumentType.IMAGE})))
    return registry


class TestDocumentProcessorRouting:
    @pytest.mark.parametrize(
        ("filename", "ext", "mime", "expected_type", "expected_extractor"),
        [
            ("doc.pdf", "pdf", "application/pdf", DocumentType.PDF, "pdf_extractor"),
            (
                "doc.docx",
                "docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                DocumentType.DOCX,
                "docx_extractor",
            ),
            (
                "sheet.xlsx",
                "xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                DocumentType.XLSX,
                "xlsx_extractor",
            ),
            ("data.csv", "csv", "text/csv", DocumentType.CSV, "csv_extractor"),
            ("notes.txt", "txt", "text/plain", DocumentType.TXT, "txt_extractor"),
            ("readme.md", "md", "text/markdown", DocumentType.MARKDOWN, "markdown_extractor"),
            (
                "guide.markdown",
                "markdown",
                "text/markdown",
                DocumentType.MARKDOWN,
                "markdown_extractor",
            ),
            ("diagram.png", "png", "image/png", DocumentType.IMAGE, "image_extractor"),
            ("photo.jpg", "jpg", "image/jpeg", DocumentType.IMAGE, "image_extractor"),
            ("scan.jpeg", "jpeg", "image/jpeg", DocumentType.IMAGE, "image_extractor"),
        ],
    )
    def test_routes_all_supported_formats_and_preserves_document_id(
        self,
        processor_env: tuple[Session, Settings, User, Workspace],
        filename: str,
        ext: str,
        mime: str,
        expected_type: DocumentType,
        expected_extractor: str,
    ) -> None:
        db, settings, user, workspace = processor_env
        doc = _persist_document(
            db,
            settings,
            user_id=user.id,
            workspace_id=workspace.id,
            original_filename=filename,
            extension=ext,
            mime_type=mime,
        )

        processor = DocumentProcessor(db, _build_full_dummy_registry(), settings)
        result = processor.process_document(document_id=doc.id, user_id=user.id)

        assert result.document_id == doc.id
        assert result.file_type == expected_type
        assert result.status == ExtractionStatus.SUCCESS
        assert result.metadata["extractor"] == expected_extractor
        assert result.content.segments[0].text == f"dummy:{expected_extractor}:{filename}"

    def test_adding_new_extractor_requires_no_processor_changes(
        self,
        processor_env: tuple[Session, Settings, User, Workspace],
    ) -> None:
        db, settings, user, workspace = processor_env
        doc = _persist_document(
            db,
            settings,
            user_id=user.id,
            workspace_id=workspace.id,
            original_filename="late.csv",
            extension="csv",
            mime_type="text/csv",
        )

        registry = ExtractorRegistry()
        processor = DocumentProcessor(db, registry, settings)

        with pytest.raises(ExtractorNotFoundError):
            processor.process_document(document_id=doc.id, user_id=user.id)

        registry.register(_make_dummy_extractor("custom_csv", frozenset({DocumentType.CSV})))
        result = processor.process_document(document_id=doc.id, user_id=user.id)
        assert result.metadata["extractor"] == "custom_csv"

    def test_rejects_unowned_or_nonexistent_document(
        self,
        processor_env: tuple[Session, Settings, User, Workspace],
    ) -> None:
        db, settings, user, workspace = processor_env
        doc = _persist_document(
            db,
            settings,
            user_id=user.id,
            workspace_id=workspace.id,
            original_filename="secret.pdf",
            extension="pdf",
            mime_type="application/pdf",
        )
        processor = DocumentProcessor(db, _build_full_dummy_registry(), settings)

        with pytest.raises(ResourceNotFoundError):
            processor.process_document(document_id=doc.id, user_id=uuid.uuid4())

        with pytest.raises(ResourceNotFoundError):
            processor.process_document(document_id=uuid.uuid4(), user_id=user.id)

    def test_missing_physical_file_raises_error(
        self,
        processor_env: tuple[Session, Settings, User, Workspace],
    ) -> None:
        db, settings, user, workspace = processor_env
        doc = _persist_document(
            db,
            settings,
            user_id=user.id,
            workspace_id=workspace.id,
            original_filename="vanished.pdf",
            extension="pdf",
            mime_type="application/pdf",
        )
        assert doc.storage_path is not None
        StorageService(settings).resolve_storage_key(doc.storage_path).unlink()

        processor = DocumentProcessor(db, _build_full_dummy_registry(), settings)
        with pytest.raises(DocumentFileMissingError):
            processor.process_document(document_id=doc.id, user_id=user.id)

    def test_handles_extractor_exception_and_mismatched_document_id(
        self,
        processor_env: tuple[Session, Settings, User, Workspace],
    ) -> None:
        db, settings, user, workspace = processor_env
        doc = _persist_document(
            db,
            settings,
            user_id=user.id,
            workspace_id=workspace.id,
            original_filename="broken.pdf",
            extension="pdf",
            mime_type="application/pdf",
        )

        class _ExplodingExtractor(BaseExtractor):
            name = "exploding"
            supported_types = frozenset({DocumentType.PDF})

            def extract(self, extraction_input: ExtractionInput) -> ExtractionResult:
                raise RuntimeError("boom")

        class _WrongIdExtractor(BaseExtractor):
            name = "wrong_id"
            supported_types = frozenset({DocumentType.PDF})

            def extract(self, extraction_input: ExtractionInput) -> ExtractionResult:
                return ExtractionResult(
                    document_id=uuid.uuid4(),
                    file_type=DocumentType.PDF,
                    status=ExtractionStatus.SUCCESS,
                )

        reg1 = ExtractorRegistry()
        reg1.register(_ExplodingExtractor())
        with pytest.raises(ExtractionError, match="failed to process"):
            DocumentProcessor(db, reg1, settings).process_document(
                document_id=doc.id, user_id=user.id
            )

        reg2 = ExtractorRegistry()
        reg2.register(_WrongIdExtractor())
        with pytest.raises(ExtractionError, match="document_id"):
            DocumentProcessor(db, reg2, settings).process_document(
                document_id=doc.id, user_id=user.id
            )
