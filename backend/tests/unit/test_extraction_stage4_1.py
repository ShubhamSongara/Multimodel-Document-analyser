"""Unit tests for Phase 4 Stage 4.1 extraction types, schemas, detector, and registry."""

import uuid
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import (
    DocumentFileMissingError,
    ExtractorNotFoundError,
    ExtractorRegistrationError,
    InconsistentDocumentMetadataError,
    UnsupportedMediaTypeError,
)
from app.extraction import (
    BaseExtractor,
    DocumentType,
    DocumentTypeDetector,
    ExtractedContent,
    ExtractedTable,
    ExtractionInput,
    ExtractionResult,
    ExtractionStatus,
    ExtractorRegistry,
    SourceLocation,
    TextSegment,
    get_document_type_for_extension,
)
from app.models.document import Document
from app.services.storage_service import StorageService


class _TestDummyExtractor(BaseExtractor):
    name = "test_dummy_pdf"
    supported_types = frozenset({DocumentType.PDF})

    def extract(self, extraction_input: ExtractionInput) -> ExtractionResult:
        return ExtractionResult(
            document_id=extraction_input.document_id,
            file_type=extraction_input.document_type,
            status=ExtractionStatus.SUCCESS,
        )


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        DATABASE_URL="postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
        JWT_SECRET_KEY="test-only-jwt-secret-key-at-least-32-chars",
        STORAGE_ROOT=tmp_path,
    )


def _make_document(
    *,
    original_filename: str = "report.pdf",
    file_extension: str = "pdf",
    storage_path: str | None = "documents/sample.pdf",
    mime_type: str = "application/pdf",
) -> Document:
    return Document(
        id=uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        original_filename=original_filename,
        stored_filename="sample.pdf",
        file_extension=file_extension,
        mime_type=mime_type,
        file_size_bytes=128,
        storage_path=storage_path,
        checksum="abc123",
        status=DocumentStatus.PENDING_PROCESSING.value,
    )


class TestDocumentTypeMapping:
    @pytest.mark.parametrize(
        ("ext", "expected"),
        [
            (".pdf", DocumentType.PDF),
            ("PDF", DocumentType.PDF),
            (".docx", DocumentType.DOCX),
            ("docx", DocumentType.DOCX),
            (".xlsx", DocumentType.XLSX),
            (".csv", DocumentType.CSV),
            (".txt", DocumentType.TXT),
            (".md", DocumentType.MARKDOWN),
            (".markdown", DocumentType.MARKDOWN),
            ("MARKDOWN", DocumentType.MARKDOWN),
            (".png", DocumentType.IMAGE),
            (".jpg", DocumentType.IMAGE),
            (".jpeg", DocumentType.IMAGE),
            ("JPEG", DocumentType.IMAGE),
        ],
    )
    def test_supported_extensions_map_to_canonical_types(
        self, ext: str, expected: DocumentType
    ) -> None:
        assert get_document_type_for_extension(ext) == expected

    @pytest.mark.parametrize("ext", ["", ".", ".exe", ".zip", ".html", "doc"])
    def test_unsupported_extensions_return_none(self, ext: str) -> None:
        assert get_document_type_for_extension(ext) is None

    def test_extraction_input_normalizes_extension_and_validates_size(self) -> None:
        inp = ExtractionInput(
            document_id=uuid.uuid4(),
            document_type=DocumentType.MARKDOWN,
            file_path=Path("sample.MD"),
            original_filename="notes.MD",
            file_extension="MD",
            mime_type="text/markdown",
            file_size_bytes=42,
        )
        assert inp.file_extension == ".md"

        with pytest.raises(ValueError, match="non-negative"):
            ExtractionInput(
                document_id=uuid.uuid4(),
                document_type=DocumentType.TXT,
                file_path=Path("a.txt"),
                original_filename="a.txt",
                file_extension=".txt",
                mime_type="text/plain",
                file_size_bytes=-1,
            )


class TestNormalizedSchemas:
    def test_source_location_supports_optional_format_fields(self) -> None:
        pdf_loc = SourceLocation(page_number=3)
        sheet_loc = SourceLocation(sheet_name="Revenue", row_start=2, row_end=10)
        assert pdf_loc.page_number == 3
        assert pdf_loc.sheet_name is None
        assert sheet_loc.sheet_name == "Revenue"
        assert sheet_loc.row_start == 2
        assert sheet_loc.row_end == 10

    def test_source_location_rejects_invalid_bounds(self) -> None:
        with pytest.raises(ValidationError):
            SourceLocation(page_number=0)

        with pytest.raises(ValidationError):
            SourceLocation(sheet_name="Sheet1", row_end=5)

        with pytest.raises(ValidationError):
            SourceLocation(sheet_name="Sheet1", row_start=10, row_end=5)

    def test_extraction_result_validates_content_and_status(self) -> None:
        doc_id = uuid.uuid4()
        result = ExtractionResult(
            document_id=doc_id,
            file_type=DocumentType.XLSX,
            status=ExtractionStatus.PARTIAL,
            content=ExtractedContent(
                segments=[
                    TextSegment(
                        text="Quarterly summary",
                        location=SourceLocation(sheet_name="Summary", row_start=1, row_end=1),
                    )
                ],
                tables=[
                    ExtractedTable(
                        headers=["Quarter", "Total"],
                        rows=[["Q1", "100"]],
                        location=SourceLocation(sheet_name="Summary", row_start=2, row_end=3),
                    )
                ],
            ),
            metadata={"sheet_count": 1},
            warnings=["Empty trailing rows skipped."],
        )
        assert result.document_id == doc_id
        assert result.status == ExtractionStatus.PARTIAL
        assert result.status.value not in {s.value for s in DocumentStatus}


class TestExtractorRegistry:
    def test_register_lookup_and_conflict_prevention(self) -> None:
        registry = ExtractorRegistry()
        extractor = _TestDummyExtractor()
        registry.register(extractor)

        assert registry.has_extractor(DocumentType.PDF) is True
        assert registry.has_extractor(DocumentType.DOCX) is False
        assert registry.get_extractor(DocumentType.PDF) is extractor
        assert registry.registered_types() == frozenset({DocumentType.PDF})

        with pytest.raises(ExtractorRegistrationError):
            registry.register(_TestDummyExtractor())

        replacement = _TestDummyExtractor()
        registry.register(replacement, override=True)
        assert registry.get_extractor(DocumentType.PDF) is replacement

    def test_missing_extractor_raises_explicit_error(self) -> None:
        registry = ExtractorRegistry()
        with pytest.raises(ExtractorNotFoundError):
            registry.get_extractor(DocumentType.CSV)

    def test_empty_supported_types_rejected(self) -> None:
        class _EmptyExtractor(BaseExtractor):
            name = "empty"
            supported_types = frozenset()

            def extract(self, extraction_input: ExtractionInput) -> ExtractionResult:
                raise NotImplementedError

        registry = ExtractorRegistry()
        with pytest.raises(ExtractorRegistrationError):
            registry.register(_EmptyExtractor())


class TestDocumentTypeDetector:
    def test_detects_valid_stored_document(self, tmp_path: Path) -> None:
        settings = _make_settings(tmp_path)
        storage = StorageService(settings)
        docs_dir = storage.documents_dir
        docs_dir.mkdir(parents=True, exist_ok=True)
        (docs_dir / "sample.pdf").write_bytes(b"%PDF-1.4\n")

        detector = DocumentTypeDetector(storage)
        detected = detector.detect(_make_document())
        assert detected.document_type == DocumentType.PDF
        assert detected.normalized_extension == ".pdf"
        assert detected.file_path == (docs_dir / "sample.pdf").resolve()

    def test_missing_file_raises_document_file_missing(self, tmp_path: Path) -> None:
        detector = DocumentTypeDetector(StorageService(_make_settings(tmp_path)))
        with pytest.raises(DocumentFileMissingError):
            detector.detect(_make_document(storage_path="documents/nonexistent.pdf"))

        with pytest.raises(DocumentFileMissingError):
            detector.detect(_make_document(storage_path=None))

    def test_unsupported_extension_rejected(self, tmp_path: Path) -> None:
        storage = StorageService(_make_settings(tmp_path))
        storage.documents_dir.mkdir(parents=True, exist_ok=True)
        (storage.documents_dir / "bad.exe").write_bytes(b"MZ")

        detector = DocumentTypeDetector(storage)
        doc = _make_document(
            original_filename="bad.exe",
            file_extension="exe",
            storage_path="documents/bad.exe",
            mime_type="application/octet-stream",
        )
        with pytest.raises(UnsupportedMediaTypeError):
            detector.detect(doc)

    def test_inconsistent_metadata_rejected(self, tmp_path: Path) -> None:
        storage = StorageService(_make_settings(tmp_path))
        storage.documents_dir.mkdir(parents=True, exist_ok=True)
        (storage.documents_dir / "actual.txt").write_text("hello", encoding="utf-8")

        detector = DocumentTypeDetector(storage)
        doc = _make_document(
            original_filename="report.pdf",
            file_extension="pdf",
            storage_path="documents/actual.txt",
        )
        with pytest.raises(InconsistentDocumentMetadataError):
            detector.detect(doc)
