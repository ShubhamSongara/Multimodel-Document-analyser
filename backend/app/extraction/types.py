"""Common document-processing types and standardized extraction input contract."""

import uuid
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from app.core.supported_formats import (
    SUPPORTED_FORMATS,
    SupportedFormat,
    get_supported_format,
    normalize_extension,
)


class DocumentType(StrEnum):
    """Canonical document types used for extractor routing."""

    PDF = "pdf"
    DOCX = "docx"
    XLSX = "xlsx"
    CSV = "csv"
    TXT = "txt"
    MARKDOWN = "markdown"
    IMAGE = "image"


FORMAT_ID_TO_DOCUMENT_TYPE: dict[str, DocumentType] = {
    "pdf": DocumentType.PDF,
    "docx": DocumentType.DOCX,
    "xlsx": DocumentType.XLSX,
    "csv": DocumentType.CSV,
    "txt": DocumentType.TXT,
    "markdown": DocumentType.MARKDOWN,
    "png": DocumentType.IMAGE,
    "jpg": DocumentType.IMAGE,
    "jpeg": DocumentType.IMAGE,
}


def _validate_format_mapping() -> None:
    """Ensure every Phase 3 supported format maps to a canonical DocumentType."""
    missing = [
        fmt.format_id
        for fmt in SUPPORTED_FORMATS
        if fmt.format_id not in FORMAT_ID_TO_DOCUMENT_TYPE
    ]
    if missing:
        raise ValueError(f"Unmapped supported formats in extraction types: {missing}")


_validate_format_mapping()


def get_document_type_for_format(fmt: SupportedFormat) -> DocumentType:
    """Return the canonical DocumentType for a registered SupportedFormat."""
    doc_type = FORMAT_ID_TO_DOCUMENT_TYPE.get(fmt.format_id)
    if doc_type is None:
        raise ValueError(f"Unsupported format_id for extraction: {fmt.format_id!r}")
    return doc_type


def get_document_type_for_extension(extension: str) -> DocumentType | None:
    """Resolve a file extension (case-insensitive) to a DocumentType, or None if unsupported."""
    fmt = get_supported_format(extension)
    if fmt is None:
        return None
    return get_document_type_for_format(fmt)


@dataclass(frozen=True, slots=True)
class ExtractionInput:
    """Standardized, server-resolved input passed to all document extractors."""

    document_id: uuid.UUID
    document_type: DocumentType
    file_path: Path
    original_filename: str
    file_extension: str
    mime_type: str
    file_size_bytes: int
    checksum: str | None = None

    def __post_init__(self) -> None:
        if self.file_size_bytes < 0:
            raise ValueError("file_size_bytes must be non-negative.")
        normalized_ext = normalize_extension(self.file_extension)
        if not normalized_ext:
            raise ValueError("file_extension must be non-empty.")
        object.__setattr__(self, "file_extension", normalized_ext)
