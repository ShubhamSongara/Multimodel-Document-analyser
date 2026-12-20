"""Central document-type detection and stored-file verification."""

from dataclasses import dataclass
from pathlib import Path

from app.core.exceptions import (
    DocumentFileMissingError,
    InconsistentDocumentMetadataError,
    StorageError,
    UnsupportedMediaTypeError,
)
from app.core.supported_formats import get_supported_format, normalize_extension
from app.extraction.types import DocumentType, get_document_type_for_format
from app.models.document import Document
from app.services.storage_service import StorageService


@dataclass(frozen=True, slots=True)
class DetectedDocument:
    """Verified stored file path and canonical DocumentType for an existing document."""

    document_type: DocumentType
    file_path: Path
    normalized_extension: str


class DocumentTypeDetector:
    """Detects and verifies a document's type and stored file using Phase 3 services."""

    def __init__(self, storage_service: StorageService) -> None:
        self._storage = storage_service

    def detect(self, document: Document) -> DetectedDocument:
        """Resolve stored file, validate existence, and verify format consistency."""
        if not document.storage_path:
            raise DocumentFileMissingError("Document does not have a stored file path.")

        try:
            file_path = self._storage.resolve_storage_key(document.storage_path)
        except StorageError as exc:
            raise InconsistentDocumentMetadataError(
                "Document storage path is invalid."
            ) from exc

        if not file_path.exists() or not file_path.is_file():
            raise DocumentFileMissingError("Stored document file does not exist.")

        meta_ext = normalize_extension(document.file_extension)
        storage_ext = normalize_extension(file_path.suffix)
        original_ext = normalize_extension(Path(document.original_filename).suffix)

        if not meta_ext:
            raise InconsistentDocumentMetadataError("Document file_extension is missing.")

        meta_format = get_supported_format(meta_ext)
        if meta_format is None:
            raise UnsupportedMediaTypeError(
                f"Unsupported document extension: {meta_ext}"
            )

        if not storage_ext:
            raise InconsistentDocumentMetadataError(
                "Stored document file is missing an extension."
            )

        storage_format = get_supported_format(storage_ext)
        if storage_format is None:
            raise UnsupportedMediaTypeError(
                f"Unsupported stored file extension: {storage_ext}"
            )

        meta_type = get_document_type_for_format(meta_format)
        storage_type = get_document_type_for_format(storage_format)

        if meta_ext != storage_ext or meta_type != storage_type:
            raise InconsistentDocumentMetadataError(
                "Document metadata extension does not match the stored file extension."
            )

        if original_ext:
            original_format = get_supported_format(original_ext)
            if (
                original_format is None
                or get_document_type_for_format(original_format) != meta_type
            ):
                raise InconsistentDocumentMetadataError(
                    "Document original filename extension does not match document metadata."
                )

        return DetectedDocument(
            document_type=meta_type,
            file_path=file_path,
            normalized_extension=meta_ext,
        )
