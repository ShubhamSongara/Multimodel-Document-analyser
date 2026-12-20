"""Common document extraction interface, types, registry, and normalized output."""

from app.extraction.base import BaseExtractor
from app.extraction.detector import DetectedDocument, DocumentTypeDetector
from app.extraction.factory import create_default_extractor_registry
from app.extraction.registry import ExtractorRegistry
from app.extraction.schemas import (
    ExtractedContent,
    ExtractedTable,
    ExtractionResult,
    ExtractionStatus,
    SourceLocation,
    TextSegment,
)
from app.extraction.types import (
    FORMAT_ID_TO_DOCUMENT_TYPE,
    DocumentType,
    ExtractionInput,
    get_document_type_for_extension,
    get_document_type_for_format,
)

__all__ = [
    "BaseExtractor",
    "DetectedDocument",
    "DocumentType",
    "DocumentTypeDetector",
    "ExtractedContent",
    "ExtractedTable",
    "ExtractionInput",
    "ExtractionResult",
    "ExtractionStatus",
    "ExtractorRegistry",
    "FORMAT_ID_TO_DOCUMENT_TYPE",
    "SourceLocation",
    "TextSegment",
    "create_default_extractor_registry",
    "get_document_type_for_extension",
    "get_document_type_for_format",
]
