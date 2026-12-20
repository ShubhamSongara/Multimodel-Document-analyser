"""Abstract base interface that all format-specific extractors must implement."""

from abc import ABC, abstractmethod
from typing import ClassVar

from app.extraction.schemas import ExtractionResult
from app.extraction.types import DocumentType, ExtractionInput


class BaseExtractor(ABC):
    """Common contract for all Phase 4 document extractors."""

    name: ClassVar[str] = "base"
    supported_types: ClassVar[frozenset[DocumentType]] = frozenset()

    def supports(self, document_type: DocumentType) -> bool:
        """Return True if this extractor handles the given DocumentType."""
        return document_type in self.supported_types

    @abstractmethod
    def extract(self, extraction_input: ExtractionInput) -> ExtractionResult:
        """Extract normalized content and metadata from a validated stored document."""
