"""Centralized extractor registry and DocumentType router."""

from app.core.exceptions import ExtractorNotFoundError, ExtractorRegistrationError
from app.extraction.base import BaseExtractor
from app.extraction.types import DocumentType


class ExtractorRegistry:
    """Maps canonical DocumentTypes to registered BaseExtractor implementations."""

    def __init__(self) -> None:
        self._extractors: dict[DocumentType, BaseExtractor] = {}

    def register(self, extractor: BaseExtractor, *, override: bool = False) -> None:
        """Register an extractor for all of its supported DocumentTypes."""
        if not isinstance(extractor, BaseExtractor):
            raise ExtractorRegistrationError("Extractor must inherit from BaseExtractor.")

        if not extractor.supported_types:
            raise ExtractorRegistrationError(
                f"Extractor {extractor.name!r} must declare at least one supported DocumentType."
            )

        if not override:
            conflicts = [
                doc_type
                for doc_type in extractor.supported_types
                if doc_type in self._extractors
            ]
            if conflicts:
                conflict_names = ", ".join(sorted(str(c) for c in conflicts))
                raise ExtractorRegistrationError(
                    f"Extractor already registered for document type(s): {conflict_names}."
                )

        for doc_type in extractor.supported_types:
            self._extractors[doc_type] = extractor

    def get_extractor(self, document_type: DocumentType) -> BaseExtractor:
        """Return the registered extractor for document_type or raise ExtractorNotFoundError."""
        extractor = self._extractors.get(document_type)
        if extractor is None:
            raise ExtractorNotFoundError(
                f"No extractor is registered for document type '{document_type.value}'."
            )
        return extractor

    def has_extractor(self, document_type: DocumentType) -> bool:
        """Return True if an extractor is registered for document_type."""
        return document_type in self._extractors

    def registered_types(self) -> frozenset[DocumentType]:
        """Return all DocumentTypes that currently have a registered extractor."""
        return frozenset(self._extractors.keys())
