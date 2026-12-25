"""Centralized query validation and safe normalization for Phase 7 retrieval."""

import unicodedata
import uuid
from dataclasses import dataclass

from app.core.config import Settings, get_settings
from app.core.exceptions import RetrievalValidationError


@dataclass(frozen=True, slots=True)
class ProcessedQuery:
    """Validated and safely normalized retrieval query parameters."""

    raw_query: str
    normalized_query: str
    top_k: int
    document_ids: list[uuid.UUID] | None


class QueryProcessor:
    """Validates and normalizes retrieval queries while preserving technical tokens."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def process(
        self,
        *,
        query: str,
        top_k: int | None = None,
        document_ids: list[uuid.UUID] | None = None,
    ) -> ProcessedQuery:
        """Validate query text, top_k bounds, and document filter list."""
        if not isinstance(query, str):
            raise RetrievalValidationError("Query must be a string.")

        # Apply NFC normalization and strip leading/trailing whitespace only;
        # internal symbols (C++, INV-2026-0045, ₹12,50,000, 98.75%) are preserved.
        normalized = unicodedata.normalize("NFC", query).strip()
        if not normalized:
            raise RetrievalValidationError("Query must not be empty or whitespace-only.")

        if len(normalized) > self._settings.RETRIEVAL_MAX_QUERY_LENGTH:
            raise RetrievalValidationError(
                f"Query exceeds maximum length of "
                f"{self._settings.RETRIEVAL_MAX_QUERY_LENGTH} characters."
            )

        effective_top_k = (
            top_k if top_k is not None else self._settings.RETRIEVAL_DEFAULT_TOP_K
        )
        if not isinstance(effective_top_k, int) or isinstance(effective_top_k, bool):
            raise RetrievalValidationError("top_k must be a positive integer.")
        if effective_top_k < 1 or effective_top_k > self._settings.RETRIEVAL_MAX_TOP_K:
            raise RetrievalValidationError(
                f"top_k must be between 1 and {self._settings.RETRIEVAL_MAX_TOP_K}."
            )

        deduped_doc_ids: list[uuid.UUID] | None = None
        if document_ids:
            seen: set[uuid.UUID] = set()
            deduped: list[uuid.UUID] = []
            for did in document_ids:
                if did not in seen:
                    seen.add(did)
                    deduped.append(did)
            deduped_doc_ids = deduped

        return ProcessedQuery(
            raw_query=query,
            normalized_query=normalized,
            top_k=effective_top_k,
            document_ids=deduped_doc_ids,
        )
