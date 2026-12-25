"""Phase 8 Stage 8.3 backend citation construction and canonical validation."""

import re
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.document_status import DocumentStatus
from app.generation.schemas import CitationItem, EvidenceItem
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.vector_store.sync_status import VectorSyncStatus

_MAX_QUOTE_CHARS = 280


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def validate_or_extract_quote(
    *,
    proposed_quote: str | None,
    canonical_content: str,
) -> tuple[str, bool]:
    """Validate proposed_quote against canonical_content or extract an exact excerpt.

    Returns (verified_quote, is_excerpt). Never fabricates text outside canonical_content.
    """
    clean_canonical = canonical_content.strip()
    if not clean_canonical:
        return "", True

    if proposed_quote and proposed_quote.strip():
        candidate = proposed_quote.strip()
        if candidate in canonical_content:
            if len(candidate) <= _MAX_QUOTE_CHARS:
                return candidate, False
            return candidate[:_MAX_QUOTE_CHARS].rstrip(), True

        norm_candidate = _normalize_ws(candidate)
        norm_canonical = _normalize_ws(canonical_content)
        if norm_candidate and norm_candidate in norm_canonical:
            if len(norm_candidate) <= _MAX_QUOTE_CHARS:
                return norm_candidate, False
            return norm_candidate[:_MAX_QUOTE_CHARS].rstrip(), True

    # Fallback: return a verbatim leading excerpt from canonical_content
    if len(clean_canonical) <= _MAX_QUOTE_CHARS:
        return clean_canonical, True
    return clean_canonical[:_MAX_QUOTE_CHARS].rstrip(), True


class CitationBuilder:
    """Constructs verified CitationItem objects strictly from canonical DB records."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def build_for_evidence(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        supplied_evidence: dict[str, EvidenceItem],
        requested_evidence_ids: list[str],
        proposed_quotes: list[str] | None = None,
        citation_counter_start: int = 1,
    ) -> tuple[list[CitationItem], list[str], list[str]]:
        """Validate evidence IDs against supplied context and PostgreSQL records.

        Returns (valid_citations, invalid_evidence_ids, warnings).
        """
        valid_citations: list[CitationItem] = []
        invalid_ids: list[str] = []
        warnings: list[str] = []
        counter = citation_counter_start

        for idx, raw_eid in enumerate(requested_evidence_ids):
            eid = raw_eid.strip()
            ev = supplied_evidence.get(eid)
            if ev is None:
                invalid_ids.append(eid)
                warnings.append(f"Rejected unknown or unsupplied evidence_id '{eid}'.")
                continue

            if ev.workspace_id != workspace_id:
                invalid_ids.append(eid)
                warnings.append(f"Rejected evidence_id '{eid}' outside authorized workspace.")
                continue

            # Re-verify canonical PostgreSQL DocumentChunk + Document
            row = self._db.execute(
                select(DocumentChunk, Document)
                .join(
                    Document,
                    (DocumentChunk.document_id == Document.id)
                    & (DocumentChunk.workspace_id == Document.workspace_id)
                    & (DocumentChunk.user_id == Document.user_id),
                )
                .where(
                    DocumentChunk.id == ev.chunk_id,
                    DocumentChunk.document_id == ev.document_id,
                    DocumentChunk.workspace_id == workspace_id,
                    DocumentChunk.user_id == user_id,
                    Document.status == DocumentStatus.COMPLETED.value,
                    Document.vector_sync_status != VectorSyncStatus.DELETE_PENDING.value,
                )
            ).first()

            if row is None:
                invalid_ids.append(eid)
                warnings.append(
                    f"Rejected citation for evidence_id '{eid}': canonical chunk or "
                    "document is missing, deleted, or unauthorized."
                )
                continue

            chunk_row, doc_row = row
            if (
                chunk_row.page_number != ev.page_number
                or chunk_row.sheet_name != ev.sheet_name
                or chunk_row.row_start != ev.row_start
                or chunk_row.row_end != ev.row_end
            ):
                invalid_ids.append(eid)
                warnings.append(
                    f"Rejected citation for evidence_id '{eid}': source location metadata "
                    "does not match canonical PostgreSQL record."
                )
                continue

            proposed_q = (
                proposed_quotes[idx]
                if proposed_quotes and idx < len(proposed_quotes)
                else None
            )
            verified_quote, is_excerpt = validate_or_extract_quote(
                proposed_quote=proposed_q,
                canonical_content=chunk_row.content,
            )

            valid_citations.append(
                CitationItem(
                    citation_id=f"C{counter}",
                    evidence_id=eid,
                    chunk_id=chunk_row.id,
                    document_id=doc_row.id,
                    document_name=doc_row.original_filename,
                    source_file=ev.source_file,
                    page_number=chunk_row.page_number,
                    sheet_name=chunk_row.sheet_name,
                    row_start=chunk_row.row_start,
                    row_end=chunk_row.row_end,
                    section_heading=chunk_row.section_heading,
                    chunk_type=str(chunk_row.chunk_type or ev.chunk_type),
                    supporting_quote=verified_quote,
                    is_excerpt=is_excerpt,
                )
            )
            counter += 1

        return valid_citations, invalid_ids, warnings
