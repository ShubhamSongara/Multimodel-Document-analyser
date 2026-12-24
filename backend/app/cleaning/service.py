"""Centralized, non-destructive Phase 5.1 document cleaning service."""

from copy import deepcopy

from app.cleaning.header_footer import remove_repeated_headers_and_footers
from app.cleaning.operations import (
    clean_table,
    normalize_line_breaks,
    normalize_whitespace,
    remove_extraction_artifacts,
)
from app.cleaning.schemas import CleanedDocument, CleaningConfig, CleaningSummary
from app.core.logging import get_logger
from app.extraction.schemas import (
    ExtractedContent,
    ExtractedTable,
    ExtractionResult,
    TextSegment,
)
from app.extraction.types import DocumentType

logger = get_logger(__name__)


class DocumentCleaner:
    """Cleans Phase 4 ExtractionResult outputs while preserving structure and provenance."""

    def __init__(self, config: CleaningConfig | None = None) -> None:
        self._config = config or CleaningConfig()

    def _clean_segment(
        self,
        segment: TextSegment,
        *,
        file_type: DocumentType,
    ) -> tuple[TextSegment | None, int]:
        """Clean a single TextSegment according to its type and source document format."""
        seg_type = segment.segment_type
        location_copy = (
            segment.location.model_copy(deep=True) if segment.location is not None else None
        )

        if seg_type == "code_block":
            no_artifacts, count = remove_extraction_artifacts(segment.text, preserve_code=True)
            cleaned_text = normalize_whitespace(no_artifacts, preserve_code=True)
            if not cleaned_text:
                return None, count
            return (
                TextSegment(text=cleaned_text, location=location_copy, segment_type=seg_type),
                count,
            )

        if seg_type == "visual_description":
            no_artifacts, count = remove_extraction_artifacts(segment.text, preserve_code=False)
            cleaned_text = normalize_line_breaks(no_artifacts, unwrap_soft_wraps=False)
            if not cleaned_text:
                return None, count
            return (
                TextSegment(text=cleaned_text, location=location_copy, segment_type=seg_type),
                count,
            )

        unwrap_soft = (
            file_type == DocumentType.PDF
            and seg_type == "page_text"
            and self._config.unwrap_pdf_soft_wraps
        )
        no_artifacts, count = remove_extraction_artifacts(segment.text, preserve_code=False)
        line_normalized = normalize_line_breaks(no_artifacts, unwrap_soft_wraps=unwrap_soft)
        cleaned_text = normalize_whitespace(line_normalized, preserve_indentation=True)

        if not cleaned_text:
            return None, count

        return (
            TextSegment(text=cleaned_text, location=location_copy, segment_type=seg_type),
            count,
        )

    def clean(self, extraction_result: ExtractionResult) -> CleanedDocument:
        """Return a non-destructive CleanedDocument from an ExtractionResult."""
        warnings = list(extraction_result.warnings)
        metadata = deepcopy(extraction_result.metadata)
        original_segments = extraction_result.content.segments
        original_tables = extraction_result.content.tables

        total_artifacts = 0
        working_segments: list[TextSegment] = []

        # Step 1: Pre-normalize line endings and artifacts per segment (with failure isolation)
        for idx, seg in enumerate(original_segments):
            try:
                is_code = seg.segment_type == "code_block"
                no_art, count = remove_extraction_artifacts(seg.text, preserve_code=is_code)
                total_artifacts += count
                working_segments.append(
                    TextSegment(
                        text=no_art,
                        location=seg.location.model_copy(deep=True) if seg.location else None,
                        segment_type=seg.segment_type,
                    )
                )
            except Exception as exc:
                logger.warning(
                    "Segment %d pre-cleaning failed for document_id=%s (%s); keeping original.",
                    idx,
                    extraction_result.document_id,
                    exc.__class__.__name__,
                )
                warnings.append(f"Cleaning skipped on segment {idx} due to unexpected error.")
                working_segments.append(seg.model_copy(deep=True))

        # Step 2: Conservative repeated header/footer removal for multi-page PDFs
        removed_headers: list[str] = []
        removed_footers: list[str] = []
        removed_hf_count = 0

        if extraction_result.file_type == DocumentType.PDF and working_segments:
            (
                working_segments,
                removed_headers,
                removed_footers,
                removed_hf_count,
            ) = remove_repeated_headers_and_footers(working_segments, self._config)
            if removed_hf_count > 0:
                warnings.append(
                    f"Removed {removed_hf_count} repeated header/footer occurrence(s)."
                )

        # Step 3: Format-aware line-break and whitespace normalization
        cleaned_segments: list[TextSegment] = []
        for idx, seg in enumerate(working_segments):
            try:
                cleaned_seg, count = self._clean_segment(
                    seg, file_type=extraction_result.file_type
                )
                total_artifacts += count
                if cleaned_seg is not None:
                    cleaned_segments.append(cleaned_seg)
            except Exception as exc:
                logger.warning(
                    "Segment %d cleaning failed for document_id=%s (%s); keeping original.",
                    idx,
                    extraction_result.document_id,
                    exc.__class__.__name__,
                )
                warnings.append(f"Cleaning failed on segment {idx}; preserved original text.")
                cleaned_segments.append(seg.model_copy(deep=True))

        # Step 4: Non-destructive table normalization
        cleaned_tables: list[ExtractedTable] = []
        for idx, table in enumerate(original_tables):
            try:
                cleaned_table, count = clean_table(table)
                total_artifacts += count
                cleaned_tables.append(cleaned_table)
            except Exception as exc:
                logger.warning(
                    "Table %d cleaning failed for document_id=%s (%s); keeping original.",
                    idx,
                    extraction_result.document_id,
                    exc.__class__.__name__,
                )
                warnings.append(f"Table {idx} cleaning failed; preserved original table.")
                cleaned_tables.append(table.model_copy(deep=True))

        summary = CleaningSummary(
            original_segment_count=len(original_segments),
            cleaned_segment_count=len(cleaned_segments),
            removed_header_footer_count=removed_hf_count,
            removed_headers=removed_headers,
            removed_footers=removed_footers,
            normalized_table_count=len(cleaned_tables),
            artifacts_removed_count=total_artifacts,
        )

        return CleanedDocument(
            document_id=extraction_result.document_id,
            file_type=extraction_result.file_type,
            extraction_status=extraction_result.status,
            content=ExtractedContent(segments=cleaned_segments, tables=cleaned_tables),
            metadata=metadata,
            warnings=warnings,
            cleaning_summary=summary,
        )
