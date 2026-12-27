"""Stage 10.1 PDF Intelligence extractor: page-level inspection, tables, OCR, and Vision."""

from typing import Any, ClassVar

import pymupdf

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.extraction.base import BaseExtractor
from app.extraction.pdf.inspector import inspect_pdf_page
from app.extraction.pdf.ocr_combiner import combine_native_and_ocr
from app.extraction.pdf.table_extractor import extract_tables_from_page
from app.extraction.pdf.vision_analyzer import analyze_page_with_vision, should_invoke_vision
from app.extraction.schemas import (
    ExtractedContent,
    ExtractedPageInfo,
    ExtractedTable,
    ExtractionResult,
    ExtractionStatus,
    PageClassification,
    PageExtractionMethod,
    SourceLocation,
    TextSegment,
)
from app.extraction.services.ocr_service import OcrPageResult, OcrService
from app.extraction.services.vision_service import GeminiVisionService
from app.extraction.types import DocumentType, ExtractionInput

logger = get_logger(__name__)

MIN_NATIVE_TEXT_CHARS = 30


class PdfExtractor(BaseExtractor):
    """Extracts page-level text, structured tables, OCR, and conditional Vision from PDFs."""

    name: ClassVar[str] = "pdf_extractor"
    supported_types: ClassVar[frozenset[DocumentType]] = frozenset({DocumentType.PDF})

    def __init__(
        self,
        *,
        ocr_service: OcrService | None = None,
        vision_service: GeminiVisionService | None = None,
        min_native_text_chars: int | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._ocr_service = ocr_service
        self._vision_service = vision_service
        self._min_native_text_chars = (
            min_native_text_chars
            if min_native_text_chars is not None
            else self._settings.PDF_MIN_NATIVE_TEXT_CHARS
        )

    def extract(self, extraction_input: ExtractionInput) -> ExtractionResult:
        """Process PDF page-by-page preserving order, tables, OCR, and Vision provenance."""
        warnings: list[str] = []
        segments: list[TextSegment] = []
        all_tables: list[ExtractedTable] = []
        page_records: list[ExtractedPageInfo] = []

        if extraction_input.file_size_bytes == 0 or extraction_input.file_path.stat().st_size == 0:
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.PDF,
                status=ExtractionStatus.FAILED,
                metadata={"page_count": 0},
                warnings=["PDF file is empty (0 bytes)."],
            )

        try:
            doc = pymupdf.open(extraction_input.file_path)
        except Exception as exc:
            logger.warning(
                "Failed to open PDF document_id=%s (%s).",
                extraction_input.document_id,
                exc.__class__.__name__,
            )
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.PDF,
                status=ExtractionStatus.FAILED,
                metadata={"error_type": exc.__class__.__name__},
                warnings=["PDF file is corrupted or unreadable."],
            )

        try:
            raw_meta = doc.metadata or {}
            page_count = doc.page_count
            metadata: dict[str, Any] = {
                "page_count": page_count,
                "is_encrypted": bool(doc.is_encrypted),
                "needs_password": bool(doc.needs_pass),
                "title": raw_meta.get("title") or None,
                "author": raw_meta.get("author") or None,
                "subject": raw_meta.get("subject") or None,
                "creator": raw_meta.get("creator") or None,
                "producer": raw_meta.get("producer") or None,
            }

            if doc.needs_pass:
                return ExtractionResult(
                    document_id=extraction_input.document_id,
                    file_type=DocumentType.PDF,
                    status=ExtractionStatus.FAILED,
                    metadata=metadata,
                    warnings=["PDF is password-protected and cannot be decrypted without a key."],
                )

            if page_count == 0:
                return ExtractionResult(
                    document_id=extraction_input.document_id,
                    file_type=DocumentType.PDF,
                    status=ExtractionStatus.FAILED,
                    metadata=metadata,
                    warnings=["PDF contains 0 pages."],
                )

            empty_pages: list[int] = []
            image_pages_without_text: list[int] = []
            scanned_pages: list[int] = []
            mixed_pages: list[int] = []
            ocr_pages: list[int] = []
            ocr_failed_pages: list[int] = []
            vision_pages: list[int] = []
            page_classifications: dict[int, str] = {}

            for page_idx in range(page_count):
                page_number = page_idx + 1
                page = doc.load_page(page_idx)
                page_warnings: list[str] = []

                inspection = inspect_pdf_page(
                    page,
                    page_index=page_idx,
                    min_native_text_chars=self._min_native_text_chars,
                    scanned_image_coverage_threshold=(
                        self._settings.PDF_SCANNED_IMAGE_COVERAGE_THRESHOLD
                    ),
                )
                page_classifications[page_number] = inspection.classification.value

                if inspection.classification == PageClassification.SCANNED:
                    scanned_pages.append(page_number)
                elif inspection.classification == PageClassification.MIXED:
                    mixed_pages.append(page_number)

                # Extract structured tables on non-empty digital/mixed pages
                page_tables: list[ExtractedTable] = []
                page_table_indices: list[int] = []
                if inspection.classification in {
                    PageClassification.DIGITAL,
                    PageClassification.MIXED,
                }:
                    page_tables = extract_tables_from_page(
                        page,
                        document_id=extraction_input.document_id,
                        page_number=page_number,
                    )
                    for tbl in page_tables:
                        global_idx = len(all_tables)
                        all_tables.append(tbl)
                        page_table_indices.append(global_idx)

                # Render page image only when OCR or Vision may need it
                rendered_png: bytes | None = None
                needs_ocr = (
                    self._ocr_service is not None
                    and inspection.classification
                    in {PageClassification.SCANNED, PageClassification.MIXED}
                )

                ocr_result: OcrPageResult | None = None
                if needs_ocr and self._ocr_service is not None:
                    pixmap = page.get_pixmap(dpi=self._settings.PDF_RENDER_DPI)
                    rendered_png = pixmap.tobytes("png")
                    pixmap = None
                    ocr_result = self._ocr_service.extract_from_bytes(rendered_png)
                    page_warnings.extend(f"Page {page_number}: {w}" for w in ocr_result.warnings)
                    if ocr_result.failed:
                        ocr_failed_pages.append(page_number)

                # Combine native text + OCR without duplication
                native_text = inspection.native_text
                ocr_text = ""
                combined_text = native_text
                extraction_method = PageExtractionMethod.NO_TEXT_EXTRACTED

                if ocr_result is not None and not ocr_result.failed and ocr_result.lines:
                    combined = combine_native_and_ocr(
                        native_blocks=inspection.native_blocks,
                        ocr_result=ocr_result,
                        render_dpi=self._settings.PDF_RENDER_DPI,
                    )
                    native_text = combined.native_text
                    ocr_text = combined.ocr_text
                    combined_text = combined.combined_text

                    if combined.kept_ocr_lines:
                        ocr_pages.append(page_number)

                    if native_text and combined.kept_ocr_lines:
                        extraction_method = PageExtractionMethod.NATIVE_PLUS_OCR
                    elif combined.kept_ocr_lines:
                        extraction_method = PageExtractionMethod.OCR
                    elif native_text:
                        extraction_method = PageExtractionMethod.NATIVE_TEXT

                    # Emit native blocks first, then non-overlapping OCR lines
                    for b_idx, block in enumerate(inspection.native_blocks):
                        segments.append(
                            TextSegment(
                                text=block.text,
                                location=SourceLocation(
                                    page_number=page_number,
                                    block_index=b_idx,
                                    bbox=block.bbox,
                                ),
                                segment_type="page_text",
                            )
                        )
                    base_idx = len(inspection.native_blocks)
                    for o_idx, line in enumerate(combined.kept_ocr_lines):
                        segments.append(
                            TextSegment(
                                text=line.text,
                                location=SourceLocation(
                                    page_number=page_number,
                                    block_index=base_idx + o_idx,
                                    bbox=line.bbox,
                                    confidence=line.confidence,
                                ),
                                segment_type="ocr_text",
                            )
                        )
                elif native_text:
                    extraction_method = PageExtractionMethod.NATIVE_TEXT
                    for b_idx, block in enumerate(inspection.native_blocks):
                        segments.append(
                            TextSegment(
                                text=block.text,
                                location=SourceLocation(
                                    page_number=page_number,
                                    block_index=b_idx,
                                    bbox=block.bbox,
                                ),
                                segment_type="page_text",
                            )
                        )

                # Conditional Gemini Vision for complex layouts / low-confidence scans
                vision_description: str | None = None
                if self._vision_service is not None:
                    decision = should_invoke_vision(
                        inspection=inspection,
                        tables=page_tables,
                        ocr_result=ocr_result,
                        settings=self._settings,
                        vision_pages_used=len(vision_pages),
                    )
                    if decision.invoke:
                        if rendered_png is None:
                            pixmap = page.get_pixmap(dpi=self._settings.PDF_RENDER_DPI)
                            rendered_png = pixmap.tobytes("png")
                            pixmap = None
                        v_text, v_warnings = analyze_page_with_vision(
                            vision_service=self._vision_service,
                            image_bytes=rendered_png,
                            page_number=page_number,
                        )
                        page_warnings.extend(v_warnings)
                        if v_text:
                            vision_pages.append(page_number)
                            vision_description = v_text
                            if extraction_method == PageExtractionMethod.NO_TEXT_EXTRACTED:
                                extraction_method = PageExtractionMethod.VISION_ASSISTED
                            segments.append(
                                TextSegment(
                                    text=v_text,
                                    location=SourceLocation(page_number=page_number),
                                    segment_type="vision_layout_description",
                                )
                            )

                page_status = ExtractionStatus.SUCCESS
                if not combined_text and not vision_description:
                    empty_pages.append(page_number)
                    if inspection.image_count > 0:
                        image_pages_without_text.append(page_number)
                    if inspection.classification == PageClassification.EMPTY:
                        page_status = ExtractionStatus.PARTIAL
                        page_warnings.append(
                            f"Page {page_number} is empty or has no extractable text."
                        )
                    elif page_number in ocr_failed_pages:
                        page_status = ExtractionStatus.FAILED
                    else:
                        page_status = ExtractionStatus.PARTIAL
                        page_warnings.append(
                            f"Page {page_number} yielded no extractable text."
                        )
                elif page_number in ocr_failed_pages:
                    page_status = ExtractionStatus.PARTIAL

                warnings.extend(page_warnings)
                page_records.append(
                    ExtractedPageInfo(
                        document_id=extraction_input.document_id,
                        page_index=page_idx,
                        page_number=page_number,
                        width=inspection.width,
                        height=inspection.height,
                        rotation=inspection.rotation,
                        classification=inspection.classification,
                        extraction_method=extraction_method,
                        native_text=native_text,
                        ocr_text=ocr_text,
                        combined_text=combined_text,
                        vision_description=vision_description,
                        ocr_confidence=(
                            ocr_result.average_confidence if ocr_result is not None else None
                        ),
                        image_coverage_ratio=inspection.image_coverage_ratio,
                        text_block_count=len(inspection.native_blocks),
                        table_indices=page_table_indices,
                        warnings=page_warnings,
                        status=page_status,
                    )
                )

            metadata["empty_pages"] = empty_pages
            metadata["image_pages_without_text"] = image_pages_without_text
            metadata["scanned_pages"] = scanned_pages
            metadata["mixed_pages"] = mixed_pages
            metadata["ocr_pages"] = ocr_pages
            metadata["ocr_failed_pages"] = ocr_failed_pages
            metadata["vision_pages"] = vision_pages
            metadata["table_count"] = len(all_tables)
            metadata["page_classifications"] = page_classifications

            if not segments and not all_tables:
                overall_status = ExtractionStatus.FAILED
            elif empty_pages or ocr_failed_pages:
                overall_status = ExtractionStatus.PARTIAL
            else:
                overall_status = ExtractionStatus.SUCCESS

            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.PDF,
                status=overall_status,
                content=ExtractedContent(
                    segments=segments,
                    tables=all_tables,
                    pages=page_records,
                ),
                metadata=metadata,
                warnings=warnings,
            )
        finally:
            doc.close()
