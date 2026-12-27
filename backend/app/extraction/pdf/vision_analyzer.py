"""Conditional Gemini Vision layout analysis for complex PDF pages."""

import json
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from app.core.config import Settings
from app.extraction.pdf.inspector import PdfPageInspection
from app.extraction.schemas import ExtractedTable, PageClassification
from app.extraction.services.ocr_service import OcrPageResult
from app.extraction.services.vision_service import GeminiVisionService

PDF_VISION_PROMPT = """Analyze this PDF page image for document layout and visual context.
STRICT GROUNDING RULES:
1. Describe ONLY what is visibly present on this page.
2. NEVER invent numbers, table values, dates, or page numbers.
3. Summarize the layout type, reading order, diagram/chart context, and irregular tables.
4. Return valid JSON matching the requested schema."""


class PdfPageVisionAnalysis(BaseModel):
    """Structured Vision output for a complex PDF page."""

    layout_type: str
    reading_order_notes: str = ""
    diagram_context: str = ""
    table_summary: str = ""
    confidence_note: str = ""


@dataclass(frozen=True, slots=True)
class VisionDecision:
    """Deterministic decision explaining whether Vision should be invoked."""

    invoke: bool
    reason: str


def should_invoke_vision(
    *,
    inspection: PdfPageInspection,
    tables: list[ExtractedTable],
    ocr_result: OcrPageResult | None,
    settings: Settings,
    vision_pages_used: int,
) -> VisionDecision:
    """Decide deterministically whether a PDF page requires Gemini Vision analysis."""
    if not settings.PDF_VISION_ENABLED:
        return VisionDecision(invoke=False, reason="PDF Vision disabled by configuration.")
    if vision_pages_used >= settings.PDF_VISION_MAX_PAGES_PER_DOC:
        return VisionDecision(invoke=False, reason="Per-document Vision page budget reached.")
    if inspection.classification == PageClassification.EMPTY:
        return VisionDecision(invoke=False, reason="Page is empty.")

    # 1. Mixed page with significant visual/diagram coverage and fragmented blocks
    if (
        inspection.classification == PageClassification.MIXED
        and inspection.image_coverage_ratio >= settings.PDF_SCANNED_IMAGE_COVERAGE_THRESHOLD
        and inspection.text_block_count if hasattr(inspection, "text_block_count") else False
    ):
        pass  # handled cleanly below using len(inspection.native_blocks)

    if (
        inspection.classification == PageClassification.MIXED
        and len(inspection.native_blocks) >= 5
    ):
        return VisionDecision(
            invoke=True,
            reason="Mixed page with significant visual regions and fragmented text blocks.",
        )

    # 2. Scanned page where OCR failed, returned empty, or had low average confidence
    if inspection.classification == PageClassification.SCANNED:
        if ocr_result is not None and (
            ocr_result.failed
            or not ocr_result.lines
            or (
                ocr_result.average_confidence is not None
                and ocr_result.average_confidence < settings.PDF_VISION_MIN_OCR_CONFIDENCE
            )
        ):
            return VisionDecision(
                invoke=True,
                reason="Scanned page had low-confidence or empty OCR output.",
            )

    # 3. Complex multi-column layout with embedded visual elements and no clean native tables
    if (
        inspection.has_multi_column_layout
        and inspection.image_count > 0
        and not tables
    ):
        return VisionDecision(
            invoke=True,
            reason="Complex multi-column layout with embedded visuals.",
        )

    return VisionDecision(invoke=False, reason="Native/OCR extraction sufficient.")


def _format_vision_text(parsed: PdfPageVisionAnalysis) -> str:
    parts = [f"Layout: {parsed.layout_type}"]
    if parsed.reading_order_notes.strip():
        parts.append(f"Reading order: {parsed.reading_order_notes.strip()}")
    if parsed.diagram_context.strip():
        parts.append(f"Visual/Diagram context: {parsed.diagram_context.strip()}")
    if parsed.table_summary.strip():
        parts.append(f"Visual table context: {parsed.table_summary.strip()}")
    if parsed.confidence_note.strip():
        parts.append(f"Note: {parsed.confidence_note.strip()}")
    return "\n".join(parts)


def analyze_page_with_vision(
    *,
    vision_service: GeminiVisionService,
    image_bytes: bytes,
    page_number: int,
) -> tuple[str | None, list[str]]:
    """Invoke GeminiVisionService and validate structured JSON output safely."""
    res = vision_service.analyze_image_bytes(
        image_bytes=image_bytes,
        mime_type="image/png",
        prompt=PDF_VISION_PROMPT,
        response_schema=PdfPageVisionAnalysis,
    )
    warnings = [f"Page {page_number}: {w}" for w in res.warnings]
    if res.failed or not res.description:
        return None, warnings

    raw = res.description.strip()
    try:
        parsed = PdfPageVisionAnalysis.model_validate(json.loads(raw))
        return _format_vision_text(parsed), warnings
    except (json.JSONDecodeError, ValidationError):
        # Safe fallback: keep unparsed description if Gemini returned plain text
        return raw, warnings + [
            f"Page {page_number}: Gemini Vision returned unstructured layout text."
        ]
