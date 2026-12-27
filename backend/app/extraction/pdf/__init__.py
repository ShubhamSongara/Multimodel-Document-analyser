"""Stage 10.1 PDF intelligence helpers."""

from app.extraction.pdf.inspector import NativeTextBlock, PdfPageInspection, inspect_pdf_page
from app.extraction.pdf.ocr_combiner import CombinedPageText, combine_native_and_ocr
from app.extraction.pdf.table_extractor import extract_tables_from_page
from app.extraction.pdf.vision_analyzer import (
    PdfPageVisionAnalysis,
    VisionDecision,
    analyze_page_with_vision,
    should_invoke_vision,
)

__all__ = [
    "CombinedPageText",
    "NativeTextBlock",
    "PdfPageInspection",
    "PdfPageVisionAnalysis",
    "VisionDecision",
    "analyze_page_with_vision",
    "combine_native_and_ocr",
    "extract_tables_from_page",
    "inspect_pdf_page",
    "should_invoke_vision",
]
