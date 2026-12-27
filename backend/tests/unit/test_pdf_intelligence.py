"""Unit tests for Stage 10.1 PDF Intelligence (inspection, combiner, Vision, errors)."""

import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pymupdf

from app.core.config import Settings
from app.extraction.extractors.pdf_extractor import PdfExtractor
from app.extraction.pdf.inspector import NativeTextBlock, PdfPageInspection
from app.extraction.pdf.ocr_combiner import combine_native_and_ocr
from app.extraction.pdf.vision_analyzer import (
    PdfPageVisionAnalysis,
    analyze_page_with_vision,
    should_invoke_vision,
)
from app.extraction.schemas import (
    ExtractionStatus,
    PageClassification,
    PageExtractionMethod,
)
from app.extraction.services.ocr_service import OcrLine, OcrPageResult, OcrService
from app.extraction.services.vision_service import GeminiVisionService, VisionResult
from app.extraction.types import DocumentType, ExtractionInput


def _settings(**overrides) -> Settings:
    base = {
        "APP_NAME": "Test",
        "APP_ENV": "test",
        "DEBUG": False,
        "DATABASE_URL": "postgresql+psycopg://u:p@localhost:5432/d",
        "JWT_SECRET_KEY": "test-only-jwt-secret-key-at-least-32-chars",
        "GEMINI_API_KEY": "fake-key",
        "PDF_VISION_ENABLED": True,
        "PDF_VISION_MIN_OCR_CONFIDENCE": 0.65,
        "PDF_VISION_MAX_PAGES_PER_DOC": 5,
    }
    base.update(overrides)
    return Settings(**base)


class TestOcrCombiner:
    """Verify native + OCR merging and duplicate prevention."""

    def test_deduplicates_overlapping_ocr_lines_and_keeps_new_regions(self) -> None:
        native_blocks = [
            NativeTextBlock(
                text="Quarterly Revenue Summary\nTotal: ₹12,50,000",
                bbox=[50.0, 50.0, 400.0, 110.0],
                block_index=0,
            )
        ]
        # At 144 DPI, scale = 72/144 = 0.5 -> [100, 100, 700, 200] maps to [50, 50, 350, 100]
        ocr_res = OcrPageResult(
            lines=[
                OcrLine(
                    text="Quarterly Revenue Summary",
                    confidence=0.95,
                    bbox=[100.0, 100.0, 700.0, 150.0],
                ),
                OcrLine(
                    text="Scanned Signature: Dr. Aarav Deshmukh",
                    confidence=0.91,
                    bbox=[100.0, 600.0, 700.0, 660.0],
                ),
            ],
            average_confidence=0.93,
        )
        combined = combine_native_and_ocr(
            native_blocks=native_blocks,
            ocr_result=ocr_res,
            render_dpi=144,
        )
        assert combined.deduplicated_count == 1
        assert len(combined.kept_ocr_lines) == 1
        assert "Dr. Aarav Deshmukh" in combined.ocr_text
        assert combined.combined_text.count("Quarterly Revenue Summary") == 1


class TestConditionalVision:
    """Verify deterministic Vision invocation rules and structured parsing."""

    def test_skips_normal_digital_and_invokes_on_low_confidence_scan(self) -> None:
        cfg = _settings()
        digital_with_photo = PdfPageInspection(
            page_index=0,
            page_number=1,
            width=612.0,
            height=792.0,
            rotation=0,
            native_text="A" * 200,
            native_char_count=200,
            image_count=1,
            image_coverage_ratio=0.15,
            classification=PageClassification.DIGITAL,
        )
        assert not should_invoke_vision(
            inspection=digital_with_photo,
            tables=[],
            ocr_result=None,
            settings=cfg,
            vision_pages_used=0,
        ).invoke

        low_conf_scan = PdfPageInspection(
            page_index=1,
            page_number=2,
            width=612.0,
            height=792.0,
            rotation=0,
            native_text="",
            native_char_count=0,
            image_count=1,
            image_coverage_ratio=0.90,
            classification=PageClassification.SCANNED,
        )
        decision = should_invoke_vision(
            inspection=low_conf_scan,
            tables=[],
            ocr_result=OcrPageResult(
                lines=[OcrLine(text="blurry", confidence=0.40, bbox=[0, 0, 10, 10])],
                average_confidence=0.40,
            ),
            settings=cfg,
            vision_pages_used=0,
        )
        assert decision.invoke is True

        # Budget guard stops invocation when limit reached
        assert not should_invoke_vision(
            inspection=low_conf_scan,
            tables=[],
            ocr_result=OcrPageResult(failed=True),
            settings=cfg,
            vision_pages_used=5,
        ).invoke

    def test_structured_vision_parsing_and_malformed_fallback(self) -> None:
        payload = PdfPageVisionAnalysis(
            layout_type="two_column_with_diagram",
            reading_order_notes="Read left column top-to-bottom, then right column.",
            diagram_context="Bar chart comparing Q1-Q4 revenue.",
        )
        svc_ok = GeminiVisionService(settings=_settings())
        svc_ok.analyze_image_bytes = lambda **_kw: VisionResult(  # type: ignore[method-assign]
            description=json.dumps(payload.model_dump()),
            model="gemini-3.5-flash-lite",
        )
        text, warns = analyze_page_with_vision(
            vision_service=svc_ok,
            image_bytes=b"png",
            page_number=1,
        )
        assert text is not None
        assert "two_column_with_diagram" in text
        assert warns == []

        svc_bad = GeminiVisionService(settings=_settings())
        svc_bad.analyze_image_bytes = lambda **_kw: VisionResult(  # type: ignore[method-assign]
            description="Unstructured fallback text",
            model="gemini-3.5-flash-lite",
        )
        text2, warns2 = analyze_page_with_vision(
            vision_service=svc_bad,
            image_bytes=b"png",
            page_number=2,
        )
        assert text2 == "Unstructured fallback text"
        assert len(warns2) == 1


class TestPdfPageFailureIsolation:
    """Verify one page's OCR failure does not crash valid pages."""

    def test_ocr_failure_on_page_2_preserves_page_1_and_page_order(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "mixed_fail.pdf"
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((72, 72), "Page 1 has plenty of native digital text for extraction.")
        p2 = doc.new_page()
        # Blank page with tiny text and no OCR success -> simulate scanned via 1x1 image
        from PIL import Image

        img_path = tmp_path / "tiny.png"
        Image.new("RGB", (200, 200), color="white").save(img_path)
        p2.insert_image(pymupdf.Rect(20, 20, 580, 760), filename=str(img_path))
        doc.save(pdf_path)
        doc.close()

        class _FailingOcr(OcrService):
            def extract_from_path(self, image_path: Path) -> OcrPageResult:
                return OcrPageResult(failed=True, warnings=["OCR engine timeout"])

            def extract_from_bytes(self, image_bytes: bytes) -> OcrPageResult:
                return OcrPageResult(failed=True, warnings=["OCR engine timeout"])

        extractor = PdfExtractor(ocr_service=_FailingOcr(), settings=_settings())
        res = extractor.extract(
            ExtractionInput(
                document_id=uuid.uuid4(),
                document_type=DocumentType.PDF,
                file_path=pdf_path,
                original_filename=pdf_path.name,
                file_extension=".pdf",
                mime_type="application/pdf",
                file_size_bytes=pdf_path.stat().st_size,
            )
        )
        assert res.file_type == DocumentType.PDF
        assert res.status == ExtractionStatus.PARTIAL
        assert len(res.content.pages) == 2
        assert res.content.pages[0].page_number == 1
        assert res.content.pages[0].extraction_method == PageExtractionMethod.NATIVE_TEXT
        assert res.content.pages[1].page_number == 2
        assert res.content.pages[1].status == ExtractionStatus.FAILED
        assert SimpleNamespace(ok=True).ok
