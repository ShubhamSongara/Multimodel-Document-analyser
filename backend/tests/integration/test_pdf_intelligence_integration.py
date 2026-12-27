"""Integration tests for Stage 10.1 PDF Intelligence with real PyMuPDF, RapidOCR, and Phase 5."""

import io
import uuid
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from app.chunking.metadata_service import ChunkMetadataGenerator
from app.chunking.processor import DocumentChunker
from app.cleaning.service import DocumentCleaner
from app.core.config import Settings
from app.extraction.extractors.pdf_extractor import PdfExtractor
from app.extraction.schemas import (
    ExtractionStatus,
    PageClassification,
    PageExtractionMethod,
)
from app.extraction.services.ocr_service import RapidOcrService
from app.extraction.types import DocumentType, ExtractionInput


def _settings() -> Settings:
    return Settings(
        APP_NAME="Test",
        APP_ENV="test",
        DEBUG=False,
        DATABASE_URL="postgresql+psycopg://u:p@localhost:5432/d",
        JWT_SECRET_KEY="test-only-jwt-secret-key-at-least-32-chars",
        PDF_VISION_ENABLED=False,  # isolate local PyMuPDF + RapidOCR tests
    )


def _render_text_image(lines: list[str], *, width: int = 1200, height: int = 600) -> bytes:
    img = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 36)
    except OSError:
        font = ImageFont.load_default()
    y = 60
    for line in lines:
        draw.text((60, y), line, fill="black", font=font)
        y += 70
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _pdf_input(path: Path, *, doc_id: uuid.UUID | None = None) -> ExtractionInput:
    return ExtractionInput(
        document_id=doc_id or uuid.uuid4(),
        document_type=DocumentType.PDF,
        file_path=path,
        original_filename=path.name,
        file_extension=".pdf",
        mime_type="application/pdf",
        file_size_bytes=path.stat().st_size,
    )


class TestPdfIntelligenceIntegration:
    """Real PyMuPDF + RapidOCR + Phase 5 cleaning/chunking integration tests."""

    def test_digital_pdf_tables_empty_page_rotation_and_phase5_compatibility(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "complex_digital.pdf"
        doc = pymupdf.open()

        # Page 1: Digital text + Ruled Table
        p1 = doc.new_page(width=612, height=792)
        p1.insert_text((50, 50), "Quarterly Financial Report FY2026 - Overview and Ledger.")
        # Draw ruled 3x3 table
        x_cols = [50, 200, 360, 520]
        y_rows = [100, 140, 180, 220]
        for y in y_rows:
            p1.draw_line((x_cols[0], y), (x_cols[-1], y))
        for x in x_cols:
            p1.draw_line((x, y_rows[0]), (x, y_rows[-1]))
        cells = [
            ["Quarter", "Revenue", "SLA"],
            ["Q1", "12,50,000", "98.75%"],
            ["Q2", "14,00,000", ""],
        ]
        for r_idx, row in enumerate(cells):
            for c_idx, val in enumerate(row):
                if val:
                    p1.insert_text((x_cols[c_idx] + 8, y_rows[r_idx] + 25), val)

        # Page 2: Empty page (must be preserved, not silently dropped)
        doc.new_page(width=612, height=792)

        # Page 3: Rotated digital page
        p3 = doc.new_page(width=612, height=792)
        p3.set_rotation(90)
        p3.insert_text((50, 50), "Appendix Page 3 rotated layout notes and compliance summary.")

        doc.save(pdf_path)
        doc.close()

        doc_id = uuid.uuid4()
        extractor = PdfExtractor(settings=_settings())
        result = extractor.extract(_pdf_input(pdf_path, doc_id=doc_id))

        assert result.file_type == DocumentType.PDF
        assert result.status == ExtractionStatus.PARTIAL  # due to empty page 2
        assert len(result.content.pages) == 3
        assert [p.page_number for p in result.content.pages] == [1, 2, 3]
        assert result.content.pages[0].classification == PageClassification.DIGITAL
        assert result.content.pages[1].classification == PageClassification.EMPTY
        assert result.content.pages[2].classification == PageClassification.DIGITAL
        assert result.content.pages[2].rotation == 90

        # Structured table extracted with headers, empty cell preserved
        assert len(result.content.tables) >= 1
        tbl = result.content.tables[0]
        assert tbl.location is not None
        assert tbl.location.page_number == 1
        assert tbl.headers == ["Quarter", "Revenue", "SLA"]
        assert tbl.rows[0] == ["Q1", "12,50,000", "98.75%"]
        assert tbl.rows[1] == ["Q2", "14,00,000", ""]

        # Downstream Phase 5.1 -> 5.2 -> 5.3 compatibility
        cleaned = DocumentCleaner().clean(result)
        chunked = DocumentChunker().chunk(cleaned)
        meta_res = ChunkMetadataGenerator().generate(
            chunked,
            workspace_id=uuid.uuid4(),
            user_id=uuid.uuid4(),
            source_file="complex_digital.pdf",
        )
        assert len(meta_res.chunks) >= 2

    def test_real_scanned_pdf_to_rapidocr_end_to_end(self, tmp_path: Path) -> None:
        """Full integration: Scanned PDF -> PyMuPDF render -> real RapidOcrService -> output."""
        pdf_path = tmp_path / "scanned_invoice.pdf"
        scan_png = _render_text_image(
            [
                "INVOICE INV-2026-0045",
                "VENDOR APEX MERIDIAN",
                "TOTAL AMOUNT 1250000",
            ]
        )
        doc = pymupdf.open()
        page = doc.new_page(width=612, height=792)
        page.insert_image(pymupdf.Rect(30, 80, 580, 380), stream=scan_png)
        doc.save(pdf_path)
        doc.close()

        extractor = PdfExtractor(
            ocr_service=RapidOcrService(min_confidence=0.60),
            settings=_settings(),
        )
        result = extractor.extract(_pdf_input(pdf_path))

        assert result.status == ExtractionStatus.SUCCESS
        assert len(result.content.pages) == 1
        p = result.content.pages[0]
        assert p.classification == PageClassification.SCANNED
        assert p.extraction_method == PageExtractionMethod.OCR
        assert p.ocr_confidence is not None and p.ocr_confidence > 0.5
        combined_upper = p.combined_text.upper()
        assert "INV-2026-0045" in combined_upper or "INVOICE" in combined_upper

    def test_mixed_page_combines_native_and_real_ocr_without_duplicating(
        self, tmp_path: Path
    ) -> None:
        pdf_path = tmp_path / "mixed_page.pdf"
        scan_png = _render_text_image(["SCANNED ANNEX CODE 9988"])

        doc = pymupdf.open()
        page = doc.new_page(width=612, height=792)
        page.insert_text(
            (50, 50),
            "Native Digital Header: Annual Audit Compliance Report 2026.",
        )
        page.insert_image(
            pymupdf.Rect(30, 180, 580, 620),
            stream=scan_png,
            keep_proportion=False,
        )
        doc.save(pdf_path)
        doc.close()

        extractor = PdfExtractor(
            ocr_service=RapidOcrService(min_confidence=0.60),
            settings=_settings(),
        )
        result = extractor.extract(_pdf_input(pdf_path))

        assert result.status == ExtractionStatus.SUCCESS
        p = result.content.pages[0]
        assert p.classification == PageClassification.MIXED
        assert p.extraction_method == PageExtractionMethod.NATIVE_PLUS_OCR
        assert "Annual Audit Compliance Report 2026" in p.native_text
        assert "9988" in p.ocr_text

    def test_corrupted_zero_byte_and_encrypted_pdfs(self, tmp_path: Path) -> None:
        extractor = PdfExtractor(settings=_settings())

        empty_pdf = tmp_path / "empty.pdf"
        empty_pdf.write_bytes(b"")
        r_empty = extractor.extract(_pdf_input(empty_pdf))
        assert r_empty.status == ExtractionStatus.FAILED

        bad_pdf = tmp_path / "corrupt.pdf"
        bad_pdf.write_bytes(b"not-a-pdf-header")
        r_bad = extractor.extract(_pdf_input(bad_pdf))
        assert r_bad.status == ExtractionStatus.FAILED

        enc_pdf = tmp_path / "encrypted.pdf"
        d = pymupdf.open()
        p = d.new_page()
        p.insert_text((50, 50), "Secret")
        d.save(
            enc_pdf,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner123",
            user_pw="user123",
        )
        d.close()
        r_enc = extractor.extract(_pdf_input(enc_pdf))
        assert r_enc.status == ExtractionStatus.FAILED
        assert r_enc.metadata["needs_password"] is True
