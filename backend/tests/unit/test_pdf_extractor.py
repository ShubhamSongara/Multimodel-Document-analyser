"""Unit tests for Batch 3 native PDF extraction using PyMuPDF."""

import io
import uuid
from pathlib import Path

import pymupdf
from PIL import Image

from app.extraction import DocumentType, ExtractionInput, ExtractionStatus
from app.extraction.extractors.pdf_extractor import PdfExtractor


def _make_input(path: Path) -> ExtractionInput:
    return ExtractionInput(
        document_id=uuid.uuid4(),
        document_type=DocumentType.PDF,
        file_path=path,
        original_filename=path.name,
        file_extension=".pdf",
        mime_type="application/pdf",
        file_size_bytes=path.stat().st_size,
    )


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 20), color=(255, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


class TestPdfExtractor:
    def test_single_page_pdf_with_metadata(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "single.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Quarterly Financial Report")
        doc.set_metadata({"title": "Q1 Report", "author": "Finance Team"})
        doc.save(pdf_path)
        doc.close()

        result = PdfExtractor().extract(_make_input(pdf_path))
        assert result.status == ExtractionStatus.SUCCESS
        assert result.file_type == DocumentType.PDF
        assert result.metadata["page_count"] == 1
        assert result.metadata["title"] == "Q1 Report"
        assert result.metadata["author"] == "Finance Team"
        assert len(result.content.segments) == 1
        assert "Quarterly Financial Report" in result.content.segments[0].text
        assert result.content.segments[0].location is not None
        assert result.content.segments[0].location.page_number == 1

    def test_multi_page_pdf_preserves_page_boundaries(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "multi.pdf"
        doc = pymupdf.open()
        for idx in range(1, 4):
            page = doc.new_page()
            page.insert_text((72, 72), f"Page {idx} content")
        doc.save(pdf_path)
        doc.close()

        result = PdfExtractor().extract(_make_input(pdf_path))
        assert result.status == ExtractionStatus.SUCCESS
        assert result.metadata["page_count"] == 3
        assert [seg.location.page_number for seg in result.content.segments if seg.location] == [
            1,
            2,
            3,
        ]
        assert "Page 2 content" in result.content.segments[1].text

    def test_pdf_with_empty_and_mixed_image_pages(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "mixed.pdf"
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((72, 72), "Digital text on page 1")
        doc.new_page()  # empty page 2
        p3 = doc.new_page()
        p3.insert_image(pymupdf.Rect(50, 50, 150, 100), stream=_png_bytes())
        doc.save(pdf_path)
        doc.close()

        result = PdfExtractor().extract(_make_input(pdf_path))
        assert result.status == ExtractionStatus.PARTIAL
        assert result.metadata["empty_pages"] == [2, 3]
        assert result.metadata["image_pages_without_text"] == [3]
        assert len(result.content.segments) == 1
        assert result.content.segments[0].location is not None
        assert result.content.segments[0].location.page_number == 1
        assert len(result.warnings) >= 2

    def test_corrupted_and_encrypted_pdf_return_failed(self, tmp_path: Path) -> None:
        corrupt_path = tmp_path / "corrupt.pdf"
        corrupt_path.write_bytes(b"not a pdf")
        corrupt_res = PdfExtractor().extract(_make_input(corrupt_path))
        assert corrupt_res.status == ExtractionStatus.FAILED
        assert corrupt_res.warnings

        enc_path = tmp_path / "encrypted.pdf"
        doc = pymupdf.open()
        doc.new_page().insert_text((72, 72), "Secret")
        doc.save(
            enc_path,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner123",
            user_pw="user123",
        )
        doc.close()

        enc_res = PdfExtractor().extract(_make_input(enc_path))
        assert enc_res.status == ExtractionStatus.FAILED
        assert enc_res.metadata["needs_password"] is True
        assert "password" in enc_res.warnings[0].lower()
