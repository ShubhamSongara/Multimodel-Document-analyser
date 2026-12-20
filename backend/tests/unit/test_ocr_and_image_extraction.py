"""Unit tests for Batch 8 Image OCR and Scanned PDF OCR."""

import io
import uuid
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from app.extraction import DocumentType, ExtractionInput, ExtractionStatus
from app.extraction.extractors.image_extractor import ImageExtractor
from app.extraction.extractors.pdf_extractor import PdfExtractor
from app.extraction.services.ocr_service import OcrLine, OcrPageResult, OcrService


class _StubOcrService(OcrService):
    def __init__(self, result: OcrPageResult) -> None:
        self._result = result
        self.calls = 0

    def extract_from_path(self, image_path: Path) -> OcrPageResult:
        self.calls += 1
        return self._result

    def extract_from_bytes(self, image_bytes: bytes) -> OcrPageResult:
        self.calls += 1
        return self._result


def _make_image_input(path: Path, ext: str = ".png", mime: str = "image/png") -> ExtractionInput:
    return ExtractionInput(
        document_id=uuid.uuid4(),
        document_type=DocumentType.IMAGE,
        file_path=path,
        original_filename=path.name,
        file_extension=ext,
        mime_type=mime,
        file_size_bytes=path.stat().st_size,
    )


def _make_pdf_input(path: Path) -> ExtractionInput:
    return ExtractionInput(
        document_id=uuid.uuid4(),
        document_type=DocumentType.PDF,
        file_path=path,
        original_filename=path.name,
        file_extension=".pdf",
        mime_type="application/pdf",
        file_size_bytes=path.stat().st_size,
    )


class TestImageAndScannedPdfOcr:
    def test_real_rapidocr_on_generated_text_image(self, tmp_path: Path) -> None:
        img_path = tmp_path / "invoice.png"
        img = Image.new("RGB", (400, 120), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((20, 40), "INVOICE 2026", fill=(0, 0, 0))
        img.save(img_path)

        result = ImageExtractor().extract(_make_image_input(img_path))
        assert result.metadata["width"] == 400
        assert result.metadata["height"] == 120
        assert result.status in {ExtractionStatus.SUCCESS, ExtractionStatus.PARTIAL}

    def test_image_with_no_text_and_corrupted_image(self, tmp_path: Path) -> None:
        blank_path = tmp_path / "blank.png"
        Image.new("RGB", (60, 60), color=(255, 255, 255)).save(blank_path)
        blank_res = ImageExtractor(ocr_service=_StubOcrService(OcrPageResult())).extract(
            _make_image_input(blank_path)
        )
        assert blank_res.status == ExtractionStatus.FAILED
        assert "No text detected" in blank_res.warnings[0]

        corrupt_path = tmp_path / "corrupt.jpg"
        corrupt_path.write_bytes(b"not an image")
        corrupt_res = ImageExtractor().extract(
            _make_image_input(corrupt_path, ext=".jpg", mime="image/jpeg")
        )
        assert corrupt_res.status == ExtractionStatus.FAILED
        assert corrupt_res.warnings

    def test_low_confidence_ocr_and_ocr_failure(self, tmp_path: Path) -> None:
        img_path = tmp_path / "low.png"
        Image.new("RGB", (50, 50), color=(200, 200, 200)).save(img_path)

        low_ocr = _StubOcrService(
            OcrPageResult(
                lines=[OcrLine(text="blurry", confidence=0.35, bbox=[1.0, 2.0, 20.0, 12.0])],
                average_confidence=0.35,
                low_confidence_count=1,
                warnings=["1 OCR text region(s) had confidence below 0.60."],
            )
        )
        res = ImageExtractor(ocr_service=low_ocr).extract(_make_image_input(img_path))
        assert res.status == ExtractionStatus.SUCCESS
        assert res.metadata["ocr_low_confidence_count"] == 1
        assert res.content.segments[0].location is not None
        assert res.content.segments[0].location.confidence == 0.35

        fail_ocr = _StubOcrService(
            OcrPageResult(warnings=["OCR processing failed."], failed=True)
        )
        fail_res = ImageExtractor(ocr_service=fail_ocr).extract(_make_image_input(img_path))
        assert fail_res.status == ExtractionStatus.FAILED
        assert fail_res.warnings

    def test_mixed_digital_and_scanned_pdf_only_ocrs_scanned_pages(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "mixed_scanned.pdf"
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((72, 72), "This page already has plenty of digital native text.")

        img_buf = io.BytesIO()
        Image.new("RGB", (100, 50), color=(255, 255, 255)).save(img_buf, format="PNG")
        p2 = doc.new_page()
        p2.insert_image(pymupdf.Rect(50, 50, 150, 100), stream=img_buf.getvalue())
        doc.save(pdf_path)
        doc.close()

        stub_ocr = _StubOcrService(
            OcrPageResult(
                lines=[
                    OcrLine(
                        text="Scanned page 2",
                        confidence=0.92,
                        bbox=[10.0, 10.0, 90.0, 30.0],
                    )
                ],
                average_confidence=0.92,
            )
        )
        result = PdfExtractor(ocr_service=stub_ocr).extract(_make_pdf_input(pdf_path))
        assert result.status == ExtractionStatus.SUCCESS
        assert stub_ocr.calls == 1  # Page 1 was NOT OCR'd
        assert result.metadata["ocr_pages"] == [2]
        assert result.content.segments[0].segment_type == "page_text"
        assert result.content.segments[1].segment_type == "ocr_text"
        assert result.content.segments[1].location is not None
        assert result.content.segments[1].location.page_number == 2
