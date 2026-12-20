"""PDF document extractor using PyMuPDF with optional OCR fallback for scanned pages."""

from typing import Any, ClassVar

import pymupdf

from app.core.logging import get_logger
from app.extraction.base import BaseExtractor
from app.extraction.schemas import (
    ExtractedContent,
    ExtractionResult,
    ExtractionStatus,
    SourceLocation,
    TextSegment,
)
from app.extraction.services.ocr_service import OcrService
from app.extraction.types import DocumentType, ExtractionInput

logger = get_logger(__name__)

MIN_NATIVE_TEXT_CHARS = 20


class PdfExtractor(BaseExtractor):
    """Extracts native page text and optionally runs OCR on scanned/image-only PDF pages."""

    name: ClassVar[str] = "pdf_extractor"
    supported_types: ClassVar[frozenset[DocumentType]] = frozenset({DocumentType.PDF})

    def __init__(
        self,
        *,
        ocr_service: OcrService | None = None,
        min_native_text_chars: int = MIN_NATIVE_TEXT_CHARS,
    ) -> None:
        self._ocr_service = ocr_service
        self._min_native_text_chars = min_native_text_chars

    def extract(self, extraction_input: ExtractionInput) -> ExtractionResult:
        """Extract text segments and metadata from each page of a PDF."""
        warnings: list[str] = []
        segments: list[TextSegment] = []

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
            ocr_pages: list[int] = []
            ocr_failed_pages: list[int] = []

            for page_idx in range(page_count):
                page_number = page_idx + 1
                page = doc.load_page(page_idx)
                page_text = (page.get_text("text") or "").strip()
                has_images = bool(page.get_images(full=True))

                if len(page_text) >= self._min_native_text_chars:
                    segments.append(
                        TextSegment(
                            text=page_text,
                            location=SourceLocation(
                                page_number=page_number,
                                block_index=0,
                            ),
                            segment_type="page_text",
                        )
                    )
                    continue

                if page_text and (self._ocr_service is None or not has_images):
                    segments.append(
                        TextSegment(
                            text=page_text,
                            location=SourceLocation(
                                page_number=page_number,
                                block_index=0,
                            ),
                            segment_type="page_text",
                        )
                    )
                    continue

                if self._ocr_service is not None and (has_images or not page_text):
                    pixmap = page.get_pixmap(dpi=200)
                    ocr_res = self._ocr_service.extract_from_bytes(pixmap.tobytes("png"))
                    if ocr_res.failed:
                        ocr_failed_pages.append(page_number)
                        warnings.extend(
                            f"Page {page_number}: {w}" for w in ocr_res.warnings
                        )
                    elif ocr_res.lines:
                        ocr_pages.append(page_number)
                        warnings.extend(
                            f"Page {page_number}: {w}" for w in ocr_res.warnings
                        )
                        for idx, line in enumerate(ocr_res.lines):
                            segments.append(
                                TextSegment(
                                    text=line.text,
                                    location=SourceLocation(
                                        page_number=page_number,
                                        block_index=idx,
                                        bbox=line.bbox,
                                        confidence=line.confidence,
                                    ),
                                    segment_type="ocr_text",
                                )
                            )
                        continue

                empty_pages.append(page_number)
                if has_images:
                    image_pages_without_text.append(page_number)

            metadata["empty_pages"] = empty_pages
            metadata["image_pages_without_text"] = image_pages_without_text
            metadata["ocr_pages"] = ocr_pages
            metadata["ocr_failed_pages"] = ocr_failed_pages

            if empty_pages:
                warnings.append(
                    f"No extractable native text found on page(s): "
                    f"{', '.join(str(p) for p in empty_pages)}."
                )
            if image_pages_without_text:
                warnings.append(
                    f"Image-only content detected on page(s): "
                    f"{', '.join(str(p) for p in image_pages_without_text)} (OCR recommended)."
                )

            if not segments:
                status = ExtractionStatus.FAILED
            elif empty_pages or ocr_failed_pages:
                status = ExtractionStatus.PARTIAL
            else:
                status = ExtractionStatus.SUCCESS

            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.PDF,
                status=status,
                content=ExtractedContent(segments=segments),
                metadata=metadata,
                warnings=warnings,
            )
        finally:
            doc.close()
