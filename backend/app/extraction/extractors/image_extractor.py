"""Image document extractor combining local OCR and optional Gemini Vision."""

from typing import Any, ClassVar

from PIL import Image, UnidentifiedImageError

from app.core.logging import get_logger
from app.extraction.base import BaseExtractor
from app.extraction.schemas import (
    ExtractedContent,
    ExtractionResult,
    ExtractionStatus,
    SourceLocation,
    TextSegment,
)
from app.extraction.services.ocr_service import OcrService, RapidOcrService
from app.extraction.types import DocumentType, ExtractionInput

logger = get_logger(__name__)


class ImageExtractor(BaseExtractor):
    """Extracts OCR text, layout boxes, metadata, and optional Vision context from images."""

    name: ClassVar[str] = "image_extractor"
    supported_types: ClassVar[frozenset[DocumentType]] = frozenset({DocumentType.IMAGE})

    def __init__(
        self,
        *,
        ocr_service: OcrService | None = None,
        vision_service: Any = None,
    ) -> None:
        self._ocr_service = ocr_service if ocr_service is not None else RapidOcrService()
        self._vision_service = vision_service

    def extract(self, extraction_input: ExtractionInput) -> ExtractionResult:
        """Validate image, run OCR, and optionally invoke Gemini Vision."""
        if extraction_input.file_size_bytes == 0 or extraction_input.file_path.stat().st_size == 0:
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.IMAGE,
                status=ExtractionStatus.FAILED,
                warnings=["Image file is empty (0 bytes)."],
            )

        try:
            with Image.open(extraction_input.file_path) as img:
                img.verify()
            with Image.open(extraction_input.file_path) as img:
                width, height = img.size
                image_format = img.format
                color_mode = img.mode
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            logger.warning(
                "Invalid image document_id=%s (%s).",
                extraction_input.document_id,
                exc.__class__.__name__,
            )
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.IMAGE,
                status=ExtractionStatus.FAILED,
                metadata={"error_type": exc.__class__.__name__},
                warnings=["Image file is corrupted or unreadable."],
            )

        warnings: list[str] = []
        segments: list[TextSegment] = []

        ocr_res = self._ocr_service.extract_from_path(extraction_input.file_path)
        warnings.extend(ocr_res.warnings)

        for idx, line in enumerate(ocr_res.lines):
            segments.append(
                TextSegment(
                    text=line.text,
                    location=SourceLocation(
                        block_index=idx,
                        bbox=line.bbox,
                        confidence=line.confidence,
                    ),
                    segment_type="ocr_text",
                )
            )

        if not ocr_res.failed and not ocr_res.lines:
            warnings.append("No text detected by OCR in image.")

        vision_succeeded = False
        vision_failed = False
        if self._vision_service is not None:
            vision_res = self._vision_service.describe_image(
                image_path=extraction_input.file_path,
                mime_type=extraction_input.mime_type,
            )
            warnings.extend(vision_res.warnings)
            if vision_res.description:
                vision_succeeded = True
                segments.append(
                    TextSegment(
                        text=vision_res.description,
                        location=SourceLocation(block_index=len(segments)),
                        segment_type="visual_description",
                    )
                )
            elif vision_res.failed:
                vision_failed = True

        metadata: dict[str, Any] = {
            "width": width,
            "height": height,
            "image_format": image_format,
            "color_mode": color_mode,
            "ocr_line_count": len(ocr_res.lines),
            "ocr_average_confidence": ocr_res.average_confidence,
            "ocr_low_confidence_count": ocr_res.low_confidence_count,
            "vision_enabled": self._vision_service is not None,
        }

        if not segments:
            status = ExtractionStatus.FAILED
        elif ocr_res.failed or vision_failed or (not ocr_res.lines and not vision_succeeded):
            status = ExtractionStatus.PARTIAL
        else:
            status = ExtractionStatus.SUCCESS

        return ExtractionResult(
            document_id=extraction_input.document_id,
            file_type=DocumentType.IMAGE,
            status=status,
            content=ExtractedContent(segments=segments),
            metadata=metadata,
            warnings=warnings,
        )
