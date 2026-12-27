"""Stage 10.2 Image Understanding extractor: metadata, OCR, Gemini Vision, and context."""

from typing import Any, ClassVar

from PIL import UnidentifiedImageError

from app.core.logging import get_logger
from app.extraction.base import BaseExtractor
from app.extraction.image_metadata import extract_image_metadata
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
    """Extracts rich image metadata, OCR text, and Gemini Vision descriptions."""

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
        """Extract metadata, OCR, and Vision understanding into unified ExtractionResult."""
        if extraction_input.file_size_bytes == 0 or extraction_input.file_path.stat().st_size == 0:
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.IMAGE,
                status=ExtractionStatus.FAILED,
                warnings=["Image file is empty (0 bytes)."],
            )

        try:
            img_meta = extract_image_metadata(
                file_path=extraction_input.file_path,
                document_id=extraction_input.document_id,
                original_filename=extraction_input.original_filename,
                mime_type=extraction_input.mime_type,
                file_size_bytes=extraction_input.file_size_bytes,
            )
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

        warnings: list[str] = list(img_meta.warnings)
        segments: list[TextSegment] = []

        # 1. OCR extraction (preserving blocks, bboxes, confidence)
        ocr_res = self._ocr_service.extract_from_path(extraction_input.file_path)
        warnings.extend(ocr_res.warnings)

        ocr_lines_text: list[str] = []
        for idx, line in enumerate(ocr_res.lines):
            ocr_lines_text.append(line.text)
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

        ocr_combined_text = "\n".join(ocr_lines_text)

        # 2. Gemini Vision understanding (passing OCR text as optional context)
        vision_succeeded = False
        vision_failed = False
        vision_description: str | None = None
        vision_model: str | None = None

        if self._vision_service is not None:
            try:
                vision_res = self._vision_service.describe_image(
                    image_path=extraction_input.file_path,
                    mime_type=extraction_input.mime_type,
                    ocr_context=ocr_combined_text or None,
                )
            except TypeError:
                # Backward compatibility for custom stub VisionService without ocr_context
                vision_res = self._vision_service.describe_image(
                    image_path=extraction_input.file_path,
                    mime_type=extraction_input.mime_type,
                )

            warnings.extend(vision_res.warnings)
            vision_model = vision_res.model
            if vision_res.description:
                vision_succeeded = True
                vision_description = vision_res.description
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
            "original_filename": img_meta.original_filename,
            "image_format": img_meta.image_format,
            "mime_type": img_meta.mime_type,
            "width": img_meta.width,
            "height": img_meta.height,
            "file_size_bytes": img_meta.file_size_bytes,
            "color_mode": img_meta.color_mode,
            "orientation": img_meta.orientation,
            "exif": img_meta.exif,
            "ocr_engine": self._ocr_service.__class__.__name__,
            "ocr_line_count": len(ocr_res.lines),
            "ocr_average_confidence": ocr_res.average_confidence,
            "ocr_low_confidence_count": ocr_res.low_confidence_count,
            "ocr_text": ocr_combined_text,
            "vision_enabled": self._vision_service is not None,
            "vision_model": vision_model,
            "vision_description": vision_description,
            "provenance": {
                "has_ocr": bool(ocr_combined_text),
                "ocr_failed": ocr_res.failed,
                "has_vision": vision_succeeded,
                "vision_failed": vision_failed,
            },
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
