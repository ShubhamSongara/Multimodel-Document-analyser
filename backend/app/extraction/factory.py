"""Factory for building the default production Phase 4 ExtractorRegistry."""

from app.core.config import Settings, get_settings
from app.extraction.extractors import (
    CsvExtractor,
    DocxExtractor,
    ImageExtractor,
    MarkdownExtractor,
    PdfExtractor,
    TxtExtractor,
    XlsxExtractor,
)
from app.extraction.registry import ExtractorRegistry
from app.extraction.services.ocr_service import RapidOcrService
from app.extraction.services.vision_service import GeminiVisionService


def create_default_extractor_registry(settings: Settings | None = None) -> ExtractorRegistry:
    """Create and populate an ExtractorRegistry with all Phase 4 format extractors."""
    cfg = settings or get_settings()
    ocr_service = RapidOcrService(min_confidence=cfg.OCR_MIN_CONFIDENCE)
    vision_service = GeminiVisionService(cfg)

    registry = ExtractorRegistry()
    registry.register(
        PdfExtractor(
            ocr_service=ocr_service,
            vision_service=vision_service,
            settings=cfg,
        )
    )
    registry.register(DocxExtractor())
    registry.register(XlsxExtractor())
    registry.register(CsvExtractor())
    registry.register(TxtExtractor())
    registry.register(MarkdownExtractor())
    registry.register(ImageExtractor(ocr_service=ocr_service, vision_service=vision_service))
    return registry
