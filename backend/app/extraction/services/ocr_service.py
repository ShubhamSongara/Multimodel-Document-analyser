"""OCR service abstraction and RapidOCR (ONNX) implementation."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.logging import get_logger

logger = get_logger(__name__)

DEFAULT_OCR_CONFIDENCE_THRESHOLD = 0.60


@dataclass(frozen=True, slots=True)
class OcrLine:
    """Single recognized text region with bounding box and confidence score."""

    text: str
    confidence: float
    bbox: list[float]


@dataclass(frozen=True, slots=True)
class OcrPageResult:
    """Structured OCR output for a single image or rendered PDF page."""

    lines: list[OcrLine] = field(default_factory=list)
    average_confidence: float | None = None
    low_confidence_count: int = 0
    warnings: list[str] = field(default_factory=list)
    failed: bool = False


class OcrService(ABC):
    """Interface for OCR engines used by ImageExtractor and scanned PdfExtractor."""

    @abstractmethod
    def extract_from_path(self, image_path: Path) -> OcrPageResult:
        """Run OCR on an image file on disk."""

    @abstractmethod
    def extract_from_bytes(self, image_bytes: bytes) -> OcrPageResult:
        """Run OCR on in-memory image bytes."""


def _normalize_bbox(raw_box: Any) -> list[float]:
    """Convert a 4-point polygon [[x1,y1], ...] into [x_min, y_min, x_max, y_max]."""
    if not raw_box:
        return [0.0, 0.0, 0.0, 0.0]
    xs = [float(pt[0]) for pt in raw_box]
    ys = [float(pt[1]) for pt in raw_box]
    return [min(xs), min(ys), max(xs), max(ys)]


class RapidOcrService(OcrService):
    """Local in-process OCR powered by RapidOCR (PaddleOCR ONNX models)."""

    def __init__(self, *, min_confidence: float = DEFAULT_OCR_CONFIDENCE_THRESHOLD) -> None:
        self._min_confidence = min_confidence
        self._engine: Any = None

    def _get_engine(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def _run(self, image_input: str | bytes) -> OcrPageResult:
        try:
            engine = self._get_engine()
            raw_results, _ = engine(image_input)
        except Exception as exc:
            logger.warning("RapidOCR failed (%s).", exc.__class__.__name__)
            return OcrPageResult(
                warnings=[f"OCR processing failed ({exc.__class__.__name__})."],
                failed=True,
            )

        if not raw_results:
            return OcrPageResult()

        parsed: list[OcrLine] = []
        low_conf = 0
        for item in raw_results:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            raw_box, text, score = item[0], str(item[1]).strip(), float(item[2])
            if not text:
                continue
            bbox = _normalize_bbox(raw_box)
            clamped_score = max(0.0, min(1.0, score))
            if clamped_score < self._min_confidence:
                low_conf += 1
            parsed.append(OcrLine(text=text, confidence=clamped_score, bbox=bbox))

        # Sort in natural reading order: top-to-bottom (y_min), then left-to-right (x_min)
        parsed.sort(key=lambda line: (round(line.bbox[1] / 10.0), line.bbox[0]))

        avg_conf = (
            round(sum(line.confidence for line in parsed) / len(parsed), 4) if parsed else None
        )
        warnings: list[str] = []
        if low_conf > 0:
            warnings.append(
                f"{low_conf} OCR text region(s) had confidence below {self._min_confidence:.2f}."
            )

        return OcrPageResult(
            lines=parsed,
            average_confidence=avg_conf,
            low_confidence_count=low_conf,
            warnings=warnings,
        )

    def extract_from_path(self, image_path: Path) -> OcrPageResult:
        """Run RapidOCR on an image file path."""
        return self._run(str(image_path))

    def extract_from_bytes(self, image_bytes: bytes) -> OcrPageResult:
        """Run RapidOCR on raw image bytes."""
        return self._run(image_bytes)
