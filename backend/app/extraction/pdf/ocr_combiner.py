"""Combines native PDF text and OCR lines on scanned/mixed pages without duplicates."""

import re
from dataclasses import dataclass, field

from app.extraction.pdf.inspector import NativeTextBlock
from app.extraction.services.ocr_service import OcrLine, OcrPageResult


@dataclass(frozen=True, slots=True)
class CombinedPageText:
    """Result of combining native PyMuPDF blocks and OCR lines."""

    native_text: str
    ocr_text: str
    combined_text: str
    kept_ocr_lines: list[OcrLine] = field(default_factory=list)
    deduplicated_count: int = 0


def _normalize_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _bboxes_overlap(a: list[float], b: list[float], *, min_overlap_ratio: float = 0.45) -> bool:
    if len(a) != 4 or len(b) != 4:
        return False
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return (inter / area_a) >= min_overlap_ratio


def combine_native_and_ocr(
    *,
    native_blocks: list[NativeTextBlock],
    ocr_result: OcrPageResult,
    render_dpi: int,
) -> CombinedPageText:
    """Merge native text blocks and non-overlapping OCR lines cleanly."""
    native_text = "\n\n".join(b.text for b in native_blocks if b.text.strip())
    norm_native_full = _normalize_line(native_text)
    norm_native_lines = {
        _normalize_line(line)
        for block in native_blocks
        for line in block.text.splitlines()
        if line.strip()
    }

    scale = 72.0 / float(max(72, render_dpi))
    kept_ocr_lines: list[OcrLine] = []
    deduped = 0

    for line in ocr_result.lines:
        norm = _normalize_line(line.text)
        if not norm:
            continue

        # Scale pixel bbox from rendered image back to PDF point coordinates
        scaled_bbox = [coord * scale for coord in line.bbox] if len(line.bbox) == 4 else []
        overlaps_native_box = any(
            _bboxes_overlap(scaled_bbox, nb.bbox) for nb in native_blocks
        )
        matches_native_text = norm in norm_native_lines or (
            len(norm) >= 8 and norm in norm_native_full
        )

        if overlaps_native_box and matches_native_text:
            deduped += 1
            continue
        if matches_native_text and len(norm) >= 12:
            deduped += 1
            continue

        kept_ocr_lines.append(line)

    ocr_text = "\n".join(line.text for line in kept_ocr_lines)
    if native_text and ocr_text:
        combined = f"{native_text}\n\n{ocr_text}"
    else:
        combined = native_text or ocr_text

    return CombinedPageText(
        native_text=native_text,
        ocr_text=ocr_text,
        combined_text=combined,
        kept_ocr_lines=kept_ocr_lines,
        deduplicated_count=deduped,
    )
