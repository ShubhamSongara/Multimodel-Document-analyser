"""Page-level inspection and digital/scanned/mixed/empty classification for PDFs."""

from dataclasses import dataclass, field

import pymupdf

from app.extraction.schemas import PageClassification


@dataclass(frozen=True, slots=True)
class NativeTextBlock:
    """Single native PyMuPDF text block in reading order."""

    text: str
    bbox: list[float]
    block_index: int


@dataclass(frozen=True, slots=True)
class PdfPageInspection:
    """Computed geometric, text, and image signals for a single PDF page."""

    page_index: int
    page_number: int
    width: float
    height: float
    rotation: int
    native_text: str
    native_char_count: int
    native_blocks: list[NativeTextBlock] = field(default_factory=list)
    image_count: int = 0
    image_coverage_ratio: float = 0.0
    image_bboxes: list[list[float]] = field(default_factory=list)
    classification: PageClassification = PageClassification.UNKNOWN
    has_multi_column_layout: bool = False


def _rect_area(bbox: list[float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _detect_multi_column(blocks: list[NativeTextBlock], page_width: float) -> bool:
    """Heuristic: detect left/right split columns with >= 2 blocks on each side."""
    if len(blocks) < 4 or page_width <= 0.0:
        return False
    mid_x = page_width * 0.5
    left_blocks = sum(1 for b in blocks if b.bbox[2] <= mid_x + page_width * 0.05)
    right_blocks = sum(1 for b in blocks if b.bbox[0] >= mid_x - page_width * 0.05)
    return left_blocks >= 2 and right_blocks >= 2


def inspect_pdf_page(
    page: pymupdf.Page,
    *,
    page_index: int,
    min_native_text_chars: int = 30,
    scanned_image_coverage_threshold: float = 0.35,
) -> PdfPageInspection:
    """Inspect a PyMuPDF page and classify it as DIGITAL, SCANNED, MIXED, or EMPTY."""
    rect = page.rect
    width = max(1.0, float(rect.width))
    height = max(1.0, float(rect.height))
    page_area = width * height
    rotation = int(page.rotation or 0)

    # Extract native text blocks sorted top-to-bottom, left-to-right
    raw_blocks = page.get_text("blocks") or []
    native_blocks: list[NativeTextBlock] = []
    for block in raw_blocks:
        if len(block) < 7 or int(block[6]) != 0:  # type 0 = text block
            continue
        text = str(block[4] or "").strip()
        if not text:
            continue
        bbox = [float(block[0]), float(block[1]), float(block[2]), float(block[3])]
        native_blocks.append(
            NativeTextBlock(
                text=text,
                bbox=bbox,
                block_index=len(native_blocks),
            )
        )

    native_blocks.sort(key=lambda b: (round(b.bbox[1] / 10.0), b.bbox[0]))
    native_text = "\n\n".join(b.text for b in native_blocks)
    meaningful_chars = len("".join(native_text.split()))

    # Inspect embedded image placements and coverage ratio
    image_bboxes: list[list[float]] = []
    try:
        img_infos = page.get_image_info(xrefs=True) or []
    except Exception:
        img_infos = []

    covered_area = 0.0
    for info in img_infos:
        raw_bbox = info.get("bbox")
        if raw_bbox and len(raw_bbox) == 4:
            clamped = [
                max(0.0, float(raw_bbox[0])),
                max(0.0, float(raw_bbox[1])),
                min(width, float(raw_bbox[2])),
                min(height, float(raw_bbox[3])),
            ]
            area = _rect_area(clamped)
            if area > 0.0:
                image_bboxes.append(clamped)
                covered_area += area

    raw_images = page.get_images(full=True) or []
    image_count = max(len(raw_images), len(image_bboxes))
    image_coverage_ratio = min(1.0, covered_area / page_area) if page_area > 0 else 0.0

    # Page classification combining text, block, and image coverage signals
    if meaningful_chars == 0 and image_count == 0 and image_coverage_ratio < 0.02:
        classification = PageClassification.EMPTY
    elif meaningful_chars < min_native_text_chars and (
        image_count > 0 or image_coverage_ratio >= scanned_image_coverage_threshold
    ):
        classification = PageClassification.SCANNED
    elif meaningful_chars >= min_native_text_chars and (
        image_coverage_ratio >= scanned_image_coverage_threshold
    ):
        classification = PageClassification.MIXED
    elif meaningful_chars > 0:
        classification = PageClassification.DIGITAL
    else:
        classification = PageClassification.EMPTY

    return PdfPageInspection(
        page_index=page_index,
        page_number=page_index + 1,
        width=round(width, 2),
        height=round(height, 2),
        rotation=rotation,
        native_text=native_text,
        native_char_count=meaningful_chars,
        native_blocks=native_blocks,
        image_count=image_count,
        image_coverage_ratio=round(image_coverage_ratio, 4),
        image_bboxes=image_bboxes,
        classification=classification,
        has_multi_column_layout=_detect_multi_column(native_blocks, width),
    )
