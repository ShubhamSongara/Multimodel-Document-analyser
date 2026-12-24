"""Conservative multi-page repeated header and footer detection for Phase 5.1."""

import math
import re
from collections import defaultdict

from app.cleaning.schemas import CleaningConfig
from app.extraction.schemas import TextSegment

_PAGE_NUMBER_TOKEN_RE = re.compile(
    r"(?i)\bpage\s*\d+(?:\s*(?:of|/)\s*\d+)?\b|\b\d+\s*/\s*\d+\b|^\s*[-–—]?\s*\d+\s*[-–—]?\s*$"
)
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")


def _canonicalize_edge_line(line: str) -> str:
    """Normalize variable page numbers in a candidate header/footer line."""
    stripped = re.sub(r"\s+", " ", line.strip())
    return _PAGE_NUMBER_TOKEN_RE.sub("<NUM>", stripped)


def _is_eligible_candidate(line: str, segment_type: str, max_len: int) -> bool:
    """Return True only if a line is short and not an explicit heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > max_len:
        return False
    if segment_type == "heading" or _HEADING_RE.match(stripped):
        return False
    return True


def remove_repeated_headers_and_footers(
    segments: list[TextSegment],
    config: CleaningConfig,
) -> tuple[list[TextSegment], list[str], list[str], int]:
    """Conservatively remove repeated page headers/footers across multi-page segments."""
    page_segments: dict[int, list[int]] = defaultdict(list)
    for idx, seg in enumerate(segments):
        if seg.location is not None and seg.location.page_number is not None:
            page_segments[seg.location.page_number].append(idx)

    total_pages = len(page_segments)
    if total_pages < config.min_header_footer_pages:
        return segments, [], [], 0

    min_occurrences = max(
        config.min_header_footer_pages,
        math.ceil(total_pages * config.min_header_footer_ratio),
    )

    top_counts: dict[str, set[int]] = defaultdict(set)
    bottom_counts: dict[str, set[int]] = defaultdict(set)

    for page_num, seg_indices in page_segments.items():
        first_seg = segments[seg_indices[0]]
        last_seg = segments[seg_indices[-1]]

        first_lines = [ln for ln in first_seg.text.splitlines() if ln.strip()]
        last_lines = [ln for ln in last_seg.text.splitlines() if ln.strip()]

        if first_lines and _is_eligible_candidate(
            first_lines[0], first_seg.segment_type, config.max_header_footer_line_length
        ):
            top_counts[_canonicalize_edge_line(first_lines[0])].add(page_num)

        if last_lines and _is_eligible_candidate(
            last_lines[-1], last_seg.segment_type, config.max_header_footer_line_length
        ):
            bottom_counts[_canonicalize_edge_line(last_lines[-1])].add(page_num)

    repeated_headers = {
        pat for pat, pages in top_counts.items() if len(pages) >= min_occurrences
    }
    repeated_footers = {
        pat for pat, pages in bottom_counts.items() if len(pages) >= min_occurrences
    }

    if not repeated_headers and not repeated_footers:
        return segments, [], [], 0

    updated: list[TextSegment] = []
    removed_count = 0

    # Map segment index -> (is_first_on_page, is_last_on_page)
    first_indices = {indices[0] for indices in page_segments.values()}
    last_indices = {indices[-1] for indices in page_segments.values()}

    for idx, seg in enumerate(segments):
        lines = seg.text.splitlines()
        if not lines:
            updated.append(seg)
            continue

        start_slice = 0
        end_slice = len(lines)

        if idx in first_indices:
            while start_slice < end_slice and not lines[start_slice].strip():
                start_slice += 1
            if start_slice < end_slice and (
                _is_eligible_candidate(
                    lines[start_slice],
                    seg.segment_type,
                    config.max_header_footer_line_length,
                )
                and _canonicalize_edge_line(lines[start_slice]) in repeated_headers
            ):
                start_slice += 1
                removed_count += 1

        if idx in last_indices and start_slice < end_slice:
            while end_slice > start_slice and not lines[end_slice - 1].strip():
                end_slice -= 1
            if end_slice > start_slice and (
                _is_eligible_candidate(
                    lines[end_slice - 1],
                    seg.segment_type,
                    config.max_header_footer_line_length,
                )
                and _canonicalize_edge_line(lines[end_slice - 1]) in repeated_footers
            ):
                end_slice -= 1
                removed_count += 1

        new_text = "\n".join(lines[start_slice:end_slice]).strip()
        if not new_text:
            continue

        updated.append(
            TextSegment(
                text=new_text,
                location=seg.location.model_copy(deep=True) if seg.location else None,
                segment_type=seg.segment_type,
            )
        )

    return (
        updated,
        sorted(repeated_headers),
        sorted(repeated_footers),
        removed_count,
    )
