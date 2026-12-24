"""Pure, idempotent text and table cleaning operations for Phase 5.1."""

import re

from app.extraction.schemas import ExtractedTable

# Remove NUL, C0/C1 control chars (except \t and \n), BOM/zero-width, and replacement char \ufffd
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufeff\u200b-\u200d\ufffd]")
_PAGE_BREAK_NOISE_RE = re.compile(r"^\s*(?:[-=_*~]{4,}|\f+)\s*$")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+\u2022]|\d+[.)]|[a-zA-Z][.)])\s+")
_HEADING_PREFIX_RE = re.compile(r"^\s*#{1,6}\s+")
_SENTENCE_END_RE = re.compile(r"[.!?:;\"'\)\]]\s*$")


def remove_extraction_artifacts(text: str, *, preserve_code: bool = False) -> tuple[str, int]:
    """Remove null/control characters and extraction noise while preserving meaningful symbols."""
    if not text:
        return "", 0

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned, count = _CONTROL_CHARS_RE.subn("", normalized)

    if preserve_code:
        return cleaned, count

    kept_lines: list[str] = []
    for line in cleaned.split("\n"):
        if _PAGE_BREAK_NOISE_RE.match(line):
            count += 1
            continue
        kept_lines.append(line)

    return "\n".join(kept_lines), count


def _is_structural_line(line: str) -> bool:
    """Return True if a line represents a heading, list item, or indented block."""
    stripped = line.strip()
    if not stripped:
        return True
    if _HEADING_PREFIX_RE.match(line) or _LIST_ITEM_RE.match(line):
        return True
    if line.startswith(("    ", "\t")):
        return True
    return False


def normalize_line_breaks(
    text: str,
    *,
    unwrap_soft_wraps: bool = False,
    preserve_code: bool = False,
) -> str:
    """Normalize CRLF/LF/CR line endings and optionally unwrap soft PDF line wraps."""
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if preserve_code:
        return normalized.strip("\n")

    lines = [line.rstrip() for line in normalized.split("\n")]

    if not unwrap_soft_wraps:
        joined = "\n".join(lines)
        return _MULTI_BLANK_LINES_RE.sub("\n\n", joined).strip()

    paragraphs: list[str] = []
    current_lines: list[str] = []

    def _flush() -> None:
        if current_lines:
            paragraphs.append("\n".join(current_lines))
            current_lines.clear()

    for line in lines:
        if not line.strip():
            _flush()
            continue

        if not current_lines:
            current_lines.append(line)
            continue

        prev = current_lines[-1]
        if (
            _is_structural_line(prev)
            or _is_structural_line(line)
            or _SENTENCE_END_RE.search(prev)
        ):
            current_lines.append(line)
        else:
            current_lines[-1] = f"{prev} {line.lstrip()}"

    _flush()
    joined = "\n\n".join(paragraphs)
    return _MULTI_BLANK_LINES_RE.sub("\n\n", joined).strip()


def normalize_whitespace(
    text: str,
    *,
    preserve_code: bool = False,
    preserve_indentation: bool = True,
) -> str:
    """Normalize repeated spaces and blank lines while preserving meaningful structure."""
    if not text:
        return ""

    if preserve_code:
        return text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")

    cleaned_lines: list[str] = []
    for raw_line in text.split("\n"):
        if not raw_line.strip():
            cleaned_lines.append("")
            continue

        if preserve_indentation and _LIST_ITEM_RE.match(raw_line):
            leading_len = len(raw_line) - len(raw_line.lstrip(" \t"))
            leading = raw_line[:leading_len].replace("\t", "    ")
            body = _MULTI_SPACE_RE.sub(" ", raw_line[leading_len:].strip())
            cleaned_lines.append(f"{leading}{body}")
        else:
            cleaned_lines.append(_MULTI_SPACE_RE.sub(" ", raw_line.strip()))

    result = "\n".join(cleaned_lines)
    result = _MULTI_BLANK_LINES_RE.sub("\n\n", result)
    return result.strip("\n")


def clean_cell_text(cell: str) -> tuple[str, int]:
    """Normalize whitespace and strip extraction artifacts inside a single table cell."""
    if not cell:
        return "", 0
    without_artifacts, count = remove_extraction_artifacts(cell, preserve_code=False)
    collapsed = _MULTI_SPACE_RE.sub(" ", without_artifacts.replace("\n", " ")).strip()
    return collapsed, count


def clean_table(table: ExtractedTable) -> tuple[ExtractedTable, int]:
    """Return a non-destructive cleaned copy of an ExtractedTable preserving structure."""
    artifact_count = 0

    cleaned_headers: list[str] = []
    for header in table.headers:
        cleaned_h, count = clean_cell_text(header)
        artifact_count += count
        cleaned_headers.append(cleaned_h)

    cleaned_rows: list[list[str]] = []
    for row in table.rows:
        cleaned_row: list[str] = []
        for cell in row:
            cleaned_c, count = clean_cell_text(cell)
            artifact_count += count
            cleaned_row.append(cleaned_c)
        cleaned_rows.append(cleaned_row)

    cleaned_caption: str | None = None
    if table.caption is not None:
        cleaned_cap, count = clean_cell_text(table.caption)
        artifact_count += count
        cleaned_caption = cleaned_cap

    location_copy = table.location.model_copy(deep=True) if table.location is not None else None
    if location_copy is not None and location_copy.column_names is not None:
        location_copy.column_names = [
            clean_cell_text(col)[0] for col in location_copy.column_names
        ]

    return (
        ExtractedTable(
            headers=cleaned_headers,
            rows=cleaned_rows,
            location=location_copy,
            caption=cleaned_caption,
        ),
        artifact_count,
    )
