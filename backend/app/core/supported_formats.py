"""Centralized registry of supported document formats for Phase 3."""

from dataclasses import dataclass
from enum import StrEnum


class FormatCategory(StrEnum):
    """Logical grouping of supported document formats."""

    DOCUMENT = "document"
    SPREADSHEET = "spreadsheet"
    TEXT = "text"
    IMAGE = "image"


@dataclass(frozen=True, slots=True)
class SupportedFormat:
    """Immutable metadata describing a supported upload format."""

    format_id: str
    display_name: str
    extensions: tuple[str, ...]
    category: FormatCategory
    expected_mime_types: tuple[str, ...]


def normalize_extension(extension: str) -> str:
    """Normalize a file extension to lowercase with a single leading dot."""
    cleaned = extension.strip().lower()
    if not cleaned or cleaned == ".":
        return ""
    if not cleaned.startswith("."):
        return f".{cleaned}"
    return cleaned


SUPPORTED_FORMATS: tuple[SupportedFormat, ...] = (
    SupportedFormat(
        format_id="pdf",
        display_name="PDF",
        extensions=(".pdf",),
        category=FormatCategory.DOCUMENT,
        expected_mime_types=("application/pdf",),
    ),
    SupportedFormat(
        format_id="docx",
        display_name="DOCX",
        extensions=(".docx",),
        category=FormatCategory.DOCUMENT,
        expected_mime_types=(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
    ),
    SupportedFormat(
        format_id="xlsx",
        display_name="XLSX",
        extensions=(".xlsx",),
        category=FormatCategory.SPREADSHEET,
        expected_mime_types=(
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ),
    ),
    SupportedFormat(
        format_id="csv",
        display_name="CSV",
        extensions=(".csv",),
        category=FormatCategory.SPREADSHEET,
        expected_mime_types=("text/csv", "application/csv"),
    ),
    SupportedFormat(
        format_id="txt",
        display_name="TXT",
        extensions=(".txt",),
        category=FormatCategory.TEXT,
        expected_mime_types=("text/plain",),
    ),
    SupportedFormat(
        format_id="markdown",
        display_name="Markdown",
        extensions=(".md", ".markdown"),
        category=FormatCategory.TEXT,
        expected_mime_types=("text/markdown", "text/x-markdown", "text/plain"),
    ),
    SupportedFormat(
        format_id="png",
        display_name="PNG",
        extensions=(".png",),
        category=FormatCategory.IMAGE,
        expected_mime_types=("image/png",),
    ),
    SupportedFormat(
        format_id="jpg",
        display_name="JPG",
        extensions=(".jpg",),
        category=FormatCategory.IMAGE,
        expected_mime_types=("image/jpeg",),
    ),
    SupportedFormat(
        format_id="jpeg",
        display_name="JPEG",
        extensions=(".jpeg",),
        category=FormatCategory.IMAGE,
        expected_mime_types=("image/jpeg",),
    ),
)


def _build_extension_index(
    formats: tuple[SupportedFormat, ...],
) -> dict[str, SupportedFormat]:
    """Build extension lookup map while preventing duplicate IDs or extensions."""
    seen_ids: set[str] = set()
    index: dict[str, SupportedFormat] = {}

    for fmt in formats:
        if fmt.format_id in seen_ids:
            raise ValueError(f"Duplicate format_id in registry: {fmt.format_id!r}")
        seen_ids.add(fmt.format_id)

        for raw_ext in fmt.extensions:
            ext = normalize_extension(raw_ext)
            if not ext or ext != raw_ext:
                raise ValueError(f"Format {fmt.format_id!r} has unnormalized extension {raw_ext!r}")
            if ext in index:
                raise ValueError(
                    f"Duplicate extension {ext!r} registered for {fmt.format_id!r} "
                    f"and {index[ext].format_id!r}"
                )
            index[ext] = fmt

    return index


_EXTENSION_INDEX: dict[str, SupportedFormat] = _build_extension_index(SUPPORTED_FORMATS)


def get_supported_formats() -> tuple[SupportedFormat, ...]:
    """Return all registered supported formats."""
    return SUPPORTED_FORMATS


def get_allowed_extensions() -> frozenset[str]:
    """Return the complete set of normalized allowed file extensions."""
    return frozenset(_EXTENSION_INDEX.keys())


def get_supported_format(extension: str) -> SupportedFormat | None:
    """Look up a SupportedFormat by extension (case-insensitive), or None if unsupported."""
    normalized = normalize_extension(extension)
    if not normalized:
        return None
    return _EXTENSION_INDEX.get(normalized)


def is_supported_extension(extension: str) -> bool:
    """Return True if the given extension is in the supported-format registry."""
    return get_supported_format(extension) is not None
