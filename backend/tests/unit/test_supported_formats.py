"""Unit tests for the centralized supported-format registry (Phase 3 Stage 1)."""

import pytest

from app.core.supported_formats import (
    SUPPORTED_FORMATS,
    FormatCategory,
    SupportedFormat,
    _build_extension_index,
    get_allowed_extensions,
    get_supported_format,
    get_supported_formats,
    is_supported_extension,
    normalize_extension,
)


def test_all_specified_formats_and_extensions_present() -> None:
    """Registry must include exactly the 9 formats and 10 extensions from Phase 3.1."""
    formats = get_supported_formats()
    assert len(formats) == 9

    expected_extensions = {
        ".pdf",
        ".docx",
        ".xlsx",
        ".csv",
        ".txt",
        ".md",
        ".markdown",
        ".png",
        ".jpg",
        ".jpeg",
    }
    assert get_allowed_extensions() == expected_extensions


def test_markdown_supports_both_md_and_markdown() -> None:
    """Markdown format must resolve for both .md and .markdown."""
    md_fmt = get_supported_format(".md")
    markdown_fmt = get_supported_format(".markdown")

    assert md_fmt is not None
    assert markdown_fmt is not None
    assert md_fmt == markdown_fmt
    assert md_fmt.format_id == "markdown"
    assert md_fmt.display_name == "Markdown"
    assert md_fmt.extensions == (".md", ".markdown")


@pytest.mark.parametrize(
    ("raw_ext", "expected_id"),
    [
        (".pdf", "pdf"),
        (".PDF", "pdf"),
        ("pdf", "pdf"),
        ("  .Docx ", "docx"),
        (".XLSX", "xlsx"),
        (".CsV", "csv"),
        (".TXT", "txt"),
        (".MD", "markdown"),
        ("MARKDOWN", "markdown"),
        (".PNG", "png"),
        (".JPG", "jpg"),
        (".JPEG", "jpeg"),
    ],
)
def test_case_insensitive_and_normalized_lookup(raw_ext: str, expected_id: str) -> None:
    """Extension lookup must be case-insensitive and handle leading dots consistently."""
    assert is_supported_extension(raw_ext) is True
    fmt = get_supported_format(raw_ext)
    assert fmt is not None
    assert fmt.format_id == expected_id


@pytest.mark.parametrize(
    "unsupported_ext",
    [
        "",
        "   ",
        ".",
        ".exe",
        ".sh",
        ".html",
        ".zip",
        ".doc",
        ".xls",
        ".gif",
        ".webp",
        "ppt",
    ],
)
def test_unsupported_extensions_rejected(unsupported_ext: str) -> None:
    """Unsupported or empty extensions must not be matched."""
    assert is_supported_extension(unsupported_ext) is False
    assert get_supported_format(unsupported_ext) is None


def test_registry_has_no_duplicate_extensions_and_rejects_duplicates() -> None:
    """Registry extensions must be unique and builder must reject duplicates."""
    all_exts = [ext for fmt in SUPPORTED_FORMATS for ext in fmt.extensions]
    assert len(all_exts) == len(set(all_exts))

    duplicate_formats = (
        SupportedFormat(
            format_id="a",
            display_name="A",
            extensions=(".pdf",),
            category=FormatCategory.DOCUMENT,
            expected_mime_types=("application/pdf",),
        ),
        SupportedFormat(
            format_id="b",
            display_name="B",
            extensions=(".pdf",),
            category=FormatCategory.DOCUMENT,
            expected_mime_types=("application/pdf",),
        ),
    )
    with pytest.raises(ValueError, match="Duplicate extension"):
        _build_extension_index(duplicate_formats)


def test_normalize_extension_behavior() -> None:
    """normalize_extension should trim, lowercase, and ensure a single leading dot."""
    assert normalize_extension("PDF") == ".pdf"
    assert normalize_extension(" .Md ") == ".md"
    assert normalize_extension("") == ""
    assert normalize_extension(".") == ""
