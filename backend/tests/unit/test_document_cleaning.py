"""Unit tests for Phase 5.1 document cleaning operations, heuristics, and quality."""

import uuid

from app.cleaning import CleanedDocument, CleaningConfig, DocumentCleaner
from app.cleaning.operations import (
    clean_table,
    normalize_line_breaks,
    normalize_whitespace,
    remove_extraction_artifacts,
)
from app.extraction.schemas import (
    ExtractedContent,
    ExtractedTable,
    ExtractionResult,
    ExtractionStatus,
    SourceLocation,
    TextSegment,
)
from app.extraction.types import DocumentType


def _make_result(
    file_type: DocumentType,
    *,
    segments: list[TextSegment] | None = None,
    tables: list[ExtractedTable] | None = None,
    status: ExtractionStatus = ExtractionStatus.SUCCESS,
) -> ExtractionResult:
    return ExtractionResult(
        document_id=uuid.uuid4(),
        file_type=file_type,
        status=status,
        content=ExtractedContent(
            segments=segments or [],
            tables=tables or [],
        ),
        metadata={"source": "unit-test"},
        warnings=[],
    )


class TestWhitespaceAndLineBreaks:
    def test_whitespace_normalization_and_empty(self) -> None:
        assert normalize_whitespace("") == ""
        assert normalize_whitespace("   hello   world  \t  test   ") == "hello world test"
        assert normalize_whitespace("a\n\n\n\nb") == "a\n\nb"
        assert normalize_whitespace("  - item   one\n  - item  two") == "  - item one\n  - item two"

    def test_line_break_normalization_crlf_lf_cr_and_pdf_soft_wraps(self) -> None:
        assert normalize_line_breaks("a\r\nb\rc\n\n\nd") == "a\nb\nc\n\nd"

        pdf_text = (
            "This is a sentence that wraps\n"
            "across two lines.\n\n"
            "# Section Heading\n"
            "- First item\n"
            "- Second item"
        )
        unwrapped = normalize_line_breaks(pdf_text, unwrap_soft_wraps=True)
        assert "This is a sentence that wraps across two lines." in unwrapped
        assert "\n\n# Section Heading\n- First item\n- Second item" in unwrapped

    def test_code_block_preserves_indentation_and_spacing(self) -> None:
        code = "def add(a, b):\r\n    return  a + b\r\n"
        result = _make_result(
            DocumentType.MARKDOWN,
            segments=[TextSegment(text=code, segment_type="code_block")],
        )
        cleaned = DocumentCleaner().clean(result)
        assert cleaned.content.segments[0].text == "def add(a, b):\n    return  a + b"


class TestHeaderFooterRemoval:
    def test_removes_repeated_pdf_headers_and_footers(self) -> None:
        segments = [
            TextSegment(
                text=f"Acme Corp Confidential\nBody content for page {p}.\nPage {p} of 4",
                location=SourceLocation(page_number=p),
                segment_type="page_text",
            )
            for p in range(1, 5)
        ]
        cleaned = DocumentCleaner().clean(_make_result(DocumentType.PDF, segments=segments))
        assert cleaned.cleaning_summary.removed_header_footer_count == 8
        for p, seg in enumerate(cleaned.content.segments, start=1):
            assert "Acme Corp Confidential" not in seg.text
            assert f"Page {p} of 4" not in seg.text
            assert f"Body content for page {p}." in seg.text

    def test_preserves_different_section_headers_and_legitimate_repeated_body_paragraphs(
        self,
    ) -> None:
        segments = [
            TextSegment(
                text=f"Section {p} Header\nStandard disclaimer paragraph.\nFooter note {p}.",
                location=SourceLocation(page_number=p),
                segment_type="page_text",
            )
            for p in range(1, 5)
        ]
        # Section headers differ per page; middle disclaimer repeats on every page
        cleaned = DocumentCleaner(
            CleaningConfig(min_header_footer_pages=3, min_header_footer_ratio=0.75)
        ).clean(_make_result(DocumentType.PDF, segments=segments))
        for seg in cleaned.content.segments:
            assert "Standard disclaimer paragraph." in seg.text

    def test_preserves_document_without_headers_or_footers(self) -> None:
        segments = [
            TextSegment(
                text=f"Unique opening line {p}.\nBody {p}.",
                location=SourceLocation(page_number=p),
                segment_type="page_text",
            )
            for p in range(1, 4)
        ]
        cleaned = DocumentCleaner().clean(_make_result(DocumentType.PDF, segments=segments))
        assert cleaned.cleaning_summary.removed_header_footer_count == 0
        assert len(cleaned.content.segments) == 3


class TestHeadingsTablesAndArtifacts:
    def test_preserves_docx_markdown_and_pdf_headings(self) -> None:
        md = _make_result(
            DocumentType.MARKDOWN,
            segments=[
                TextSegment(
                    text="#  Main   Title",
                    location=SourceLocation(heading_level=1, section="Main Title"),
                    segment_type="heading",
                ),
                TextSegment(
                    text="##  Sub   Heading",
                    location=SourceLocation(heading_level=2, section="Sub Heading"),
                    segment_type="heading",
                ),
            ],
        )
        cleaned = DocumentCleaner().clean(md)
        assert cleaned.content.segments[0].text == "# Main Title"
        assert cleaned.content.segments[0].location is not None
        assert cleaned.content.segments[0].location.heading_level == 1
        assert cleaned.content.segments[1].text == "## Sub Heading"

    def test_preserves_table_structure_empty_cells_and_special_chars(self) -> None:
        table = ExtractedTable(
            headers=["Metric\x00", "Q1  Amount", "Notes"],
            rows=[
                ["Revenue  (€)", "$1,200.50", ""],
                ["Δ  Margin", "18.5%", "α + β ≥ 0"],
            ],
            location=SourceLocation(
                sheet_name="Summary", row_start=1, row_end=3, col_start=1, col_end=3
            ),
            caption="Summary  Sheet",
        )
        cleaned_table, art_count = clean_table(table)
        assert art_count >= 1
        assert cleaned_table.headers == ["Metric", "Q1 Amount", "Notes"]
        assert cleaned_table.rows == [
            ["Revenue (€)", "$1,200.50", ""],
            ["Δ Margin", "18.5%", "α + β ≥ 0"],
        ]
        assert cleaned_table.location is not None
        assert cleaned_table.location.sheet_name == "Summary"
        assert cleaned_table.caption == "Summary Sheet"

    def test_removes_artifacts_while_preserving_unicode_math_and_currency(self) -> None:
        raw = "Cost:\x00  €500  ±  5%\u200b\ufffd\n-----\n∑ x_i ≤ 100"
        cleaned, count = remove_extraction_artifacts(raw)
        assert "\x00" not in cleaned
        assert "\ufffd" not in cleaned
        assert "\u200b" not in cleaned
        assert "-----" not in cleaned
        assert "€500" in cleaned
        assert "±" in cleaned
        assert "∑ x_i ≤ 100" in cleaned
        assert count >= 4


class TestCleaningQualityAndSafety:
    def test_idempotency_and_non_destructive_original(self) -> None:
        original = _make_result(
            DocumentType.TXT,
            segments=[
                TextSegment(
                    text="  Hello\x00   world!\r\n\r\n\r\nSecond   paragraph.  ",
                    location=SourceLocation(line_start=1, line_end=4),
                    segment_type="paragraph",
                )
            ],
        )
        snapshot = original.model_copy(deep=True)
        cleaner = DocumentCleaner()

        first = cleaner.clean(original)
        assert isinstance(first, CleanedDocument)
        assert original == snapshot  # Original ExtractionResult untouched

        re_wrapped = ExtractionResult(
            document_id=first.document_id,
            file_type=first.file_type,
            status=first.extraction_status,
            content=first.content,
            metadata=first.metadata,
            warnings=first.warnings,
        )
        second = cleaner.clean(re_wrapped)
        assert second.content == first.content

    def test_empty_and_failed_extraction_handled_safely(self) -> None:
        failed = _make_result(DocumentType.PDF, status=ExtractionStatus.FAILED)
        cleaned = DocumentCleaner().clean(failed)
        assert cleaned.extraction_status == ExtractionStatus.FAILED
        assert cleaned.content.segments == []
        assert cleaned.content.tables == []

    def test_large_document_cleaning_determinism(self) -> None:
        segments = [
            TextSegment(
                text=f"Paragraph   {i}   with\r\nsoft   wrap.",
                location=SourceLocation(page_number=(i % 10) + 1),
                segment_type="page_text",
            )
            for i in range(500)
        ]
        res = _make_result(DocumentType.PDF, segments=segments)
        cleaner = DocumentCleaner(CleaningConfig(min_header_footer_pages=100))
        c1 = cleaner.clean(res)
        c2 = cleaner.clean(res)
        assert c1.content == c2.content
        assert len(c1.content.segments) == 500
