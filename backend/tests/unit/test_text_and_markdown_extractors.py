"""Unit tests for Batch 7 TXT and Markdown extractors."""

import uuid
from pathlib import Path

from app.extraction import DocumentType, ExtractionInput, ExtractionStatus
from app.extraction.extractors.markdown_extractor import MarkdownExtractor
from app.extraction.extractors.txt_extractor import TxtExtractor


def _make_input(path: Path, doc_type: DocumentType, ext: str, mime: str) -> ExtractionInput:
    return ExtractionInput(
        document_id=uuid.uuid4(),
        document_type=doc_type,
        file_path=path,
        original_filename=path.name,
        file_extension=ext,
        mime_type=mime,
        file_size_bytes=path.stat().st_size,
    )


class TestTxtExtractor:
    def test_multi_paragraph_utf8_and_non_ascii(self, tmp_path: Path) -> None:
        txt_path = tmp_path / "notes.txt"
        txt_path.write_text("First line.\nSecond line.\n\nCafé résumé.\n", encoding="utf-8")

        result = TxtExtractor().extract(
            _make_input(txt_path, DocumentType.TXT, ".txt", "text/plain")
        )
        assert result.status == ExtractionStatus.SUCCESS
        assert len(result.content.segments) == 2
        assert result.content.segments[0].location is not None
        assert result.content.segments[0].location.line_start == 1
        assert result.content.segments[0].location.line_end == 2
        assert "Café résumé." in result.content.segments[1].text

    def test_empty_and_invalid_encoding_txt(self, tmp_path: Path) -> None:
        empty_path = tmp_path / "empty.txt"
        empty_path.write_bytes(b"")
        assert (
            TxtExtractor()
            .extract(_make_input(empty_path, DocumentType.TXT, ".txt", "text/plain"))
            .status
            == ExtractionStatus.FAILED
        )

        latin_path = tmp_path / "cp1252.txt"
        latin_path.write_bytes("Price: \x8050".encode("latin-1"))
        res = TxtExtractor().extract(
            _make_input(latin_path, DocumentType.TXT, ".txt", "text/plain")
        )
        assert res.status == ExtractionStatus.SUCCESS
        assert res.warnings


class TestMarkdownExtractor:
    def test_headings_lists_and_code_blocks(self, tmp_path: Path) -> None:
        md_path = tmp_path / "guide.md"
        md_path.write_text(
            "# Title\n\nIntro paragraph.\n\n## Steps\n- Step one\n- Step two\n\n"
            "```python\nprint('hi')\n```\n",
            encoding="utf-8",
        )

        result = MarkdownExtractor().extract(
            _make_input(md_path, DocumentType.MARKDOWN, ".md", "text/markdown")
        )
        assert result.status == ExtractionStatus.SUCCESS
        assert result.metadata["heading_count"] == 2
        assert result.metadata["code_block_count"] == 1
        types = [seg.segment_type for seg in result.content.segments]
        assert types == ["heading", "paragraph", "heading", "list_item", "list_item", "code_block"]
        assert result.content.segments[0].location is not None
        assert result.content.segments[0].location.heading_level == 1
        assert result.content.segments[3].location is not None
        assert result.content.segments[3].location.section == "Steps"

    def test_empty_markdown_returns_failed(self, tmp_path: Path) -> None:
        md_path = tmp_path / "empty.markdown"
        md_path.write_bytes(b"")
        res = MarkdownExtractor().extract(
            _make_input(md_path, DocumentType.MARKDOWN, ".markdown", "text/markdown")
        )
        assert res.status == ExtractionStatus.FAILED
