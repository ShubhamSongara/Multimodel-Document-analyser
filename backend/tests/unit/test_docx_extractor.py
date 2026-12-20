"""Unit tests for Batch 4 DOCX extraction using python-docx."""

import uuid
from pathlib import Path

from docx import Document as create_docx

from app.extraction import DocumentType, ExtractionInput, ExtractionStatus
from app.extraction.extractors.docx_extractor import DocxExtractor


def _make_input(path: Path) -> ExtractionInput:
    return ExtractionInput(
        document_id=uuid.uuid4(),
        document_type=DocumentType.DOCX,
        file_path=path,
        original_filename=path.name,
        file_extension=".docx",
        mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        file_size_bytes=path.stat().st_size,
    )


class TestDocxExtractor:
    def test_extracts_headings_paragraphs_and_tables_in_order(self, tmp_path: Path) -> None:
        docx_path = tmp_path / "report.docx"
        doc = create_docx()
        doc.core_properties.title = "Architecture Spec"
        doc.core_properties.author = "Engineering"
        doc.add_heading("Overview", level=1)
        doc.add_paragraph("First paragraph under overview.")
        doc.add_heading("Metrics", level=2)
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Metric"
        table.cell(0, 1).text = "Value"
        table.cell(1, 0).text = "Latency"
        table.cell(1, 1).text = "12ms"
        doc.add_paragraph("Closing note.")
        doc.save(docx_path)

        result = DocxExtractor().extract(_make_input(docx_path))
        assert result.status == ExtractionStatus.SUCCESS
        assert result.metadata["title"] == "Architecture Spec"
        assert result.metadata["heading_count"] == 2
        assert result.metadata["table_count"] == 1
        assert len(result.content.segments) == 4
        assert result.content.segments[0].segment_type == "heading"
        assert result.content.segments[0].location is not None
        assert result.content.segments[0].location.heading_level == 1
        assert result.content.segments[1].location is not None
        assert result.content.segments[1].location.section == "Overview"
        assert result.content.tables[0].headers == ["Metric", "Value"]
        assert result.content.tables[0].rows == [["Latency", "12ms"]]
        assert result.content.tables[0].location is not None
        assert result.content.tables[0].location.block_index == 3
        assert result.content.segments[3].location is not None
        assert result.content.segments[3].location.block_index == 4

    def test_empty_and_corrupted_docx(self, tmp_path: Path) -> None:
        empty_path = tmp_path / "empty.docx"
        create_docx().save(empty_path)
        empty_res = DocxExtractor().extract(_make_input(empty_path))
        assert empty_res.status == ExtractionStatus.FAILED
        assert empty_res.warnings

        corrupt_path = tmp_path / "corrupt.docx"
        corrupt_path.write_bytes(b"not a docx")
        corrupt_res = DocxExtractor().extract(_make_input(corrupt_path))
        assert corrupt_res.status == ExtractionStatus.FAILED
        assert corrupt_res.warnings
