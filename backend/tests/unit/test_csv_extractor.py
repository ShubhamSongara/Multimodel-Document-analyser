"""Unit tests for Batch 6 CSV extraction using pandas."""

import uuid
from pathlib import Path

from app.extraction import DocumentType, ExtractionInput, ExtractionStatus
from app.extraction.extractors.csv_extractor import CsvExtractor


def _make_input(path: Path) -> ExtractionInput:
    return ExtractionInput(
        document_id=uuid.uuid4(),
        document_type=DocumentType.CSV,
        file_path=path,
        original_filename=path.name,
        file_extension=".csv",
        mime_type="text/csv",
        file_size_bytes=path.stat().st_size,
    )


class TestCsvExtractor:
    def test_standard_csv_with_missing_values_and_non_ascii(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "sales.csv"
        csv_path.write_text("name,region,amount\nCafé,EU,120\nItem B,,95\n", encoding="utf-8")

        result = CsvExtractor().extract(_make_input(csv_path))
        assert result.status == ExtractionStatus.SUCCESS
        assert result.metadata["delimiter"] == ","
        assert result.metadata["row_count"] == 2
        assert result.content.tables[0].headers == ["name", "region", "amount"]
        assert result.content.tables[0].rows == [["Café", "EU", "120"], ["Item B", "", "95"]]
        assert result.content.tables[0].location is not None
        assert result.content.tables[0].location.row_start == 1
        assert result.content.tables[0].location.row_end == 3

    def test_semicolon_delimiter(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "semi.csv"
        csv_path.write_text("id;label\n1;Alpha\n2;Beta\n", encoding="utf-8")

        result = CsvExtractor().extract(_make_input(csv_path))
        assert result.status == ExtractionStatus.SUCCESS
        assert result.metadata["delimiter"] == ";"
        assert result.content.tables[0].rows == [["1", "Alpha"], ["2", "Beta"]]

    def test_empty_and_malformed_csv(self, tmp_path: Path) -> None:
        empty_path = tmp_path / "empty.csv"
        empty_path.write_bytes(b"")
        assert CsvExtractor().extract(_make_input(empty_path)).status == ExtractionStatus.FAILED

        malformed_path = tmp_path / "malformed.csv"
        malformed_path.write_text("a,b\n1,2\n3,4,5,6\n7,8\n", encoding="utf-8")
        malformed_res = CsvExtractor().extract(_make_input(malformed_path))
        assert malformed_res.status == ExtractionStatus.PARTIAL
        assert malformed_res.metadata["malformed_line_count"] == 1
        assert malformed_res.warnings
