"""Unit tests for Batch 5 XLSX extraction using openpyxl."""

import uuid
from pathlib import Path

from openpyxl import Workbook

from app.extraction import DocumentType, ExtractionInput, ExtractionStatus
from app.extraction.extractors.xlsx_extractor import XlsxExtractor


def _make_input(path: Path) -> ExtractionInput:
    return ExtractionInput(
        document_id=uuid.uuid4(),
        document_type=DocumentType.XLSX,
        file_path=path,
        original_filename=path.name,
        file_extension=".xlsx",
        mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        file_size_bytes=path.stat().st_size,
    )


class TestXlsxExtractor:
    def test_single_and_multi_sheet_with_mixed_types_and_blanks(self, tmp_path: Path) -> None:
        xlsx_path = tmp_path / "financials.xlsx"
        wb = Workbook()
        ws1 = wb.active
        assert ws1 is not None
        ws1.title = "Revenue"
        ws1.append(["Quarter", "Amount", "Notes"])
        ws1.append(["Q1", 12500.5, None])
        ws1.append(["Q2", 15000, "Strong"])

        ws2 = wb.create_sheet("EmptySheet")
        _ = ws2
        wb.save(xlsx_path)

        result = XlsxExtractor().extract(_make_input(xlsx_path))
        assert result.status == ExtractionStatus.SUCCESS
        assert result.metadata["sheet_names"] == ["Revenue", "EmptySheet"]
        assert result.metadata["empty_sheets"] == ["EmptySheet"]
        assert result.metadata["formula_evaluation"] == "cached_values_only"
        assert len(result.content.tables) == 1
        table = result.content.tables[0]
        assert table.headers == ["Quarter", "Amount", "Notes"]
        assert table.rows == [["Q1", "12500.5", ""], ["Q2", "15000", "Strong"]]
        assert table.location is not None
        assert table.location.sheet_name == "Revenue"
        assert table.location.row_start == 1
        assert table.location.row_end == 3
        assert table.location.col_start == 1
        assert table.location.col_end == 3

    def test_truncates_large_sheet_as_partial(self, tmp_path: Path) -> None:
        xlsx_path = tmp_path / "large.xlsx"
        wb = Workbook()
        ws = wb.active
        assert ws is not None
        ws.title = "Data"
        for i in range(1, 10):
            ws.append([f"row_{i}", i])
        wb.save(xlsx_path)

        result = XlsxExtractor(max_rows_per_sheet=5).extract(_make_input(xlsx_path))
        assert result.status == ExtractionStatus.PARTIAL
        assert result.metadata["truncated_sheets"] == ["Data"]
        assert len(result.content.tables[0].rows) == 4

    def test_empty_and_corrupted_workbook(self, tmp_path: Path) -> None:
        empty_path = tmp_path / "empty.xlsx"
        Workbook().save(empty_path)
        assert XlsxExtractor().extract(_make_input(empty_path)).status == ExtractionStatus.FAILED

        corrupt_path = tmp_path / "corrupt.xlsx"
        corrupt_path.write_bytes(b"not an xlsx")
        corrupt_res = XlsxExtractor().extract(_make_input(corrupt_path))
        assert corrupt_res.status == ExtractionStatus.FAILED
        assert corrupt_res.warnings
