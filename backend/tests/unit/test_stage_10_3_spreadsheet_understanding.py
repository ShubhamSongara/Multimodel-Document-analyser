"""Unit tests for Stage 10.3 Spreadsheet Understanding (XLSX, CSV, types, summaries)."""

import datetime as dt
import uuid
from pathlib import Path

from openpyxl import Workbook

from app.extraction.extractors.csv_extractor import CsvExtractor
from app.extraction.extractors.xlsx_extractor import XlsxExtractor
from app.extraction.schemas import ExtractionStatus
from app.extraction.spreadsheet.profiler import (
    RawCellSample,
    build_worksheet_profile,
    detect_column_type,
    interpret_column_name,
)
from app.extraction.spreadsheet.schemas import SpreadsheetColumnType
from app.extraction.types import DocumentType, ExtractionInput


def _xlsx_input(path: Path) -> ExtractionInput:
    return ExtractionInput(
        document_id=uuid.uuid4(),
        document_type=DocumentType.XLSX,
        file_path=path,
        original_filename=path.name,
        file_extension=".xlsx",
        mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        file_size_bytes=path.stat().st_size,
    )


def _csv_input(path: Path) -> ExtractionInput:
    return ExtractionInput(
        document_id=uuid.uuid4(),
        document_type=DocumentType.CSV,
        file_path=path,
        original_filename=path.name,
        file_extension=".csv",
        mime_type="text/csv",
        file_size_bytes=path.stat().st_size,
    )


class TestColumnAndDataTypeDetection:
    """Verify column interpretation, data types, leading zeros, dates, and ambiguity."""

    def test_column_interpretations_and_data_types(self) -> None:
        assert interpret_column_name("Emp_ID") == "Employee identifier"
        assert interpret_column_name("Dept") == "Department"
        assert interpret_column_name("DOJ") == "Date of joining"
        assert interpret_column_name("Qty") == "Quantity"

        # Leading-zero IDs stay STRING, never INTEGER
        t_id, *_ = detect_column_type(
            [
                RawCellSample(text="00123", raw_value="00123"),
                RawCellSample(text="00456", raw_value="00456"),
            ]
        )
        assert t_id == SpreadsheetColumnType.STRING

        # Dates vs Datetimes vs Booleans vs Decimals vs Mixed
        t_date, *_ = detect_column_type(
            [RawCellSample(text="2026-01-15", raw_value=dt.date(2026, 1, 15), is_date=True)]
        )
        assert t_date == SpreadsheetColumnType.DATE

        t_dt, *_ = detect_column_type(
            [
                RawCellSample(
                    text="2026-01-15 14:30:00",
                    raw_value=dt.datetime(2026, 1, 15, 14, 30, 0),
                    is_date=True,
                )
            ]
        )
        assert t_dt == SpreadsheetColumnType.DATETIME

        t_bool, *_ = detect_column_type(
            [
                RawCellSample(text="true", raw_value=True),
                RawCellSample(text="false", raw_value=False),
            ]
        )
        assert t_bool == SpreadsheetColumnType.BOOLEAN

        t_curr, _, is_curr, is_pct, _, _ = detect_column_type(
            [
                RawCellSample(text="₹12,50,000", raw_value=1250000, number_format="₹#,##0"),
                RawCellSample(text="₹14,00,000.50", raw_value=1400000.5, number_format="₹#,##0.00"),
            ]
        )
        assert t_curr == SpreadsheetColumnType.DECIMAL
        assert is_curr is True
        assert is_pct is False

        t_mixed, conf, *_ = detect_column_type(
            [RawCellSample(text="100"), RawCellSample(text="N/A"), RawCellSample(text="200")]
        )
        assert t_mixed == SpreadsheetColumnType.MIXED
        assert conf < 1.0

    def test_duplicate_and_blank_headers_preserved(self) -> None:
        profile = build_worksheet_profile(
            worksheet_name="Data",
            worksheet_index=0,
            headers=["Emp_ID", "", "Emp_ID"],
            data_rows=[["001", "A", "002"]],
            row_start=1,
            row_end=2,
        )
        assert profile.columns[0].original_name == "Emp_ID"
        assert profile.columns[0].is_duplicate_header is False
        assert profile.columns[1].header_present is False
        assert profile.columns[2].is_duplicate_header is True
        assert profile.excel_range == "A1:C2"


class TestXlsxAndCsvExtractors:
    """Verify multi-sheet, hidden/empty sheets, blank leading rows, and CSV edge cases."""

    def test_xlsx_multi_sheet_hidden_empty_and_row_numbers(self, tmp_path: Path) -> None:
        xlsx_path = tmp_path / "company.xlsx"
        wb = Workbook()
        ws1 = wb.active
        assert ws1 is not None
        ws1.title = "Employees & HR"
        # Leave rows 1-2 blank to verify Excel row_start=3
        ws1.cell(row=3, column=1, value="Emp_ID")
        ws1.cell(row=3, column=2, value="Dept")
        ws1.cell(row=3, column=3, value="DOJ")
        ws1.cell(row=3, column=4, value="Salary")
        ws1.cell(row=4, column=1, value="00123")
        ws1.cell(row=4, column=2, value="Engineering")
        ws1.cell(row=4, column=3, value=dt.date(2025, 4, 1))
        ws1.cell(row=4, column=4, value=125000)

        ws2 = wb.create_sheet("Empty_Sheet")
        _ = ws2

        ws3 = wb.create_sheet("Hidden_Audit")
        ws3.sheet_state = "hidden"
        ws3.append(["Audit_ID", "Passed"])
        ws3.append([1, True])
        wb.save(xlsx_path)

        res = XlsxExtractor().extract(_xlsx_input(xlsx_path))
        assert res.status == ExtractionStatus.SUCCESS
        assert res.metadata["sheet_names"] == ["Employees & HR", "Empty_Sheet", "Hidden_Audit"]
        assert res.metadata["empty_sheets"] == ["Empty_Sheet"]
        assert res.metadata["hidden_sheets"] == ["Hidden_Audit"]

        t_emp = res.content.tables[0]
        assert t_emp.location is not None
        assert t_emp.location.row_start == 3
        assert t_emp.location.row_end == 4
        assert t_emp.rows[0][0] == "00123"  # leading zero preserved

        wp = res.metadata["workbook_profile"]
        emp_prof = wp["worksheets"][0]
        assert emp_prof["excel_range"] == "A3:D4"
        assert emp_prof["columns"][0]["detected_type"] == "string"
        assert emp_prof["columns"][0]["contextual_interpretation"] == "Employee identifier"
        assert emp_prof["columns"][2]["detected_type"] == "date"

    def test_csv_semicolon_quoted_fallback_encoding_and_errors(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "ledger.csv"
        csv_path.write_bytes(
            'Dept;Amount;Note\n"Finance, Ops";1500.50;"Q1; ok"\n'.encode("cp1252")
        )
        res = CsvExtractor().extract(_csv_input(csv_path))
        assert res.status == ExtractionStatus.SUCCESS
        assert res.metadata["delimiter"] == ";"
        assert res.content.tables[0].rows[0] == ["Finance, Ops", "1500.50", "Q1; ok"]
        assert "workbook_profile" in res.metadata

        empty_csv = tmp_path / "empty.csv"
        empty_csv.write_bytes(b"")
        assert CsvExtractor().extract(_csv_input(empty_csv)).status == ExtractionStatus.FAILED

        bad_xlsx = tmp_path / "bad.xlsx"
        bad_xlsx.write_bytes(b"not-an-xlsx")
        assert XlsxExtractor().extract(_xlsx_input(bad_xlsx)).status == ExtractionStatus.FAILED
