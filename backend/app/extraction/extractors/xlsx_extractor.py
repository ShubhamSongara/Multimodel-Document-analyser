"""XLSX workbook extractor using openpyxl."""

from typing import Any, ClassVar

from openpyxl import load_workbook

from app.core.logging import get_logger
from app.extraction.base import BaseExtractor
from app.extraction.schemas import (
    ExtractedContent,
    ExtractedTable,
    ExtractionResult,
    ExtractionStatus,
    SourceLocation,
    TextSegment,
)
from app.extraction.types import DocumentType, ExtractionInput

logger = get_logger(__name__)

DEFAULT_MAX_ROWS_PER_SHEET = 10_000


def _format_cell_value(value: Any) -> str:
    """Convert an Excel cell value to a normalized string representation."""
    if value is None:
        return ""
    return str(value).strip()


class XlsxExtractor(BaseExtractor):
    """Extracts worksheets, cell values, tables, and sheet-level metadata from XLSX files."""

    name: ClassVar[str] = "xlsx_extractor"
    supported_types: ClassVar[frozenset[DocumentType]] = frozenset({DocumentType.XLSX})

    def __init__(self, *, max_rows_per_sheet: int = DEFAULT_MAX_ROWS_PER_SHEET) -> None:
        self._max_rows_per_sheet = max_rows_per_sheet

    def extract(self, extraction_input: ExtractionInput) -> ExtractionResult:
        """Extract tabular content and metadata from all worksheets in an XLSX workbook."""
        if extraction_input.file_size_bytes == 0 or extraction_input.file_path.stat().st_size == 0:
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.XLSX,
                status=ExtractionStatus.FAILED,
                metadata={"sheet_names": []},
                warnings=["XLSX file is empty (0 bytes)."],
            )

        try:
            workbook = load_workbook(
                filename=extraction_input.file_path,
                read_only=True,
                data_only=True,
            )
        except Exception as exc:
            logger.warning(
                "Failed to open XLSX document_id=%s (%s).",
                extraction_input.document_id,
                exc.__class__.__name__,
            )
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.XLSX,
                status=ExtractionStatus.FAILED,
                metadata={"error_type": exc.__class__.__name__},
                warnings=["XLSX file is corrupted or unreadable."],
            )

        warnings: list[str] = []
        tables: list[ExtractedTable] = []
        segments: list[TextSegment] = []
        empty_sheets: list[str] = []
        truncated_sheets: list[str] = []
        sheet_summaries: dict[str, dict[str, int]] = {}

        try:
            sheet_names = list(workbook.sheetnames)
            for sheet_name in sheet_names:
                ws = workbook[sheet_name]
                extracted_rows: list[tuple[int, list[str]]] = []
                max_col = 0
                truncated = False

                for row_idx, raw_row in enumerate(ws.iter_rows(values_only=True), start=1):
                    if len(extracted_rows) >= self._max_rows_per_sheet:
                        truncated = True
                        break
                    cells = [_format_cell_value(cell) for cell in raw_row]
                    if any(cell != "" for cell in cells):
                        # Trim trailing empty cells while preserving internal blank columns
                        last_non_empty = max(
                            idx for idx, val in enumerate(cells) if val != ""
                        )
                        trimmed = cells[: last_non_empty + 1]
                        max_col = max(max_col, len(trimmed))
                        extracted_rows.append((row_idx, trimmed))

                if truncated:
                    truncated_sheets.append(sheet_name)
                    warnings.append(
                        f"Worksheet '{sheet_name}' exceeded {self._max_rows_per_sheet} "
                        "non-empty rows and was truncated."
                    )

                if not extracted_rows:
                    empty_sheets.append(sheet_name)
                    warnings.append(f"Worksheet '{sheet_name}' is empty.")
                    sheet_summaries[sheet_name] = {"row_count": 0, "column_count": 0}
                    continue

                # Pad rows to uniform width for rectangular table representation
                normalized_rows = [
                    row_vals + [""] * (max_col - len(row_vals))
                    for _, row_vals in extracted_rows
                ]
                row_start = extracted_rows[0][0]
                row_end = extracted_rows[-1][0]
                headers = normalized_rows[0]
                data_rows = normalized_rows[1:]

                location = SourceLocation(
                    sheet_name=sheet_name,
                    row_start=row_start,
                    row_end=row_end,
                    col_start=1,
                    col_end=max_col,
                    column_names=headers,
                )

                tables.append(
                    ExtractedTable(
                        headers=headers,
                        rows=data_rows,
                        location=location,
                        caption=sheet_name,
                    )
                )
                col_summary = ", ".join(h or f"col_{i + 1}" for i, h in enumerate(headers))
                segments.append(
                    TextSegment(
                        text=(
                            f"Worksheet '{sheet_name}' (rows {row_start}-{row_end}, "
                            f"columns: {col_summary})"
                        ),
                        location=location,
                        segment_type="sheet_summary",
                    )
                )
                sheet_summaries[sheet_name] = {
                    "row_count": len(normalized_rows),
                    "column_count": max_col,
                }
        finally:
            workbook.close()

        metadata: dict[str, Any] = {
            "sheet_names": sheet_names,
            "sheet_count": len(sheet_names),
            "empty_sheets": empty_sheets,
            "truncated_sheets": truncated_sheets,
            "sheet_summaries": sheet_summaries,
            "formula_evaluation": "cached_values_only",
        }

        if not tables:
            status = ExtractionStatus.FAILED
        elif truncated_sheets:
            status = ExtractionStatus.PARTIAL
        else:
            status = ExtractionStatus.SUCCESS

        return ExtractionResult(
            document_id=extraction_input.document_id,
            file_type=DocumentType.XLSX,
            status=status,
            content=ExtractedContent(segments=segments, tables=tables),
            metadata=metadata,
            warnings=warnings,
        )
