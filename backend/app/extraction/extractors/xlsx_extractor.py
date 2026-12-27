"""Stage 10.3 XLSX workbook extractor with column understanding, types, and summaries."""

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
from app.extraction.spreadsheet.profiler import RawCellSample, build_worksheet_profile
from app.extraction.spreadsheet.schemas import WorkbookProfile, WorksheetProfile
from app.extraction.types import DocumentType, ExtractionInput

logger = get_logger(__name__)

DEFAULT_MAX_ROWS_PER_SHEET = 10_000


def _format_cell_value(value: Any) -> str:
    """Convert an Excel cell value to a normalized string representation."""
    if value is None:
        return ""
    return str(value).strip()


class XlsxExtractor(BaseExtractor):
    """Extracts worksheets, column profiles, types, tables, and summaries from XLSX."""

    name: ClassVar[str] = "xlsx_extractor"
    supported_types: ClassVar[frozenset[DocumentType]] = frozenset({DocumentType.XLSX})

    def __init__(self, *, max_rows_per_sheet: int = DEFAULT_MAX_ROWS_PER_SHEET) -> None:
        self._max_rows_per_sheet = max_rows_per_sheet

    def extract(self, extraction_input: ExtractionInput) -> ExtractionResult:
        """Extract tabular content, column profiles, and summaries from all worksheets."""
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
        hidden_sheets: list[str] = []
        truncated_sheets: list[str] = []
        sheet_summaries: dict[str, dict[str, int]] = {}
        ws_profiles: list[WorksheetProfile] = []

        try:
            sheet_names = list(workbook.sheetnames)
            for sheet_idx, sheet_name in enumerate(sheet_names):
                ws = workbook[sheet_name]
                is_hidden = getattr(ws, "sheet_state", "visible") != "visible"
                if is_hidden:
                    hidden_sheets.append(sheet_name)

                merged_ranges: list[str] = []
                merged_obj = getattr(ws, "merged_cells", None)
                if merged_obj is not None and hasattr(merged_obj, "ranges"):
                    merged_ranges = [str(r) for r in merged_obj.ranges]

                extracted_rows: list[tuple[int, list[RawCellSample]]] = []
                max_col = 0
                truncated = False

                for row_idx, raw_row in enumerate(ws.iter_rows(values_only=False), start=1):
                    if len(extracted_rows) >= self._max_rows_per_sheet:
                        truncated = True
                        break
                    samples = [
                        RawCellSample(
                            text=_format_cell_value(getattr(cell, "value", cell)),
                            raw_value=getattr(cell, "value", cell),
                            is_date=bool(getattr(cell, "is_date", False)),
                            number_format=getattr(cell, "number_format", None),
                        )
                        for cell in raw_row
                    ]
                    if any(s.text != "" for s in samples):
                        last_non_empty = max(
                            idx for idx, s in enumerate(samples) if s.text != ""
                        )
                        trimmed = samples[: last_non_empty + 1]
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
                    ws_profile = build_worksheet_profile(
                        worksheet_name=sheet_name,
                        worksheet_index=sheet_idx,
                        headers=[],
                        data_rows=[],
                        is_hidden=is_hidden,
                        merged_cell_ranges=merged_ranges,
                    )
                    ws_profiles.append(ws_profile)
                    continue

                normalized_samples = [
                    row_samples + [RawCellSample(text="")] * (max_col - len(row_samples))
                    for _, row_samples in extracted_rows
                ]
                normalized_rows = [[s.text for s in row_s] for row_s in normalized_samples]
                row_start = extracted_rows[0][0]
                row_end = extracted_rows[-1][0]
                headers = normalized_rows[0]
                data_rows = normalized_rows[1:]
                data_sample_rows = normalized_samples[1:]

                raw_samples_by_col = [
                    [row_s[c_idx] for row_s in data_sample_rows]
                    for c_idx in range(max_col)
                ]

                ws_profile = build_worksheet_profile(
                    worksheet_name=sheet_name,
                    worksheet_index=sheet_idx,
                    headers=headers,
                    data_rows=data_rows,
                    raw_samples_by_col=raw_samples_by_col,
                    row_start=row_start,
                    row_end=row_end,
                    is_hidden=is_hidden,
                    merged_cell_ranges=merged_ranges,
                )
                ws_profiles.append(ws_profile)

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
                        table_id=f"{extraction_input.document_id}-s{sheet_idx}",
                        document_id=extraction_input.document_id,
                        table_index=len(tables),
                        row_count=len(normalized_rows),
                        col_count=max_col,
                        headers=headers,
                        rows=data_rows,
                        location=location,
                        caption=sheet_name,
                        extraction_method="openpyxl_worksheet",
                    )
                )
                segments.append(
                    TextSegment(
                        text=ws_profile.summary_text,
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

        workbook_profile = WorkbookProfile(
            document_id=extraction_input.document_id,
            original_filename=extraction_input.original_filename,
            workbook_format="xlsx",
            worksheet_count=len(sheet_names),
            worksheets=ws_profiles,
        )

        metadata: dict[str, Any] = {
            "sheet_names": sheet_names,
            "sheet_count": len(sheet_names),
            "empty_sheets": empty_sheets,
            "hidden_sheets": hidden_sheets,
            "truncated_sheets": truncated_sheets,
            "sheet_summaries": sheet_summaries,
            "workbook_profile": workbook_profile.model_dump(mode="json"),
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
