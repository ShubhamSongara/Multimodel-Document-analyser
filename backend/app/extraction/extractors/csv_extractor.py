"""CSV document extractor using pandas."""

import csv
from pathlib import Path
from typing import ClassVar

import pandas as pd
from pandas.errors import EmptyDataError, ParserError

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
from app.extraction.spreadsheet.profiler import build_worksheet_profile
from app.extraction.spreadsheet.schemas import WorkbookProfile
from app.extraction.types import DocumentType, ExtractionInput

logger = get_logger(__name__)

CANDIDATE_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
CANDIDATE_DELIMITERS = (",", ";", "\t", "|")


def _detect_encoding(file_path: Path) -> tuple[str, bool]:
    """Detect a readable text encoding from common candidates."""
    raw = file_path.read_bytes()
    for idx, encoding in enumerate(CANDIDATE_ENCODINGS):
        try:
            raw.decode(encoding)
            return encoding, idx > 1
        except UnicodeDecodeError:
            continue
    return "latin-1", True


def _detect_delimiter(file_path: Path, encoding: str) -> str:
    """Sniff CSV delimiter from sample lines, falling back to comma."""
    with file_path.open("r", encoding=encoding, errors="replace", newline="") as handle:
        sample = handle.read(8192)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="".join(CANDIDATE_DELIMITERS))
        return dialect.delimiter
    except csv.Error:
        return ","


class CsvExtractor(BaseExtractor):
    """Extracts columns, rows, delimiters, and row ranges from CSV files via pandas."""

    name: ClassVar[str] = "csv_extractor"
    supported_types: ClassVar[frozenset[DocumentType]] = frozenset({DocumentType.CSV})

    def extract(self, extraction_input: ExtractionInput) -> ExtractionResult:
        """Parse a CSV file into normalized tabular content with recovery warnings."""
        if extraction_input.file_size_bytes == 0 or extraction_input.file_path.stat().st_size == 0:
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.CSV,
                status=ExtractionStatus.FAILED,
                metadata={"row_count": 0, "column_count": 0},
                warnings=["CSV file is empty (0 bytes)."],
            )

        encoding, used_fallback_encoding = _detect_encoding(extraction_input.file_path)
        delimiter = _detect_delimiter(extraction_input.file_path, encoding)
        warnings: list[str] = []
        if used_fallback_encoding:
            warnings.append(f"CSV decoded using fallback encoding '{encoding}'.")

        malformed_lines: list[str] = []

        def _capture_bad_line(bad_line: list[str]) -> None:
            malformed_lines.append(delimiter.join(bad_line))
            return None

        try:
            with extraction_input.file_path.open(
                "r", encoding=encoding, errors="replace", newline=""
            ) as handle:
                header_row = next(csv.reader(handle, delimiter=delimiter), None)

            if not header_row:
                raise EmptyDataError("No header row")

            df = pd.read_csv(
                extraction_input.file_path,
                sep=delimiter,
                encoding=encoding,
                dtype=str,
                keep_default_na=False,
                header=0,
                names=[str(col).strip() for col in header_row],
                index_col=False,
                engine="python",
                on_bad_lines=_capture_bad_line,
            )
        except EmptyDataError:
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.CSV,
                status=ExtractionStatus.FAILED,
                metadata={"encoding": encoding, "delimiter": delimiter},
                warnings=["CSV file contains no columns or rows."],
            )
        except (ParserError, UnicodeError, OSError) as exc:
            logger.warning(
                "Failed to parse CSV document_id=%s (%s).",
                extraction_input.document_id,
                exc.__class__.__name__,
            )
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.CSV,
                status=ExtractionStatus.FAILED,
                metadata={"encoding": encoding, "delimiter": delimiter},
                warnings=["CSV file is malformed and could not be parsed."],
            )

        headers = [str(col).strip() for col in df.columns.tolist()]
        rows = [[str(cell).strip() for cell in row] for row in df.to_numpy().tolist()]

        if malformed_lines:
            warnings.append(
                f"Detected {len(malformed_lines)} malformed CSV line(s) that could not be "
                "aligned to table columns."
            )

        if not headers and not rows:
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.CSV,
                status=ExtractionStatus.FAILED,
                metadata={"encoding": encoding, "delimiter": delimiter},
                warnings=warnings or ["CSV file contains no extractable content."],
            )

        total_rows_including_header = 1 + len(rows)
        location = SourceLocation(
            row_start=1,
            row_end=total_rows_including_header,
            col_start=1,
            col_end=max(1, len(headers)),
            column_names=headers,
        )

        ws_profile = build_worksheet_profile(
            worksheet_name=extraction_input.original_filename,
            worksheet_index=0,
            headers=headers,
            data_rows=rows,
            row_start=1,
            row_end=total_rows_including_header,
        )
        workbook_profile = WorkbookProfile(
            document_id=extraction_input.document_id,
            original_filename=extraction_input.original_filename,
            workbook_format="csv",
            worksheet_count=1,
            worksheets=[ws_profile],
        )

        tables = [
            ExtractedTable(
                table_id=f"{extraction_input.document_id}-csv0",
                document_id=extraction_input.document_id,
                table_index=0,
                row_count=total_rows_including_header,
                col_count=max(1, len(headers)),
                headers=headers,
                rows=rows,
                location=location,
                caption=extraction_input.original_filename,
                extraction_method="pandas_csv",
            )
        ]
        segments = [
            TextSegment(
                text=ws_profile.summary_text,
                location=location,
                segment_type="table_summary",
            )
        ]

        status = ExtractionStatus.PARTIAL if malformed_lines else ExtractionStatus.SUCCESS
        metadata = {
            "encoding": encoding,
            "delimiter": delimiter,
            "row_count": len(rows),
            "column_count": len(headers),
            "columns": headers,
            "malformed_line_count": len(malformed_lines),
            "workbook_profile": workbook_profile.model_dump(mode="json"),
        }

        return ExtractionResult(
            document_id=extraction_input.document_id,
            file_type=DocumentType.CSV,
            status=status,
            content=ExtractedContent(segments=segments, tables=tables),
            metadata=metadata,
            warnings=warnings,
        )
