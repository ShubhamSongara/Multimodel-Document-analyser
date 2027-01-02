"""Phase 11.1 structured XLSX/CSV data loading, schema inspection, and source-row mapping."""

import csv
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook
from pandas.errors import EmptyDataError, ParserError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.analytics.exceptions import AnalyticsExecutionError, AnalyticsValidationError
from app.analytics.schemas import ColumnDataType, ColumnSchemaInfo, DatasetSchemaSummary
from app.core.config import Settings, get_settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import ResourceNotFoundError, StorageError
from app.core.logging import get_logger
from app.models.document import Document
from app.models.workspace import Workspace
from app.services.storage_service import StorageService

logger = get_logger(__name__)

SOURCE_ROW_COL = "__source_row__"
CANDIDATE_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
_CURRENCY_RE = re.compile(r"^[\s₹$€£¥]*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*%?$")
_BOOL_TRUE = {"true", "yes", "1"}
_BOOL_FALSE = {"false", "no", "0"}


@dataclass(slots=True)
class LoadedDataset:
    """In-memory typed DataFrame with preserved original source-row mapping and schema."""

    df: pd.DataFrame
    schema: DatasetSchemaSummary
    column_by_internal: dict[str, ColumnSchemaInfo]
    original_to_internal: dict[str, str]


def _disambiguate_headers(raw_headers: list[Any]) -> list[tuple[str, str, bool]]:
    """Return (original_name, internal_name, is_duplicate) tuples safely."""
    seen_counts: dict[str, int] = {}
    used_internal: set[str] = set()
    result: list[tuple[str, str, bool]] = []

    for idx, raw in enumerate(raw_headers, start=1):
        base = str(raw).strip() if raw is not None else ""
        if not base or base.lower() == "nan":
            base = f"Column_{idx}"
        count = seen_counts.get(base, 0) + 1
        seen_counts[base] = count
        is_dup = count > 1
        internal = base if count == 1 else f"{base} ({count})"
        while internal in used_internal or internal == SOURCE_ROW_COL:
            count += 1
            internal = f"{base} ({count})"
            is_dup = True
        used_internal.add(internal)
        result.append((base, internal, is_dup))
    return result


def _parse_numeric_scalar(val: Any) -> float | None:
    """Parse numeric value, handling currency symbols and thousands separators."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip()
    if not text or text.lower() in {"nan", "none", "null", "na", "n/a", "-"}:
        return None
    # Strip leading/trailing currency & commas
    cleaned = text.replace(",", "").strip()
    for sym in ("₹", "$", "€", "£", "¥", "%"):
        cleaned = cleaned.replace(sym, "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _is_missing_scalar(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and pd.isna(val):
        return True
    if isinstance(val, str):
        return val.strip() == "" or val.strip().lower() in {"nan", "none", "null", "na", "n/a"}
    return False


def _inspect_and_coerce_column(series: pd.Series) -> tuple[pd.Series, ColumnDataType, int, int]:
    """Infer column type and coerce series safely without fabricating zeros."""
    total = len(series)
    non_null_mask = ~series.map(_is_missing_scalar)
    non_null_count = int(non_null_mask.sum())
    missing_count = total - non_null_count

    if non_null_count == 0:
        return series.where(non_null_mask, other=pd.NA), ColumnDataType.EMPTY, 0, missing_count

    non_null_vals = series[non_null_mask].tolist()

    # 1. Boolean check (strict true/false/yes/no; pure 0/1 treated as numeric)
    lowered = [str(v).strip().lower() for v in non_null_vals]
    if all(
        isinstance(v, bool) or s in {"true", "false", "yes", "no"}
        for v, s in zip(non_null_vals, lowered, strict=True)
    ):
        coerced = series.map(
            lambda v: (
                pd.NA
                if _is_missing_scalar(v)
                else (v if isinstance(v, bool) else str(v).strip().lower() in _BOOL_TRUE)
            )
        )
        return coerced, ColumnDataType.BOOLEAN, non_null_count, missing_count

    # 2. Numeric check
    parsed_nums = [_parse_numeric_scalar(v) for v in non_null_vals]
    num_hits = sum(1 for x in parsed_nums if x is not None)
    if num_hits == non_null_count:
        coerced = series.map(lambda v: pd.NA if _is_missing_scalar(v) else _parse_numeric_scalar(v))
        return (
            pd.to_numeric(coerced, errors="coerce"),
            ColumnDataType.NUMERIC,
            non_null_count,
            missing_count,
        )

    # 3. Datetime check
    try:
        parsed_dt = pd.to_datetime(
            series.where(non_null_mask, other=None), format="mixed", errors="coerce"
        )
        dt_hits = int(parsed_dt.notna().sum())
        if dt_hits == non_null_count:
            return parsed_dt, ColumnDataType.DATETIME, non_null_count, missing_count
    except Exception:
        dt_hits = 0

    # 4. Mixed vs Text
    if num_hits > 0 and num_hits < non_null_count:
        return (
            series.where(non_null_mask, other=pd.NA),
            ColumnDataType.MIXED,
            non_null_count,
            missing_count,
        )

    cleaned_text = series.map(lambda v: pd.NA if _is_missing_scalar(v) else str(v).strip())
    return cleaned_text, ColumnDataType.TEXT, non_null_count, missing_count


def _detect_csv_encoding(file_path: Path) -> str:
    raw = file_path.read_bytes()
    for encoding in CANDIDATE_ENCODINGS:
        try:
            raw.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin-1"


def _detect_csv_delimiter(file_path: Path, encoding: str) -> str:
    with file_path.open("r", encoding=encoding, errors="replace", newline="") as handle:
        sample = handle.read(8192)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="".join(CANDIDATE_DELIMITERS))
        return dialect.delimiter
    except csv.Error:
        return ","


class SpreadsheetDataLoader:
    """Loads authorized XLSX/CSV documents into typed DataFrames with source-row mapping."""

    def __init__(
        self,
        db: Session,
        *,
        storage_service: StorageService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._storage = storage_service or StorageService(settings=self._settings)

    def load_document(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        document_id: uuid.UUID,
        sheet_name: str | None = None,
    ) -> LoadedDataset:
        """Validate ownership, load XLSX/CSV safely, inspect schema, and track source rows."""
        workspace = self._db.scalar(
            select(Workspace).where(
                Workspace.id == workspace_id,
                Workspace.user_id == user_id,
            )
        )
        if workspace is None:
            raise ResourceNotFoundError("Workspace not found.")

        doc = self._db.scalar(
            select(Document).where(
                Document.id == document_id,
                Document.workspace_id == workspace_id,
                Document.user_id == user_id,
            )
        )
        if doc is None:
            raise ResourceNotFoundError("Document not found in this workspace.")

        if doc.status != DocumentStatus.COMPLETED:
            raise AnalyticsValidationError(
                f"Document '{doc.original_filename}' is not ready for analysis "
                f"(status={doc.status})."
            )

        ext = (doc.file_extension or "").strip().lower()
        if ext not in {".xlsx", ".csv"}:
            raise AnalyticsValidationError(
                f"Unsupported file type '{ext}' for analytical engine. "
                "Only .xlsx and .csv are supported."
            )

        try:
            file_path = self._storage.resolve_storage_key(doc.storage_path)
        except StorageError as exc:
            logger.warning("Invalid storage key for document_id=%s", doc.id)
            raise AnalyticsExecutionError("Stored document file could not be accessed.") from exc

        if not file_path.exists() or not file_path.is_file():
            raise AnalyticsExecutionError("Stored document file is missing.")

        file_size = file_path.stat().st_size
        if file_size == 0:
            raise AnalyticsValidationError(
                f"Spreadsheet '{doc.original_filename}' is empty (0 bytes)."
            )
        if file_size > self._settings.ANALYTICS_MAX_FILE_SIZE_BYTES:
            raise AnalyticsExecutionError(
                f"Spreadsheet '{doc.original_filename}' exceeds the maximum analytical file size "
                f"limit ({self._settings.ANALYTICS_MAX_FILE_SIZE_BYTES} bytes)."
            )

        if ext == ".xlsx":
            return self._load_xlsx(doc=doc, file_path=file_path, sheet_name=sheet_name)
        return self._load_csv(doc=doc, file_path=file_path)

    def list_xlsx_sheets(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        document_id: uuid.UUID,
    ) -> list[str]:
        """Return worksheet names for an authorized XLSX document."""
        doc = self._db.scalar(
            select(Document).where(
                Document.id == document_id,
                Document.workspace_id == workspace_id,
                Document.user_id == user_id,
            )
        )
        if doc is None:
            raise ResourceNotFoundError("Document not found in this workspace.")
        if (doc.file_extension or "").lower() != ".xlsx":
            return []
        file_path = self._storage.resolve_storage_key(doc.storage_path)
        wb = load_workbook(filename=file_path, read_only=True, data_only=True)
        try:
            return list(wb.sheetnames)
        finally:
            wb.close()

    def _load_xlsx(
        self,
        *,
        doc: Document,
        file_path: Path,
        sheet_name: str | None,
    ) -> LoadedDataset:
        try:
            wb = load_workbook(filename=file_path, read_only=True, data_only=True)
        except Exception as exc:
            logger.warning("Corrupted XLSX document_id=%s (%s)", doc.id, exc.__class__.__name__)
            raise AnalyticsExecutionError(
                f"XLSX file '{doc.original_filename}' is corrupted or unreadable."
            ) from exc

        try:
            available_sheets = list(wb.sheetnames)
            if not available_sheets:
                raise AnalyticsValidationError(
                    f"XLSX file '{doc.original_filename}' contains no worksheets."
                )

            selected_sheet = sheet_name.strip() if sheet_name and sheet_name.strip() else None
            if selected_sheet is None:
                selected_sheet = available_sheets[0]
            elif selected_sheet not in available_sheets:
                # Case-insensitive fallback match
                ci_match = next(
                    (s for s in available_sheets if s.lower() == selected_sheet.lower()),
                    None,
                )
                if ci_match is None:
                    raise AnalyticsValidationError(
                        f"Worksheet '{selected_sheet}' not found in '{doc.original_filename}'. "
                        f"Available sheets: {', '.join(available_sheets)}."
                    )
                selected_sheet = ci_match

            ws = wb[selected_sheet]
            non_empty_rows: list[tuple[int, list[Any]]] = []
            for row_idx, raw_row in enumerate(ws.iter_rows(values_only=True), start=1):
                values = list(raw_row)
                if any(not _is_missing_scalar(v) for v in values):
                    non_empty_rows.append((row_idx, values))
                    if len(non_empty_rows) - 1 > self._settings.ANALYTICS_MAX_ROWS_LOADED:
                        raise AnalyticsExecutionError(
                            f"Worksheet '{selected_sheet}' exceeds the maximum row limit "
                            f"({self._settings.ANALYTICS_MAX_ROWS_LOADED} rows)."
                        )
        finally:
            wb.close()

        if not non_empty_rows:
            raise AnalyticsValidationError(
                f"Worksheet '{selected_sheet}' in '{doc.original_filename}' is empty."
            )

        header_row_idx, raw_headers = non_empty_rows[0]
        # Trim trailing completely-empty header cells only if no data exists in those columns
        max_width = max(len(r) for _, r in non_empty_rows)
        padded_headers = list(raw_headers) + [None] * (max_width - len(raw_headers))
        # Drop trailing columns where both header and all data cells are empty
        last_used_col = -1
        for col_i in range(max_width):
            if any(col_i < len(r) and not _is_missing_scalar(r[col_i]) for _, r in non_empty_rows):
                last_used_col = col_i
        if last_used_col < 0:
            raise AnalyticsValidationError(
                f"Worksheet '{selected_sheet}' in '{doc.original_filename}' "
                "has no populated columns."
            )
        padded_headers = padded_headers[: last_used_col + 1]

        if len(padded_headers) > self._settings.ANALYTICS_MAX_COLUMNS:
            raise AnalyticsExecutionError(
                f"Worksheet '{selected_sheet}' exceeds maximum column limit "
                f"({self._settings.ANALYTICS_MAX_COLUMNS} columns)."
            )

        data_rows = non_empty_rows[1:]
        if not data_rows:
            raise AnalyticsValidationError(
                f"Worksheet '{selected_sheet}' in '{doc.original_filename}' contains a header "
                f"(row {header_row_idx}) but no data rows."
            )

        header_specs = _disambiguate_headers(padded_headers)
        records: list[dict[str, Any]] = []
        for orig_row_num, values in data_rows:
            row_dict: dict[str, Any] = {SOURCE_ROW_COL: orig_row_num}
            for col_i, (_, internal_name, _) in enumerate(header_specs):
                row_dict[internal_name] = values[col_i] if col_i < len(values) else None
            records.append(row_dict)

        df = pd.DataFrame.from_records(records)
        return self._build_loaded_dataset(
            df=df,
            doc=doc,
            file_type="xlsx",
            sheet_name=selected_sheet,
            available_sheets=available_sheets,
            header_specs=header_specs,
            source_row_note=(
                f"Excel worksheet row numbers preserved (header at row {header_row_idx})."
            ),
        )

    def _load_csv(self, *, doc: Document, file_path: Path) -> LoadedDataset:
        encoding = _detect_csv_encoding(file_path)
        delimiter = _detect_csv_delimiter(file_path, encoding)
        warnings: list[str] = []

        try:
            with file_path.open("r", encoding=encoding, errors="replace", newline="") as handle:
                reader = csv.reader(handle, delimiter=delimiter)
                header_row = next(reader, None)
        except OSError as exc:
            raise AnalyticsExecutionError(
                f"CSV file '{doc.original_filename}' could not be read."
            ) from exc

        if not header_row or all(_is_missing_scalar(c) for c in header_row):
            raise AnalyticsValidationError(
                f"CSV file '{doc.original_filename}' contains no header columns."
            )

        if len(header_row) > self._settings.ANALYTICS_MAX_COLUMNS:
            raise AnalyticsExecutionError(
                f"CSV file '{doc.original_filename}' exceeds maximum column limit "
                f"({self._settings.ANALYTICS_MAX_COLUMNS} columns)."
            )

        header_specs = _disambiguate_headers(header_row)
        internal_names = [spec[1] for spec in header_specs]
        bad_lines: list[str] = []

        def _capture_bad(line: list[str]) -> None:
            bad_lines.append(delimiter.join(line))
            return None

        try:
            df = pd.read_csv(
                file_path,
                sep=delimiter,
                encoding=encoding,
                dtype=object,
                keep_default_na=False,
                header=0,
                names=internal_names,
                index_col=False,
                engine="python",
                on_bad_lines=_capture_bad,
            )
        except EmptyDataError as exc:
            raise AnalyticsValidationError(
                f"CSV file '{doc.original_filename}' contains no data."
            ) from exc
        except (ParserError, UnicodeError, OSError) as exc:
            logger.warning("Failed parsing CSV document_id=%s (%s)", doc.id, exc.__class__.__name__)
            raise AnalyticsExecutionError(
                f"CSV file '{doc.original_filename}' is malformed or unreadable."
            ) from exc

        if len(df) == 0:
            raise AnalyticsValidationError(
                f"CSV file '{doc.original_filename}' contains a header but no data rows."
            )
        if len(df) > self._settings.ANALYTICS_MAX_ROWS_LOADED:
            raise AnalyticsExecutionError(
                f"CSV file '{doc.original_filename}' exceeds maximum row limit "
                f"({self._settings.ANALYTICS_MAX_ROWS_LOADED} rows)."
            )

        if bad_lines:
            warnings.append(f"Skipped {len(bad_lines)} malformed CSV line(s).")

        # Preserve 1-based data record numbers (record 1 = first row after header).
        df.insert(0, SOURCE_ROW_COL, list(range(1, len(df) + 1)))

        return self._build_loaded_dataset(
            df=df,
            doc=doc,
            file_type="csv",
            sheet_name=None,
            available_sheets=[],
            header_specs=header_specs,
            encoding=encoding,
            delimiter=delimiter,
            warnings=warnings,
            source_row_note=(
                "CSV 1-based data record numbers preserved (record 1 is first data row after "
                "header; physical line numbers may differ if quoted multiline fields exist)."
            ),
        )

    def _build_loaded_dataset(
        self,
        *,
        df: pd.DataFrame,
        doc: Document,
        file_type: str,
        sheet_name: str | None,
        available_sheets: list[str],
        header_specs: list[tuple[str, str, bool]],
        encoding: str | None = None,
        delimiter: str | None = None,
        warnings: list[str] | None = None,
        source_row_note: str = "",
    ) -> LoadedDataset:
        col_infos: list[ColumnSchemaInfo] = []
        col_by_internal: dict[str, ColumnSchemaInfo] = {}
        orig_to_internal: dict[str, str] = {}
        numeric_cols: list[str] = []
        text_cols: list[str] = []
        bool_cols: list[str] = []
        dt_cols: list[str] = []
        mixed_cols: list[str] = []
        all_warnings = list(warnings or [])

        for pos, (orig_name, internal_name, is_dup) in enumerate(header_specs, start=1):
            coerced, dtype, non_null_cnt, missing_cnt = _inspect_and_coerce_column(
                df[internal_name]
            )
            df[internal_name] = coerced
            info = ColumnSchemaInfo(
                original_name=orig_name,
                internal_name=internal_name,
                position=pos,
                data_type=dtype,
                non_null_count=non_null_cnt,
                missing_count=missing_cnt,
                is_duplicate_name=is_dup,
            )
            col_infos.append(info)
            col_by_internal[internal_name] = info
            if orig_name not in orig_to_internal:
                orig_to_internal[orig_name] = internal_name
            if is_dup:
                all_warnings.append(
                    f"Duplicate column name '{orig_name}' disambiguated as '{internal_name}'."
                )
            if dtype == ColumnDataType.NUMERIC:
                numeric_cols.append(internal_name)
            elif dtype == ColumnDataType.TEXT:
                text_cols.append(internal_name)
            elif dtype == ColumnDataType.BOOLEAN:
                bool_cols.append(internal_name)
            elif dtype == ColumnDataType.DATETIME:
                dt_cols.append(internal_name)
            elif dtype == ColumnDataType.MIXED:
                mixed_cols.append(internal_name)

        schema = DatasetSchemaSummary(
            document_id=doc.id,
            workspace_id=doc.workspace_id,
            user_id=doc.user_id,
            file_name=doc.original_filename,
            file_type=file_type,  # type: ignore[arg-type]
            sheet_name=sheet_name,
            available_sheets=available_sheets,
            total_rows=len(df),
            total_columns=len(col_infos),
            columns=col_infos,
            numeric_columns=numeric_cols,
            text_columns=text_cols,
            boolean_columns=bool_cols,
            datetime_columns=dt_cols,
            mixed_columns=mixed_cols,
            encoding=encoding,
            delimiter=delimiter,
            source_row_note=source_row_note,
            warnings=list(dict.fromkeys(all_warnings)),
        )
        return LoadedDataset(
            df=df,
            schema=schema,
            column_by_internal=col_by_internal,
            original_to_internal=orig_to_internal,
        )
