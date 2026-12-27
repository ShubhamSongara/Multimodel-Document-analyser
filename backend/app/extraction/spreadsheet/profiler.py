"""Deterministic column understanding, data-type detection, and sheet summaries."""

import datetime as dt
import re
from dataclasses import dataclass
from typing import Any

from openpyxl.utils import get_column_letter

from app.extraction.spreadsheet.schemas import (
    ColumnProfile,
    SpreadsheetColumnType,
    WorksheetProfile,
)

_ABBREVIATION_MAP: dict[str, str] = {
    "emp_id": "Employee identifier",
    "empid": "Employee identifier",
    "employee_id": "Employee identifier",
    "dept": "Department",
    "doj": "Date of joining",
    "dob": "Date of birth",
    "qty": "Quantity",
    "amt": "Amount",
    "rev": "Revenue",
    "sal": "Salary",
    "salary": "Employee salary",
    "pct": "Percentage",
    "sla": "Service level agreement",
    "sku": "Stock keeping unit identifier",
    "inv": "Invoice reference",
    "inv_no": "Invoice number",
    "id": "Identifier",
}

_INT_PATTERN = re.compile(r"^[+-]?\d+$")
_DECIMAL_PATTERN = re.compile(r"^[+-]?(?:\d+\.\d+|\d*\.\d+)$")
_LEADING_ZERO_ID_PATTERN = re.compile(r"^0\d+$")
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$|^\d{2}[/-]\d{2}[/-]\d{4}$")
_DATETIME_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?")
_BOOL_VALUES = frozenset({"true", "false", "yes", "no"})


@dataclass(frozen=True, slots=True)
class RawCellSample:
    """Raw cell metadata sampled for type detection without altering display value."""

    text: str
    raw_value: Any = None
    is_date: bool = False
    number_format: str | None = None


def interpret_column_name(column_name: str) -> str | None:
    """Return an optional contextual interpretation without modifying original name."""
    cleaned = column_name.strip()
    if not cleaned:
        return None
    normalized = re.sub(r"[\s\-]+", "_", cleaned.lower())
    if normalized in _ABBREVIATION_MAP:
        return _ABBREVIATION_MAP[normalized]
    if normalized.endswith("_id") and len(normalized) > 3:
        prefix = normalized[:-3].replace("_", " ").title()
        return f"{prefix} identifier"
    if normalized.endswith("_date") and len(normalized) > 5:
        prefix = normalized[:-5].replace("_", " ").title()
        return f"{prefix} date"
    return None


def _classify_single_sample(sample: RawCellSample) -> tuple[SpreadsheetColumnType, bool, bool]:
    """Return (type, is_currency, is_percentage) for one non-empty cell sample."""
    txt = sample.text.strip()
    if not txt:
        return SpreadsheetColumnType.EMPTY, False, False

    num_fmt = (sample.number_format or "").lower()
    is_currency = any(sym in txt or sym in num_fmt for sym in ("₹", "$", "€", "£", "¥"))
    is_percentage = txt.endswith("%") or "%" in num_fmt

    if sample.is_date or isinstance(sample.raw_value, dt.datetime):
        if isinstance(sample.raw_value, dt.datetime) and (
            sample.raw_value.hour != 0
            or sample.raw_value.minute != 0
            or sample.raw_value.second != 0
        ):
            return SpreadsheetColumnType.DATETIME, False, False
        return SpreadsheetColumnType.DATE, False, False
    if isinstance(sample.raw_value, dt.date):
        return SpreadsheetColumnType.DATE, False, False

    if isinstance(sample.raw_value, bool) or txt.lower() in _BOOL_VALUES:
        return SpreadsheetColumnType.BOOLEAN, False, False

    # Preserve leading-zero identifiers like "00123" as STRING, never INTEGER
    if _LEADING_ZERO_ID_PATTERN.match(txt):
        return SpreadsheetColumnType.STRING, False, False

    if _DATETIME_PATTERN.match(txt):
        return SpreadsheetColumnType.DATETIME, False, False
    if _DATE_PATTERN.match(txt):
        return SpreadsheetColumnType.DATE, False, False

    stripped_num = txt.replace(",", "").lstrip("₹$€£¥").rstrip("%").strip()
    if isinstance(sample.raw_value, int) and not isinstance(sample.raw_value, bool):
        return SpreadsheetColumnType.INTEGER, is_currency, is_percentage
    if isinstance(sample.raw_value, float):
        if sample.raw_value.is_integer() and "." not in txt:
            return SpreadsheetColumnType.INTEGER, is_currency, is_percentage
        return SpreadsheetColumnType.DECIMAL, is_currency, is_percentage

    if _INT_PATTERN.match(stripped_num):
        return SpreadsheetColumnType.INTEGER, is_currency, is_percentage
    if _DECIMAL_PATTERN.match(stripped_num):
        return SpreadsheetColumnType.DECIMAL, is_currency, is_percentage

    return SpreadsheetColumnType.STRING, is_currency, is_percentage


def detect_column_type(
    samples: list[RawCellSample],
) -> tuple[SpreadsheetColumnType, float, bool, bool, int, int]:
    """Detect column data type, confidence, currency/percent flags, and counts."""
    non_empty = 0
    missing = 0
    type_counts: dict[SpreadsheetColumnType, int] = {}
    has_currency = False
    has_percentage = False

    for s in samples:
        if not s.text.strip():
            missing += 1
            continue
        non_empty += 1
        ctype, curr, pct = _classify_single_sample(s)
        has_currency = has_currency or curr
        has_percentage = has_percentage or pct
        type_counts[ctype] = type_counts.get(ctype, 0) + 1

    if non_empty == 0:
        return SpreadsheetColumnType.EMPTY, 1.0, False, False, 0, missing

    if len(type_counts) == 1:
        only_type = next(iter(type_counts))
        return only_type, 1.0, has_currency, has_percentage, non_empty, missing

    # Integer + Decimal together safely promote to DECIMAL
    if set(type_counts) == {SpreadsheetColumnType.INTEGER, SpreadsheetColumnType.DECIMAL}:
        return SpreadsheetColumnType.DECIMAL, 0.95, has_currency, has_percentage, non_empty, missing

    dominant_count = max(type_counts.values())
    confidence = round(dominant_count / non_empty, 3)
    return SpreadsheetColumnType.MIXED, confidence, has_currency, has_percentage, non_empty, missing


def build_worksheet_profile(
    *,
    worksheet_name: str,
    worksheet_index: int,
    headers: list[str],
    data_rows: list[list[str]],
    raw_samples_by_col: list[list[RawCellSample]] | None = None,
    row_start: int | None = None,
    row_end: int | None = None,
    is_hidden: bool = False,
    merged_cell_ranges: list[str] | None = None,
) -> WorksheetProfile:
    """Build deterministic ColumnProfile list and grounded WorksheetProfile summary."""
    merged = list(merged_cell_ranges or [])
    if not headers and not data_rows:
        hidden_note = " (hidden worksheet)" if is_hidden else ""
        return WorksheetProfile(
            worksheet_name=worksheet_name,
            worksheet_index=worksheet_index,
            is_hidden=is_hidden,
            is_empty=True,
            populated_row_count=0,
            populated_column_count=0,
            merged_cell_ranges=merged,
            summary_text=f"Worksheet '{worksheet_name}'{hidden_note} is empty (0 populated rows).",
        )

    col_count = max(len(headers), max((len(r) for r in data_rows), default=0))
    seen_headers: dict[str, int] = {}
    column_profiles: list[ColumnProfile] = []

    for c_idx in range(col_count):
        orig_name = headers[c_idx].strip() if c_idx < len(headers) else ""
        header_present = bool(orig_name)
        effective_name = orig_name if header_present else f"Column_{get_column_letter(c_idx + 1)}"
        key = effective_name.lower()
        seen_headers[key] = seen_headers.get(key, 0) + 1
        is_dup = header_present and seen_headers[key] > 1

        if raw_samples_by_col is not None and c_idx < len(raw_samples_by_col):
            col_samples = raw_samples_by_col[c_idx]
        else:
            col_samples = [
                RawCellSample(text=row[c_idx] if c_idx < len(row) else "")
                for row in data_rows
            ]

        ctype, conf, curr, pct, non_empty, missing = detect_column_type(col_samples)
        column_profiles.append(
            ColumnProfile(
                original_name=orig_name,
                position=c_idx + 1,
                column_letter=get_column_letter(c_idx + 1),
                worksheet_name=worksheet_name,
                header_present=header_present,
                is_duplicate_header=is_dup,
                contextual_interpretation=(
                    interpret_column_name(orig_name) if header_present else None
                ),
                detected_type=ctype,
                type_confidence=conf,
                has_currency_format=curr,
                has_percentage_format=pct,
                non_empty_count=non_empty,
                missing_count=missing,
            )
        )

    col_descriptions: list[str] = []
    missing_obs: list[str] = []
    for cp in column_profiles:
        label = cp.original_name or f"(blank header {cp.column_letter})"
        interp = f" [{cp.contextual_interpretation}]" if cp.contextual_interpretation else ""
        col_descriptions.append(f"{label}{interp} ({cp.detected_type.value})")
        if cp.missing_count > 0:
            missing_obs.append(f"{label}: {cp.missing_count} missing")

    end_letter = get_column_letter(max(1, col_count))
    excel_range = (
        f"A{row_start}:{end_letter}{row_end}"
        if row_start is not None and row_end is not None
        else None
    )
    hidden_tag = " [Hidden]" if is_hidden else ""
    summary_lines = [
        f"Worksheet '{worksheet_name}'{hidden_tag}: {len(data_rows)} data row(s), "
        f"{col_count} column(s)"
        + (f", range {excel_range}." if excel_range else "."),
        f"Columns: {', '.join(col_descriptions)}.",
    ]
    if missing_obs:
        summary_lines.append(f"Missing values: {', '.join(missing_obs)}.")
    if merged:
        summary_lines.append(f"Merged cell ranges: {', '.join(merged[:10])}.")

    return WorksheetProfile(
        worksheet_name=worksheet_name,
        worksheet_index=worksheet_index,
        is_hidden=is_hidden,
        is_empty=False,
        populated_row_count=len(data_rows),
        populated_column_count=col_count,
        row_start=row_start,
        row_end=row_end,
        excel_range=excel_range,
        header_present=any(cp.header_present for cp in column_profiles),
        merged_cell_ranges=merged,
        columns=column_profiles,
        summary_text=" ".join(summary_lines),
    )
