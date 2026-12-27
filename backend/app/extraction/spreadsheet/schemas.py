"""Normalized Pydantic models for Stage 10.3 Spreadsheet Understanding."""

import uuid
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class SpreadsheetColumnType(StrEnum):
    """Detected column-level data types preserving ambiguity and leading-zero IDs."""

    STRING = "string"
    INTEGER = "integer"
    DECIMAL = "decimal"
    DATE = "date"
    DATETIME = "datetime"
    BOOLEAN = "boolean"
    EMPTY = "empty"
    MIXED = "mixed"


class ColumnProfile(BaseModel):
    """Column-level metadata, type detection, and optional contextual interpretation."""

    model_config = ConfigDict(extra="forbid")

    original_name: str
    position: int = Field(ge=1)
    column_letter: str
    worksheet_name: str
    header_present: bool = True
    is_duplicate_header: bool = False
    contextual_interpretation: str | None = None
    detected_type: SpreadsheetColumnType = SpreadsheetColumnType.EMPTY
    type_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    has_currency_format: bool = False
    has_percentage_format: bool = False
    non_empty_count: int = Field(default=0, ge=0)
    missing_count: int = Field(default=0, ge=0)


class WorksheetProfile(BaseModel):
    """Worksheet-level structure, dimensions, columns, and grounded summary."""

    model_config = ConfigDict(extra="forbid")

    worksheet_name: str
    worksheet_index: int = Field(ge=0)
    is_hidden: bool = False
    is_empty: bool = False
    populated_row_count: int = Field(default=0, ge=0)
    populated_column_count: int = Field(default=0, ge=0)
    row_start: int | None = Field(default=None, ge=1)
    row_end: int | None = Field(default=None, ge=1)
    excel_range: str | None = None
    header_present: bool = False
    merged_cell_ranges: list[str] = Field(default_factory=list)
    columns: list[ColumnProfile] = Field(default_factory=list)
    summary_text: str = ""


class WorkbookProfile(BaseModel):
    """Workbook-level metadata across all sheets (XLSX) or logical table (CSV)."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID
    original_filename: str
    workbook_format: str
    worksheet_count: int = Field(ge=0)
    worksheets: list[WorksheetProfile] = Field(default_factory=list)
