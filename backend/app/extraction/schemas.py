"""Pydantic models for normalized document extraction output."""

import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.extraction.types import DocumentType


class ExtractionStatus(StrEnum):
    """Result status of an extraction run (independent of Phase 3 DocumentStatus)."""

    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"


class PageClassification(StrEnum):
    """Page-level content classification for PDF intelligence."""

    DIGITAL = "DIGITAL"
    SCANNED = "SCANNED"
    MIXED = "MIXED"
    EMPTY = "EMPTY"
    UNKNOWN = "UNKNOWN"


class PageExtractionMethod(StrEnum):
    """Extraction method provenance recorded per page."""

    NATIVE_TEXT = "NATIVE_TEXT"
    OCR = "OCR"
    NATIVE_PLUS_OCR = "NATIVE_PLUS_OCR"
    VISION_ASSISTED = "VISION_ASSISTED"
    NO_TEXT_EXTRACTED = "NO_TEXT_EXTRACTED"


class SourceLocation(BaseModel):
    """Optional source-location metadata preserved across document formats."""

    model_config = ConfigDict(extra="forbid")

    page_number: int | None = Field(default=None, ge=1)
    sheet_name: str | None = Field(default=None, min_length=1)
    row_start: int | None = Field(default=None, ge=1)
    row_end: int | None = Field(default=None, ge=1)
    col_start: int | None = Field(default=None, ge=1)
    col_end: int | None = Field(default=None, ge=1)
    column_names: list[str] | None = None
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)
    block_index: int | None = Field(default=None, ge=0)
    section: str | None = Field(default=None, min_length=1)
    heading_level: int | None = Field(default=None, ge=1, le=6)
    bbox: list[float] | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_ranges(self) -> "SourceLocation":
        """Ensure row, column, and line ranges are well-ordered when specified."""
        for start_name, end_name in (
            ("row_start", "row_end"),
            ("col_start", "col_end"),
            ("line_start", "line_end"),
        ):
            start_val = getattr(self, start_name)
            end_val = getattr(self, end_name)
            if end_val is not None and start_val is None:
                raise ValueError(f"{start_name} is required when {end_name} is provided.")
            if start_val is not None and end_val is not None and end_val < start_val:
                raise ValueError(f"{end_name} must be greater than or equal to {start_name}.")
        return self


class TextSegment(BaseModel):
    """Normalized extracted text block with optional source location."""

    model_config = ConfigDict(extra="forbid")

    text: str
    location: SourceLocation | None = None
    segment_type: str = Field(default="text", min_length=1)


class ExtractedTable(BaseModel):
    """Normalized extracted tabular structure with optional source location."""

    model_config = ConfigDict(extra="forbid")

    table_id: str | None = None
    document_id: uuid.UUID | None = None
    table_index: int | None = Field(default=None, ge=0)
    row_count: int | None = Field(default=None, ge=0)
    col_count: int | None = Field(default=None, ge=0)
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    location: SourceLocation | None = None
    caption: str | None = None
    extraction_method: str | None = None
    warnings: list[str] = Field(default_factory=list)


class ExtractedPageInfo(BaseModel):
    """Page-level normalized metadata and provenance for multi-page documents (PDF)."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID
    page_index: int = Field(ge=0)
    page_number: int = Field(ge=1)
    width: float = Field(gt=0.0)
    height: float = Field(gt=0.0)
    rotation: int = 0
    classification: PageClassification = PageClassification.UNKNOWN
    extraction_method: PageExtractionMethod = PageExtractionMethod.NO_TEXT_EXTRACTED
    native_text: str = ""
    ocr_text: str = ""
    combined_text: str = ""
    vision_description: str | None = None
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    image_coverage_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    text_block_count: int = Field(default=0, ge=0)
    table_indices: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    status: ExtractionStatus = ExtractionStatus.SUCCESS


class ExtractedContent(BaseModel):
    """Container for all normalized text segments, tables, and page records."""

    model_config = ConfigDict(extra="forbid")

    segments: list[TextSegment] = Field(default_factory=list)
    tables: list[ExtractedTable] = Field(default_factory=list)
    pages: list[ExtractedPageInfo] = Field(default_factory=list)

    @property
    def full_text(self) -> str:
        """Return all non-empty segment texts joined by blank lines."""
        return "\n\n".join(seg.text for seg in self.segments if seg.text)


class ExtractionResult(BaseModel):
    """Standardized output contract returned by every document extractor."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID
    file_type: DocumentType
    status: ExtractionStatus
    content: ExtractedContent = Field(default_factory=ExtractedContent)
    metadata: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
