"""Pydantic schemas and configuration for Phase 5.1 document cleaning."""

import uuid
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.extraction.schemas import ExtractedContent, ExtractionStatus
from app.extraction.types import DocumentType


class CleaningConfig(BaseModel):
    """Configuration for conservative document-cleaning heuristics."""

    model_config = ConfigDict(extra="forbid")

    min_header_footer_pages: int = Field(default=3, ge=2)
    min_header_footer_ratio: float = Field(default=0.6, gt=0.0, le=1.0)
    max_header_footer_line_length: int = Field(default=120, ge=20)
    unwrap_pdf_soft_wraps: bool = True


class CleaningSummary(BaseModel):
    """Structured summary of cleaning operations applied to an ExtractionResult."""

    model_config = ConfigDict(extra="forbid")

    original_segment_count: int = Field(default=0, ge=0)
    cleaned_segment_count: int = Field(default=0, ge=0)
    removed_header_footer_count: int = Field(default=0, ge=0)
    removed_headers: list[str] = Field(default_factory=list)
    removed_footers: list[str] = Field(default_factory=list)
    normalized_table_count: int = Field(default=0, ge=0)
    artifacts_removed_count: int = Field(default=0, ge=0)


class CleanedDocument(BaseModel):
    """Non-destructive cleaned representation derived from a Phase 4 ExtractionResult."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID
    file_type: DocumentType
    extraction_status: ExtractionStatus
    content: ExtractedContent = Field(default_factory=ExtractedContent)
    metadata: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    cleaning_summary: CleaningSummary = Field(default_factory=CleaningSummary)
