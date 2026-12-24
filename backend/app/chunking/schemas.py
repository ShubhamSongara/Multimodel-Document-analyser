"""Stage 5.2 chunk result models and strategy identifiers."""

import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.extraction.schemas import SourceLocation
from app.extraction.types import DocumentType


class ChunkStrategyType(StrEnum):
    """Identifiers for the seven Phase 5.2 chunking strategies."""

    RECURSIVE_TEXT = "recursive_text"
    HEADING_AWARE = "heading_aware"
    TABLE_AWARE = "table_aware"
    EXCEL_SHEET = "excel_sheet"
    CSV_ROW_GROUP = "csv_row_group"
    IMAGE_MULTIMODAL = "image_multimodal"
    PDF_PAGE_AWARE = "pdf_page_aware"


class GeneratedChunk(BaseModel):
    """In-memory chunk representation for Stage 5.2 (before Stage 5.3 full metadata)."""

    model_config = ConfigDict(extra="forbid")

    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1)
    strategy: ChunkStrategyType
    estimated_token_count: int = Field(ge=1)
    token_count_is_exact: bool = False
    source_locations: list[SourceLocation] = Field(default_factory=list)
    context: dict[str, Any] = Field(default_factory=dict)


class ChunkingResult(BaseModel):
    """Ordered collection of chunks generated from a Phase 5.1 CleanedDocument."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID
    file_type: DocumentType
    chunks: list[GeneratedChunk] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    strategies_used: list[ChunkStrategyType] = Field(default_factory=list)
