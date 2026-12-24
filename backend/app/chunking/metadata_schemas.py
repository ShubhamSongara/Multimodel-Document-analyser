"""Stage 5.3 validated chunk metadata schemas."""

import uuid
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.extraction.types import DocumentType


class ChunkType(StrEnum):
    """Controlled Stage 5.3 chunk type identifiers aligned with Stage 5.2 strategies."""

    TEXT = "text"
    HEADING_SECTION = "heading_section"
    TABLE = "table"
    EXCEL_SHEET = "excel_sheet"
    CSV_ROWS = "csv_rows"
    IMAGE_MULTIMODAL = "image_multimodal"
    PDF_PAGE = "pdf_page"


class ChunkMetadata(BaseModel):
    """Complete 14-field Stage 5.3 metadata representation for a single chunk."""

    model_config = ConfigDict(extra="forbid")

    # Required (non-nullable) fields
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    workspace_id: uuid.UUID
    user_id: uuid.UUID
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1)
    source_file: str = Field(min_length=1)
    chunk_type: ChunkType
    token_count: int = Field(ge=0)

    # Nullable fields
    page_number: int | None = Field(default=None, ge=1)
    sheet_name: str | None = Field(default=None, min_length=1, max_length=255)
    row_start: int | None = Field(default=None, ge=1)
    row_end: int | None = Field(default=None, ge=1)
    section_heading: str | None = Field(default=None, min_length=1, max_length=512)

    @model_validator(mode="after")
    def validate_fields(self) -> "ChunkMetadata":
        """Validate non-blank strings and consistent row bounds."""
        if not self.content.strip():
            raise ValueError("content must not be empty or whitespace-only.")
        if not self.source_file.strip():
            raise ValueError("source_file must not be empty or whitespace-only.")
        if self.row_end is not None and self.row_start is None:
            raise ValueError("row_start is required when row_end is provided.")
        if (
            self.row_start is not None
            and self.row_end is not None
            and self.row_end < self.row_start
        ):
            raise ValueError("row_end must be greater than or equal to row_start.")
        return self


class ChunkMetadataResult(BaseModel):
    """Collection of validated Stage 5.3 ChunkMetadata records for one document."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID
    workspace_id: uuid.UUID
    user_id: uuid.UUID
    file_type: DocumentType
    source_file: str = Field(min_length=1)
    chunks: list[ChunkMetadata] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    token_count_is_exact: bool = False
    tokenizer_method: str = "heuristic_word_char_estimate"
