"""Centralized, validated configuration for Phase 5.2 chunking strategies."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import Settings, get_settings


class ChunkingConfig(BaseModel):
    """Validated chunking configuration derived from centralized Settings."""

    model_config = ConfigDict(extra="forbid")

    target_tokens: int = Field(default=350, ge=20, le=8192)
    max_tokens: int = Field(default=500, ge=20, le=16384)
    min_tokens: int = Field(default=50, ge=1, le=4096)
    overlap_tokens: int = Field(default=50, ge=0, le=4096)
    table_row_group_size: int = Field(default=15, ge=1, le=500)
    excel_row_group_size: int = Field(default=20, ge=1, le=500)
    csv_row_group_size: int = Field(default=25, ge=1, le=500)
    chars_per_token: float = Field(default=4.0, gt=0.5, le=10.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> "ChunkingConfig":
        """Ensure chunk size, min/max, and overlap relationships are valid."""
        if self.max_tokens < self.target_tokens:
            raise ValueError("max_tokens must be greater than or equal to target_tokens.")
        if self.min_tokens > self.target_tokens:
            raise ValueError("min_tokens must be less than or equal to target_tokens.")
        if self.overlap_tokens >= self.target_tokens:
            raise ValueError("overlap_tokens must be strictly less than target_tokens.")
        return self

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "ChunkingConfig":
        """Build a ChunkingConfig from centralized application Settings."""
        cfg = settings or get_settings()
        return cls(
            target_tokens=cfg.CHUNKING_TARGET_TOKENS,
            max_tokens=cfg.CHUNKING_MAX_TOKENS,
            min_tokens=cfg.CHUNKING_MIN_TOKENS,
            overlap_tokens=cfg.CHUNKING_OVERLAP_TOKENS,
            table_row_group_size=cfg.CHUNKING_TABLE_ROW_GROUP_SIZE,
            excel_row_group_size=cfg.CHUNKING_EXCEL_ROW_GROUP_SIZE,
            csv_row_group_size=cfg.CHUNKING_CSV_ROW_GROUP_SIZE,
            chars_per_token=cfg.CHUNKING_CHARS_PER_TOKEN,
        )
