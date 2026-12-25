"""Pydantic schemas and configuration for Phase 6.1 Gemini embeddings."""

import uuid
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.config import Settings, get_settings

ALLOWED_EMBEDDING_TASK_TYPES = frozenset(
    {
        "RETRIEVAL_DOCUMENT",
        "RETRIEVAL_QUERY",
        "SEMANTIC_SIMILARITY",
        "CLASSIFICATION",
        "CLUSTERING",
        "QUESTION_ANSWERING",
        "FACT_VERIFICATION",
        "CODE_RETRIEVAL_QUERY",
    }
)


class EmbeddingStatus(StrEnum):
    """Generation status for an individual chunk embedding."""

    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    SKIPPED_OVERSIZED = "SKIPPED_OVERSIZED"


class EmbeddingConfig(BaseModel):
    """Validated configuration for GeminiEmbeddingService."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(default="gemini-embedding-001", min_length=1)
    dimensions: int = Field(default=768, ge=1, le=3072)
    task_type: str = Field(default="RETRIEVAL_DOCUMENT", min_length=1)
    max_input_tokens: int = Field(default=2048, ge=1, le=8192)
    batch_size: int = Field(default=20, ge=1, le=100)
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    retry_base_seconds: float = Field(default=1.0, gt=0.0, le=30.0)
    max_concurrency: int = Field(default=2, ge=1, le=16)

    @field_validator("task_type")
    @classmethod
    def validate_task_type(cls, value: str) -> str:
        """Ensure task_type is a recognized Gemini embedding task type."""
        cleaned = value.strip().upper()
        if cleaned not in ALLOWED_EMBEDDING_TASK_TYPES:
            raise ValueError(f"Unsupported embedding task_type: {value!r}")
        return cleaned

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        """Ensure model_name is non-empty."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("model_name must not be empty.")
        return cleaned

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "EmbeddingConfig":
        """Construct EmbeddingConfig from centralized application Settings."""
        cfg = settings or get_settings()
        return cls(
            model_name=cfg.GEMINI_EMBEDDING_MODEL,
            dimensions=cfg.GEMINI_EMBEDDING_DIMENSIONS,
            task_type=cfg.GEMINI_EMBEDDING_TASK_TYPE,
            max_input_tokens=cfg.GEMINI_EMBEDDING_MAX_INPUT_TOKENS,
            batch_size=cfg.GEMINI_EMBEDDING_BATCH_SIZE,
            timeout_seconds=cfg.GEMINI_TIMEOUT_SECONDS,
            max_retries=cfg.GEMINI_MAX_RETRIES,
            retry_base_seconds=cfg.GEMINI_EMBEDDING_RETRY_BASE_SECONDS,
            max_concurrency=cfg.GEMINI_EMBEDDING_MAX_CONCURRENCY,
        )


class ChunkEmbeddingItem(BaseModel):
    """Structured embedding result mapped to a single Phase 5.3 ChunkMetadata item."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    workspace_id: uuid.UUID
    user_id: uuid.UUID
    chunk_index: int = Field(ge=0)
    embedding: list[float] | None = None
    model_name: str = Field(min_length=1)
    dimensions: int = Field(ge=1)
    task_type: str = Field(min_length=1)
    status: EmbeddingStatus
    error_message: str | None = None


class EmbeddingBatchResult(BaseModel):
    """Ordered collection of embedding results for a document or chunk batch."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID | None = None
    workspace_id: uuid.UUID | None = None
    user_id: uuid.UUID | None = None
    model_name: str
    dimensions: int
    task_type: str
    items: list[ChunkEmbeddingItem] = Field(default_factory=list)
    total_chunks: int = Field(ge=0)
    succeeded_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)

    def failed_chunk_ids(self) -> list[uuid.UUID]:
        """Return chunk IDs whose embedding generation did not succeed."""
        return [
            item.chunk_id
            for item in self.items
            if item.status != EmbeddingStatus.SUCCESS
        ]
