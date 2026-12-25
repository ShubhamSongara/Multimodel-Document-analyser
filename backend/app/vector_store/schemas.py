"""Pydantic schemas and configuration for Phase 6.2 ChromaDB vector storage."""

import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import BACKEND_DIR, Settings, get_settings

ChromaMetadataValue = str | int | float | bool


class VectorStoreConfig(BaseModel):
    """Validated configuration for persistent ChromaDB storage."""

    model_config = ConfigDict(extra="forbid")

    persist_directory: Path = BACKEND_DIR / "data" / "chroma"
    collection_name: str = Field(default="document_chunks_v1", min_length=1)
    distance_metric: str = Field(default="cosine", min_length=1)
    embedding_model: str = Field(default="gemini-embedding-001", min_length=1)
    embedding_dimensions: int = Field(default=768, ge=1, le=3072)
    embedding_task_type: str = Field(default="RETRIEVAL_DOCUMENT", min_length=1)
    upsert_batch_size: int = Field(default=100, ge=1, le=5000)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "VectorStoreConfig":
        """Build VectorStoreConfig from centralized application Settings."""
        cfg = settings or get_settings()
        return cls(
            persist_directory=cfg.CHROMA_PERSIST_DIRECTORY,
            collection_name=cfg.CHROMA_COLLECTION_NAME,
            embedding_model=cfg.GEMINI_EMBEDDING_MODEL,
            embedding_dimensions=cfg.GEMINI_EMBEDDING_DIMENSIONS,
            embedding_task_type=cfg.GEMINI_EMBEDDING_TASK_TYPE,
            upsert_batch_size=cfg.CHROMA_UPSERT_BATCH_SIZE,
        )


class VectorRecord(BaseModel):
    """Validated record ready for ChromaDB collection.upsert()."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    workspace_id: uuid.UUID
    user_id: uuid.UUID
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1)
    embedding: list[float]
    metadata: dict[str, ChromaMetadataValue]


class VectorUpsertResult(BaseModel):
    """Structured result for ChromaDB batch upsert operations."""

    model_config = ConfigDict(extra="forbid")

    collection_name: str
    submitted_count: int = Field(ge=0)
    upserted_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    failed_chunk_ids: list[uuid.UUID] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class VectorDeleteResult(BaseModel):
    """Structured result for ChromaDB delete operations."""

    model_config = ConfigDict(extra="forbid")

    collection_name: str
    scope: str
    deleted_count: int | None = None
    success: bool
    warnings: list[str] = Field(default_factory=list)


class StoredVectorRecord(BaseModel):
    """Read-back representation of a ChromaDB record for verification."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document: str | None = None
    embedding: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
