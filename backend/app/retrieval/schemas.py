"""Pydantic schemas for Phase 7 Stage 7.1 dense retrieval."""

import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DenseRetrievalRequest(BaseModel):
    """Request payload for dense semantic retrieval within a workspace."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    document_ids: list[uuid.UUID] | None = None
    top_k: int | None = Field(default=None, ge=1)

    @field_validator("query")
    @classmethod
    def validate_query_not_blank(cls, value: str) -> str:
        """Reject whitespace-only queries."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty or whitespace-only.")
        return cleaned


class RetrievedChunkMetadata(BaseModel):
    """Source and structural metadata returned with each retrieved chunk."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    workspace_id: uuid.UUID
    chunk_index: int = Field(ge=0)
    source_file: str
    page_number: int | None = None
    sheet_name: str | None = None
    row_start: int | None = None
    row_end: int | None = None
    section_heading: str | None = None
    chunk_type: str
    token_count: int = Field(ge=0)


class RetrievedChunkItem(BaseModel):
    """Single ranked dense-retrieval result preserving raw distance and cosine similarity."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    chunk_id: uuid.UUID
    content: str
    distance: float
    distance_metric: str = "cosine"
    similarity_score: float
    metadata: RetrievedChunkMetadata


class DenseRetrievalResponse(BaseModel):
    """Structured response for Stage 7.1 dense retrieval."""

    model_config = ConfigDict(extra="forbid")

    workspace_id: uuid.UUID
    query: str
    top_k: int = Field(ge=1)
    total_results: int = Field(ge=0)
    distance_metric: str = "cosine"
    score_definition: str = (
        "distance is raw ChromaDB cosine distance (1 - cosine_similarity) in [0, 2]; "
        "similarity_score = 1 - distance in [-1, 1]"
    )
    embedding_model: str
    embedding_dimensions: int = Field(ge=1)
    results: list[RetrievedChunkItem] = Field(default_factory=list)


class SparseRetrievalRequest(BaseModel):
    """Request payload for Stage 7.2 BM25 sparse keyword retrieval within a workspace."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    document_ids: list[uuid.UUID] | None = None
    top_k: int | None = Field(default=None, ge=1)

    @field_validator("query")
    @classmethod
    def validate_query_not_blank(cls, value: str) -> str:
        """Reject whitespace-only queries."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty or whitespace-only.")
        return cleaned


class SparseRetrievedChunkItem(BaseModel):
    """Single ranked sparse-retrieval result with raw Okapi BM25 score."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    chunk_id: uuid.UUID
    content: str
    bm25_score: float = Field(ge=0.0)
    metadata: RetrievedChunkMetadata


class SparseRetrievalResponse(BaseModel):
    """Structured response for Stage 7.2 BM25 sparse retrieval."""

    model_config = ConfigDict(extra="forbid")

    workspace_id: uuid.UUID
    query: str
    top_k: int = Field(ge=1)
    total_results: int = Field(ge=0)
    scoring_algorithm: str = "okapi_bm25"
    bm25_k1: float = Field(gt=0.0)
    bm25_b: float = Field(ge=0.0, le=1.0)
    score_definition: str = (
        "Okapi BM25 score using Lucene non-negative IDF = ln(1 + (N - df + 0.5)/(df + 0.5)); "
        "unbounded non-negative score where higher indicates stronger lexical relevance"
    )
    results: list[SparseRetrievedChunkItem] = Field(default_factory=list)


class HybridRetrievalRequest(BaseModel):
    """Request payload for Stage 7.3/7.4 hybrid retrieval with RRF ranking."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    document_ids: list[uuid.UUID] | None = None
    top_k: int | None = Field(default=None, ge=1)
    allow_partial: bool | None = None

    @field_validator("query")
    @classmethod
    def validate_query_not_blank(cls, value: str) -> str:
        """Reject whitespace-only queries."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty or whitespace-only.")
        return cleaned


class HybridRetrievedChunkItem(BaseModel):
    """Single ranked hybrid-retrieval result with dense, sparse, and RRF provenance."""

    model_config = ConfigDict(extra="forbid")

    final_rank: int = Field(ge=1)
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    workspace_id: uuid.UUID
    content: str
    source_file: str
    page_number: int | None = None
    sheet_name: str | None = None
    row_start: int | None = None
    row_end: int | None = None
    section_heading: str | None = None
    chunk_type: str
    token_count: int = Field(ge=0)
    dense_rank: int | None = Field(default=None, ge=1)
    dense_distance: float | None = None
    dense_similarity: float | None = None
    bm25_rank: int | None = Field(default=None, ge=1)
    bm25_score: float | None = Field(default=None, ge=0.0)
    rrf_score: float = Field(gt=0.0)
    retrieval_sources: list[str] = Field(default_factory=list)


class HybridRetrievalResponse(BaseModel):
    """Structured response for Stage 7.3 hybrid retrieval + Stage 7.4 RRF ranking."""

    model_config = ConfigDict(extra="forbid")

    workspace_id: uuid.UUID
    query: str
    top_k: int = Field(ge=1)
    total_results: int = Field(ge=0)
    rrf_k: int = Field(ge=1)
    reranker_enabled: bool = False
    is_partial: bool = False
    completed_branches: list[str] = Field(default_factory=list)
    failed_branches: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    results: list[HybridRetrievedChunkItem] = Field(default_factory=list)
