"""Pydantic schemas for Phase 7 Stage 7.5 retrieval evaluation."""

import uuid
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field


class EvaluationQueryItem(BaseModel):
    """Single grounded evaluation query with expected relevant chunks and grades."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    query: str
    category: str
    workspace_id: uuid.UUID
    document_ids: list[uuid.UUID] | None = None
    expected_relevant_chunk_ids: list[uuid.UUID] = Field(default_factory=list)
    expected_relevant_document_ids: list[uuid.UUID] = Field(default_factory=list)
    expected_page_numbers: list[int] = Field(default_factory=list)
    expected_sheet_names: list[str] = Field(default_factory=list)
    expected_row_ranges: list[tuple[int, int]] = Field(default_factory=list)
    relevance_judgments: dict[uuid.UUID, int] = Field(default_factory=dict)


class EvaluationDataset(BaseModel):
    """Versioned retrieval evaluation dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_version: str
    description: str
    grounding_notes: str
    queries: list[EvaluationQueryItem] = Field(default_factory=list)


class MethodCutoffMetrics(BaseModel):
    """Aggregate retrieval metrics at a specific cutoff K."""

    model_config = ConfigDict(extra="forbid")

    k: int = Field(ge=1)
    mean_recall_at_k: float = Field(ge=0.0, le=1.0)
    mean_precision_at_k: float = Field(ge=0.0, le=1.0)
    mean_ndcg_at_k: float = Field(ge=0.0, le=1.0)


class MethodAggregateMetrics(BaseModel):
    """Aggregate metrics across all evaluated queries for a retrieval method."""

    model_config = ConfigDict(extra="forbid")

    method: str
    queries_evaluated: int = Field(ge=0)
    queries_failed: int = Field(ge=0)
    mrr: float = Field(ge=0.0, le=1.0)
    cutoff_metrics: list[MethodCutoffMetrics] = Field(default_factory=list)


class QueryEvaluationDetail(BaseModel):
    """Per-query evaluation result for a single retrieval method."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    category: str
    method: str
    retrieved_chunk_ids: list[uuid.UUID] = Field(default_factory=list)
    reciprocal_rank: float = Field(ge=0.0, le=1.0)
    recall_by_k: dict[int, float] = Field(default_factory=dict)
    precision_by_k: dict[int, float] = Field(default_factory=dict)
    ndcg_by_k: dict[int, float] = Field(default_factory=dict)
    error: str | None = None


class RetrievalEvaluationReport(BaseModel):
    """Reproducible comparative evaluation report across Dense, BM25, and Hybrid+RRF."""

    model_config = ConfigDict(extra="forbid")

    dataset_version: str
    workspace_id: uuid.UUID
    total_queries: int = Field(ge=0)
    total_relevant_chunks: int = Field(ge=0)
    k_values: list[int] = Field(default_factory=list)
    precision_convention: str = (
        "Precision@K uses K as the fixed denominator (relevant_in_top_k / K)"
    )
    aggregation_method: str = "arithmetic_mean_over_queries"
    retrieval_config: dict[str, object] = Field(default_factory=dict)
    reranker_status: str = "NOT_IMPLEMENTED_INTENTIONALLY_DISABLED"
    executed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    failed_or_skipped_queries: list[str] = Field(default_factory=list)
    method_aggregates: list[MethodAggregateMetrics] = Field(default_factory=list)
    per_query_details: list[QueryEvaluationDetail] = Field(default_factory=list)
