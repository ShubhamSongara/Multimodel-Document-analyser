"""Phase 7 Stage 7.5 reproducible retrieval evaluation framework."""

from app.retrieval.evaluation.dataset import (
    EVALUATION_DATASET_VERSION,
    EvaluationCorpusChunk,
    EvaluationCorpusFixture,
    build_default_evaluation_fixture,
)
from app.retrieval.evaluation.metrics import (
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
)
from app.retrieval.evaluation.runner import (
    RetrievalEvaluationRunner,
    format_evaluation_markdown,
)
from app.retrieval.evaluation.schemas import (
    EvaluationDataset,
    EvaluationQueryItem,
    MethodAggregateMetrics,
    MethodCutoffMetrics,
    QueryEvaluationDetail,
    RetrievalEvaluationReport,
)

__all__ = [
    "EVALUATION_DATASET_VERSION",
    "EvaluationCorpusChunk",
    "EvaluationCorpusFixture",
    "EvaluationDataset",
    "EvaluationQueryItem",
    "MethodAggregateMetrics",
    "MethodCutoffMetrics",
    "QueryEvaluationDetail",
    "RetrievalEvaluationReport",
    "RetrievalEvaluationRunner",
    "build_default_evaluation_fixture",
    "compute_ndcg_at_k",
    "compute_precision_at_k",
    "compute_recall_at_k",
    "compute_reciprocal_rank",
    "format_evaluation_markdown",
]
