"""Phase 5 Stage 5.4 chunking evaluation framework."""

from app.chunking.evaluation.dataset import (
    EvaluationDocumentSpec,
    build_synthetic_evaluation_corpus,
)
from app.chunking.evaluation.metrics import (
    compare_chunk_sizes,
    evaluate_document_size,
    evaluate_overlap,
    evaluate_retrieval_usefulness,
    evaluate_sentence_integrity,
    evaluate_table_readability,
    validate_chunk_metadata,
)
from app.chunking.evaluation.runner import ChunkingEvaluationRunner
from app.chunking.evaluation.schemas import (
    ChunkingEvaluationReport,
    ChunkSizeComparisonRow,
    DocumentSizeMetrics,
    EvaluationConfig,
    MetadataValidationResult,
    OverlapMetrics,
    RetrievalCaseResult,
    RetrievalEvalCase,
    RetrievalUsefulnessSummary,
    SentenceIntegrityIssue,
    SentenceIntegrityResult,
    TableReadabilityResult,
)

__all__ = [
    "ChunkSizeComparisonRow",
    "ChunkingEvaluationReport",
    "ChunkingEvaluationRunner",
    "DocumentSizeMetrics",
    "EvaluationConfig",
    "EvaluationDocumentSpec",
    "MetadataValidationResult",
    "OverlapMetrics",
    "RetrievalCaseResult",
    "RetrievalEvalCase",
    "RetrievalUsefulnessSummary",
    "SentenceIntegrityIssue",
    "SentenceIntegrityResult",
    "TableReadabilityResult",
    "build_synthetic_evaluation_corpus",
    "compare_chunk_sizes",
    "evaluate_document_size",
    "evaluate_overlap",
    "evaluate_retrieval_usefulness",
    "evaluate_sentence_integrity",
    "evaluate_table_readability",
    "validate_chunk_metadata",
]
