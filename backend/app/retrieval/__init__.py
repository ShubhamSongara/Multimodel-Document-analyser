"""Phase 7 retrieval package (Stages 7.1 Dense, 7.2 BM25, 7.3 Hybrid, 7.4 RRF, 7.5 Eval)."""

from app.retrieval.bm25_index import BM25Index, BM25SearchHit, IndexedChunkEntry
from app.retrieval.bm25_manager import (
    BM25WorkspaceIndexManager,
    CachedWorkspaceIndex,
    get_bm25_index_manager,
    is_document_bm25_eligible,
)
from app.retrieval.cross_modal_planner import CrossModalQueryPlanner
from app.retrieval.cross_modal_schemas import (
    CrossModalOperation,
    CrossModalQueryPlan,
    CrossModalRetrievalRequest,
    CrossModalRetrievalResponse,
    ModalityGroup,
    SourceCoverageItem,
)
from app.retrieval.cross_modal_service import CrossModalRetrievalService
from app.retrieval.hybrid_service import HybridRetrievalService
from app.retrieval.query_processor import ProcessedQuery, QueryProcessor
from app.retrieval.rrf import FusedResult, RankedCandidate, ReciprocalRankFuser
from app.retrieval.schemas import (
    DenseRetrievalRequest,
    DenseRetrievalResponse,
    HybridRetrievalRequest,
    HybridRetrievalResponse,
    HybridRetrievedChunkItem,
    RetrievedChunkItem,
    RetrievedChunkMetadata,
    SparseRetrievalRequest,
    SparseRetrievalResponse,
    SparseRetrievedChunkItem,
)
from app.retrieval.service import (
    ELIGIBLE_VECTOR_SYNC_STATUSES,
    DenseRetrievalService,
    cosine_distance_to_similarity,
)
from app.retrieval.sparse_service import SparseRetrievalService
from app.retrieval.tokenizer import BM25Tokenizer

__all__ = [
    "BM25Index",
    "BM25SearchHit",
    "BM25Tokenizer",
    "BM25WorkspaceIndexManager",
    "CachedWorkspaceIndex",
    "CrossModalOperation",
    "CrossModalQueryPlan",
    "CrossModalQueryPlanner",
    "CrossModalRetrievalRequest",
    "CrossModalRetrievalResponse",
    "CrossModalRetrievalService",
    "DenseRetrievalRequest",
    "DenseRetrievalResponse",
    "DenseRetrievalService",
    "ELIGIBLE_VECTOR_SYNC_STATUSES",
    "FusedResult",
    "HybridRetrievalRequest",
    "HybridRetrievalResponse",
    "HybridRetrievalService",
    "HybridRetrievedChunkItem",
    "IndexedChunkEntry",
    "ModalityGroup",
    "ProcessedQuery",
    "QueryProcessor",
    "RankedCandidate",
    "ReciprocalRankFuser",
    "RetrievedChunkItem",
    "RetrievedChunkMetadata",
    "SourceCoverageItem",
    "SparseRetrievalRequest",
    "SparseRetrievalResponse",
    "SparseRetrievalService",
    "SparseRetrievedChunkItem",
    "cosine_distance_to_similarity",
    "get_bm25_index_manager",
    "is_document_bm25_eligible",
]
