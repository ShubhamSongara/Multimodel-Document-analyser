"""Phase 7 Stage 7.3 hybrid retrieval orchestrating dense, BM25, and RRF."""

import uuid

from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AppException,
    ResourceNotFoundError,
    RetrievalEligibilityError,
    RetrievalError,
)
from app.core.logging import get_logger
from app.repositories.document_repository import DocumentRepository
from app.repositories.workspace_repository import WorkspaceRepository
from app.retrieval.bm25_manager import is_document_bm25_eligible
from app.retrieval.query_processor import QueryProcessor
from app.retrieval.rrf import RankedCandidate, ReciprocalRankFuser
from app.retrieval.schemas import (
    DenseRetrievalResponse,
    HybridRetrievalResponse,
    HybridRetrievedChunkItem,
    SparseRetrievalResponse,
)
from app.retrieval.service import ELIGIBLE_VECTOR_SYNC_STATUSES, DenseRetrievalService
from app.retrieval.sparse_service import SparseRetrievalService

logger = get_logger(__name__)


class HybridRetrievalService:
    """Combines Stage 7.1 dense retrieval and Stage 7.2 BM25 via Stage 7.4 RRF."""

    def __init__(
        self,
        db: Session,
        *,
        dense_service: DenseRetrievalService,
        sparse_service: SparseRetrievalService,
        rrf: ReciprocalRankFuser | None = None,
        query_processor: QueryProcessor | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._dense = dense_service
        self._sparse = sparse_service
        self._rrf = rrf or ReciprocalRankFuser(k=self._settings.RRF_K)
        self._query_processor = query_processor or QueryProcessor(self._settings)
        self._workspaces = WorkspaceRepository(db)
        self._documents = DocumentRepository(db)

    def _validate_authorized_scope(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        document_ids: list[uuid.UUID] | None,
    ) -> None:
        """Verify workspace ownership and optional document ownership/eligibility upfront."""
        workspace = self._workspaces.get_by_id_and_user(
            workspace_id=workspace_id,
            user_id=user_id,
        )
        if workspace is None:
            raise ResourceNotFoundError("Workspace not found.")

        if document_ids:
            for did in document_ids:
                doc = self._documents.get_by_id_and_user(
                    document_id=did,
                    user_id=user_id,
                )
                if doc is None or doc.workspace_id != workspace.id:
                    raise ResourceNotFoundError("One or more requested documents were not found.")
                if (
                    doc.vector_sync_status not in ELIGIBLE_VECTOR_SYNC_STATUSES
                    or not is_document_bm25_eligible(doc)
                ):
                    raise RetrievalEligibilityError(
                        f"Document '{doc.original_filename}' is not ready for hybrid retrieval "
                        f"(status={doc.status}, vector_sync_status={doc.vector_sync_status})."
                    )

    def retrieve(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        query: str,
        document_ids: list[uuid.UUID] | None = None,
        top_k: int | None = None,
        allow_partial: bool | None = None,
        sheet_name: str | None = None,
    ) -> HybridRetrievalResponse:
        """Execute dense and sparse retrieval on the same scope and fuse via RRF."""
        processed = self._query_processor.process(
            query=query,
            top_k=top_k,
            document_ids=document_ids,
        )
        use_partial = (
            self._settings.HYBRID_ALLOW_PARTIAL_DEFAULT
            if allow_partial is None
            else allow_partial
        )

        # Enforce PostgreSQL ownership and eligibility before running either branch.
        self._validate_authorized_scope(
            user_id=user_id,
            workspace_id=workspace_id,
            document_ids=processed.document_ids,
        )

        branch_top_k = min(
            self._settings.RETRIEVAL_MAX_TOP_K,
            processed.top_k * self._settings.HYBRID_BRANCH_TOP_K_MULTIPLIER,
        )

        dense_resp: DenseRetrievalResponse | None = None
        sparse_resp: SparseRetrievalResponse | None = None
        completed_branches: list[str] = []
        failed_branches: list[str] = []
        warnings: list[str] = []
        dense_exc: Exception | None = None
        sparse_exc: Exception | None = None

        try:
            dense_resp = self._dense.retrieve(
                user_id=user_id,
                workspace_id=workspace_id,
                query=processed.normalized_query,
                document_ids=processed.document_ids,
                top_k=branch_top_k,
                sheet_name=sheet_name,
            )
            completed_branches.append("dense")
        except Exception as exc:
            dense_exc = exc
            failed_branches.append("dense")
            logger.warning(
                "Hybrid retrieval dense branch failed workspace_id=%s user_id=%s: %s",
                workspace_id,
                user_id,
                exc.__class__.__name__,
            )
            if not use_partial:
                raise
            warnings.append(f"Dense retrieval branch failed ({exc.__class__.__name__}).")

        try:
            sparse_resp = self._sparse.retrieve(
                user_id=user_id,
                workspace_id=workspace_id,
                query=processed.normalized_query,
                document_ids=processed.document_ids,
                top_k=branch_top_k,
                sheet_name=sheet_name,
            )
            completed_branches.append("sparse")
        except Exception as exc:
            sparse_exc = exc
            failed_branches.append("sparse")
            logger.warning(
                "Hybrid retrieval sparse branch failed workspace_id=%s user_id=%s: %s",
                workspace_id,
                user_id,
                exc.__class__.__name__,
            )
            if not use_partial:
                raise
            warnings.append(f"Sparse retrieval branch failed ({exc.__class__.__name__}).")

        if not completed_branches:
            if isinstance(dense_exc, AppException):
                raise dense_exc
            if isinstance(sparse_exc, AppException):
                raise sparse_exc
            raise RetrievalError("Both dense and sparse retrieval branches failed.")

        dense_candidates = (
            [
                RankedCandidate(
                    chunk_id=item.chunk_id,
                    document_id=item.metadata.document_id,
                    workspace_id=item.metadata.workspace_id,
                    content=item.content,
                    metadata=item.metadata,
                    source="dense",
                    rank=item.rank,
                    dense_distance=item.distance,
                    dense_similarity=item.similarity_score,
                )
                for item in dense_resp.results
            ]
            if dense_resp is not None
            else []
        )

        sparse_candidates = (
            [
                RankedCandidate(
                    chunk_id=item.chunk_id,
                    document_id=item.metadata.document_id,
                    workspace_id=item.metadata.workspace_id,
                    content=item.content,
                    metadata=item.metadata,
                    source="sparse",
                    rank=item.rank,
                    bm25_score=item.bm25_score,
                )
                for item in sparse_resp.results
            ]
            if sparse_resp is not None
            else []
        )

        fused = self._rrf.fuse(
            dense_results=dense_candidates,
            sparse_results=sparse_candidates,
            top_k=processed.top_k,
        )

        items = [
            HybridRetrievedChunkItem(
                final_rank=entry.final_rank,
                chunk_id=entry.chunk_id,
                document_id=entry.document_id,
                workspace_id=entry.workspace_id,
                content=entry.content,
                source_file=entry.metadata.source_file,
                page_number=entry.metadata.page_number,
                sheet_name=entry.metadata.sheet_name,
                row_start=entry.metadata.row_start,
                row_end=entry.metadata.row_end,
                section_heading=entry.metadata.section_heading,
                chunk_type=entry.metadata.chunk_type,
                token_count=entry.metadata.token_count,
                dense_rank=entry.dense_rank,
                dense_distance=entry.dense_distance,
                dense_similarity=entry.dense_similarity,
                bm25_rank=entry.bm25_rank,
                bm25_score=entry.bm25_score,
                rrf_score=entry.rrf_score,
                retrieval_sources=list(entry.retrieval_sources),
            )
            for entry in fused
        ]

        return HybridRetrievalResponse(
            workspace_id=workspace_id,
            query=processed.normalized_query,
            top_k=processed.top_k,
            total_results=len(items),
            rrf_k=self._rrf.k,
            reranker_enabled=False,
            is_partial=bool(failed_branches),
            completed_branches=completed_branches,
            failed_branches=failed_branches,
            warnings=warnings,
            results=items,
        )
