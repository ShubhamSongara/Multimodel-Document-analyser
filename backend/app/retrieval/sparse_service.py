"""Phase 7 Stage 7.2 sparse BM25 retrieval service with PostgreSQL ownership validation."""

import uuid

from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    ResourceNotFoundError,
    RetrievalEligibilityError,
    RetrievalValidationError,
)
from app.core.logging import get_logger
from app.repositories.document_repository import DocumentRepository
from app.repositories.workspace_repository import WorkspaceRepository
from app.retrieval.bm25_manager import (
    BM25WorkspaceIndexManager,
    get_bm25_index_manager,
    is_document_bm25_eligible,
)
from app.retrieval.schemas import (
    RetrievedChunkMetadata,
    SparseRetrievalResponse,
    SparseRetrievedChunkItem,
)
from app.retrieval.tokenizer import BM25Tokenizer

logger = get_logger(__name__)


class SparseRetrievalService:
    """Executes authorized BM25 keyword retrieval over canonical PostgreSQL chunks."""

    def __init__(
        self,
        db: Session,
        *,
        index_manager: BM25WorkspaceIndexManager | None = None,
        tokenizer: BM25Tokenizer | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._index_manager = index_manager or get_bm25_index_manager(self._settings)
        self._tokenizer = tokenizer or BM25Tokenizer()
        self._workspaces = WorkspaceRepository(db)
        self._documents = DocumentRepository(db)

    def retrieve(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        query: str,
        document_ids: list[uuid.UUID] | None = None,
        top_k: int | None = None,
        sheet_name: str | None = None,
    ) -> SparseRetrievalResponse:
        """Validate ownership/eligibility, tokenize query, and rank chunks via BM25."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise RetrievalValidationError("Query must not be empty or whitespace-only.")
        if len(cleaned_query) > self._settings.RETRIEVAL_MAX_QUERY_LENGTH:
            raise RetrievalValidationError(
                f"Query exceeds maximum length of {self._settings.RETRIEVAL_MAX_QUERY_LENGTH} "
                "characters."
            )

        effective_top_k = (
            top_k if top_k is not None else self._settings.RETRIEVAL_DEFAULT_TOP_K
        )
        if effective_top_k < 1 or effective_top_k > self._settings.RETRIEVAL_MAX_TOP_K:
            raise RetrievalValidationError(
                f"top_k must be between 1 and {self._settings.RETRIEVAL_MAX_TOP_K}."
            )

        # 1. Verify workspace exists and belongs to authenticated user
        workspace = self._workspaces.get_by_id_and_user(
            workspace_id=workspace_id,
            user_id=user_id,
        )
        if workspace is None:
            raise ResourceNotFoundError("Workspace not found.")

        # 2. Validate optional document_ids (ownership, workspace scope, eligibility)
        scoped_doc_ids: set[uuid.UUID] | None = None
        if document_ids:
            deduped_doc_ids: list[uuid.UUID] = []
            seen: set[uuid.UUID] = set()
            for did in document_ids:
                if did not in seen:
                    seen.add(did)
                    deduped_doc_ids.append(did)

            for did in deduped_doc_ids:
                doc = self._documents.get_by_id_and_user(
                    document_id=did,
                    user_id=user_id,
                )
                if doc is None or doc.workspace_id != workspace.id:
                    raise ResourceNotFoundError("One or more requested documents were not found.")
                if not is_document_bm25_eligible(doc):
                    raise RetrievalEligibilityError(
                        f"Document '{doc.original_filename}' is not ready for retrieval "
                        f"(status={doc.status}, vector_sync_status={doc.vector_sync_status})."
                    )
            scoped_doc_ids = set(deduped_doc_ids)

        # 3. Validate query produces usable tokens
        query_tokens = self._tokenizer.tokenize(cleaned_query)
        if not query_tokens:
            raise RetrievalValidationError(
                "Query contains no usable search tokens after preprocessing."
            )

        # 4. Obtain fresh workspace BM25 index from canonical PostgreSQL chunks
        cached = self._index_manager.get_or_build_index(
            self._db,
            workspace_id=workspace.id,
            user_id=user_id,
        )

        # 5. Score and rank via Okapi BM25
        hits = cached.index.search(
            cleaned_query,
            top_k=effective_top_k,
            document_ids=scoped_doc_ids,
            sheet_name=sheet_name.strip() if sheet_name and sheet_name.strip() else None,
        )

        results: list[SparseRetrievedChunkItem] = []
        for rank_idx, hit in enumerate(hits, start=1):
            entry = hit.entry
            metadata = RetrievedChunkMetadata(
                chunk_id=entry.chunk_id,
                document_id=entry.document_id,
                workspace_id=entry.workspace_id,
                chunk_index=entry.chunk_index,
                source_file=entry.source_file,
                page_number=entry.page_number,
                sheet_name=entry.sheet_name,
                row_start=entry.row_start,
                row_end=entry.row_end,
                section_heading=entry.section_heading,
                chunk_type=entry.chunk_type,
                token_count=entry.token_count,
            )
            results.append(
                SparseRetrievedChunkItem(
                    rank=rank_idx,
                    chunk_id=entry.chunk_id,
                    content=entry.content,
                    bm25_score=hit.score,
                    metadata=metadata,
                )
            )

        logger.info(
            "Sparse BM25 retrieval workspace_id=%s user_id=%s top_k=%d corpus=%d hits=%d",
            workspace.id,
            user_id,
            effective_top_k,
            cached.index.corpus_size,
            len(results),
        )

        return SparseRetrievalResponse(
            workspace_id=workspace.id,
            query=cleaned_query,
            top_k=effective_top_k,
            total_results=len(results),
            bm25_k1=cached.index.k1,
            bm25_b=cached.index.b,
            results=results,
        )
