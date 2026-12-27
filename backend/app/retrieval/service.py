"""Phase 7 Stage 7.1 dense retrieval service with PostgreSQL ownership validation."""

import math
import uuid

from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    ResourceNotFoundError,
    RetrievalEligibilityError,
    RetrievalValidationError,
    VectorStoreError,
    VectorStoreValidationError,
)
from app.core.logging import get_logger
from app.embeddings.service import GeminiEmbeddingService
from app.repositories.document_repository import DocumentRepository
from app.repositories.workspace_repository import WorkspaceRepository
from app.retrieval.schemas import (
    DenseRetrievalResponse,
    RetrievedChunkItem,
    RetrievedChunkMetadata,
)
from app.vector_store.filters import build_retrieval_filter
from app.vector_store.service import ChromaVectorStoreService
from app.vector_store.sync_status import VectorSyncStatus

logger = get_logger(__name__)

ELIGIBLE_VECTOR_SYNC_STATUSES = frozenset(
    {VectorSyncStatus.SYNCED.value, VectorSyncStatus.PARTIAL.value}
)


def cosine_distance_to_similarity(distance: float) -> float:
    """Convert ChromaDB cosine distance [0, 2] to cosine similarity [-1, 1]."""
    if not math.isfinite(distance):
        raise VectorStoreError("Non-finite distance score returned by vector store.")
    if distance < -1e-5 or distance > 2.0 + 1e-5:
        raise VectorStoreError(
            f"Cosine distance {distance} is outside valid range [0.0, 2.0]."
        )
    clamped = min(2.0, max(0.0, distance))
    return round(1.0 - clamped, 6)


class DenseRetrievalService:
    """Executes authorized dense vector retrieval against the shared ChromaDB collection."""

    def __init__(
        self,
        db: Session,
        *,
        embedding_service: GeminiEmbeddingService,
        vector_store: ChromaVectorStoreService,
        settings: Settings | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._embeddings = embedding_service
        self._vector_store = vector_store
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
    ) -> DenseRetrievalResponse:
        """Validate ownership/eligibility, embed query, and retrieve ranked chunks."""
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

        # 2. Validate requested document_ids (ownership, workspace scope, sync eligibility)
        deduped_doc_ids: list[uuid.UUID] = []
        if document_ids:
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
                if doc.vector_sync_status not in ELIGIBLE_VECTOR_SYNC_STATUSES:
                    raise RetrievalEligibilityError(
                        f"Document '{doc.original_filename}' is not ready for retrieval "
                        f"(vector_sync_status={doc.vector_sync_status})."
                    )
        else:
            workspace_docs = self._documents.list_by_workspace_and_user(
                workspace_id=workspace.id,
                user_id=user_id,
            )
            eligible_docs = [
                d for d in workspace_docs if d.vector_sync_status in ELIGIBLE_VECTOR_SYNC_STATUSES
            ]
            if not eligible_docs:
                return DenseRetrievalResponse(
                    workspace_id=workspace.id,
                    query=cleaned_query,
                    top_k=effective_top_k,
                    total_results=0,
                    embedding_model=self._embeddings.config.model_name,
                    embedding_dimensions=self._embeddings.config.dimensions,
                    results=[],
                )

        # 3. Generate query embedding using RETRIEVAL_QUERY
        query_embedding = self._embeddings.embed_query(cleaned_query)

        # 4. Query ChromaDB with mandatory workspace + user filter
        where = build_retrieval_filter(
            workspace_id=workspace.id,
            user_id=user_id,
            document_ids=deduped_doc_ids or None,
            sheet_name=sheet_name,
        )
        raw_hits = self._vector_store.query_similar(
            query_embedding=query_embedding,
            top_k=effective_top_k,
            where=where,
        )

        # 5. Validate returned metadata/ownership and construct ranked results
        expected_doc_strs = {str(d) for d in deduped_doc_ids} if deduped_doc_ids else None
        results: list[RetrievedChunkItem] = []

        for rank_idx, (rec, distance) in enumerate(raw_hits, start=1):
            meta = rec.metadata
            if (
                meta.get("workspace_id") != str(workspace.id)
                or meta.get("user_id") != str(user_id)
            ):
                raise VectorStoreValidationError(
                    "Retrieved vector metadata failed ownership consistency validation."
                )
            if expected_doc_strs is not None and meta.get("document_id") not in expected_doc_strs:
                raise VectorStoreValidationError(
                    "Retrieved vector metadata failed document filter validation."
                )

            if not rec.document or not rec.document.strip():
                raise VectorStoreValidationError(
                    f"Retrieved vector chunk_id={rec.chunk_id} is missing content."
                )

            try:
                chunk_uuid = uuid.UUID(str(meta.get("chunk_id") or rec.chunk_id))
                doc_uuid = uuid.UUID(str(meta["document_id"]))
                ws_uuid = uuid.UUID(str(meta["workspace_id"]))
                chunk_metadata = RetrievedChunkMetadata(
                    chunk_id=chunk_uuid,
                    document_id=doc_uuid,
                    workspace_id=ws_uuid,
                    chunk_index=int(meta["chunk_index"]),
                    source_file=str(meta["source_file"]),
                    page_number=int(meta["page_number"])
                    if meta.get("page_number") is not None
                    else None,
                    sheet_name=str(meta["sheet_name"])
                    if meta.get("sheet_name") is not None
                    else None,
                    row_start=int(meta["row_start"])
                    if meta.get("row_start") is not None
                    else None,
                    row_end=int(meta["row_end"])
                    if meta.get("row_end") is not None
                    else None,
                    section_heading=str(meta["section_heading"])
                    if meta.get("section_heading") is not None
                    else None,
                    chunk_type=str(meta["chunk_type"]),
                    token_count=int(meta["token_count"]),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise VectorStoreValidationError(
                    f"Retrieved vector chunk_id={rec.chunk_id} has malformed metadata."
                ) from exc

            similarity = cosine_distance_to_similarity(distance)
            results.append(
                RetrievedChunkItem(
                    rank=rank_idx,
                    chunk_id=chunk_uuid,
                    content=rec.document,
                    distance=round(max(0.0, min(2.0, distance)), 6),
                    distance_metric="cosine",
                    similarity_score=similarity,
                    metadata=chunk_metadata,
                )
            )

        logger.info(
            "Dense retrieval workspace_id=%s user_id=%s top_k=%d hits=%d",
            workspace.id,
            user_id,
            effective_top_k,
            len(results),
        )

        return DenseRetrievalResponse(
            workspace_id=workspace.id,
            query=cleaned_query,
            top_k=effective_top_k,
            total_results=len(results),
            embedding_model=self._embeddings.config.model_name,
            embedding_dimensions=self._embeddings.config.dimensions,
            results=results,
        )
