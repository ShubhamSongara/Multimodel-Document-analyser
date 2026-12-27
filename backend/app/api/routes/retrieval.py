"""Authenticated Stage 7.1 dense retrieval API endpoint."""

import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.dependencies import get_db
from app.dependencies.auth import get_current_user
from app.embeddings.service import GeminiEmbeddingService
from app.models.user import User
from app.retrieval.bm25_manager import get_bm25_index_manager
from app.retrieval.cross_modal_schemas import (
    CrossModalRetrievalRequest,
    CrossModalRetrievalResponse,
)
from app.retrieval.cross_modal_service import CrossModalRetrievalService
from app.retrieval.hybrid_service import HybridRetrievalService
from app.retrieval.query_processor import QueryProcessor
from app.retrieval.rrf import ReciprocalRankFuser
from app.retrieval.schemas import (
    DenseRetrievalRequest,
    DenseRetrievalResponse,
    HybridRetrievalRequest,
    HybridRetrievalResponse,
    SparseRetrievalRequest,
    SparseRetrievalResponse,
)
from app.retrieval.service import DenseRetrievalService
from app.retrieval.sparse_service import SparseRetrievalService
from app.vector_store.client import ChromaClientManager
from app.vector_store.service import ChromaVectorStoreService

router = APIRouter(prefix="/workspaces", tags=["Retrieval"])


def get_dense_retrieval_service(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DenseRetrievalService:
    """Construct DenseRetrievalService using centralized settings and dependencies."""
    embedding_service = GeminiEmbeddingService(settings=settings)
    vector_store = ChromaVectorStoreService(ChromaClientManager(settings=settings))
    return DenseRetrievalService(
        db,
        embedding_service=embedding_service,
        vector_store=vector_store,
        settings=settings,
    )


def get_sparse_retrieval_service(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SparseRetrievalService:
    """Construct SparseRetrievalService using centralized settings and BM25 manager."""
    return SparseRetrievalService(
        db,
        index_manager=get_bm25_index_manager(settings),
        settings=settings,
    )


def get_hybrid_retrieval_service(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> HybridRetrievalService:
    """Construct HybridRetrievalService reusing Stage 7.1, 7.2, and 7.4 components."""
    dense_service = get_dense_retrieval_service(db=db, settings=settings)
    sparse_service = get_sparse_retrieval_service(db=db, settings=settings)
    return HybridRetrievalService(
        db,
        dense_service=dense_service,
        sparse_service=sparse_service,
        rrf=ReciprocalRankFuser(k=settings.RRF_K),
        query_processor=QueryProcessor(settings=settings),
        settings=settings,
    )


@router.post(
    "/{workspace_id}/retrieve",
    response_model=DenseRetrievalResponse,
    status_code=status.HTTP_200_OK,
    summary="Dense semantic retrieval within an owned workspace",
)
def retrieve_dense_chunks(
    workspace_id: uuid.UUID,
    payload: DenseRetrievalRequest,
    current_user: User = Depends(get_current_user),
    service: DenseRetrievalService = Depends(get_dense_retrieval_service),
) -> DenseRetrievalResponse:
    """Embed a user query and retrieve top-k relevant chunks from ChromaDB."""
    return service.retrieve(
        user_id=current_user.id,
        workspace_id=workspace_id,
        query=payload.query,
        document_ids=payload.document_ids,
        top_k=payload.top_k,
    )


@router.post(
    "/{workspace_id}/retrieve/sparse",
    response_model=SparseRetrievalResponse,
    status_code=status.HTTP_200_OK,
    summary="Sparse BM25 keyword retrieval within an owned workspace",
)
def retrieve_sparse_chunks(
    workspace_id: uuid.UUID,
    payload: SparseRetrievalRequest,
    current_user: User = Depends(get_current_user),
    service: SparseRetrievalService = Depends(get_sparse_retrieval_service),
) -> SparseRetrievalResponse:
    """Tokenize a user query and retrieve top-k relevant chunks using Okapi BM25."""
    return service.retrieve(
        user_id=current_user.id,
        workspace_id=workspace_id,
        query=payload.query,
        document_ids=payload.document_ids,
        top_k=payload.top_k,
    )


def get_cross_modal_retrieval_service(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> CrossModalRetrievalService:
    """Construct CrossModalRetrievalService reusing HybridRetrievalService."""
    hybrid_service = get_hybrid_retrieval_service(db=db, settings=settings)
    return CrossModalRetrievalService(
        db,
        hybrid_service=hybrid_service,
        settings=settings,
    )


@router.post(
    "/{workspace_id}/retrieve/hybrid",
    response_model=HybridRetrievalResponse,
    status_code=status.HTTP_200_OK,
    summary="Hybrid dense + BM25 retrieval ranked with Reciprocal Rank Fusion",
)
def retrieve_hybrid_chunks(
    workspace_id: uuid.UUID,
    payload: HybridRetrievalRequest,
    current_user: User = Depends(get_current_user),
    service: HybridRetrievalService = Depends(get_hybrid_retrieval_service),
) -> HybridRetrievalResponse:
    """Run dense and BM25 retrieval over the same scope and fuse via RRF."""
    return service.retrieve(
        user_id=current_user.id,
        workspace_id=workspace_id,
        query=payload.query,
        document_ids=payload.document_ids,
        top_k=payload.top_k,
        allow_partial=payload.allow_partial,
    )


@router.post(
    "/{workspace_id}/retrieve/cross-modal",
    response_model=CrossModalRetrievalResponse,
    status_code=status.HTTP_200_OK,
    summary="Cross-modal multi-source retrieval across documents and formats",
)
def retrieve_cross_modal_chunks(
    workspace_id: uuid.UUID,
    payload: CrossModalRetrievalRequest,
    current_user: User = Depends(get_current_user),
    service: CrossModalRetrievalService = Depends(get_cross_modal_retrieval_service),
) -> CrossModalRetrievalResponse:
    """Plan and orchestrate retrieval across multiple documents and modalities."""
    return service.retrieve(
        user_id=current_user.id,
        workspace_id=workspace_id,
        query=payload.query,
        document_ids=payload.document_ids,
        top_k=payload.top_k,
        allow_partial=payload.allow_partial,
        sheet_name=payload.sheet_name,
    )
