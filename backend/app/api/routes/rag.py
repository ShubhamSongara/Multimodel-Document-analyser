"""Authenticated Phase 8 grounded RAG answer-generation endpoint."""

import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.routes.retrieval import (
    get_cross_modal_retrieval_service,
    get_hybrid_retrieval_service,
)
from app.core.config import Settings, get_settings
from app.database.dependencies import get_db
from app.dependencies.auth import get_current_user
from app.generation.llm_service import GeminiGenerationService
from app.generation.pipeline import RAGAnswerPipeline
from app.generation.schemas import RAGAnswerRequest, RAGAnswerResponse
from app.models.user import User

router = APIRouter(prefix="/workspaces", tags=["RAG"])


def get_rag_pipeline(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> RAGAnswerPipeline:
    """Construct RAGAnswerPipeline using existing retrieval, DB, and Gemini dependencies."""
    hybrid_retrieval = get_hybrid_retrieval_service(db=db, settings=settings)
    cross_modal_retrieval = get_cross_modal_retrieval_service(db=db, settings=settings)
    llm_service = GeminiGenerationService(settings=settings)
    return RAGAnswerPipeline(
        db,
        hybrid_retrieval=hybrid_retrieval,
        cross_modal_retrieval=cross_modal_retrieval,
        llm_service=llm_service,
        settings=settings,
    )


@router.post(
    "/{workspace_id}/rag/answer",
    response_model=RAGAnswerResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate a grounded, verified answer with citations from workspace documents",
)
def generate_rag_answer(
    workspace_id: uuid.UUID,
    payload: RAGAnswerRequest,
    current_user: User = Depends(get_current_user),
    pipeline: RAGAnswerPipeline = Depends(get_rag_pipeline),
) -> RAGAnswerResponse:
    """Run Phase 7 hybrid retrieval, Gemini grounded generation, citations, and verification."""
    return pipeline.answer_question(
        user_id=current_user.id,
        workspace_id=workspace_id,
        question=payload.question,
        document_ids=payload.document_ids,
        top_k=payload.top_k,
        max_output_tokens=payload.max_output_tokens,
        allow_general_knowledge=payload.allow_general_knowledge,
        chat_id=payload.chat_id,
        persist_to_chat=payload.persist_to_chat,
    )
