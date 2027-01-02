"""Authenticated Phase 9 conversational chat API routes."""

import uuid

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from app.api.routes.analytics import get_analytical_service
from app.api.routes.rag import get_rag_pipeline
from app.core.config import Settings, get_settings
from app.database.dependencies import get_db
from app.dependencies.auth import get_current_active_user
from app.generation.llm_service import GeminiGenerationService
from app.models.user import User
from app.schemas.chat import (
    ChatCreateRequest,
    ChatListResponse,
    ChatResponse,
    ChatUpdateRequest,
    MessageListResponse,
    SendMessageRequest,
    SendMessageResponse,
)
from app.services.chat_service import ChatService
from app.services.conversation_context_service import ConversationContextService

router = APIRouter(prefix="/chats", tags=["Chats"])


def get_chat_service(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ChatService:
    """Construct ChatService with RAG, Context, and Phase 11 Analytical services."""
    rag_pipeline = get_rag_pipeline(db=db, settings=settings)
    llm_service = GeminiGenerationService(settings=settings)
    context_service = ConversationContextService(
        db,
        llm_service=llm_service,
        settings=settings,
    )
    analytical_service = get_analytical_service(db=db, settings=settings)
    return ChatService(
        db,
        rag_pipeline=rag_pipeline,
        context_service=context_service,
        analytical_service=analytical_service,
        settings=settings,
    )


@router.post(
    "",
    response_model=ChatResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new workspace conversation",
)
def create_chat(
    payload: ChatCreateRequest,
    current_user: User = Depends(get_current_active_user),
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Create a new chat scoped to an owned workspace."""
    return service.create_chat(
        user_id=current_user.id,
        workspace_id=payload.workspace_id,
        title=payload.title,
        document_ids=payload.document_ids,
    )


@router.get(
    "",
    response_model=ChatListResponse,
    status_code=status.HTTP_200_OK,
    summary="List conversations owned by the current user",
)
def list_chats(
    workspace_id: uuid.UUID | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_active_user),
    service: ChatService = Depends(get_chat_service),
    settings: Settings = Depends(get_settings),
) -> ChatListResponse:
    """Return paginated chats, optionally filtered by workspace_id."""
    bounded_limit = min(limit, settings.CHAT_MAX_PAGE_SIZE)
    return service.list_chats(
        user_id=current_user.id,
        workspace_id=workspace_id,
        limit=bounded_limit,
        offset=offset,
    )


@router.get(
    "/{chat_id}",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Get conversation details",
)
def get_chat(
    chat_id: uuid.UUID,
    current_user: User = Depends(get_current_active_user),
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Retrieve an owned chat by ID."""
    return service.get_chat(user_id=current_user.id, chat_id=chat_id)


@router.patch(
    "/{chat_id}",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Update conversation title or selected document scope",
)
def update_chat(
    chat_id: uuid.UUID,
    payload: ChatUpdateRequest,
    current_user: User = Depends(get_current_active_user),
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Update title or document selection for an owned chat."""
    fields_set = payload.model_fields_set
    return service.update_chat(
        user_id=current_user.id,
        chat_id=chat_id,
        title=payload.title,
        document_ids=payload.document_ids,
        update_documents="document_ids" in fields_set,
    )


@router.delete(
    "/{chat_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a conversation",
)
def delete_chat(
    chat_id: uuid.UUID,
    current_user: User = Depends(get_current_active_user),
    service: ChatService = Depends(get_chat_service),
) -> Response:
    """Delete an owned chat and its messages without touching documents or vectors."""
    service.delete_chat(user_id=current_user.id, chat_id=chat_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/{chat_id}/messages",
    response_model=MessageListResponse,
    status_code=status.HTTP_200_OK,
    summary="List chronological messages for a conversation",
)
def list_chat_messages(
    chat_id: uuid.UUID,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_active_user),
    service: ChatService = Depends(get_chat_service),
    settings: Settings = Depends(get_settings),
) -> MessageListResponse:
    """Return paginated chronological messages for an owned chat."""
    bounded_limit = min(limit, settings.CHAT_MAX_PAGE_SIZE)
    return service.list_messages(
        user_id=current_user.id,
        chat_id=chat_id,
        limit=bounded_limit,
        offset=offset,
    )


@router.post(
    "/{chat_id}/messages",
    response_model=SendMessageResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Send a user message and generate a grounded assistant response",
)
def send_chat_message(
    chat_id: uuid.UUID,
    payload: SendMessageRequest,
    current_user: User = Depends(get_current_active_user),
    service: ChatService = Depends(get_chat_service),
) -> SendMessageResponse:
    """Persist user message, run multi-turn grounded RAG, and persist verified answer."""
    return service.send_message(
        user_id=current_user.id,
        chat_id=chat_id,
        content=payload.content,
        document_ids=payload.document_ids,
        top_k=payload.top_k,
        allow_general_knowledge=payload.allow_general_knowledge,
    )
