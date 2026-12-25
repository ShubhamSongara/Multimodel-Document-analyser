"""Pydantic schemas for Phase 9 conversational chat, messages, and source preview."""

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.generation.schemas import AnswerStatus, CitationItem, ClaimVerificationItem


class ChatCreateRequest(BaseModel):
    """Request payload to create a new workspace conversation."""

    model_config = ConfigDict(extra="forbid")

    workspace_id: uuid.UUID
    title: str | None = Field(default=None, max_length=255)
    document_ids: list[uuid.UUID] | None = None

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ChatUpdateRequest(BaseModel):
    """Request payload to update chat title or selected document scope."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, max_length=255)
    document_ids: list[uuid.UUID] | None = None


class ChatResponse(BaseModel):
    """Serialized Chat metadata record."""

    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID
    workspace_id: uuid.UUID
    user_id: uuid.UUID
    title: str | None = None
    summary: str | None = None
    selected_document_ids: list[uuid.UUID] | None = None
    created_at: datetime
    updated_at: datetime


class ChatListResponse(BaseModel):
    """Paginated list of user conversations."""

    model_config = ConfigDict(extra="forbid")

    items: list[ChatResponse] = Field(default_factory=list)
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


class MessageResponse(BaseModel):
    """Serialized chat message with structured citations and status metadata."""

    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID
    chat_id: uuid.UUID
    role: str
    content: str
    sequence: int | None = None
    answer_status: AnswerStatus | None = None
    citations: list[CitationItem] = Field(default_factory=list)
    claim_verification: list[ClaimVerificationItem] = Field(default_factory=list)
    document_ids: list[uuid.UUID] | None = None
    warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class MessageListResponse(BaseModel):
    """Paginated chronological message history for a conversation."""

    model_config = ConfigDict(extra="forbid")

    chat_id: uuid.UUID
    items: list[MessageResponse] = Field(default_factory=list)
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


class SendMessageRequest(BaseModel):
    """Request payload to send a user message and generate a grounded assistant reply."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1)
    document_ids: list[uuid.UUID] | None = None
    top_k: int | None = Field(default=None, ge=1)
    allow_general_knowledge: bool | None = None

    @field_validator("content")
    @classmethod
    def validate_content_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("content must not be empty or whitespace-only.")
        return cleaned


class SendMessageResponse(BaseModel):
    """Response returned after persisting the user turn and verified assistant turn."""

    model_config = ConfigDict(extra="forbid")

    chat: ChatResponse
    user_message: MessageResponse
    assistant_message: MessageResponse


class DocumentSourcePreviewResponse(BaseModel):
    """Authorized canonical source preview for a cited document or chunk."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID
    document_name: str
    file_extension: str
    mime_type: str
    status: str
    chunk_id: uuid.UUID | None = None
    page_number: int | None = None
    sheet_name: str | None = None
    row_start: int | None = None
    row_end: int | None = None
    section_heading: str | None = None
    chunk_type: str | None = None
    content: str
    preview_kind: str = "chunk_text"
