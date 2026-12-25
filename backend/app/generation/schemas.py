"""Pydantic schemas for Phase 8 LLM answer generation, citations, and verification."""

import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AnswerStatus(StrEnum):
    """High-level status of the generated RAG answer."""

    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    GENERATION_FAILED = "GENERATION_FAILED"


class ClaimVerificationStatus(StrEnum):
    """Verification outcome for an individual factual claim."""

    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    CONFLICTING = "CONFLICTING"
    UNVERIFIABLE = "UNVERIFIABLE"


class EvidenceItem(BaseModel):
    """Normalized internal evidence item constructed from Phase 7 retrieved chunks."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    workspace_id: uuid.UUID
    user_id: uuid.UUID | None = None
    content: str
    source_file: str
    page_number: int | None = None
    sheet_name: str | None = None
    row_start: int | None = None
    row_end: int | None = None
    section_heading: str | None = None
    chunk_type: str
    token_count: int = Field(ge=0)
    final_rank: int = Field(ge=1)
    dense_rank: int | None = None
    dense_similarity: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    retrieval_sources: list[str] = Field(default_factory=list)


class LLMGenerationConfig(BaseModel):
    """Validated configuration for Gemini generation."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    max_context_tokens: int = Field(default=12000, ge=512, le=1000000)
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    retry_base_seconds: float = Field(default=1.0, gt=0.0, le=30.0)


class LLMTokenUsage(BaseModel):
    """Normalized token usage reported by the LLM provider."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class LLMGenerationResult(BaseModel):
    """Provider-agnostic normalized generation result."""

    model_config = ConfigDict(extra="forbid")

    text: str
    model: str
    finish_reason: str | None = None
    token_usage: LLMTokenUsage = Field(default_factory=LLMTokenUsage)
    metadata: dict[str, Any] = Field(default_factory=dict)


class StructuredClaimDraft(BaseModel):
    """Single claim emitted by the structured Gemini generation schema."""

    claim_text: str
    evidence_ids: list[str] = Field(default_factory=list)
    supporting_quotes: list[str] = Field(default_factory=list)
    is_general_knowledge: bool = False


class StructuredLLMAnswer(BaseModel):
    """Structured JSON output expected from Gemini grounded generation."""

    answer: str
    insufficient_evidence: bool = False
    conflict_detected: bool = False
    missing_information: str | None = None
    general_knowledge_note: str | None = None
    claims: list[StructuredClaimDraft] = Field(default_factory=list)


class CitationItem(BaseModel):
    """Backend-constructed, verified citation pointing to canonical chunk metadata."""

    model_config = ConfigDict(extra="forbid")

    citation_id: str
    evidence_id: str
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str
    source_file: str
    page_number: int | None = None
    sheet_name: str | None = None
    row_start: int | None = None
    row_end: int | None = None
    section_heading: str | None = None
    chunk_type: str
    supporting_quote: str
    is_excerpt: bool = False


class ClaimVerificationItem(BaseModel):
    """Verification outcome for a single answer claim."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    claim_text: str
    evidence_ids: list[str] = Field(default_factory=list)
    citation_ids: list[str] = Field(default_factory=list)
    verification_status: ClaimVerificationStatus
    explanation: str | None = None


class AnswerVerificationResult(BaseModel):
    """Normalized verification summary produced by Stage 8.4."""

    model_config = ConfigDict(extra="forbid")

    overall_status: AnswerStatus
    claims: list[ClaimVerificationItem] = Field(default_factory=list)
    valid_citations: list[CitationItem] = Field(default_factory=list)
    invalid_evidence_ids: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    conflicting_evidence_detected: bool = False
    warnings: list[str] = Field(default_factory=list)


class RAGAnswerRequest(BaseModel):
    """API request payload for Phase 8 grounded RAG answer generation."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    document_ids: list[uuid.UUID] | None = None
    top_k: int | None = Field(default=None, ge=1)
    max_output_tokens: int | None = Field(default=None, ge=64, le=8192)
    allow_general_knowledge: bool | None = None
    chat_id: uuid.UUID | None = None
    persist_to_chat: bool = False

    @field_validator("question")
    @classmethod
    def validate_question_not_blank(cls, value: str) -> str:
        """Reject whitespace-only questions."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be empty or whitespace-only.")
        return cleaned


class RAGAnswerResponse(BaseModel):
    """Final normalized API response for Phase 8 grounded RAG answer generation."""

    model_config = ConfigDict(extra="forbid")

    workspace_id: uuid.UUID
    question: str
    answer: str
    answer_status: AnswerStatus
    citations: list[CitationItem] = Field(default_factory=list)
    claim_verification: list[ClaimVerificationItem] = Field(default_factory=list)
    verification_status: AnswerStatus
    retrieval_metadata: dict[str, Any] = Field(default_factory=dict)
    model_metadata: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    chat_id: uuid.UUID | None = None
    message_id: uuid.UUID | None = None
