"""Phase 8 LLM answer generation, citations, and verification package."""

from app.generation.citations import CitationBuilder, validate_or_extract_quote
from app.generation.context import ContextBudgetManager, PreparedContext
from app.generation.llm_service import GeminiGenerationService
from app.generation.pipeline import RAGAnswerPipeline
from app.generation.prompts import (
    GROUNDED_SYSTEM_INSTRUCTION,
    PROMPT_TEMPLATE_VERSION,
    build_grounded_user_prompt,
)
from app.generation.schemas import (
    AnswerStatus,
    AnswerVerificationResult,
    CitationItem,
    ClaimVerificationItem,
    ClaimVerificationStatus,
    EvidenceItem,
    LLMGenerationConfig,
    LLMGenerationResult,
    LLMTokenUsage,
    RAGAnswerRequest,
    RAGAnswerResponse,
    StructuredClaimDraft,
    StructuredLLMAnswer,
)
from app.generation.verifier import AnswerVerificationService

__all__ = [
    "AnswerStatus",
    "AnswerVerificationResult",
    "AnswerVerificationService",
    "CitationBuilder",
    "CitationItem",
    "ClaimVerificationItem",
    "ClaimVerificationStatus",
    "ContextBudgetManager",
    "EvidenceItem",
    "GROUNDED_SYSTEM_INSTRUCTION",
    "GeminiGenerationService",
    "LLMGenerationConfig",
    "LLMGenerationResult",
    "LLMTokenUsage",
    "PROMPT_TEMPLATE_VERSION",
    "PreparedContext",
    "RAGAnswerPipeline",
    "RAGAnswerRequest",
    "RAGAnswerResponse",
    "StructuredClaimDraft",
    "StructuredLLMAnswer",
    "build_grounded_user_prompt",
    "validate_or_extract_quote",
]
