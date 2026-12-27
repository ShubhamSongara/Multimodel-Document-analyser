"""Phase 8 complete RAG answer-generation, citation, verification, and chat pipeline."""

import json
import uuid

from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import GenerationError, ResourceNotFoundError
from app.core.logging import get_logger
from app.generation.context import ContextBudgetManager
from app.generation.llm_service import GeminiGenerationService
from app.generation.prompts import (
    GROUNDED_SYSTEM_INSTRUCTION,
    PROMPT_TEMPLATE_VERSION,
    build_grounded_user_prompt,
)
from app.generation.schemas import (
    AnswerStatus,
    RAGAnswerResponse,
    StructuredLLMAnswer,
)
from app.generation.verifier import AnswerVerificationService
from app.repositories.chat_repository import ChatRepository
from app.retrieval.cross_modal_service import CrossModalRetrievalService
from app.retrieval.hybrid_service import HybridRetrievalService

logger = get_logger(__name__)


def _parse_structured_llm_output(raw_text: str) -> StructuredLLMAnswer:
    """Parse Gemini JSON response into StructuredLLMAnswer safely."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        payload = json.loads(cleaned)
        return StructuredLLMAnswer.model_validate(payload)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise GenerationError(
            "Gemini returned malformed structured output that could not be verified."
        ) from exc


class RAGAnswerPipeline:
    """Coordinates retrieval, context budgeting, Gemini generation, verification, and chat."""

    def __init__(
        self,
        db: Session,
        *,
        hybrid_retrieval: HybridRetrievalService,
        llm_service: GeminiGenerationService,
        cross_modal_retrieval: CrossModalRetrievalService | None = None,
        context_manager: ContextBudgetManager | None = None,
        verifier: AnswerVerificationService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._hybrid = hybrid_retrieval
        self._cross_modal = cross_modal_retrieval or CrossModalRetrievalService(
            db,
            hybrid_service=hybrid_retrieval,
            settings=self._settings,
        )
        self._llm = llm_service
        self._context = context_manager or ContextBudgetManager()
        self._verifier = verifier or AnswerVerificationService(db)
        self._chats = ChatRepository(db)

    def answer_question(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        question: str,
        document_ids: list[uuid.UUID] | None = None,
        top_k: int | None = None,
        max_output_tokens: int | None = None,
        allow_general_knowledge: bool | None = None,
        chat_id: uuid.UUID | None = None,
        persist_to_chat: bool = False,
        conversation_context: str | None = None,
        retrieval_query_override: str | None = None,
    ) -> RAGAnswerResponse:
        """Execute the full Phase 8 grounded RAG pipeline."""
        use_general_knowledge = (
            self._settings.RAG_ALLOW_GENERAL_KNOWLEDGE_DEFAULT
            if allow_general_knowledge is None
            else allow_general_knowledge
        )

        # Validate target chat upfront if chat_id was explicitly provided
        target_chat = None
        if chat_id is not None:
            target_chat = self._chats.get_by_id_workspace_user(
                chat_id=chat_id,
                workspace_id=workspace_id,
                user_id=user_id,
            )
            if target_chat is None:
                raise ResourceNotFoundError("Chat not found in this workspace.")

        # 1. Execute Stage 10.4 cross-modal retrieval (reuses Phase 7 hybrid retrieval)
        retrieval_query = (
            retrieval_query_override.strip()
            if retrieval_query_override and retrieval_query_override.strip()
            else question
        )
        retrieval_resp = self._cross_modal.retrieve(
            user_id=user_id,
            workspace_id=workspace_id,
            query=retrieval_query,
            document_ids=document_ids,
            top_k=top_k,
            conversation_context=conversation_context,
        )

        retrieval_meta = {
            "top_k": retrieval_resp.top_k,
            "total_retrieved": retrieval_resp.total_results,
            "rrf_k": self._settings.RRF_K,
            "is_partial": retrieval_resp.is_partial,
            "cross_modal": {
                "operation": retrieval_resp.plan.operation.value,
                "is_multi_source": retrieval_resp.plan.is_multi_source,
                "requested_sources": retrieval_resp.requested_sources,
                "covered_sources": retrieval_resp.covered_sources,
                "missing_sources": retrieval_resp.missing_sources,
                "failed_sources": retrieval_resp.failed_sources,
            },
        }

        # 2. Short-circuit without calling Gemini if retrieval returned 0 chunks
        if not retrieval_resp.results:
            insufficient_msg = (
                "The available uploaded documents do not contain relevant information "
                "to answer this question."
            )
            return self._finalize_response(
                user_id=user_id,
                workspace_id=workspace_id,
                question=retrieval_resp.query,
                answer=insufficient_msg,
                answer_status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                citations=[],
                claim_verification=[],
                retrieval_metadata=retrieval_meta,
                model_metadata={"skipped_generation": True, "reason": "no_retrieved_chunks"},
                warnings=list(retrieval_resp.warnings),
                target_chat=target_chat,
                persist_to_chat=persist_to_chat or (chat_id is not None),
            )

        # 3. Context budgeting & deterministic evidence selection
        gen_cfg = self._llm.default_config(max_output_tokens=max_output_tokens)
        prepared = self._context.prepare(
            system_instruction=GROUNDED_SYSTEM_INSTRUCTION,
            question=retrieval_resp.query,
            retrieved_items=retrieval_resp.results,
            max_context_tokens=gen_cfg.max_context_tokens,
            reserved_output_tokens=gen_cfg.max_output_tokens,
        )
        if not prepared.supplied_evidence:
            insufficient_msg = (
                "Retrieved chunks exceeded the configured context token budget; "
                "no evidence could be supplied for generation."
            )
            return self._finalize_response(
                user_id=user_id,
                workspace_id=workspace_id,
                question=retrieval_resp.query,
                answer=insufficient_msg,
                answer_status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                citations=[],
                claim_verification=[],
                retrieval_metadata=retrieval_meta,
                model_metadata={"skipped_generation": True, "reason": "context_budget_exceeded"},
                warnings=list(retrieval_resp.warnings),
                target_chat=target_chat,
                persist_to_chat=persist_to_chat or (chat_id is not None),
            )

        # 4. Build prompt & invoke Gemini LLM generation service
        cross_modal_lines: list[str] = []
        if retrieval_resp.plan.is_multi_source:
            cross_modal_lines.append(
                f"Operation: {retrieval_resp.plan.operation.value}. "
                "Synthesize across all covered sources and cite each contributing "
                "source explicitly."
            )
            if retrieval_resp.covered_sources:
                cross_modal_lines.append(
                    f"Covered sources: {', '.join(retrieval_resp.covered_sources)}."
                )
            if retrieval_resp.missing_sources:
                cross_modal_lines.append(
                    "Missing sources (no evidence retrieved; do NOT fabricate values for them): "
                    f"{', '.join(retrieval_resp.missing_sources)}."
                )
            if retrieval_resp.failed_sources:
                cross_modal_lines.append(
                    "Failed sources (retrieval error; report partial availability honestly): "
                    f"{', '.join(retrieval_resp.failed_sources)}."
                )
        user_prompt = build_grounded_user_prompt(
            question=question.strip(),
            evidence_items=prepared.supplied_evidence,
            allow_general_knowledge=use_general_knowledge,
            conversation_context=conversation_context,
            cross_modal_context="\n".join(cross_modal_lines) if cross_modal_lines else None,
        )
        llm_result = self._llm.generate(
            system_instruction=GROUNDED_SYSTEM_INSTRUCTION,
            user_prompt=user_prompt,
            config=gen_cfg,
            response_schema=StructuredLLMAnswer,
        )
        structured = _parse_structured_llm_output(llm_result.text)

        # 5. Stage 8.3 & 8.4 Citation construction and verification
        final_answer, verification = self._verifier.verify(
            user_id=user_id,
            workspace_id=workspace_id,
            structured_answer=structured,
            supplied_evidence=prepared.supplied_evidence,
            allow_general_knowledge=use_general_knowledge,
        )

        all_warnings = list(retrieval_resp.warnings) + list(verification.warnings)
        if prepared.dropped_chunk_ids:
            all_warnings.append(
                f"Dropped {len(prepared.dropped_chunk_ids)} lower-ranked chunk(s) "
                "due to token budget."
            )

        model_meta = {
            "model": llm_result.model,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "finish_reason": llm_result.finish_reason,
            "token_usage": llm_result.token_usage.model_dump(),
            "estimated_input_tokens": prepared.estimated_input_tokens,
            "supplied_evidence_ids": [e.evidence_id for e in prepared.supplied_evidence],
        }

        return self._finalize_response(
            user_id=user_id,
            workspace_id=workspace_id,
            question=retrieval_resp.query,
            answer=final_answer,
            answer_status=verification.overall_status,
            citations=verification.valid_citations,
            claim_verification=verification.claims,
            retrieval_metadata=retrieval_meta,
            model_metadata=model_meta,
            warnings=all_warnings,
            target_chat=target_chat,
            persist_to_chat=persist_to_chat or (chat_id is not None),
        )

    def _finalize_response(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        question: str,
        answer: str,
        answer_status: AnswerStatus,
        citations: list,
        claim_verification: list,
        retrieval_metadata: dict,
        model_metadata: dict,
        warnings: list[str],
        target_chat,
        persist_to_chat: bool,
    ) -> RAGAnswerResponse:
        persisted_chat_id: uuid.UUID | None = None
        persisted_msg_id: uuid.UUID | None = None

        if persist_to_chat:
            if target_chat is None:
                target_chat = self._chats.create_chat(
                    workspace_id=workspace_id,
                    user_id=user_id,
                    title=question[:120],
                )
            self._chats.add_message(
                chat_id=target_chat.id,
                user_id=user_id,
                role="user",
                content=question,
            )
            assistant_msg = self._chats.add_message(
                chat_id=target_chat.id,
                user_id=user_id,
                role="assistant",
                content=answer,
                message_metadata={
                    "answer_status": answer_status.value,
                    "citations": [c.model_dump(mode="json") for c in citations],
                    "claim_verification": [
                        cv.model_dump(mode="json") for cv in claim_verification
                    ],
                    "retrieval_metadata": retrieval_metadata,
                    "model_metadata": model_metadata,
                },
            )
            self._db.commit()
            persisted_chat_id = target_chat.id
            persisted_msg_id = assistant_msg.id

        logger.info(
            "RAG pipeline completed workspace_id=%s user_id=%s status=%s citations=%d",
            workspace_id,
            user_id,
            answer_status.value,
            len(citations),
        )

        return RAGAnswerResponse(
            workspace_id=workspace_id,
            question=question,
            answer=answer,
            answer_status=answer_status,
            citations=citations,
            claim_verification=claim_verification,
            verification_status=answer_status,
            retrieval_metadata=retrieval_metadata,
            model_metadata=model_metadata,
            warnings=warnings,
            chat_id=persisted_chat_id,
            message_id=persisted_msg_id,
        )
