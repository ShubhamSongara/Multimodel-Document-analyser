"""Phase 9 Stage 9.3 bounded multi-turn conversation context management."""

from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.chunking.tokenizer import EstimatedTokenCounter, TokenCounter
from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.generation.llm_service import GeminiGenerationService
from app.generation.schemas import LLMGenerationConfig
from app.models.chat import Chat
from app.models.message import Message
from app.repositories.chat_repository import ChatRepository

logger = get_logger(__name__)

_SUMMARY_SYSTEM_INSTRUCTION = (
    "You summarize prior conversation turns concisely so follow-up questions can be "
    "understood. Preserve key entities, topics, and questions asked. Do not invent facts."
)

_CONTEXTUALIZE_SYSTEM_INSTRUCTION = (
    "Rewrite the user's follow-up question into a standalone search query using the "
    "conversation context so document retrieval can find relevant passages. "
    "Preserve all exact identifiers, numbers, and technical terms. "
    "Return ONLY the rewritten search query text, nothing else."
)


@dataclass(frozen=True, slots=True)
class PreparedConversationContext:
    """Bounded conversation context and retrieval query for a multi-turn turn."""

    formatted_history: str | None
    retrieval_query: str
    recent_message_count: int
    used_summary: bool


class ConversationContextService:
    """Builds bounded conversation context and maintains rolling summaries."""

    def __init__(
        self,
        db: Session,
        *,
        llm_service: GeminiGenerationService | None = None,
        token_counter: TokenCounter | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._chats = ChatRepository(db)
        self._llm = llm_service
        self._counter = token_counter or EstimatedTokenCounter()

    def build_context(
        self,
        *,
        chat: Chat,
        current_question: str,
        exclude_message_id=None,
    ) -> PreparedConversationContext:
        """Load bounded recent turns + summary within CHAT_HISTORY_TOKEN_BUDGET."""
        recent_limit = self._settings.CHAT_RECENT_MESSAGES_LIMIT
        fetch_limit = recent_limit + (1 if exclude_message_id is not None else 0)
        recent = self._chats.list_recent_messages(
            chat_id=chat.id,
            user_id=chat.user_id,
            limit=fetch_limit,
        )
        if exclude_message_id is not None:
            recent = [m for m in recent if m.id != exclude_message_id]
        recent = recent[-recent_limit:]

        budget = self._settings.CHAT_HISTORY_TOKEN_BUDGET
        parts: list[str] = []
        used_tokens = 0
        used_summary = False

        if chat.summary and chat.summary.strip():
            summary_block = f"Earlier conversation summary: {chat.summary.strip()}"
            summary_tokens = self._counter.count_tokens(summary_block)
            if summary_tokens <= budget // 2:
                parts.append(summary_block)
                used_tokens += summary_tokens
                used_summary = True

        selected_turns: list[str] = []
        for msg in reversed(recent):
            role_label = "User" if msg.role == "user" else "Assistant"
            line = f"{role_label}: {msg.content.strip()}"
            t_count = self._counter.count_tokens(line)
            if used_tokens + t_count > budget:
                break
            selected_turns.append(line)
            used_tokens += t_count

        selected_turns.reverse()
        parts.extend(selected_turns)

        formatted_history = "\n".join(parts) if parts else None
        retrieval_query = self._contextualize_retrieval_query(
            current_question=current_question,
            formatted_history=formatted_history,
        )

        return PreparedConversationContext(
            formatted_history=formatted_history,
            retrieval_query=retrieval_query,
            recent_message_count=len(selected_turns),
            used_summary=used_summary,
        )

    def _contextualize_retrieval_query(
        self,
        *,
        current_question: str,
        formatted_history: str | None,
    ) -> str:
        """Build a self-contained retrieval query for follow-up questions."""
        cleaned = current_question.strip()
        if not formatted_history:
            return cleaned

        # Heuristic: if question is short or contains follow-up pronouns/references,
        # enrich retrieval using LLM contextualizer when available, or deterministic fallback.
        lowered = cleaned.lower()
        looks_like_followup = len(cleaned.split()) <= 10 or any(
            marker in lowered
            for marker in (
                "it",
                "this",
                "that",
                "they",
                "them",
                "those",
                "these",
                "previous",
                "second",
                "first",
                "more detail",
                "elaborate",
                "compare",
                "which document",
            )
        )
        if not looks_like_followup:
            return cleaned

        if self._llm is not None:
            try:
                cfg = self._llm.default_config(max_output_tokens=128)
                res = self._llm.generate(
                    system_instruction=_CONTEXTUALIZE_SYSTEM_INSTRUCTION,
                    user_prompt=(
                        f"CONVERSATION:\n{formatted_history}\n\nFOLLOW_UP_QUESTION:\n{cleaned}"
                    ),
                    config=LLMGenerationConfig(
                        model_name=cfg.model_name,
                        temperature=0.0,
                        max_output_tokens=128,
                        max_context_tokens=cfg.max_context_tokens,
                        timeout_seconds=cfg.timeout_seconds,
                        max_retries=1,
                        retry_base_seconds=cfg.retry_base_seconds,
                    ),
                )
                rewritten = res.text.strip()
                if rewritten and len(rewritten) <= self._settings.RETRIEVAL_MAX_QUERY_LENGTH:
                    return rewritten
            except Exception as exc:
                logger.warning(
                    "Follow-up query contextualization failed (%s); falling back.",
                    exc.__class__.__name__,
                )

        # Deterministic fallback: combine recent user context + current follow-up
        last_user_lines = [
            line.removeprefix("User:").strip()
            for line in formatted_history.splitlines()
            if line.startswith("User:")
        ]
        if last_user_lines:
            combined = f"{last_user_lines[-1]} {cleaned}".strip()
            return combined[: self._settings.RETRIEVAL_MAX_QUERY_LENGTH]
        return cleaned

    def maybe_update_summary(self, *, chat: Chat) -> str | None:
        """Update rolling summary when message count exceeds CHAT_SUMMARY_TRIGGER_MESSAGES.

        Failures never raise or corrupt the persisted conversation.
        """
        if self._llm is None:
            return None

        all_messages, total = self._chats.list_messages(
            chat_id=chat.id,
            user_id=chat.user_id,
            limit=200,
            offset=0,
        )
        recent_limit = self._settings.CHAT_RECENT_MESSAGES_LIMIT
        if (
            total <= self._settings.CHAT_SUMMARY_TRIGGER_MESSAGES
            or len(all_messages) <= recent_limit
        ):
            return None

        older_messages: list[Message] = all_messages[:-recent_limit]
        transcript = "\n".join(
            f"{'User' if m.role == 'user' else 'Assistant'}: {m.content.strip()}"
            for m in older_messages[-20:]
        )
        try:
            cfg = self._llm.default_config(max_output_tokens=256)
            res = self._llm.generate(
                system_instruction=_SUMMARY_SYSTEM_INSTRUCTION,
                user_prompt=(
                    f"Existing summary: {chat.summary or 'None'}\n\n"
                    f"Older turns:\n{transcript}\n\n"
                    "Provide an updated concise summary."
                ),
                config=LLMGenerationConfig(
                    model_name=cfg.model_name,
                    temperature=0.0,
                    max_output_tokens=256,
                    max_context_tokens=cfg.max_context_tokens,
                    timeout_seconds=cfg.timeout_seconds,
                    max_retries=1,
                    retry_base_seconds=cfg.retry_base_seconds,
                ),
            )
            new_summary = res.text.strip()
            if new_summary:
                self._chats.touch_chat(chat, summary=new_summary)
                return new_summary
        except Exception as exc:
            logger.warning(
                "Chat summary update skipped for chat_id=%s (%s).",
                chat.id,
                exc.__class__.__name__,
            )
        return None
