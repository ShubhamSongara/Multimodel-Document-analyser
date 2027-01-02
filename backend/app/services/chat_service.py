"""Phase 9 Stage 9.1 & 9.3 conversational chat service."""

import uuid

from sqlalchemy.orm import Session

from app.analytics.exceptions import AnalyticsExecutionError, AnalyticsValidationError
from app.analytics.schemas import QueryRouteType
from app.analytics.service import AnalyticalService
from app.core.config import Settings, get_settings
from app.core.exceptions import ResourceNotFoundError, RetrievalValidationError
from app.core.logging import get_logger
from app.generation.pipeline import RAGAnswerPipeline
from app.generation.schemas import AnswerStatus, CitationItem, ClaimVerificationItem
from app.models.chat import Chat
from app.models.message import Message
from app.repositories.chat_repository import ChatRepository
from app.repositories.document_repository import DocumentRepository
from app.repositories.workspace_repository import WorkspaceRepository
from app.schemas.chat import (
    ChatListResponse,
    ChatResponse,
    MessageListResponse,
    MessageResponse,
    SendMessageResponse,
)
from app.services.conversation_context_service import ConversationContextService

logger = get_logger(__name__)


def _dedupe_uuids(ids: list[uuid.UUID] | None) -> list[uuid.UUID] | None:
    if ids is None:
        return None
    seen: set[uuid.UUID] = set()
    out: list[uuid.UUID] = []
    for item in ids:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _chat_to_response(chat: Chat) -> ChatResponse:
    selected_uuids: list[uuid.UUID] | None = None
    if chat.selected_document_ids is not None:
        selected_uuids = [uuid.UUID(str(x)) for x in chat.selected_document_ids]
    return ChatResponse(
        id=chat.id,
        workspace_id=chat.workspace_id,
        user_id=chat.user_id,
        title=chat.title,
        summary=chat.summary,
        selected_document_ids=selected_uuids,
        created_at=chat.created_at,
        updated_at=chat.updated_at,
    )


def _message_to_response(msg: Message) -> MessageResponse:
    meta = dict(msg.message_metadata or {})
    raw_cits = meta.get("citations") or []
    raw_claims = meta.get("claim_verification") or []
    raw_doc_ids = meta.get("document_ids")
    raw_status = meta.get("answer_status")
    return MessageResponse(
        id=msg.id,
        chat_id=msg.chat_id,
        role=msg.role,
        content=msg.content,
        sequence=meta.get("sequence"),
        answer_status=AnswerStatus(raw_status) if raw_status else None,
        citations=[CitationItem.model_validate(c) for c in raw_cits],
        claim_verification=[ClaimVerificationItem.model_validate(cv) for cv in raw_claims],
        document_ids=[uuid.UUID(str(d)) for d in raw_doc_ids] if raw_doc_ids else None,
        warnings=list(meta.get("warnings") or []),
        metadata={
            k: v
            for k, v in meta.items()
            if k
            not in {
                "citations",
                "claim_verification",
                "answer_status",
                "document_ids",
                "warnings",
                "sequence",
            }
        },
        created_at=msg.created_at,
    )


class ChatService:
    """Manages workspace conversations, multi-turn context, and RAG message turns."""

    def __init__(
        self,
        db: Session,
        *,
        rag_pipeline: RAGAnswerPipeline | None = None,
        context_service: ConversationContextService | None = None,
        analytical_service: AnalyticalService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._chats = ChatRepository(db)
        self._workspaces = WorkspaceRepository(db)
        self._documents = DocumentRepository(db)
        self._rag = rag_pipeline
        self._context = context_service
        self._analytics = analytical_service

    def _validate_workspace_and_docs(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        document_ids: list[uuid.UUID] | None,
    ) -> list[uuid.UUID] | None:
        ws = self._workspaces.get_by_id_and_user(workspace_id=workspace_id, user_id=user_id)
        if ws is None:
            raise ResourceNotFoundError("Workspace not found.")

        deduped = _dedupe_uuids(document_ids)
        if deduped:
            for did in deduped:
                doc = self._documents.get_by_id_and_user(document_id=did, user_id=user_id)
                if doc is None or doc.workspace_id != ws.id:
                    raise ResourceNotFoundError("One or more requested documents were not found.")
        return deduped

    def create_chat(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        title: str | None = None,
        document_ids: list[uuid.UUID] | None = None,
    ) -> ChatResponse:
        """Create a new isolated conversation inside an owned workspace."""
        validated_docs = self._validate_workspace_and_docs(
            user_id=user_id,
            workspace_id=workspace_id,
            document_ids=document_ids,
        )
        chat = self._chats.create_chat(
            workspace_id=workspace_id,
            user_id=user_id,
            title=title,
            selected_document_ids=[str(d) for d in validated_docs]
            if validated_docs is not None
            else None,
        )
        self._db.commit()
        self._db.refresh(chat)
        return _chat_to_response(chat)

    def list_chats(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> ChatListResponse:
        """List owned chats, optionally scoped to an owned workspace."""
        if workspace_id is not None:
            ws = self._workspaces.get_by_id_and_user(workspace_id=workspace_id, user_id=user_id)
            if ws is None:
                raise ResourceNotFoundError("Workspace not found.")
        chats, total = self._chats.list_chats(
            user_id=user_id,
            workspace_id=workspace_id,
            limit=limit,
            offset=offset,
        )
        return ChatListResponse(
            items=[_chat_to_response(c) for c in chats],
            total=total,
            limit=limit,
            offset=offset,
        )

    def get_chat(self, *, user_id: uuid.UUID, chat_id: uuid.UUID) -> ChatResponse:
        """Retrieve an owned chat by ID."""
        chat = self._chats.get_by_id_and_user(chat_id=chat_id, user_id=user_id)
        if chat is None:
            raise ResourceNotFoundError("Chat not found.")
        return _chat_to_response(chat)

    def update_chat(
        self,
        *,
        user_id: uuid.UUID,
        chat_id: uuid.UUID,
        title: str | None = None,
        document_ids: list[uuid.UUID] | None = None,
        update_documents: bool = False,
    ) -> ChatResponse:
        """Update an owned chat's title or selected document scope."""
        chat = self._chats.get_by_id_and_user(chat_id=chat_id, user_id=user_id)
        if chat is None:
            raise ResourceNotFoundError("Chat not found.")

        validated_docs = None
        if update_documents:
            validated_docs = self._validate_workspace_and_docs(
                user_id=user_id,
                workspace_id=chat.workspace_id,
                document_ids=document_ids,
            )

        self._chats.touch_chat(
            chat,
            title=title,
            selected_document_ids=[str(d) for d in validated_docs]
            if validated_docs is not None
            else None,
            update_selected_docs=update_documents,
        )
        self._db.commit()
        self._db.refresh(chat)
        return _chat_to_response(chat)

    def delete_chat(self, *, user_id: uuid.UUID, chat_id: uuid.UUID) -> None:
        """Delete an owned chat and its messages without affecting documents or vectors."""
        chat = self._chats.get_by_id_and_user(chat_id=chat_id, user_id=user_id)
        if chat is None:
            raise ResourceNotFoundError("Chat not found.")
        self._chats.delete_chat(chat)
        self._db.commit()
        logger.info("Deleted chat id=%s user_id=%s", chat_id, user_id)

    def list_messages(
        self,
        *,
        user_id: uuid.UUID,
        chat_id: uuid.UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> MessageListResponse:
        """Return paginated chronological messages for an owned chat."""
        chat = self._chats.get_by_id_and_user(chat_id=chat_id, user_id=user_id)
        if chat is None:
            raise ResourceNotFoundError("Chat not found.")
        msgs, total = self._chats.list_messages(
            chat_id=chat.id,
            user_id=user_id,
            limit=limit,
            offset=offset,
        )
        return MessageListResponse(
            chat_id=chat.id,
            items=[_message_to_response(m) for m in msgs],
            total=total,
            limit=limit,
            offset=offset,
        )

    def send_message(
        self,
        *,
        user_id: uuid.UUID,
        chat_id: uuid.UUID,
        content: str,
        document_ids: list[uuid.UUID] | None = None,
        top_k: int | None = None,
        allow_general_knowledge: bool | None = None,
    ) -> SendMessageResponse:
        """Persist user turn, run bounded multi-turn RAG pipeline, and persist assistant turn."""
        if self._rag is None or self._context is None:
            raise RuntimeError("ChatService requires rag_pipeline and context_service.")

        cleaned = content.strip()
        if not cleaned:
            raise RetrievalValidationError("Message content must not be empty.")

        chat = self._chats.get_by_id_and_user(chat_id=chat_id, user_id=user_id)
        if chat is None:
            raise ResourceNotFoundError("Chat not found.")

        # Resolve effective document scope: explicit override > stored selection > workspace all
        if document_ids is not None:
            effective_docs = self._validate_workspace_and_docs(
                user_id=user_id,
                workspace_id=chat.workspace_id,
                document_ids=document_ids,
            )
            self._chats.touch_chat(
                chat,
                selected_document_ids=[str(d) for d in effective_docs]
                if effective_docs is not None
                else None,
                update_selected_docs=True,
            )
        else:
            stored = (
                [uuid.UUID(str(d)) for d in chat.selected_document_ids]
                if chat.selected_document_ids
                else None
            )
            effective_docs = self._validate_workspace_and_docs(
                user_id=user_id,
                workspace_id=chat.workspace_id,
                document_ids=stored,
            )

        # Persist user message immediately so it is never lost and DB lock is released before LLM
        next_seq = self._chats.count_messages(chat_id=chat.id, user_id=user_id) + 1
        user_msg = self._chats.add_message(
            chat_id=chat.id,
            user_id=user_id,
            role="user",
            content=cleaned,
            message_metadata={
                "sequence": next_seq,
                "document_ids": [str(d) for d in effective_docs] if effective_docs else None,
            },
        )
        if not chat.title:
            self._chats.touch_chat(chat, title=cleaned[:120])
        else:
            self._chats.touch_chat(chat)
        self._db.commit()
        self._db.refresh(user_msg)
        self._db.refresh(chat)

        # Build bounded multi-turn context (excluding the just-persisted user message)
        ctx = self._context.build_context(
            chat=chat,
            current_question=cleaned,
            exclude_message_id=user_msg.id,
        )

        # Phase 11: Classify & route between DOCUMENT_QUERY, DATA_ANALYSIS_QUERY, MIXED, AMBIGUOUS
        route = QueryRouteType.DOCUMENT_QUERY
        analytics_meta: dict | None = None
        chart_spec_meta: dict | None = None
        analytics_answer_block: str | None = None
        analytics_warnings: list[str] = []

        if self._analytics is not None:
            classification = self._analytics.classify_query(
                user_id=user_id,
                workspace_id=chat.workspace_id,
                question=cleaned,
                document_ids=effective_docs,
            )
            route = classification.route

            if route == QueryRouteType.AMBIGUOUS_QUERY:
                clarification = (
                    classification.clarification_prompt
                    or "Please specify which spreadsheet or sheet you want to analyze."
                )
                assistant_msg = self._chats.add_message(
                    chat_id=chat.id,
                    user_id=user_id,
                    role="assistant",
                    content=clarification,
                    message_metadata={
                        "sequence": next_seq + 1,
                        "answer_status": AnswerStatus.INSUFFICIENT_EVIDENCE.value,
                        "citations": [],
                        "claim_verification": [],
                        "document_ids": [str(d) for d in effective_docs]
                        if effective_docs
                        else None,
                        "warnings": [clarification],
                        "analytics_route": route.value,
                        "context_turns_used": ctx.recent_message_count,
                        "context_summary_used": ctx.used_summary,
                    },
                )
                self._chats.touch_chat(chat)
                self._db.commit()
                self._db.refresh(assistant_msg)
                self._db.refresh(chat)
                return SendMessageResponse(
                    chat=_chat_to_response(chat),
                    user_message=_message_to_response(user_msg),
                    assistant_message=_message_to_response(assistant_msg),
                )

            if route in {QueryRouteType.DATA_ANALYSIS_QUERY, QueryRouteType.MIXED_QUERY}:
                target_doc = (
                    classification.target_document_ids[0]
                    if classification.target_document_ids
                    else None
                )
                try:
                    ana_resp = self._analytics.run_query(
                        user_id=user_id,
                        workspace_id=chat.workspace_id,
                        question=cleaned,
                        document_id=target_doc,
                        sheet_name=classification.target_sheet_name,
                        include_chart=True,
                    )
                    if ana_resp.result is not None:
                        res = ana_resp.result
                        analytics_answer_block = res.answer_text
                        analytics_meta = {
                            "route": route.value,
                            "document_id": str(res.document_id),
                            "file_name": res.file_name,
                            "sheet_name": res.sheet_name,
                            "columns": res.columns,
                            "rows": res.rows,
                            "total_output_rows": res.total_output_rows,
                            "truncated": res.truncated,
                            "explanation": res.explanation.model_dump(mode="json"),
                            "source_references": res.source_references.model_dump(mode="json"),
                        }
                        if res.chart_spec is not None:
                            chart_spec_meta = res.chart_spec.model_dump(mode="json")
                    analytics_warnings.extend(ana_resp.warnings)
                except (AnalyticsValidationError, AnalyticsExecutionError) as exc:
                    analytics_warnings.append(f"Analytical execution note: {exc.message}")
                    if route == QueryRouteType.DATA_ANALYSIS_QUERY:
                        assistant_msg = self._chats.add_message(
                            chat_id=chat.id,
                            user_id=user_id,
                            role="assistant",
                            content=exc.message,
                            message_metadata={
                                "sequence": next_seq + 1,
                                "answer_status": AnswerStatus.INSUFFICIENT_EVIDENCE.value,
                                "citations": [],
                                "claim_verification": [],
                                "document_ids": [str(d) for d in effective_docs]
                                if effective_docs
                                else None,
                                "warnings": analytics_warnings,
                                "analytics_route": route.value,
                                "context_turns_used": ctx.recent_message_count,
                                "context_summary_used": ctx.used_summary,
                            },
                        )
                        self._chats.touch_chat(chat)
                        self._db.commit()
                        self._db.refresh(assistant_msg)
                        self._db.refresh(chat)
                        return SendMessageResponse(
                            chat=_chat_to_response(chat),
                            user_message=_message_to_response(user_msg),
                            assistant_message=_message_to_response(assistant_msg),
                        )

        if route == QueryRouteType.DATA_ANALYSIS_QUERY and analytics_answer_block is not None:
            msg_meta: dict = {
                "sequence": next_seq + 1,
                "answer_status": AnswerStatus.SUPPORTED.value,
                "citations": [],
                "claim_verification": [],
                "document_ids": [str(d) for d in effective_docs] if effective_docs else None,
                "warnings": analytics_warnings,
                "analytics_route": route.value,
                "analytics": analytics_meta,
                "context_turns_used": ctx.recent_message_count,
                "context_summary_used": ctx.used_summary,
            }
            if chart_spec_meta is not None:
                msg_meta["chart_spec"] = chart_spec_meta
            assistant_msg = self._chats.add_message(
                chat_id=chat.id,
                user_id=user_id,
                role="assistant",
                content=analytics_answer_block,
                message_metadata=msg_meta,
            )
            self._chats.touch_chat(chat)
            self._db.commit()
            self._db.refresh(assistant_msg)
            self._db.refresh(chat)
            return SendMessageResponse(
                chat=_chat_to_response(chat),
                user_message=_message_to_response(user_msg),
                assistant_message=_message_to_response(assistant_msg),
            )

        # Execute Phase 7 + Phase 8 RAG pipeline (for DOCUMENT_QUERY and MIXED_QUERY)
        rag_resp = self._rag.answer_question(
            user_id=user_id,
            workspace_id=chat.workspace_id,
            question=cleaned,
            document_ids=effective_docs,
            top_k=top_k,
            allow_general_knowledge=allow_general_knowledge,
            persist_to_chat=False,
            conversation_context=ctx.formatted_history,
            retrieval_query_override=ctx.retrieval_query,
        )

        final_content = rag_resp.answer
        if route == QueryRouteType.MIXED_QUERY and analytics_answer_block:
            final_content = f"{analytics_answer_block}\n\nDocument Evidence:\n{rag_resp.answer}"

        rag_meta: dict = {
            "sequence": next_seq + 1,
            "answer_status": rag_resp.answer_status.value,
            "citations": [c.model_dump(mode="json") for c in rag_resp.citations],
            "claim_verification": [
                cv.model_dump(mode="json") for cv in rag_resp.claim_verification
            ],
            "document_ids": [str(d) for d in effective_docs] if effective_docs else None,
            "warnings": list(dict.fromkeys([*rag_resp.warnings, *analytics_warnings])),
            "retrieval_metadata": rag_resp.retrieval_metadata,
            "model_metadata": rag_resp.model_metadata,
            "analytics_route": route.value,
            "context_turns_used": ctx.recent_message_count,
            "context_summary_used": ctx.used_summary,
        }
        if analytics_meta is not None:
            rag_meta["analytics"] = analytics_meta
        if chart_spec_meta is not None:
            rag_meta["chart_spec"] = chart_spec_meta

        assistant_msg = self._chats.add_message(
            chat_id=chat.id,
            user_id=user_id,
            role="assistant",
            content=final_content,
            message_metadata=rag_meta,
        )
        self._chats.touch_chat(chat)
        self._context.maybe_update_summary(chat=chat)
        self._db.commit()
        self._db.refresh(assistant_msg)
        self._db.refresh(chat)

        return SendMessageResponse(
            chat=_chat_to_response(chat),
            user_message=_message_to_response(user_msg),
            assistant_message=_message_to_response(assistant_msg),
        )
