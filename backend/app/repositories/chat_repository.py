"""Repository for Chat and Message persistence scoped to workspace and owner."""

import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.security import utc_now
from app.models.chat import Chat
from app.models.message import Message


class ChatRepository:
    """Encapsulates SQLAlchemy persistence and ownership checks for Chat and Message."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def get_by_id_and_user(
        self,
        *,
        chat_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> Chat | None:
        """Return an owned Chat across any owned workspace, or None."""
        stmt = select(Chat).where(
            Chat.id == chat_id,
            Chat.user_id == user_id,
        )
        return self._db.scalar(stmt)

    def get_by_id_workspace_user(
        self,
        *,
        chat_id: uuid.UUID,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> Chat | None:
        """Return an owned Chat inside the given workspace, or None."""
        stmt = select(Chat).where(
            Chat.id == chat_id,
            Chat.workspace_id == workspace_id,
            Chat.user_id == user_id,
        )
        return self._db.scalar(stmt)

    def list_chats(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[Chat], int]:
        """Return paginated chats owned by user_id, optionally filtered by workspace_id."""
        filters = [Chat.user_id == user_id]
        if workspace_id is not None:
            filters.append(Chat.workspace_id == workspace_id)

        total = self._db.scalar(select(func.count(Chat.id)).where(*filters)) or 0
        stmt = (
            select(Chat)
            .where(*filters)
            .order_by(Chat.updated_at.desc(), Chat.id.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self._db.scalars(stmt).all()), int(total)

    def create_chat(
        self,
        *,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
        title: str | None = None,
        selected_document_ids: list[str] | None = None,
    ) -> Chat:
        """Create and flush a new workspace Chat."""
        chat = Chat(
            workspace_id=workspace_id,
            user_id=user_id,
            title=title[:255] if title else None,
            selected_document_ids=selected_document_ids,
        )
        self._db.add(chat)
        self._db.flush()
        return chat

    def delete_chat(self, chat: Chat) -> None:
        """Delete an owned Chat and its cascaded messages."""
        self._db.delete(chat)
        self._db.flush()

    def count_messages(
        self,
        *,
        chat_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> int:
        """Return total number of messages in an owned chat."""
        stmt = select(func.count(Message.id)).where(
            Message.chat_id == chat_id,
            Message.user_id == user_id,
        )
        return int(self._db.scalar(stmt) or 0)

    def list_messages(
        self,
        *,
        chat_id: uuid.UUID,
        user_id: uuid.UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[Message], int]:
        """Return paginated messages in stable chronological order."""
        filters = (Message.chat_id == chat_id, Message.user_id == user_id)
        total = self._db.scalar(select(func.count(Message.id)).where(*filters)) or 0
        stmt = (
            select(Message)
            .where(*filters)
            .order_by(Message.created_at.asc(), Message.id.asc())
            .limit(limit)
            .offset(offset)
        )
        return list(self._db.scalars(stmt).all()), int(total)

    def list_recent_messages(
        self,
        *,
        chat_id: uuid.UUID,
        user_id: uuid.UUID,
        limit: int,
    ) -> list[Message]:
        """Return the most recent `limit` messages in chronological order."""
        stmt = (
            select(Message)
            .where(Message.chat_id == chat_id, Message.user_id == user_id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(limit)
        )
        rows = list(self._db.scalars(stmt).all())
        rows.reverse()
        return rows

    def add_message(
        self,
        *,
        chat_id: uuid.UUID,
        user_id: uuid.UUID,
        role: str,
        content: str,
        message_metadata: dict[str, Any] | None = None,
    ) -> Message:
        """Append a message to an owned Chat and flush."""
        msg = Message(
            chat_id=chat_id,
            user_id=user_id,
            role=role,
            content=content,
            message_metadata=message_metadata,
        )
        self._db.add(msg)
        self._db.flush()
        return msg

    def touch_chat(
        self,
        chat: Chat,
        *,
        title: str | None = None,
        summary: str | None = None,
        selected_document_ids: list[str] | None = None,
        update_selected_docs: bool = False,
    ) -> None:
        """Update chat metadata and updated_at timestamp."""
        if title is not None:
            chat.title = title[:255]
        if summary is not None:
            chat.summary = summary
        if update_selected_docs:
            chat.selected_document_ids = selected_document_ids
        chat.updated_at = utc_now()
        self._db.flush()
