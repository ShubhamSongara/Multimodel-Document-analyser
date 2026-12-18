"""Integration tests for Phase 2.1 SQLAlchemy models, ownership constraints, and cascades."""

import uuid
from collections.abc import Generator
from pathlib import Path

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, configure_mappers, sessionmaker

from app.core.security import hash_password
from app.database.base import Base
from app.models import Chat, Document, DocumentChunk, Message, User, Workspace


@pytest.fixture
def db_session(tmp_path: Path) -> Generator[Session]:
    """Create an isolated SQLite database with foreign keys enabled."""
    db_file = tmp_path / "models_phase2_1.db"
    engine = create_engine(f"sqlite:///{db_file.as_posix()}")

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fk(dbapi_connection: object, _connection_record: object) -> None:
        cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _create_user(db: Session, email: str, full_name: str = "Test User") -> User:
    user = User(
        full_name=full_name,
        email=email,
        hashed_password=hash_password("StrongPass123!"),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def test_models_import_and_mappers_configure() -> None:
    """All six Phase 2.1 models should configure cleanly without circular imports."""
    configure_mappers()
    assert {User, Workspace, Document, Chat, Message, DocumentChunk}


def test_user_multiple_workspaces_and_relationships(db_session: Session) -> None:
    """A user can own multiple workspaces, and relationships resolve in both directions."""
    user = _create_user(db_session, "owner@example.com")

    ws1 = Workspace(user_id=user.id, name="Research Papers", description="PDF collection")
    ws2 = Workspace(user_id=user.id, name="Financial Reports")
    db_session.add_all([ws1, ws2])
    db_session.commit()

    db_session.refresh(user)
    assert isinstance(ws1.id, uuid.UUID)
    assert len(user.workspaces) == 2
    assert {w.name for w in user.workspaces} == {"Research Papers", "Financial Reports"}
    assert ws1.user.id == user.id


def test_workspace_rejects_nonexistent_user(db_session: Session) -> None:
    """Workspace must reference a valid existing user."""
    ws = Workspace(user_id=uuid.uuid4(), name="Orphan Workspace")
    db_session.add(ws)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_document_chat_message_chunk_relationships_and_constraints(db_session: Session) -> None:
    """Valid ownership hierarchy, unique chunk index, and role constraints work."""
    user = _create_user(db_session, "hierarchy@example.com")
    ws = Workspace(user_id=user.id, name="Main Workspace")
    db_session.add(ws)
    db_session.commit()

    doc = Document(
        workspace_id=ws.id,
        user_id=user.id,
        original_filename="report.pdf",
        file_extension="pdf",
        mime_type="application/pdf",
        file_size_bytes=1024,
        status="UPLOADED",
    )
    chat = Chat(workspace_id=ws.id, user_id=user.id, title="Q&A Session")
    db_session.add_all([doc, chat])
    db_session.commit()

    msg = Message(
        chat_id=chat.id,
        user_id=user.id,
        role="user",
        content="Summarize report.pdf",
        message_metadata={"source": "ui"},
    )
    chunk0 = DocumentChunk(
        document_id=doc.id,
        workspace_id=ws.id,
        user_id=user.id,
        chunk_index=0,
        content="First chunk content",
        page_number=1,
        token_count=4,
    )
    db_session.add_all([msg, chunk0])
    db_session.commit()

    db_session.refresh(ws)
    assert len(ws.documents) == 1
    assert len(ws.chats) == 1
    assert len(doc.chunks) == 1
    assert len(chat.messages) == 1

    # Duplicate (document_id, chunk_index) rejected
    dup_chunk = DocumentChunk(
        document_id=doc.id,
        workspace_id=ws.id,
        user_id=user.id,
        chunk_index=0,
        content="Duplicate index",
    )
    db_session.add(dup_chunk)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Invalid message role rejected
    bad_msg = Message(
        chat_id=chat.id,
        user_id=user.id,
        role="moderator",
        content="Invalid role",
    )
    db_session.add(bad_msg)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_cross_owner_composite_foreign_keys_rejected(db_session: Session) -> None:
    """Documents, chats, messages, and chunks cannot reference another user's parent."""
    user_a = _create_user(db_session, "user_a@example.com")
    user_b = _create_user(db_session, "user_b@example.com")

    ws_a = Workspace(user_id=user_a.id, name="User A Workspace")
    db_session.add(ws_a)
    db_session.commit()

    # User B cannot create a Document in User A's workspace
    bad_doc = Document(
        workspace_id=ws_a.id,
        user_id=user_b.id,
        original_filename="hijack.pdf",
        file_extension="pdf",
        mime_type="application/pdf",
        file_size_bytes=512,
    )
    db_session.add(bad_doc)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # User B cannot create a Chat in User A's workspace
    bad_chat = Chat(workspace_id=ws_a.id, user_id=user_b.id, title="Hijack Chat")
    db_session.add(bad_chat)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Create valid doc and chat for User A, then test cross-owner Message & DocumentChunk
    doc_a = Document(
        workspace_id=ws_a.id,
        user_id=user_a.id,
        original_filename="valid.pdf",
        file_extension="pdf",
        mime_type="application/pdf",
        file_size_bytes=256,
    )
    chat_a = Chat(workspace_id=ws_a.id, user_id=user_a.id, title="Valid Chat")
    db_session.add_all([doc_a, chat_a])
    db_session.commit()

    bad_msg = Message(chat_id=chat_a.id, user_id=user_b.id, role="user", content="Cross owner")
    db_session.add(bad_msg)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    bad_chunk = DocumentChunk(
        document_id=doc_a.id,
        workspace_id=ws_a.id,
        user_id=user_b.id,
        chunk_index=0,
        content="Cross owner chunk",
    )
    db_session.add(bad_chunk)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_cascade_deletes_workspace_document_and_chat(db_session: Session) -> None:
    """Deleting a workspace cascades to documents, chunks, chats, and messages."""
    user = _create_user(db_session, "cascade@example.com")
    ws = Workspace(user_id=user.id, name="Cascade Workspace")
    db_session.add(ws)
    db_session.commit()

    doc = Document(
        workspace_id=ws.id,
        user_id=user.id,
        original_filename="notes.txt",
        file_extension="txt",
        mime_type="text/plain",
        file_size_bytes=128,
    )
    chat = Chat(workspace_id=ws.id, user_id=user.id, title="Cascade Chat")
    db_session.add_all([doc, chat])
    db_session.commit()

    chunk = DocumentChunk(
        document_id=doc.id,
        workspace_id=ws.id,
        user_id=user.id,
        chunk_index=0,
        content="Chunk text",
    )
    msg = Message(chat_id=chat.id, user_id=user.id, role="user", content="Hello")
    db_session.add_all([chunk, msg])
    db_session.commit()

    db_session.delete(ws)
    db_session.commit()

    assert db_session.scalars(select(Workspace)).all() == []
    assert db_session.scalars(select(Document)).all() == []
    assert db_session.scalars(select(DocumentChunk)).all() == []
    assert db_session.scalars(select(Chat)).all() == []
    assert db_session.scalars(select(Message)).all() == []
