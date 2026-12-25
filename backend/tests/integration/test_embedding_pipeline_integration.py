"""Integration tests: Phase 4 -> 5.1 -> 5.2 -> 5.3 -> Phase 6.1 Embeddings (mocked SDK)."""

import uuid
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.chunking import ChunkMetadataGenerator, DocumentChunker
from app.cleaning import DocumentCleaner
from app.core.config import Settings
from app.core.document_status import DocumentStatus
from app.database.base import Base
from app.embeddings import EmbeddingConfig, EmbeddingStatus, GeminiEmbeddingService
from app.models import Document, User, Workspace
from app.services.document_processor_service import DocumentProcessor
from app.services.storage_service import StorageService


@pytest.fixture
def embedding_env(
    tmp_path: Path,
) -> Generator[tuple[Session, Settings, User, Workspace]]:
    """Isolated SQLite DB session and temporary storage root."""
    db_file = tmp_path / "embedding_e2e.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    session_local = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    settings = Settings(
        DATABASE_URL="postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
        JWT_SECRET_KEY="test-only-jwt-secret-key-at-least-32-chars",
        STORAGE_ROOT=tmp_path / "storage",
        GEMINI_API_KEY="fake-integration-key",
    )

    with session_local() as db:
        user = User(
            full_name="Embed Tester",
            email="embed@example.com",
            hashed_password="hashed-password",
        )
        db.add(user)
        db.flush()

        workspace = Workspace(user_id=user.id, name="Embedding Workspace")
        db.add(workspace)
        db.commit()
        db.refresh(user)
        db.refresh(workspace)

        yield db, settings, user, workspace

    Base.metadata.drop_all(bind=engine)
    engine.dispose()


class TestPhase61EmbeddingPipelineIntegration:
    def test_embeds_phase53_document_chunks_preserving_metadata(
        self,
        embedding_env: tuple[Session, Settings, User, Workspace],
    ) -> None:
        db, settings, user, workspace = embedding_env
        storage = StorageService(settings)
        storage.documents_dir.mkdir(parents=True, exist_ok=True)
        stored_name = f"{uuid.uuid4().hex}.md"
        (storage.documents_dir / stored_name).write_text(
            "# Overview\n\nFirst section content.\n\n## Details\n\nSecond section content.",
            encoding="utf-8",
        )

        doc = Document(
            workspace_id=workspace.id,
            user_id=user.id,
            original_filename="architecture.md",
            stored_filename=stored_name,
            file_extension="md",
            mime_type="text/markdown",
            file_size_bytes=75,
            storage_path=f"documents/{stored_name}",
            checksum="sha256-test",
            status=DocumentStatus.PENDING_PROCESSING.value,
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)

        extracted = DocumentProcessor(db, settings=settings).process_document(
            document_id=doc.id, user_id=user.id
        )
        cleaned = DocumentCleaner().clean(extracted)
        chunked = DocumentChunker().chunk(cleaned)
        meta_res = ChunkMetadataGenerator().generate_for_document(chunked, document=doc)
        meta_snapshot = meta_res.model_copy(deep=True)

        class _FakeModels:
            def embed_content(self, *, model: str, contents: list[str], config: object) -> object:
                return SimpleNamespace(
                    embeddings=[
                        SimpleNamespace(values=[0.05 + i * 0.01 for _ in range(768)])
                        for i in range(len(contents))
                    ]
                )

        emb_service = GeminiEmbeddingService(
            settings,
            config=EmbeddingConfig.from_settings(settings),
            client_factory=lambda _k, _t: SimpleNamespace(models=_FakeModels()),
        )
        emb_res = emb_service.embed_document_chunks(meta_res)

        assert meta_res == meta_snapshot
        assert emb_res.document_id == doc.id
        assert emb_res.workspace_id == workspace.id
        assert emb_res.user_id == user.id
        assert emb_res.total_chunks == len(meta_res.chunks) == 2
        assert emb_res.succeeded_count == 2
        assert emb_res.failed_count == 0
        for chunk_meta, emb_item in zip(meta_res.chunks, emb_res.items, strict=True):
            assert emb_item.chunk_id == chunk_meta.chunk_id
            assert emb_item.chunk_index == chunk_meta.chunk_index
            assert emb_item.status == EmbeddingStatus.SUCCESS
            assert len(emb_item.embedding or []) == 768
