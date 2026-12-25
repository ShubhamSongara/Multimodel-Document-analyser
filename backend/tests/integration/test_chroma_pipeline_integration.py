"""Integration tests: Phase 4 -> 5.1 -> 5.2 -> 5.3 -> 6.1 -> 6.2 ChromaDB storage."""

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
from app.embeddings import EmbeddingConfig, GeminiEmbeddingService
from app.models import Document, User, Workspace
from app.services.document_processor_service import DocumentProcessor
from app.services.document_service import DocumentService
from app.services.storage_service import StorageService
from app.vector_store import (
    ChromaClientManager,
    ChromaVectorStoreService,
    build_document_in_workspace_filter,
)


@pytest.fixture
def chroma_pipeline_env(
    tmp_path: Path,
) -> Generator[tuple[Session, Settings, User, Workspace, ChromaClientManager]]:
    """Isolated SQLite DB, temp storage root, and temp persistent ChromaDB."""
    db_file = tmp_path / "chroma_e2e.db"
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
        CHROMA_PERSIST_DIRECTORY=tmp_path / "chroma",
        GEMINI_API_KEY="fake-integration-key",
    )
    manager = ChromaClientManager(settings=settings)

    with session_local() as db:
        user = User(
            full_name="Chroma Tester",
            email="chroma@example.com",
            hashed_password="hashed-password",
        )
        db.add(user)
        db.flush()

        workspace = Workspace(user_id=user.id, name="Chroma Workspace")
        db.add(workspace)
        db.commit()
        db.refresh(user)
        db.refresh(workspace)

        yield db, settings, user, workspace, manager

    manager.close()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


class TestPhase62ChromaPipelineIntegration:
    def test_end_to_end_upsert_verification_and_document_deletion_cleanup(
        self,
        chroma_pipeline_env: tuple[Session, Settings, User, Workspace, ChromaClientManager],
    ) -> None:
        db, settings, user, workspace, manager = chroma_pipeline_env
        storage = StorageService(settings)
        storage.documents_dir.mkdir(parents=True, exist_ok=True)
        stored_name = f"{uuid.uuid4().hex}.md"
        (storage.documents_dir / stored_name).write_text(
            "# Section A\n\nAlpha content.\n\n## Section B\n\nBeta content.",
            encoding="utf-8",
        )

        doc = Document(
            workspace_id=workspace.id,
            user_id=user.id,
            original_filename="guide.md",
            stored_filename=stored_name,
            file_extension="md",
            mime_type="text/markdown",
            file_size_bytes=64,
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

        class _FakeModels:
            def embed_content(self, *, model: str, contents: list[str], config: object) -> object:
                return SimpleNamespace(
                    embeddings=[
                        SimpleNamespace(values=[0.1 + i * 0.01 for _ in range(768)])
                        for i in range(len(contents))
                    ]
                )

        emb_res = GeminiEmbeddingService(
            settings,
            config=EmbeddingConfig.from_settings(settings),
            client_factory=lambda _k, _t: SimpleNamespace(models=_FakeModels()),
        ).embed_document_chunks(meta_res)

        vector_store = ChromaVectorStoreService(manager)
        upsert_res = vector_store.upsert_from_embeddings(
            metadata_result=meta_res,
            embedding_result=emb_res,
        )
        assert upsert_res.upserted_count == len(meta_res.chunks) == 2
        assert upsert_res.failed_count == 0
        assert vector_store.count() == 2

        loaded = vector_store.get_by_filter(
            where=build_document_in_workspace_filter(doc.id, workspace.id),
            include_embeddings=True,
        )
        assert len(loaded) == 2
        assert all(len(item.embedding or []) == 768 for item in loaded)
        assert {item.metadata["source_file"] for item in loaded} == {"guide.md"}

        # Document deletion via DocumentService also cleans up ChromaDB vectors
        DocumentService(db, settings=settings, vector_store=vector_store).delete_document(
            document_id=doc.id, user_id=user.id
        )
        assert vector_store.count() == 0
