"""Integration tests for Phase 6.3 data consistency, recovery, deletion, and reconciliation."""

import uuid
from collections.abc import Generator
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.chunking import ChunkMetadataGenerator, DocumentChunker
from app.cleaning import DocumentCleaner
from app.core.config import Settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import VectorStoreError
from app.core.security import utc_now
from app.database.base import Base
from app.embeddings import EmbeddingConfig, GeminiEmbeddingService
from app.models import Document, User, Workspace
from app.repositories.document_chunk_repository import DocumentChunkRepository
from app.repositories.vector_sync_repository import VectorSyncRepository
from app.services.document_processor_service import DocumentProcessor
from app.services.document_service import DocumentService
from app.services.storage_service import StorageService
from app.vector_store import (
    ChromaClientManager,
    ChromaVectorStoreService,
    SyncOperationStatus,
    SyncOperationType,
    VectorReconciliationService,
    VectorSyncService,
    VectorSyncStatus,
)


@pytest.fixture
def sync_env(
    tmp_path: Path,
) -> Generator[tuple[Session, Settings, User, Workspace, ChromaClientManager]]:
    """Isolated SQLite DB, temp storage root, and temp persistent ChromaDB."""
    db_file = tmp_path / "sync_e2e.db"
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
        GEMINI_API_KEY="fake-sync-key",
        VECTOR_SYNC_MAX_RETRIES=2,
        VECTOR_SYNC_RETRY_BASE_SECONDS=0.01,
    )
    manager = ChromaClientManager(settings=settings)

    with session_local() as db:
        user = User(
            full_name="Sync Tester",
            email="sync@example.com",
            hashed_password="hashed-password",
        )
        db.add(user)
        db.flush()

        workspace = Workspace(user_id=user.id, name="Sync Workspace")
        db.add(workspace)
        db.commit()
        db.refresh(user)
        db.refresh(workspace)

        yield db, settings, user, workspace, manager

    manager.close()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def _create_stored_md_doc(
    db: Session,
    settings: Settings,
    *,
    user_id: uuid.UUID,
    workspace_id: uuid.UUID,
    filename: str,
    text: str,
) -> Document:
    storage = StorageService(settings)
    storage.documents_dir.mkdir(parents=True, exist_ok=True)
    stored_name = f"{uuid.uuid4().hex}.md"
    target = storage.documents_dir / stored_name
    target.write_text(text, encoding="utf-8")

    doc = Document(
        workspace_id=workspace_id,
        user_id=user_id,
        original_filename=filename,
        stored_filename=stored_name,
        file_extension="md",
        mime_type="text/markdown",
        file_size_bytes=target.stat().st_size,
        storage_path=f"documents/{stored_name}",
        checksum="sha256-test",
        status=DocumentStatus.PENDING_PROCESSING.value,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc


def _build_metadata(db: Session, settings: Settings, doc: Document):
    extracted = DocumentProcessor(db, settings=settings).process_document(
        document_id=doc.id, user_id=doc.user_id
    )
    cleaned = DocumentCleaner().clean(extracted)
    chunked = DocumentChunker().chunk(cleaned)
    return ChunkMetadataGenerator().generate_for_document(chunked, document=doc)


def _ok_embedding_service(settings: Settings) -> GeminiEmbeddingService:
    class _FakeModels:
        def embed_content(self, *, model: str, contents: list[str], config: object) -> object:
            return SimpleNamespace(
                embeddings=[
                    SimpleNamespace(values=[0.1 + i * 0.01 for _ in range(768)])
                    for i in range(len(contents))
                ]
            )

    return GeminiEmbeddingService(
        settings,
        config=EmbeddingConfig.from_settings(settings),
        client_factory=lambda _k, _t: SimpleNamespace(models=_FakeModels()),
    )


class TestPhase63ConsistencyAndRecovery:
    def test_successful_sync_and_reprocessing_cleans_stale_vectors(
        self,
        sync_env: tuple[Session, Settings, User, Workspace, ChromaClientManager],
    ) -> None:
        db, settings, user, workspace, manager = sync_env
        doc = _create_stored_md_doc(
            db,
            settings,
            user_id=user.id,
            workspace_id=workspace.id,
            filename="guide.md",
            text="# A\n\nOne.\n\n## B\n\nTwo.\n\n## C\n\nThree.",
        )
        store = ChromaVectorStoreService(manager)
        sync = VectorSyncService(
            db,
            embedding_service=_ok_embedding_service(settings),
            vector_store=store,
            settings=settings,
        )

        # Generation 1: 3 chunks
        meta1 = _build_metadata(db, settings, doc)
        assert len(meta1.chunks) == 3
        res1 = sync.index_document_chunks(document=doc, metadata_result=meta1)
        assert res1.operation_status == SyncOperationStatus.COMPLETED
        assert res1.vector_sync_status == VectorSyncStatus.SYNCED
        assert store.count() == 3

        # Reprocess with fewer chunks (Generation 2: 2 chunks)
        assert doc.storage_path is not None
        StorageService(settings).resolve_storage_key(doc.storage_path).write_text(
            "# A\n\nUpdated one.\n\n## B\n\nUpdated two.",
            encoding="utf-8",
        )
        meta2 = _build_metadata(db, settings, doc)
        assert len(meta2.chunks) == 2
        res2 = sync.index_document_chunks(document=doc, metadata_result=meta2)
        assert res2.operation_status == SyncOperationStatus.COMPLETED
        assert res2.vector_sync_status == VectorSyncStatus.SYNCED
        assert res2.stale_deleted_count == 1
        assert store.count() == 2
        assert doc.processing_generation == 2

    def test_permanent_embedding_failure_is_not_retried_indefinitely(
        self,
        sync_env: tuple[Session, Settings, User, Workspace, ChromaClientManager],
    ) -> None:
        db, settings, user, workspace, manager = sync_env
        doc = _create_stored_md_doc(
            db,
            settings,
            user_id=user.id,
            workspace_id=workspace.id,
            filename="bad_key.md",
            text="# A\n\nBody.",
        )
        bad_settings = settings.model_copy(update={"GEMINI_API_KEY": None})
        sync = VectorSyncService(
            db,
            embedding_service=GeminiEmbeddingService(bad_settings),
            vector_store=ChromaVectorStoreService(manager),
            settings=bad_settings,
        )
        meta = _build_metadata(db, bad_settings, doc)
        res = sync.index_document_chunks(document=doc, metadata_result=meta)
        assert res.operation_status == SyncOperationStatus.PERMANENT_FAILED
        assert res.vector_sync_status == VectorSyncStatus.FAILED
        assert VectorSyncRepository(db).list_recoverable_operations() == []

    def test_worker_crash_after_chroma_upsert_recovers_without_reembedding(
        self,
        sync_env: tuple[Session, Settings, User, Workspace, ChromaClientManager],
    ) -> None:
        db, settings, user, workspace, manager = sync_env
        doc = _create_stored_md_doc(
            db,
            settings,
            user_id=user.id,
            workspace_id=workspace.id,
            filename="crash.md",
            text="# A\n\nAlpha.\n\n## B\n\nBeta.",
        )
        meta = _build_metadata(db, settings, doc)
        store = ChromaVectorStoreService(manager)

        # Simulate worker already wrote vectors to ChromaDB, then crashed while PROCESSING
        emb_res = _ok_embedding_service(settings).embed_document_chunks(meta)
        DocumentChunkRepository(db).replace_document_chunks(document=doc, chunks=meta.chunks)
        store.upsert_from_embeddings(metadata_result=meta, embedding_result=emb_res)

        op = VectorSyncRepository(db).create_operation(
            document_id=doc.id,
            workspace_id=doc.workspace_id,
            user_id=doc.user_id,
            operation_type=SyncOperationType.INDEX,
            processing_generation=1,
            expected_chunk_ids=[str(c.chunk_id) for c in meta.chunks],
        )
        op.operation_status = SyncOperationStatus.PROCESSING.value
        op.locked_until = utc_now() - timedelta(seconds=60)  # Stale expired lease
        db.commit()

        # Recovery should detect existing ChromaDB IDs and complete WITHOUT calling Gemini again
        calls = 0

        class _CountingModels:
            def embed_content(self, *, model: str, contents: list[str], config: object) -> object:
                nonlocal calls
                calls += 1
                raise AssertionError("Gemini should not be called when vectors already exist!")

        no_call_emb = GeminiEmbeddingService(
            settings,
            client_factory=lambda _k, _t: SimpleNamespace(models=_CountingModels()),
        )
        sync = VectorSyncService(
            db, embedding_service=no_call_emb, vector_store=store, settings=settings
        )
        recovered = sync.recover_pending_operations()
        assert len(recovered) == 1
        assert recovered[0].operation_status == SyncOperationStatus.COMPLETED
        assert recovered[0].vector_sync_status == VectorSyncStatus.SYNCED
        assert calls == 0
        assert store.count() == 2

    def test_deletion_failure_preserves_outbox_and_recovers_later(
        self,
        sync_env: tuple[Session, Settings, User, Workspace, ChromaClientManager],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        db, settings, user, workspace, manager = sync_env
        doc = _create_stored_md_doc(
            db,
            settings,
            user_id=user.id,
            workspace_id=workspace.id,
            filename="del.md",
            text="# A\n\nDelete me.",
        )
        other_doc = _create_stored_md_doc(
            db,
            settings,
            user_id=user.id,
            workspace_id=workspace.id,
            filename="keep.md",
            text="# B\n\nKeep me.",
        )
        store = ChromaVectorStoreService(manager)
        sync = VectorSyncService(
            db,
            embedding_service=_ok_embedding_service(settings),
            vector_store=store,
            settings=settings,
        )
        sync.index_document_chunks(document=doc, metadata_result=_build_metadata(db, settings, doc))
        sync.index_document_chunks(
            document=other_doc, metadata_result=_build_metadata(db, settings, other_doc)
        )
        assert store.count() == 2

        # Simulate ChromaDB outage during DocumentService.delete_document
        orig_delete = store.delete_document_chunks

        def _failing_delete(**kwargs):
            raise RuntimeError("ChromaDB temporarily down")

        monkeypatch.setattr(store, "delete_document_chunks", _failing_delete)
        with pytest.raises(RuntimeError):
            DocumentService(db, settings=settings, vector_store=store).delete_document(
                document_id=doc.id, user_id=user.id
            )
        assert store.count() == 2

        # Restore ChromaDB and run recovery -> deletes doc's vector, keeps other_doc's vector
        monkeypatch.setattr(store, "delete_document_chunks", orig_delete)
        rec = sync.recover_pending_operations()
        assert any(r.operation_type == SyncOperationType.DELETE_DOCUMENT for r in rec)
        assert store.count() == 1

    def test_reconciliation_repairs_missing_and_orphaned_vectors_safely(
        self,
        sync_env: tuple[Session, Settings, User, Workspace, ChromaClientManager],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        db, settings, user, workspace, manager = sync_env
        doc = _create_stored_md_doc(
            db,
            settings,
            user_id=user.id,
            workspace_id=workspace.id,
            filename="recon.md",
            text="# A\n\nFirst.\n\n## B\n\nSecond.",
        )
        store = ChromaVectorStoreService(manager)
        sync = VectorSyncService(
            db,
            embedding_service=_ok_embedding_service(settings),
            vector_store=store,
            settings=settings,
        )
        meta = _build_metadata(db, settings, doc)
        sync.index_document_chunks(document=doc, metadata_result=meta)
        assert store.count() == 2

        # Delete 1 vector directly in ChromaDB to simulate drift while doc says SYNCED
        store.delete_by_chunk_ids(chunk_ids=[meta.chunks[0].chunk_id], user_id=user.id)
        assert store.count() == 1

        recon = VectorReconciliationService(
            db, vector_store=store, sync_service=sync, settings=settings
        )

        # Failed ChromaDB read must NOT delete anything
        def _fail_read(**kwargs):
            raise VectorStoreError("read timeout")

        monkeypatch.setattr(store, "get_by_filter", _fail_read)
        aborted = recon.reconcile_document(document_id=doc.id, user_id=user.id)
        assert aborted.chroma_read_failed is True
        assert store.count() == 1

        monkeypatch.undo()
        report = recon.reconcile_document(document_id=doc.id, user_id=user.id)
        assert report.status_corrected is True
        assert report.recovery_scheduled is True
        assert len(report.missing_vector_ids) == 1
        assert store.count() == 2
        db.refresh(doc)
        assert doc.vector_sync_status == VectorSyncStatus.SYNCED.value
