"""Unit tests for Phase 12 Redis, Celery, Pipeline, Retry, Recovery, and Idempotency."""

import uuid
from datetime import timedelta
from pathlib import Path

import pytest
from celery.exceptions import SoftTimeLimitExceeded
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import ConflictError, EmbeddingError, ExtractionError
from app.core.security import utc_now
from app.database.base import Base
from app.embeddings import EmbeddingConfig, GeminiEmbeddingService
from app.embeddings.schemas import ChunkEmbeddingItem, EmbeddingBatchResult, EmbeddingStatus
from app.models import Document, DocumentProcessingJob, User, Workspace
from app.models.processing_job import (
    DispatchStatus,
    ProcessingJobStatus,
    ProcessingStage,
)
from app.repositories.document_chunk_repository import DocumentChunkRepository
from app.services.processing_job_service import ProcessingJobService
from app.services.storage_service import StorageService
from app.workers.celery_app import celery_app, create_celery_app
from app.workers.pipeline import BackgroundDocumentPipeline
from app.workers.redis_health import check_redis_connection, redact_redis_url


@pytest.fixture
def phase12_env(tmp_path: Path):
    db_file = tmp_path / "p12_unit.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _rec) -> None:
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    settings = get_settings().model_copy(
        update={
            "STORAGE_ROOT": tmp_path / "storage",
            "CHROMA_PERSIST_DIRECTORY": tmp_path / "chroma",
            "CHROMA_COLLECTION_NAME": "p12_test",
            "BM25_INDEX_DIRECTORY": tmp_path / "bm25",
            "CELERY_AUTO_DISPATCH_ON_UPLOAD": False,
        }
    )
    storage = StorageService(settings=settings)
    (tmp_path / "storage" / "documents").mkdir(parents=True, exist_ok=True)
    try:
        yield SessionLocal, settings, storage, tmp_path
    finally:
        Base.metadata.drop_all(engine)
        engine.dispose()


def _seed_txt_doc(db, storage: StorageService, tmp_path: Path) -> tuple[User, Workspace, Document]:
    user = User(
        id=uuid.uuid4(),
        email=f"u_{uuid.uuid4().hex[:8]}@example.com",
        full_name="P12 User",
        hashed_password="h",
        is_active=True,
    )
    db.add(user)
    db.flush()
    ws = Workspace(id=uuid.uuid4(), user_id=user.id, name="P12 WS")
    db.add(ws)
    db.flush()

    src = tmp_path / "notes.txt"
    src.write_text(
        "Phase 12 background processing verifies extraction, cleaning, chunking, "
        "and ChromaDB sync.",
        encoding="utf-8",
    )
    size = src.stat().st_size
    stored = storage.store_staged_file(src, ".txt")
    doc = Document(
        id=uuid.uuid4(),
        workspace_id=ws.id,
        user_id=user.id,
        original_filename="notes.txt",
        stored_filename=stored.stored_filename,
        file_extension="txt",
        mime_type="text/plain",
        file_size_bytes=size,
        storage_path=stored.storage_key,
        status=DocumentStatus.PENDING_PROCESSING.value,
    )
    db.add(doc)
    db.commit()
    return user, ws, doc


def test_celery_configuration_and_task_registration() -> None:
    app = create_celery_app()
    assert app.conf.task_serializer == "json"
    assert app.conf.task_acks_late is True
    assert app.conf.task_reject_on_worker_lost is True
    assert app.conf.task_soft_time_limit >= 30
    assert app.conf.task_time_limit > app.conf.task_soft_time_limit
    assert "app.workers.tasks.process_document_task" in celery_app.tasks
    assert "app.workers.tasks.recover_jobs_task" in celery_app.tasks
    assert "app.workers.tasks.worker_health_task" in celery_app.tasks


def test_redis_health_check_and_url_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    assert redact_redis_url("redis://:supersecret@redis.internal:6379/2") == (
        "redis://redis.internal:6379/2"
    )

    class _FakeRedisOk:
        def ping(self) -> bool:
            return True

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        "app.workers.redis_health.redis.Redis.from_url", lambda *a, **kw: _FakeRedisOk()
    )
    ok, err = check_redis_connection()
    assert ok is True
    assert err is None

    def _boom(*_a, **_kw):
        raise ConnectionError("refused")

    monkeypatch.setattr("app.workers.redis_health.redis.Redis.from_url", _boom)
    ok2, err2 = check_redis_connection()
    assert ok2 is False
    assert err2 is not None and "ConnectionError" in err2


def test_background_pipeline_full_execution_and_duplicate_protection(phase12_env) -> None:
    SessionLocal, settings, storage, tmp_path = phase12_env

    class _FakeEmbeddingService(GeminiEmbeddingService):
        def __init__(self) -> None:
            self._settings = settings
            self._config = EmbeddingConfig(model_name="gemini-embedding-001", dimensions=768)

        def embed_chunks(self, chunks):
            items = [
                ChunkEmbeddingItem(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    workspace_id=c.workspace_id,
                    user_id=c.user_id,
                    chunk_index=c.chunk_index,
                    status=EmbeddingStatus.SUCCESS,
                    embedding=[0.1] * 768,
                    model_name="gemini-embedding-001",
                    task_type="RETRIEVAL_DOCUMENT",
                    dimensions=768,
                )
                for c in chunks
            ]
            return EmbeddingBatchResult(
                document_id=chunks[0].document_id if chunks else None,
                workspace_id=chunks[0].workspace_id if chunks else None,
                user_id=chunks[0].user_id if chunks else None,
                model_name="gemini-embedding-001",
                dimensions=768,
                task_type="RETRIEVAL_DOCUMENT",
                items=items,
                total_chunks=len(items),
                succeeded_count=len(items),
                failed_count=0,
            )

    with SessionLocal() as db:
        user, _, doc = _seed_txt_doc(db, storage, tmp_path)
        job_svc = ProcessingJobService(db, settings=settings)
        job = job_svc.stage_ingest_job(document=doc)
        db.commit()

        pipeline = BackgroundDocumentPipeline(
            db,
            settings=settings,
            embedding_service=_FakeEmbeddingService(),
        )
        outcome = pipeline.execute_job(job_id=job.id, worker_hostname="test-worker")
        assert outcome.status == ProcessingJobStatus.COMPLETED
        assert outcome.stage == ProcessingStage.COMPLETED

        db.refresh(doc)
        db.refresh(job)
        assert doc.status == DocumentStatus.COMPLETED.value
        assert job.progress_percentage == 100
        assert job.attempt_count == 1
        chunks = DocumentChunkRepository(db).list_by_document_and_user(
            document_id=doc.id, user_id=user.id
        )
        assert len(chunks) >= 1

        # Duplicate task delivery on completed job must be a safe no-op
        dup_outcome = pipeline.execute_job(job_id=job.id, worker_hostname="test-worker-2")
        assert dup_outcome.status == ProcessingJobStatus.COMPLETED
        chunks_after = DocumentChunkRepository(db).list_by_document_and_user(
            document_id=doc.id, user_id=user.id
        )
        assert len(chunks_after) == len(chunks)


def test_transient_retry_permanent_failure_timeout_and_stale_recovery(phase12_env) -> None:
    SessionLocal, settings, storage, tmp_path = phase12_env

    with SessionLocal() as db:
        _, _, doc = _seed_txt_doc(db, storage, tmp_path)
        job_svc = ProcessingJobService(db, settings=settings)
        job = job_svc.stage_ingest_job(document=doc)
        db.commit()

        # 1. Transient embedding failure schedules retry
        class _TransientEmb(GeminiEmbeddingService):
            def __init__(self) -> None:
                self._settings = settings
                self._config = EmbeddingConfig(model_name="gemini-embedding-001", dimensions=768)

            def embed_chunks(self, chunks):
                raise EmbeddingError("Gemini 429 rate limit")

        pipeline = BackgroundDocumentPipeline(
            db, settings=settings, embedding_service=_TransientEmb()
        )
        out1 = pipeline.execute_job(job_id=job.id)
        assert out1.status == ProcessingJobStatus.RETRYING
        assert out1.should_retry is True
        assert out1.retry_countdown_seconds > 0

        # 2. Permanent extraction error fails immediately without retry
        class _PermProcessor:
            def process_document(self, **_kwargs):
                raise ExtractionError("File is corrupted and unreadable.")

        job2 = DocumentProcessingJob(
            document_id=doc.id,
            workspace_id=doc.workspace_id,
            user_id=doc.user_id,
            job_type="REPROCESS",
            status=ProcessingJobStatus.QUEUED.value,
            current_stage=ProcessingStage.QUEUED.value,
            progress_percentage=0,
            attempt_count=0,
            max_attempts=4,
            idempotency_key=f"perm:{uuid.uuid4().hex}",
            dispatch_status=DispatchStatus.DISPATCHED.value,
        )
        # Complete first job so partial unique index allows second test job
        job.status = ProcessingJobStatus.COMPLETED.value
        db.add(job2)
        db.commit()

        perm_pipeline = BackgroundDocumentPipeline(
            db,
            settings=settings,
            processor=_PermProcessor(),  # type: ignore[arg-type]
        )
        out2 = perm_pipeline.execute_job(job_id=job2.id)
        assert out2.status == ProcessingJobStatus.FAILED
        assert out2.should_retry is False
        assert out2.error_code == "EXTRACTION_PERMANENT_ERROR"

        # 3. SoftTimeLimitExceeded handled cleanly as permanent timeout failure
        class _TimeoutProcessor:
            def process_document(self, **_kwargs):
                raise SoftTimeLimitExceeded()

        job3 = DocumentProcessingJob(
            document_id=doc.id,
            workspace_id=doc.workspace_id,
            user_id=doc.user_id,
            job_type="REPROCESS",
            status=ProcessingJobStatus.QUEUED.value,
            current_stage=ProcessingStage.QUEUED.value,
            progress_percentage=0,
            attempt_count=0,
            max_attempts=4,
            idempotency_key=f"timeout:{uuid.uuid4().hex}",
            dispatch_status=DispatchStatus.DISPATCHED.value,
        )
        db.add(job3)
        db.commit()
        timeout_pipeline = BackgroundDocumentPipeline(
            db,
            settings=settings,
            processor=_TimeoutProcessor(),  # type: ignore[arg-type]
        )
        out3 = timeout_pipeline.execute_job(job_id=job3.id)
        assert out3.status == ProcessingJobStatus.FAILED
        assert out3.error_code == "TASK_TIMEOUT"

        # 4. Stale lease recovery & reprocess conflict guard
        stale_job = DocumentProcessingJob(
            document_id=doc.id,
            workspace_id=doc.workspace_id,
            user_id=doc.user_id,
            job_type="REPROCESS",
            status=ProcessingJobStatus.RUNNING.value,
            current_stage=ProcessingStage.EXTRACTING.value,
            progress_percentage=25,
            attempt_count=1,
            max_attempts=4,
            idempotency_key=f"stale:{uuid.uuid4().hex}",
            dispatch_status=DispatchStatus.DISPATCHED.value,
            lease_expires_at=utc_now() - timedelta(minutes=10),
        )
        db.add(stale_job)
        db.commit()

        # Active job blocks duplicate reprocess
        with pytest.raises(ConflictError):
            job_svc.reprocess_document(document_id=doc.id, user_id=doc.user_id)

        dispatched_ids: list[str] = []
        rec_svc = ProcessingJobService(
            db,
            settings=settings.model_copy(update={"CELERY_AUTO_DISPATCH_ON_UPLOAD": True}),
            publisher=lambda **kw: dispatched_ids.append(kw["job_id"]) or "task-rec-1",
        )
        summary = rec_svc.recover_pending_and_stale_jobs()
        assert summary["recovered_stale"] == 1
        assert len(dispatched_ids) >= 1
