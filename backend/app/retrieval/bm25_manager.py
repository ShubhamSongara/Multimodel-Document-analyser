"""Workspace-scoped BM25 index manager with bounded LRU cache and freshness checks."""

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import BM25IndexError
from app.core.logging import get_logger
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.retrieval.bm25_index import BM25Index, IndexedChunkEntry
from app.retrieval.tokenizer import BM25Tokenizer
from app.vector_store.sync_status import VectorSyncStatus

logger = get_logger(__name__)


def is_document_bm25_eligible(document: Document) -> bool:
    """Return True if a document's canonical chunks are eligible for BM25 retrieval."""
    return (
        document.status == DocumentStatus.COMPLETED.value
        and document.vector_sync_status != VectorSyncStatus.DELETE_PENDING.value
    )


@dataclass(frozen=True, slots=True)
class CachedWorkspaceIndex:
    """Cached BM25 index paired with its PostgreSQL corpus fingerprint."""

    workspace_id: uuid.UUID
    user_id: uuid.UUID
    fingerprint: tuple[object, ...]
    index: BM25Index
    built_at_epoch: float
    build_duration_ms: float


class BM25WorkspaceIndexManager:
    """Manages per-workspace BM25 indexes built from canonical PostgreSQL chunks."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        tokenizer: BM25Tokenizer | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._tokenizer = tokenizer or BM25Tokenizer()
        self._lock = threading.RLock()
        self._cache: OrderedDict[uuid.UUID, CachedWorkspaceIndex] = OrderedDict()

    def _compute_workspace_fingerprint(
        self,
        db: Session,
        *,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> tuple[object, ...]:
        """Compute a lightweight fingerprint of eligible documents and chunks."""
        doc_rows = db.execute(
            select(
                Document.id,
                Document.processing_generation,
                Document.status,
                Document.vector_sync_status,
                Document.updated_at,
            )
            .where(
                Document.workspace_id == workspace_id,
                Document.user_id == user_id,
                Document.status == DocumentStatus.COMPLETED.value,
                Document.vector_sync_status != VectorSyncStatus.DELETE_PENDING.value,
            )
            .order_by(Document.id.asc())
        ).all()

        chunk_stats = db.execute(
            select(
                func.count(DocumentChunk.id),
                func.max(DocumentChunk.created_at),
            )
            .join(
                Document,
                (DocumentChunk.document_id == Document.id)
                & (DocumentChunk.workspace_id == Document.workspace_id)
                & (DocumentChunk.user_id == Document.user_id),
            )
            .where(
                DocumentChunk.workspace_id == workspace_id,
                DocumentChunk.user_id == user_id,
                Document.status == DocumentStatus.COMPLETED.value,
                Document.vector_sync_status != VectorSyncStatus.DELETE_PENDING.value,
            )
        ).one()

        doc_sig = tuple(
            (
                str(r.id),
                int(r.processing_generation),
                r.status,
                r.vector_sync_status,
                r.updated_at.isoformat() if r.updated_at else None,
            )
            for r in doc_rows
        )
        chunk_count = int(chunk_stats[0] or 0)
        max_created = chunk_stats[1].isoformat() if chunk_stats[1] else None
        return (
            self._settings.BM25_K1,
            self._settings.BM25_B,
            chunk_count,
            max_created,
            doc_sig,
        )

    def _load_entries_from_db(
        self,
        db: Session,
        *,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> list[IndexedChunkEntry]:
        """Load canonical eligible DocumentChunk rows for a workspace."""
        rows = db.execute(
            select(DocumentChunk, Document.original_filename)
            .join(
                Document,
                (DocumentChunk.document_id == Document.id)
                & (DocumentChunk.workspace_id == Document.workspace_id)
                & (DocumentChunk.user_id == Document.user_id),
            )
            .where(
                DocumentChunk.workspace_id == workspace_id,
                DocumentChunk.user_id == user_id,
                Document.status == DocumentStatus.COMPLETED.value,
                Document.vector_sync_status != VectorSyncStatus.DELETE_PENDING.value,
            )
            .order_by(DocumentChunk.document_id.asc(), DocumentChunk.chunk_index.asc())
        ).all()

        entries: list[IndexedChunkEntry] = []
        for chunk, original_filename in rows:
            meta = chunk.chunk_metadata or {}
            source_file = str(meta.get("source_file") or original_filename or "").strip()
            if not source_file:
                raise BM25IndexError(
                    f"Canonical chunk {chunk.id} is missing source_file metadata."
                )
            entries.append(
                IndexedChunkEntry(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    workspace_id=chunk.workspace_id,
                    user_id=chunk.user_id,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    source_file=source_file,
                    page_number=chunk.page_number,
                    sheet_name=chunk.sheet_name,
                    row_start=chunk.row_start,
                    row_end=chunk.row_end,
                    section_heading=chunk.section_heading,
                    chunk_type=str(chunk.chunk_type or "text"),
                    token_count=int(chunk.token_count or 0),
                )
            )
        return entries

    def get_or_build_index(
        self,
        db: Session,
        *,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
        force_rebuild: bool = False,
    ) -> CachedWorkspaceIndex:
        """Return a fresh BM25 index for the workspace, rebuilding atomically if stale."""
        fingerprint = self._compute_workspace_fingerprint(
            db, workspace_id=workspace_id, user_id=user_id
        )

        if not force_rebuild:
            with self._lock:
                cached = self._cache.get(workspace_id)
                if (
                    cached is not None
                    and cached.user_id == user_id
                    and cached.fingerprint == fingerprint
                ):
                    self._cache.move_to_end(workspace_id)
                    return cached

        # Build outside the lock / into a new local object so a failure never
        # replaces or corrupts an existing cached index.
        start = time.perf_counter()
        entries = self._load_entries_from_db(
            db, workspace_id=workspace_id, user_id=user_id
        )
        new_index = BM25Index(
            entries,
            tokenizer=self._tokenizer,
            k1=self._settings.BM25_K1,
            b=self._settings.BM25_B,
        )
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)

        record = CachedWorkspaceIndex(
            workspace_id=workspace_id,
            user_id=user_id,
            fingerprint=fingerprint,
            index=new_index,
            built_at_epoch=time.time(),
            build_duration_ms=elapsed_ms,
        )

        with self._lock:
            self._cache[workspace_id] = record
            self._cache.move_to_end(workspace_id)
            max_cached = self._settings.BM25_MAX_CACHED_WORKSPACES
            while len(self._cache) > max_cached:
                self._cache.popitem(last=False)

        logger.info(
            "Built BM25 index workspace_id=%s user_id=%s chunks=%d build_ms=%.3f",
            workspace_id,
            user_id,
            new_index.corpus_size,
            elapsed_ms,
        )
        return record

    def invalidate_workspace(self, workspace_id: uuid.UUID) -> None:
        """Remove a workspace's cached BM25 index so the next query rebuilds it."""
        with self._lock:
            self._cache.pop(workspace_id, None)

    def clear(self) -> None:
        """Clear all cached workspace BM25 indexes."""
        with self._lock:
            self._cache.clear()

    def cache_size(self) -> int:
        """Return number of workspace indexes currently cached."""
        with self._lock:
            return len(self._cache)


_default_bm25_manager: BM25WorkspaceIndexManager | None = None
_manager_lock = threading.Lock()


def get_bm25_index_manager(
    settings: Settings | None = None,
) -> BM25WorkspaceIndexManager:
    """Return the process-wide bounded BM25WorkspaceIndexManager singleton."""
    global _default_bm25_manager
    with _manager_lock:
        if _default_bm25_manager is None:
            _default_bm25_manager = BM25WorkspaceIndexManager(settings=settings)
        return _default_bm25_manager
