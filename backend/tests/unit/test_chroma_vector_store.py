"""Unit and persistence tests for Phase 6.2 ChromaDB vector storage."""

import math
import uuid
from pathlib import Path

import pytest

from app.chunking.metadata_schemas import ChunkMetadata, ChunkType
from app.core.exceptions import (
    VectorStoreInitializationError,
    VectorStoreValidationError,
)
from app.embeddings.schemas import ChunkEmbeddingItem, EmbeddingStatus
from app.vector_store import (
    ChromaClientManager,
    ChromaVectorStoreService,
    VectorRecord,
    VectorStoreConfig,
    build_document_filter,
    build_document_in_workspace_filter,
    build_user_filter,
    build_vector_record,
    build_workspace_filter,
    build_workspace_for_user_filter,
    validate_chroma_metadata_dict,
)


def _vec(dims: int = 768, seed: float = 0.1) -> list[float]:
    return [seed + (i * 0.0001) for i in range(dims)]


def _make_pair(
    *,
    doc_id: uuid.UUID | None = None,
    ws_id: uuid.UUID | None = None,
    user_id: uuid.UUID | None = None,
    chunk_index: int = 0,
    content: str = "Sample chunk content.",
    dims: int = 768,
    page_number: int | None = None,
) -> tuple[ChunkMetadata, ChunkEmbeddingItem]:
    cid = uuid.uuid4()
    did = doc_id or uuid.uuid4()
    wid = ws_id or uuid.uuid4()
    uid = user_id or uuid.uuid4()
    meta = ChunkMetadata(
        chunk_id=cid,
        document_id=did,
        workspace_id=wid,
        user_id=uid,
        chunk_index=chunk_index,
        content=content,
        source_file="report.pdf",
        page_number=page_number,
        chunk_type=ChunkType.PDF_PAGE,
        token_count=4,
    )
    emb = ChunkEmbeddingItem(
        chunk_id=cid,
        document_id=did,
        workspace_id=wid,
        user_id=uid,
        chunk_index=chunk_index,
        embedding=_vec(dims),
        model_name="gemini-embedding-001",
        dimensions=dims,
        task_type="RETRIEVAL_DOCUMENT",
        status=EmbeddingStatus.SUCCESS,
    )
    return meta, emb


def _make_store(
    tmp_path: Path, **overrides: object
) -> tuple[ChromaClientManager, ChromaVectorStoreService]:
    cfg = VectorStoreConfig(persist_directory=tmp_path / "chroma", **overrides)  # type: ignore[arg-type]
    manager = ChromaClientManager(config=cfg)
    return manager, ChromaVectorStoreService(manager)


class TestClientInitializationAndPersistence:
    def test_creates_directory_and_reuses_collection_idempotently(self, tmp_path: Path) -> None:
        persist_dir = tmp_path / "nested" / "chroma"
        assert not persist_dir.exists()
        mgr, store = _make_store(tmp_path)
        mgr._config = mgr.config.model_copy(update={"persist_directory": persist_dir})

        col1 = mgr.get_or_create_collection()
        col2 = mgr.get_or_create_collection()
        assert persist_dir.exists()
        assert col1.name == "document_chunks_v1"
        assert col1 is col2
        assert store.count() == 0
        mgr.close()

    def test_rejects_mismatched_existing_collection_config(self, tmp_path: Path) -> None:
        mgr1, _ = _make_store(tmp_path, embedding_dimensions=768)
        mgr1.get_or_create_collection()
        mgr1.close()

        mgr2, _ = _make_store(tmp_path, embedding_dimensions=256)
        with pytest.raises(VectorStoreInitializationError, match="dimensions mismatch"):
            mgr2.get_or_create_collection()
        mgr2.close()

    def test_persists_records_across_client_restart(self, tmp_path: Path) -> None:
        cfg = VectorStoreConfig(persist_directory=tmp_path / "persist_chroma")
        mgr1 = ChromaClientManager(config=cfg)
        store1 = ChromaVectorStoreService(mgr1)

        meta, emb = _make_pair(content="Persistent content survives restart.", page_number=2)
        rec = build_vector_record(meta, emb, config=cfg)
        upsert_res = store1.upsert_records([rec])
        assert upsert_res.upserted_count == 1
        mgr1.close()
        del store1
        del mgr1

        # Reinitialize a brand-new PersistentClient against the same directory
        mgr2 = ChromaClientManager(config=cfg)
        store2 = ChromaVectorStoreService(mgr2)
        assert store2.count() == 1
        loaded = store2.get_by_ids(chunk_ids=[meta.chunk_id], include_embeddings=True)
        assert len(loaded) == 1
        assert loaded[0].chunk_id == str(meta.chunk_id)
        assert loaded[0].document == "Persistent content survives restart."
        assert loaded[0].metadata["page_number"] == 2
        assert loaded[0].metadata["embedding_model"] == "gemini-embedding-001"
        assert len(loaded[0].embedding or []) == 768
        mgr2.close()


class TestValidationAndNormalization:
    def test_omits_none_fields_and_rejects_invalid_metadata_and_vectors(
        self, tmp_path: Path
    ) -> None:
        cfg = VectorStoreConfig(persist_directory=tmp_path / "chroma")
        meta, emb = _make_pair(page_number=None)
        rec = build_vector_record(meta, emb, config=cfg)
        assert "page_number" not in rec.metadata
        assert "sheet_name" not in rec.metadata
        assert rec.metadata["chunk_id"] == str(meta.chunk_id)
        assert isinstance(rec.metadata["chunk_index"], int)

        with pytest.raises(VectorStoreValidationError, match="None"):
            validate_chroma_metadata_dict({**rec.metadata, "page_number": None})
        with pytest.raises(VectorStoreValidationError, match="Unsupported"):
            validate_chroma_metadata_dict({**rec.metadata, "extra": {"nested": 1}})

        bad_dim = emb.model_copy(update={"embedding": [0.1, 0.2]})
        with pytest.raises(VectorStoreValidationError):
            build_vector_record(meta, bad_dim, config=cfg)

        nan_emb = emb.model_copy(update={"embedding": [math.nan] + [0.1] * 767})
        with pytest.raises(VectorStoreValidationError):
            build_vector_record(meta, nan_emb, config=cfg)

        mgr, store = _make_store(tmp_path)
        with pytest.raises(VectorStoreValidationError, match="Duplicate"):
            store.upsert_records([rec, rec])
        mgr.close()


class TestUpsertDeleteAndFilters:
    def test_upsert_is_idempotent_and_updates_existing_record(self, tmp_path: Path) -> None:
        mgr, store = _make_store(tmp_path, upsert_batch_size=2)
        doc_id, ws_id, user_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        pairs = [
            _make_pair(
                doc_id=doc_id,
                ws_id=ws_id,
                user_id=user_id,
                chunk_index=i,
                content=f"v1_{i}",
            )
            for i in range(3)
        ]
        records = [build_vector_record(m, e, config=mgr.config) for m, e in pairs]

        r1 = store.upsert_records(records)
        assert r1.upserted_count == 3
        assert store.count() == 3

        # Repeat upsert with updated content on chunk 0 -> no duplicates!
        updated_rec0 = VectorRecord(
            chunk_id=records[0].chunk_id,
            document_id=records[0].document_id,
            workspace_id=records[0].workspace_id,
            user_id=records[0].user_id,
            chunk_index=0,
            content="v2_updated_0",
            embedding=records[0].embedding,
            metadata=records[0].metadata,
        )
        r2 = store.upsert_records([updated_rec0, records[1], records[2]])
        assert r2.upserted_count == 3
        assert store.count() == 3
        fetched = store.get_by_ids(chunk_ids=[records[0].chunk_id], include_embeddings=False)
        assert fetched[0].document == "v2_updated_0"
        mgr.close()

    def test_filters_and_isolated_deletes(self, tmp_path: Path) -> None:
        mgr, store = _make_store(tmp_path)
        u1, u2 = uuid.uuid4(), uuid.uuid4()
        ws1, ws2 = uuid.uuid4(), uuid.uuid4()
        d1, d2, d3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

        p1 = _make_pair(doc_id=d1, ws_id=ws1, user_id=u1, chunk_index=0, content="u1_ws1_d1")
        p2 = _make_pair(doc_id=d2, ws_id=ws1, user_id=u1, chunk_index=0, content="u1_ws1_d2")
        p3 = _make_pair(doc_id=d3, ws_id=ws2, user_id=u2, chunk_index=0, content="u2_ws2_d3")
        recs = [build_vector_record(m, e, config=mgr.config) for m, e in (p1, p2, p3)]
        store.upsert_records(recs)

        assert len(store.get_by_filter(where=build_user_filter(u1))) == 2
        assert len(store.get_by_filter(where=build_workspace_filter(ws1))) == 2
        assert len(store.get_by_filter(where=build_document_filter(d1))) == 1
        assert len(store.get_by_filter(where=build_document_in_workspace_filter(d1, ws1))) == 1
        assert len(store.get_by_filter(where=build_workspace_for_user_filter(ws2, u2))) == 1
        assert len(store.get_by_filter(where=build_workspace_for_user_filter(ws1, u2))) == 0

        # User 2 cannot delete User 1's chunk by guessed chunk_id
        denied = store.delete_by_chunk_ids(chunk_ids=[p1[0].chunk_id], user_id=u2)
        assert denied.deleted_count == 0
        assert store.count() == 3

        # Delete d1 in ws1 leaves d2 and d3 intact
        del_doc = store.delete_document_chunks(document_id=d1, workspace_id=ws1, user_id=u1)
        assert del_doc.deleted_count == 1
        assert store.count() == 2

        # Delete ws1 for u1 leaves u2's ws2 intact
        del_ws = store.delete_workspace_chunks(workspace_id=ws1, user_id=u1)
        assert del_ws.deleted_count == 1
        assert store.count() == 1
        mgr.close()
