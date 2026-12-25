"""ChromaDB vector storage service supporting upsert, delete, and metadata filters."""

import uuid
from typing import Any

from app.chunking.metadata_schemas import ChunkMetadataResult
from app.core.exceptions import VectorStoreError, VectorStoreValidationError
from app.core.logging import get_logger
from app.embeddings.schemas import EmbeddingBatchResult, EmbeddingStatus
from app.embeddings.validation import validate_embedding_vector
from app.vector_store.client import ChromaClientManager
from app.vector_store.filters import (
    build_metadata_filter,
    build_workspace_for_user_filter,
)
from app.vector_store.metadata import build_vector_record, validate_chroma_metadata_dict
from app.vector_store.schemas import (
    StoredVectorRecord,
    VectorDeleteResult,
    VectorRecord,
    VectorUpsertResult,
)

logger = get_logger(__name__)


class ChromaVectorStoreService:
    """Manages persistent ChromaDB storage for validated chunk embeddings."""

    def __init__(self, client_manager: ChromaClientManager) -> None:
        self._manager = client_manager

    @property
    def collection_name(self) -> str:
        """Return the configured ChromaDB collection name."""
        return self._manager.config.collection_name

    def count(self) -> int:
        """Return total number of stored records in the collection."""
        collection = self._manager.get_or_create_collection()
        return int(collection.count())

    def _validate_records_batch(self, records: list[VectorRecord]) -> None:
        """Validate dimensions, metadata, non-empty content, and ID uniqueness."""
        seen_ids: set[uuid.UUID] = set()
        expected_dims = self._manager.config.embedding_dimensions
        for rec in records:
            if rec.chunk_id in seen_ids:
                raise VectorStoreValidationError(
                    f"Duplicate chunk_id in upsert batch: {rec.chunk_id}."
                )
            seen_ids.add(rec.chunk_id)

            if not rec.content.strip():
                raise VectorStoreValidationError(
                    f"Chunk {rec.chunk_id} has empty text content."
                )
            validate_embedding_vector(rec.embedding, expected_dimensions=expected_dims)
            validate_chroma_metadata_dict(dict(rec.metadata))

    def upsert_records(self, records: list[VectorRecord]) -> VectorUpsertResult:
        """Upsert validated VectorRecord instances into ChromaDB using stable chunk IDs."""
        if not records:
            return VectorUpsertResult(
                collection_name=self.collection_name,
                submitted_count=0,
                upserted_count=0,
                failed_count=0,
            )

        self._validate_records_batch(records)
        collection = self._manager.get_or_create_collection()
        batch_size = self._manager.config.upsert_batch_size

        upserted_count = 0
        failed_ids: list[uuid.UUID] = []
        warnings: list[str] = []

        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            ids = [str(r.chunk_id) for r in batch]
            embeddings = [r.embedding for r in batch]
            documents = [r.content for r in batch]
            metadatas: list[dict[str, Any]] = [dict(r.metadata) for r in batch]

            if not (len(ids) == len(embeddings) == len(documents) == len(metadatas)):
                raise VectorStoreValidationError("Mismatched input list lengths for upsert.")

            try:
                collection.upsert(
                    ids=ids,
                    embeddings=embeddings,  # type: ignore[arg-type]
                    documents=documents,
                    metadatas=metadatas,  # type: ignore[arg-type]
                )
                upserted_count += len(batch)
            except Exception as exc:
                logger.error(
                    "ChromaDB upsert batch failed (size=%d, err=%s).",
                    len(batch),
                    exc.__class__.__name__,
                )
                failed_ids.extend(r.chunk_id for r in batch)
                warnings.append(
                    f"Upsert batch starting at offset {start} failed ({exc.__class__.__name__})."
                )

        return VectorUpsertResult(
            collection_name=self.collection_name,
            submitted_count=len(records),
            upserted_count=upserted_count,
            failed_count=len(failed_ids),
            failed_chunk_ids=failed_ids,
            warnings=warnings,
        )

    def upsert_from_embeddings(
        self,
        *,
        metadata_result: ChunkMetadataResult,
        embedding_result: EmbeddingBatchResult,
    ) -> VectorUpsertResult:
        """Associate Phase 5.3 metadata with Phase 6.1 embeddings and upsert into ChromaDB."""
        if (
            embedding_result.document_id is not None
            and embedding_result.document_id != metadata_result.document_id
        ):
            raise VectorStoreValidationError(
                "EmbeddingBatchResult document_id does not match ChunkMetadataResult."
            )

        emb_by_chunk_id = {item.chunk_id: item for item in embedding_result.items}
        records: list[VectorRecord] = []
        skipped_failed_ids: list[uuid.UUID] = []
        warnings: list[str] = []

        for chunk in metadata_result.chunks:
            emb_item = emb_by_chunk_id.get(chunk.chunk_id)
            if emb_item is None:
                skipped_failed_ids.append(chunk.chunk_id)
                warnings.append(f"Missing embedding result for chunk_id={chunk.chunk_id}.")
                continue
            if emb_item.status != EmbeddingStatus.SUCCESS:
                skipped_failed_ids.append(chunk.chunk_id)
                warnings.append(
                    f"Skipping chunk_id={chunk.chunk_id} with embedding status "
                    f"{emb_item.status.value}."
                )
                continue

            records.append(
                build_vector_record(
                    chunk,
                    emb_item,
                    config=self._manager.config,
                )
            )

        upsert_res = self.upsert_records(records)
        all_failed = [*skipped_failed_ids, *upsert_res.failed_chunk_ids]
        return VectorUpsertResult(
            collection_name=self.collection_name,
            submitted_count=len(metadata_result.chunks),
            upserted_count=upsert_res.upserted_count,
            failed_count=len(all_failed),
            failed_chunk_ids=all_failed,
            warnings=[*warnings, *upsert_res.warnings],
        )

    def delete_by_chunk_ids(
        self,
        *,
        chunk_ids: list[uuid.UUID],
        user_id: uuid.UUID,
        workspace_id: uuid.UUID | None = None,
    ) -> VectorDeleteResult:
        """Delete specific chunk IDs scoped to the authenticated user (and optional workspace)."""
        if not chunk_ids:
            return VectorDeleteResult(
                collection_name=self.collection_name,
                scope="chunk_ids",
                deleted_count=0,
                success=True,
            )

        where = build_metadata_filter(user_id=user_id, workspace_id=workspace_id)
        collection = self._manager.get_or_create_collection()
        id_strs = [str(cid) for cid in chunk_ids]

        try:
            existing = collection.get(ids=id_strs, where=where, include=[])
            matched_ids = existing.get("ids") or []
            if matched_ids:
                collection.delete(ids=matched_ids, where=where)
            return VectorDeleteResult(
                collection_name=self.collection_name,
                scope="chunk_ids",
                deleted_count=len(matched_ids),
                success=True,
            )
        except Exception as exc:
            logger.error("ChromaDB delete_by_chunk_ids failed (%s).", exc.__class__.__name__)
            raise VectorStoreError("Failed to delete chunk vectors from vector store.") from exc

    def delete_document_chunks(
        self,
        *,
        document_id: uuid.UUID,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID | None = None,
    ) -> VectorDeleteResult:
        """Delete all vectors belonging to document_id within workspace_id."""
        where = build_metadata_filter(
            document_id=document_id,
            workspace_id=workspace_id,
            user_id=user_id,
        )
        collection = self._manager.get_or_create_collection()

        try:
            existing = collection.get(where=where, include=[])
            matched_ids = existing.get("ids") or []
            if matched_ids:
                collection.delete(where=where)
            return VectorDeleteResult(
                collection_name=self.collection_name,
                scope="document",
                deleted_count=len(matched_ids),
                success=True,
            )
        except Exception as exc:
            logger.error(
                "ChromaDB delete_document_chunks failed for document_id=%s (%s).",
                document_id,
                exc.__class__.__name__,
            )
            raise VectorStoreError("Failed to delete document vectors from vector store.") from exc

    def delete_workspace_chunks(
        self,
        *,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> VectorDeleteResult:
        """Delete all vectors belonging to workspace_id owned by user_id."""
        where = build_workspace_for_user_filter(workspace_id, user_id)
        collection = self._manager.get_or_create_collection()

        try:
            existing = collection.get(where=where, include=[])
            matched_ids = existing.get("ids") or []
            if matched_ids:
                collection.delete(where=where)
            return VectorDeleteResult(
                collection_name=self.collection_name,
                scope="workspace",
                deleted_count=len(matched_ids),
                success=True,
            )
        except Exception as exc:
            logger.error(
                "ChromaDB delete_workspace_chunks failed for workspace_id=%s (%s).",
                workspace_id,
                exc.__class__.__name__,
            )
            raise VectorStoreError(
                "Failed to delete workspace vectors from vector store."
            ) from exc

    def _to_stored_records(self, raw: dict[str, Any]) -> list[StoredVectorRecord]:
        ids = raw.get("ids") or []
        docs = raw.get("documents")
        embs = raw.get("embeddings")
        metas = raw.get("metadatas")

        items: list[StoredVectorRecord] = []
        for idx, cid in enumerate(ids):
            emb_val = None
            if embs is not None and idx < len(embs) and embs[idx] is not None:
                emb_val = [float(v) for v in embs[idx]]
            items.append(
                StoredVectorRecord(
                    chunk_id=str(cid),
                    document=docs[idx] if docs is not None and idx < len(docs) else None,
                    embedding=emb_val,
                    metadata=dict(metas[idx]) if metas is not None and idx < len(metas) else {},
                )
            )
        return items

    def get_by_ids(
        self,
        *,
        chunk_ids: list[uuid.UUID],
        where: dict[str, Any] | None = None,
        include_embeddings: bool = True,
    ) -> list[StoredVectorRecord]:
        """Fetch stored records by chunk IDs (and optional ownership filter) for verification."""
        if not chunk_ids:
            return []
        collection = self._manager.get_or_create_collection()
        include: list[str] = ["documents", "metadatas"]
        if include_embeddings:
            include.append("embeddings")

        raw = collection.get(
            ids=[str(cid) for cid in chunk_ids],
            where=where,
            include=include,  # type: ignore[arg-type]
        )
        return self._to_stored_records(dict(raw))

    def get_by_filter(
        self,
        *,
        where: dict[str, Any],
        include_embeddings: bool = False,
    ) -> list[StoredVectorRecord]:
        """Fetch stored records matching a metadata filter for verification."""
        collection = self._manager.get_or_create_collection()
        include: list[str] = ["documents", "metadatas"]
        if include_embeddings:
            include.append("embeddings")

        raw = collection.get(
            where=where,
            include=include,  # type: ignore[arg-type]
        )
        return self._to_stored_records(dict(raw))

    def query_similar(
        self,
        *,
        query_embedding: list[float],
        top_k: int,
        where: dict[str, Any],
    ) -> list[tuple[StoredVectorRecord, float]]:
        """Query the collection by dense vector similarity with mandatory metadata filters."""
        import math

        if top_k < 1:
            raise VectorStoreValidationError("top_k must be at least 1.")

        validated_query = validate_embedding_vector(
            query_embedding,
            expected_dimensions=self._manager.config.embedding_dimensions,
        )
        collection = self._manager.get_or_create_collection()

        try:
            total = int(collection.count())
            if total == 0:
                return []

            raw = collection.query(
                query_embeddings=[validated_query],  # type: ignore[arg-type]
                n_results=min(top_k, total),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except VectorStoreError:
            raise
        except Exception as exc:
            logger.error("ChromaDB query_similar failed (%s).", exc.__class__.__name__)
            raise VectorStoreError("Vector similarity search failed.") from exc

        ids_outer = raw.get("ids") or []
        if not ids_outer or not ids_outer[0]:
            return []

        ids = ids_outer[0]
        docs_outer = raw.get("documents") or [[]]
        metas_outer = raw.get("metadatas") or [[]]
        dists_outer = raw.get("distances") or [[]]

        docs = docs_outer[0] if docs_outer else []
        metas = metas_outer[0] if metas_outer else []
        dists = dists_outer[0] if dists_outer else []

        results: list[tuple[StoredVectorRecord, float]] = []
        for idx, cid in enumerate(ids):
            if idx >= len(dists) or dists[idx] is None:
                raise VectorStoreError("ChromaDB query response missing distance score.")
            dist = float(dists[idx])
            if not math.isfinite(dist):
                raise VectorStoreError("ChromaDB query returned non-finite distance score.")
            record = StoredVectorRecord(
                chunk_id=str(cid),
                document=docs[idx] if idx < len(docs) else None,
                embedding=None,
                metadata=dict(metas[idx]) if idx < len(metas) and metas[idx] else {},
            )
            results.append((record, dist))

        return results
