"""Metadata normalization and validation for ChromaDB storage."""

from typing import Any

from app.chunking.metadata_schemas import ChunkMetadata
from app.core.exceptions import EmbeddingValidationError, VectorStoreValidationError
from app.embeddings.schemas import ChunkEmbeddingItem, EmbeddingStatus
from app.embeddings.validation import validate_embedding_vector
from app.vector_store.schemas import ChromaMetadataValue, VectorRecord, VectorStoreConfig

_REQUIRED_METADATA_KEYS = frozenset(
    {
        "chunk_id",
        "document_id",
        "workspace_id",
        "user_id",
        "chunk_index",
        "source_file",
        "chunk_type",
        "token_count",
        "embedding_model",
        "embedding_dimensions",
        "embedding_task_type",
    }
)


def validate_chroma_metadata_dict(
    metadata: dict[str, Any],
) -> dict[str, ChromaMetadataValue]:
    """Ensure every metadata value is a primitive supported by ChromaDB (never None)."""
    normalized: dict[str, ChromaMetadataValue] = {}
    for key, value in metadata.items():
        if value is None:
            raise VectorStoreValidationError(
                f"ChromaDB metadata field '{key}' must not be None."
            )
        if isinstance(value, (bool, int, float, str)):
            normalized[key] = value
        else:
            raise VectorStoreValidationError(
                f"Unsupported ChromaDB metadata type for '{key}': {type(value).__name__}."
            )

    missing = [k for k in _REQUIRED_METADATA_KEYS if k not in normalized]
    if missing:
        raise VectorStoreValidationError(
            f"Missing required ChromaDB metadata field(s): {', '.join(sorted(missing))}."
        )
    return normalized


def build_vector_record(
    chunk: ChunkMetadata,
    embedding_item: ChunkEmbeddingItem,
    *,
    config: VectorStoreConfig,
) -> VectorRecord:
    """Validate and normalize a Phase 5.3 chunk + Phase 6.1 embedding into a VectorRecord."""
    if chunk.chunk_id != embedding_item.chunk_id:
        raise VectorStoreValidationError(
            f"Chunk ID mismatch: metadata={chunk.chunk_id} vs embedding={embedding_item.chunk_id}."
        )
    if (
        chunk.document_id != embedding_item.document_id
        or chunk.workspace_id != embedding_item.workspace_id
        or chunk.user_id != embedding_item.user_id
    ):
        raise VectorStoreValidationError(
            f"Ownership ID mismatch for chunk_id={chunk.chunk_id}."
        )

    if not chunk.content.strip():
        raise VectorStoreValidationError(
            f"Chunk {chunk.chunk_id} has empty content and cannot be stored."
        )

    if embedding_item.status != EmbeddingStatus.SUCCESS:
        raise VectorStoreValidationError(
            f"Chunk {chunk.chunk_id} embedding status is "
            f"{embedding_item.status.value}, not SUCCESS."
        )

    if embedding_item.model_name != config.embedding_model:
        raise VectorStoreValidationError(
            f"Embedding model mismatch for chunk {chunk.chunk_id}: "
            f"expected {config.embedding_model!r}, got {embedding_item.model_name!r}."
        )
    if embedding_item.dimensions != config.embedding_dimensions:
        raise VectorStoreValidationError(
            f"Embedding dimensions mismatch for chunk {chunk.chunk_id}: "
            f"expected {config.embedding_dimensions}, got {embedding_item.dimensions}."
        )
    if embedding_item.task_type != config.embedding_task_type:
        raise VectorStoreValidationError(
            f"Embedding task_type mismatch for chunk {chunk.chunk_id}: "
            f"expected {config.embedding_task_type!r}, got {embedding_item.task_type!r}."
        )

    try:
        vector = validate_embedding_vector(
            embedding_item.embedding,
            expected_dimensions=config.embedding_dimensions,
        )
    except EmbeddingValidationError as exc:
        raise VectorStoreValidationError(str(exc)) from exc

    raw_meta: dict[str, ChromaMetadataValue] = {
        "chunk_id": str(chunk.chunk_id),
        "document_id": str(chunk.document_id),
        "workspace_id": str(chunk.workspace_id),
        "user_id": str(chunk.user_id),
        "chunk_index": int(chunk.chunk_index),
        "source_file": chunk.source_file,
        "chunk_type": chunk.chunk_type.value,
        "token_count": int(chunk.token_count),
        "embedding_model": embedding_item.model_name,
        "embedding_dimensions": int(embedding_item.dimensions),
        "embedding_task_type": embedding_item.task_type,
    }

    # Omit unavailable optional fields (never pass Python None to ChromaDB)
    if chunk.page_number is not None:
        raw_meta["page_number"] = int(chunk.page_number)
    if chunk.sheet_name is not None:
        raw_meta["sheet_name"] = chunk.sheet_name
    if chunk.row_start is not None:
        raw_meta["row_start"] = int(chunk.row_start)
    if chunk.row_end is not None:
        raw_meta["row_end"] = int(chunk.row_end)
    if chunk.section_heading is not None:
        raw_meta["section_heading"] = chunk.section_heading

    validated_meta = validate_chroma_metadata_dict(raw_meta)

    return VectorRecord(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        workspace_id=chunk.workspace_id,
        user_id=chunk.user_id,
        chunk_index=chunk.chunk_index,
        content=chunk.content,
        embedding=vector,
        metadata=validated_meta,
    )
