"""Repository for persisting and querying Stage 5.3 DocumentChunk records."""

import uuid
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.chunking.metadata_schemas import ChunkMetadata
from app.models.document import Document
from app.models.document_chunk import DocumentChunk


class DocumentChunkRepository:
    """Encapsulates SQLAlchemy persistence and ownership queries for DocumentChunk."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def replace_document_chunks(
        self,
        *,
        document: Document,
        chunks: list[ChunkMetadata],
        extra_metadata_by_index: dict[int, dict[str, Any]] | None = None,
    ) -> list[DocumentChunk]:
        """Replace all persisted chunks for an owned document atomically in the session."""
        self._db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id == document.id,
                DocumentChunk.user_id == document.user_id,
            )
        )

        orm_chunks: list[DocumentChunk] = []
        for item in chunks:
            if (
                item.document_id != document.id
                or item.workspace_id != document.workspace_id
                or item.user_id != document.user_id
            ):
                raise ValueError("ChunkMetadata ownership does not match target Document.")

            extra = (
                extra_metadata_by_index.get(item.chunk_index, {})
                if extra_metadata_by_index
                else {}
            )
            chunk_meta_payload = {
                "source_file": item.source_file,
                **extra,
            }

            orm_chunk = DocumentChunk(
                id=item.chunk_id,
                document_id=item.document_id,
                workspace_id=item.workspace_id,
                user_id=item.user_id,
                chunk_index=item.chunk_index,
                content=item.content,
                chunk_metadata=chunk_meta_payload,
                page_number=item.page_number,
                sheet_name=item.sheet_name,
                row_start=item.row_start,
                row_end=item.row_end,
                section_heading=item.section_heading,
                chunk_type=item.chunk_type.value,
                token_count=item.token_count,
            )
            self._db.add(orm_chunk)
            orm_chunks.append(orm_chunk)

        self._db.flush()
        return orm_chunks

    def list_by_document_and_user(
        self,
        *,
        document_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> list[DocumentChunk]:
        """Return all persisted chunks for an owned document ordered by chunk_index."""
        stmt = (
            select(DocumentChunk)
            .where(
                DocumentChunk.document_id == document_id,
                DocumentChunk.user_id == user_id,
            )
            .order_by(DocumentChunk.chunk_index.asc())
        )
        return list(self._db.scalars(stmt).all())
