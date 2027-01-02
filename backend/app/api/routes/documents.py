"""Document deletion and authorized source preview API routes."""

import uuid
from typing import Any

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import ResourceNotFoundError
from app.database.dependencies import get_db
from app.dependencies.auth import get_current_active_user
from app.models.document_chunk import DocumentChunk
from app.models.user import User
from app.repositories.document_repository import DocumentRepository
from app.schemas.chat import DocumentSourcePreviewResponse
from app.schemas.document import DocumentStatusDetailResponse, ReprocessDocumentResponse
from app.schemas.error import ErrorEnvelope
from app.services.document_service import DocumentService
from app.services.processing_job_service import ProcessingJobService

router = APIRouter(prefix="/documents", tags=["Documents"])

_DELETE_RESPONSES: dict[int | str, dict[str, Any]] = {
    status.HTTP_401_UNAUTHORIZED: {
        "model": ErrorEnvelope,
        "description": "Authentication required or access token invalid/expired.",
    },
    status.HTTP_403_FORBIDDEN: {
        "model": ErrorEnvelope,
        "description": "Authenticated user account is inactive.",
    },
    status.HTTP_404_NOT_FOUND: {
        "model": ErrorEnvelope,
        "description": "Document not found or not owned by the authenticated user.",
    },
    status.HTTP_500_INTERNAL_SERVER_ERROR: {
        "model": ErrorEnvelope,
        "description": "Storage deletion failure.",
    },
}


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document",
    responses=_DELETE_RESPONSES,
)
async def delete_document(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Delete an owned document from secure storage and PostgreSQL."""
    DocumentService(db, settings).delete_document(
        document_id=document_id,
        user_id=current_user.id,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/{document_id}/preview",
    response_model=DocumentSourcePreviewResponse,
    status_code=status.HTTP_200_OK,
    summary="Authorized canonical source preview for a cited document or chunk",
)
def preview_document_source(
    document_id: uuid.UUID,
    chunk_id: uuid.UUID | None = Query(default=None),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> DocumentSourcePreviewResponse:
    """Return canonical chunk or document preview without exposing filesystem paths."""
    doc = DocumentRepository(db).get_by_id_and_user(
        document_id=document_id,
        user_id=current_user.id,
    )
    if doc is None:
        raise ResourceNotFoundError("Document not found.")

    target_chunk: DocumentChunk | None = None
    if chunk_id is not None:
        target_chunk = db.scalar(
            select(DocumentChunk).where(
                DocumentChunk.id == chunk_id,
                DocumentChunk.document_id == doc.id,
                DocumentChunk.user_id == current_user.id,
            )
        )
        if target_chunk is None:
            raise ResourceNotFoundError("Cited chunk not found in this document.")
    else:
        target_chunk = db.scalar(
            select(DocumentChunk)
            .where(
                DocumentChunk.document_id == doc.id,
                DocumentChunk.user_id == current_user.id,
            )
            .order_by(DocumentChunk.chunk_index.asc())
            .limit(1)
        )

    if target_chunk is not None:
        return DocumentSourcePreviewResponse(
            document_id=doc.id,
            document_name=doc.original_filename,
            file_extension=doc.file_extension,
            mime_type=doc.mime_type,
            status=doc.status,
            chunk_id=target_chunk.id,
            page_number=target_chunk.page_number,
            sheet_name=target_chunk.sheet_name,
            row_start=target_chunk.row_start,
            row_end=target_chunk.row_end,
            section_heading=target_chunk.section_heading,
            chunk_type=target_chunk.chunk_type,
            content=target_chunk.content,
            preview_kind="chunk_text",
        )

    return DocumentSourcePreviewResponse(
        document_id=doc.id,
        document_name=doc.original_filename,
        file_extension=doc.file_extension,
        mime_type=doc.mime_type,
        status=doc.status,
        chunk_id=None,
        content=(
            f"Document '{doc.original_filename}' ({doc.status}) has no processed text chunks "
            "available for inline preview yet."
        ),
        preview_kind="metadata_only",
    )


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Get document processing job stage and progress",
)
def get_document_processing_status(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DocumentStatusDetailResponse:
    """Return persisted document status and latest background job progress."""
    doc, job = ProcessingJobService(db, settings=settings).get_document_status(
        document_id=document_id,
        user_id=current_user.id,
    )
    return DocumentStatusDetailResponse(
        document_id=doc.id,
        status=doc.status,
        job_id=job.id if job else None,
        job_type=job.job_type if job else None,
        processing_status=job.status if job else None,
        current_stage=job.current_stage if job else None,
        progress_percentage=job.progress_percentage if job else 0,
        attempt_count=job.attempt_count if job else 0,
        max_attempts=job.max_attempts if job else 0,
        dispatch_status=job.dispatch_status if job else None,
        last_error_code=job.last_error_code if job else None,
        safe_error_message=job.safe_error_message if job else None,
        updated_at=job.updated_at if job else doc.updated_at,
    )


@router.post(
    "/{document_id}/reprocess",
    response_model=ReprocessDocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue document reprocessing",
)
def reprocess_document(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ReprocessDocumentResponse:
    """Queue a new background processing job for an owned document."""
    doc, job = ProcessingJobService(db, settings=settings).reprocess_document(
        document_id=document_id,
        user_id=current_user.id,
    )
    return ReprocessDocumentResponse(
        document_id=doc.id,
        job_id=job.id,
        status=doc.status,
        processing_status=job.status,
        current_stage=job.current_stage,
        message="Document reprocessing queued.",
    )
