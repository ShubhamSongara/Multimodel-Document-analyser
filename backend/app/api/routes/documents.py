"""Document deletion API routes."""

import uuid

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.dependencies import get_db
from app.dependencies.auth import get_current_active_user
from app.models.user import User
from app.schemas.error import ErrorEnvelope
from app.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["Documents"])

_DELETE_RESPONSES = {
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
