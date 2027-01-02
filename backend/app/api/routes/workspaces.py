"""Workspace management and workspace document metadata API routes."""

import uuid

from fastapi import APIRouter, Depends, File, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.dependencies import get_db
from app.dependencies.auth import get_current_active_user
from app.models.user import User
from app.repositories.processing_job_repository import ProcessingJobRepository
from app.schemas.document import DocumentResponse
from app.schemas.error import ErrorEnvelope
from app.schemas.workspace import WorkspaceCreate, WorkspaceResponse, WorkspaceUpdate
from app.services.document_service import DocumentService
from app.services.workspace_service import WorkspaceService

router = APIRouter(prefix="/workspaces", tags=["Workspaces"])

_AUTH_RESPONSES = {
    status.HTTP_401_UNAUTHORIZED: {
        "model": ErrorEnvelope,
        "description": "Authentication required or access token invalid/expired.",
    },
    status.HTTP_403_FORBIDDEN: {
        "model": ErrorEnvelope,
        "description": "Authenticated user account is inactive.",
    },
}

_ITEM_RESPONSES = {
    **_AUTH_RESPONSES,
    status.HTTP_404_NOT_FOUND: {
        "model": ErrorEnvelope,
        "description": "Workspace not found or not owned by the authenticated user.",
    },
}


@router.post(
    "",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new workspace",
    responses=_AUTH_RESPONSES,
)
async def create_workspace(
    payload: WorkspaceCreate,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> WorkspaceResponse:
    """Create a workspace owned by the authenticated user."""
    workspace = WorkspaceService(db).create_workspace(current_user.id, payload)
    return WorkspaceResponse.model_validate(workspace)


@router.get(
    "",
    response_model=list[WorkspaceResponse],
    status_code=status.HTTP_200_OK,
    summary="List user workspaces",
    responses=_AUTH_RESPONSES,
)
async def list_workspaces(
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> list[WorkspaceResponse]:
    """Return all workspaces owned by the authenticated user."""
    workspaces = WorkspaceService(db).get_user_workspaces(current_user.id)
    return [WorkspaceResponse.model_validate(ws) for ws in workspaces]


@router.get(
    "/{workspace_id}",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_200_OK,
    summary="Get workspace details",
    responses=_ITEM_RESPONSES,
)
async def get_workspace(
    workspace_id: uuid.UUID,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> WorkspaceResponse:
    """Retrieve one workspace owned by the authenticated user."""
    workspace = WorkspaceService(db).get_workspace_by_id(workspace_id, current_user.id)
    return WorkspaceResponse.model_validate(workspace)


@router.patch(
    "/{workspace_id}",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_200_OK,
    summary="Rename or update a workspace",
    responses=_ITEM_RESPONSES,
)
async def update_workspace(
    workspace_id: uuid.UUID,
    payload: WorkspaceUpdate,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> WorkspaceResponse:
    """Rename or update an owned workspace."""
    workspace = WorkspaceService(db).update_workspace(workspace_id, current_user.id, payload)
    return WorkspaceResponse.model_validate(workspace)


@router.delete(
    "/{workspace_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a workspace",
    responses=_ITEM_RESPONSES,
)
async def delete_workspace(
    workspace_id: uuid.UUID,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> Response:
    """Delete an owned workspace and its cascaded dependent records."""
    WorkspaceService(db).delete_workspace(workspace_id, current_user.id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _serialize_document_with_job(doc, job) -> DocumentResponse:
    base = DocumentResponse.model_validate(doc)
    if job is None:
        return base
    return base.model_copy(
        update={
            "processing_status": job.status,
            "processing_stage": job.current_stage,
            "progress_percentage": job.progress_percentage,
            "processing_error": job.safe_error_message,
            "active_job_id": job.id,
        }
    )


@router.get(
    "/{workspace_id}/documents",
    response_model=list[DocumentResponse],
    status_code=status.HTTP_200_OK,
    summary="List documents in a workspace",
    responses=_ITEM_RESPONSES,
)
def list_workspace_documents(
    workspace_id: uuid.UUID,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
) -> list[DocumentResponse]:
    """Return document metadata records belonging to an owned workspace."""
    documents = WorkspaceService(db).list_workspace_documents(workspace_id, current_user.id)
    latest_jobs = ProcessingJobRepository(db).list_latest_by_document_ids(
        document_ids=[d.id for d in documents],
        user_id=current_user.id,
    )
    return [
        _serialize_document_with_job(doc, latest_jobs.get(doc.id))
        for doc in documents
    ]


@router.post(
    "/{workspace_id}/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document to a workspace",
    responses={
        **_ITEM_RESPONSES,
        status.HTTP_400_BAD_REQUEST: {
            "model": ErrorEnvelope,
            "description": "Empty, malformed, or invalid file content.",
        },
        status.HTTP_413_CONTENT_TOO_LARGE: {
            "model": ErrorEnvelope,
            "description": "Uploaded file exceeds MAX_UPLOAD_SIZE_BYTES.",
        },
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {
            "model": ErrorEnvelope,
            "description": "Unsupported file extension.",
        },
    },
)
async def upload_workspace_document(
    workspace_id: uuid.UUID,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DocumentResponse:
    """Validate, securely store, and persist metadata for an uploaded document."""
    document = await DocumentService(db, settings).upload_document(
        workspace_id=workspace_id,
        user_id=current_user.id,
        upload_file=file,
    )
    latest_job = ProcessingJobRepository(db).get_latest_by_document_and_user(
        document_id=document.id,
        user_id=current_user.id,
    )
    return _serialize_document_with_job(document, latest_job)
