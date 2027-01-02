"""Pydantic schemas for document metadata API responses."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentResponse(BaseModel):
    """Public document metadata representation (never exposes internal storage paths)."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    workspace_id: uuid.UUID
    user_id: uuid.UUID
    original_filename: str
    file_extension: str
    mime_type: str
    file_size_bytes: int
    checksum: str | None
    status: str
    processing_status: str | None = None
    processing_stage: str | None = None
    progress_percentage: int | None = None
    processing_error: str | None = None
    active_job_id: uuid.UUID | None = None
    created_at: datetime
    updated_at: datetime


class DocumentStatusDetailResponse(BaseModel):
    """Detailed processing job progress and status for a single document."""

    model_config = ConfigDict(from_attributes=True)

    document_id: uuid.UUID
    status: str
    job_id: uuid.UUID | None = None
    job_type: str | None = None
    processing_status: str | None = None
    current_stage: str | None = None
    progress_percentage: int = 0
    attempt_count: int = 0
    max_attempts: int = 0
    dispatch_status: str | None = None
    last_error_code: str | None = None
    safe_error_message: str | None = None
    updated_at: datetime


class ReprocessDocumentResponse(BaseModel):
    """Response returned when a document reprocessing job is queued."""

    document_id: uuid.UUID
    job_id: uuid.UUID
    status: str
    processing_status: str
    current_stage: str
    message: str
