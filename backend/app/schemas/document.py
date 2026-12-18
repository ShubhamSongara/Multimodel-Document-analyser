"""Pydantic schemas for document metadata API responses."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentResponse(BaseModel):
    """Document metadata representation matching the Document ORM model."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    workspace_id: uuid.UUID
    user_id: uuid.UUID
    original_filename: str
    stored_filename: str | None
    file_extension: str
    mime_type: str
    file_size_bytes: int
    storage_path: str | None
    checksum: str | None
    status: str
    created_at: datetime
    updated_at: datetime
