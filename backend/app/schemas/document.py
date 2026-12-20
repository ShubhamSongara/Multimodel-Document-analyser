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
    created_at: datetime
    updated_at: datetime
