"""Pydantic schemas for workspace management requests and responses."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

WORKSPACE_NAME_MAX_LENGTH = 120
WORKSPACE_DESCRIPTION_MAX_LENGTH = 2000


class WorkspaceCreate(BaseModel):
    """Request payload for creating a workspace."""

    name: str = Field(..., min_length=1, max_length=WORKSPACE_NAME_MAX_LENGTH)
    description: str | None = Field(default=None, max_length=WORKSPACE_DESCRIPTION_MAX_LENGTH)

    @field_validator("name", mode="before")
    @classmethod
    def validate_and_trim_name(cls, value: object) -> str:
        """Trim leading/trailing whitespace and reject empty or whitespace-only names."""
        if not isinstance(value, str):
            raise ValueError("Workspace name must be a string.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Workspace name must not be empty.")
        if len(cleaned) > WORKSPACE_NAME_MAX_LENGTH:
            raise ValueError(
                f"Workspace name must be at most {WORKSPACE_NAME_MAX_LENGTH} characters."
            )
        return cleaned

    @field_validator("description", mode="before")
    @classmethod
    def trim_description(cls, value: object) -> str | None:
        """Trim optional description whitespace and normalize empty string to None."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Workspace description must be a string.")
        cleaned = value.strip()
        return cleaned or None


class WorkspaceUpdate(BaseModel):
    """Request payload for renaming or updating an existing workspace."""

    name: str | None = Field(default=None, max_length=WORKSPACE_NAME_MAX_LENGTH)
    description: str | None = Field(default=None, max_length=WORKSPACE_DESCRIPTION_MAX_LENGTH)

    @field_validator("name", mode="before")
    @classmethod
    def validate_optional_name(cls, value: object) -> str | None:
        """Trim name and reject empty or whitespace-only values when provided."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Workspace name must be a string.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Workspace name must not be empty.")
        if len(cleaned) > WORKSPACE_NAME_MAX_LENGTH:
            raise ValueError(
                f"Workspace name must be at most {WORKSPACE_NAME_MAX_LENGTH} characters."
            )
        return cleaned

    @field_validator("description", mode="before")
    @classmethod
    def trim_optional_description(cls, value: object) -> str | None:
        """Trim optional description whitespace and normalize empty string to None."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Workspace description must be a string.")
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def reject_explicit_null_name(self) -> "WorkspaceUpdate":
        """Reject explicit null for name when included in PATCH payload."""
        if "name" in self.model_fields_set and self.name is None:
            raise ValueError("Workspace name must not be null or empty.")
        return self


class WorkspaceResponse(BaseModel):
    """Public workspace representation serialized from SQLAlchemy Workspace model."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    description: str | None
    user_id: uuid.UUID
    created_at: datetime
    updated_at: datetime
