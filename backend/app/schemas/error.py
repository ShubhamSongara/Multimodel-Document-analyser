"""Pydantic error response schemas for OpenAPI documentation."""

from typing import Any

from pydantic import BaseModel


class ErrorDetail(BaseModel):
    """Standardized error detail payload."""

    code: str
    message: str
    details: Any = None


class ErrorEnvelope(BaseModel):
    """Top-level error envelope returned by centralized exception handlers."""

    error: ErrorDetail
