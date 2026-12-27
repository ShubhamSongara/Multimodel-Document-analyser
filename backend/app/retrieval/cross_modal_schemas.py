"""Pydantic schemas and modality mappings for Phase 10 Stage 10.4 Cross-Modal Retrieval."""

import uuid
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.retrieval.schemas import HybridRetrievedChunkItem


class CrossModalOperation(StrEnum):
    """High-level reasoning/retrieval operation inferred from a user question."""

    EXPLANATION = "EXPLANATION"
    COMPARISON = "COMPARISON"
    SUMMARIZATION = "SUMMARIZATION"
    COMBINATION = "COMBINATION"
    SINGLE_SOURCE = "SINGLE_SOURCE"


class ModalityGroup(StrEnum):
    """Normalized document modality groups supported by the platform."""

    PDF = "pdf"
    SPREADSHEET = "spreadsheet"
    IMAGE = "image"
    DOCX = "docx"
    TEXT = "text"


EXTENSION_TO_MODALITY: dict[str, ModalityGroup] = {
    ".pdf": ModalityGroup.PDF,
    ".xlsx": ModalityGroup.SPREADSHEET,
    ".csv": ModalityGroup.SPREADSHEET,
    ".png": ModalityGroup.IMAGE,
    ".jpg": ModalityGroup.IMAGE,
    ".jpeg": ModalityGroup.IMAGE,
    ".docx": ModalityGroup.DOCX,
    ".txt": ModalityGroup.TEXT,
    ".md": ModalityGroup.TEXT,
    ".markdown": ModalityGroup.TEXT,
}


def modality_for_extension(file_extension: str | None) -> ModalityGroup | None:
    """Map a document file extension to its normalized ModalityGroup."""
    if not file_extension:
        return None
    normalized = file_extension.strip().lower()
    if not normalized.startswith("."):
        normalized = f".{normalized}"
    return EXTENSION_TO_MODALITY.get(normalized)


class CrossModalQueryPlan(BaseModel):
    """Structured query plan produced by CrossModalQueryPlanner."""

    model_config = ConfigDict(extra="forbid")

    operation: CrossModalOperation = CrossModalOperation.SINGLE_SOURCE
    is_multi_source: bool = False
    target_modalities: list[ModalityGroup] = Field(default_factory=list)
    target_filenames: list[str] = Field(default_factory=list)
    target_sheet_names: list[str] = Field(default_factory=list)
    target_sections: list[str] = Field(default_factory=list)
    sub_queries: dict[str, str] = Field(default_factory=dict)
    planner_source: Literal["deterministic", "llm"] = "deterministic"


class SourceCoverageItem(BaseModel):
    """Coverage status for a single requested modality or document source."""

    model_config = ConfigDict(extra="forbid")

    source_label: str
    modality: ModalityGroup | None = None
    document_ids: list[uuid.UUID] = Field(default_factory=list)
    retrieved_count: int = Field(default=0, ge=0)
    status: Literal["covered", "missing", "failed"]
    error: str | None = None


class CrossModalRetrievalRequest(BaseModel):
    """Request body for Stage 10.4 cross-modal retrieval."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=2000)
    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=50)
    top_k: int | None = Field(default=None, ge=1, le=50)
    allow_partial: bool | None = None
    sheet_name: str | None = Field(default=None, max_length=255)

    @field_validator("query")
    @classmethod
    def validate_query_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Query must not be blank.")
        return stripped


class CrossModalRetrievalResponse(BaseModel):
    """Normalized cross-modal retrieval response preserving provenance and coverage."""

    model_config = ConfigDict(extra="forbid")

    workspace_id: uuid.UUID
    query: str
    top_k: int = Field(ge=1)
    total_results: int = Field(ge=0)
    plan: CrossModalQueryPlan
    requested_sources: list[str] = Field(default_factory=list)
    covered_sources: list[str] = Field(default_factory=list)
    missing_sources: list[str] = Field(default_factory=list)
    failed_sources: list[str] = Field(default_factory=list)
    source_coverage: list[SourceCoverageItem] = Field(default_factory=list)
    is_partial: bool = False
    warnings: list[str] = Field(default_factory=list)
    results: list[HybridRetrievedChunkItem] = Field(default_factory=list)
