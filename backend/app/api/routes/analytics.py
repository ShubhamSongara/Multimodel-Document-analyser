"""Authenticated Phase 11 Excel and CSV Analytical Engine API endpoints."""

import uuid

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.analytics.plan_builder import AnalyticalPlanBuilder
from app.analytics.schemas import (
    AnalyticalQueryRequest,
    AnalyticalQueryResponse,
    DatasetSchemaSummary,
)
from app.analytics.service import AnalyticalService
from app.core.config import Settings, get_settings
from app.database.dependencies import get_db
from app.dependencies.auth import get_current_user
from app.generation.llm_service import GeminiGenerationService
from app.models.user import User

router = APIRouter(prefix="/workspaces", tags=["Analytics"])


def get_analytical_service(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AnalyticalService:
    """Construct AnalyticalService with centralized settings and Gemini plan fallback."""
    llm_service = GeminiGenerationService(settings=settings)
    return AnalyticalService(
        db,
        plan_builder=AnalyticalPlanBuilder(llm_service=llm_service),
        settings=settings,
    )


@router.post(
    "/{workspace_id}/analytics/query",
    response_model=AnalyticalQueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Run a controlled analytical query on an uploaded XLSX or CSV document",
)
def run_analytical_query(
    workspace_id: uuid.UUID,
    payload: AnalyticalQueryRequest,
    current_user: User = Depends(get_current_user),
    service: AnalyticalService = Depends(get_analytical_service),
) -> AnalyticalQueryResponse:
    """Classify, validate, execute, and optionally chart an analytical spreadsheet query."""
    return service.run_query(
        user_id=current_user.id,
        workspace_id=workspace_id,
        question=payload.question,
        document_id=payload.document_id,
        sheet_name=payload.sheet_name,
        plan=payload.plan,
        include_chart=payload.include_chart,
    )


@router.get(
    "/{workspace_id}/analytics/documents/{document_id}/schema",
    response_model=DatasetSchemaSummary,
    status_code=status.HTTP_200_OK,
    summary="Inspect columns, data types, and sheet names for an XLSX/CSV document",
)
def inspect_spreadsheet_schema(
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
    sheet_name: str | None = Query(default=None, max_length=255),
    current_user: User = Depends(get_current_user),
    service: AnalyticalService = Depends(get_analytical_service),
) -> DatasetSchemaSummary:
    """Return schema inspection metadata for an authorized XLSX or CSV document."""
    return service.inspect_document_schema(
        user_id=current_user.id,
        workspace_id=workspace_id,
        document_id=document_id,
        sheet_name=sheet_name,
    )
