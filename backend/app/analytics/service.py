"""Orchestration service for Phase 11 Excel & CSV Analytical Engine."""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.analytics.charts import ChartSpecGenerator
from app.analytics.classifier import QueryClassifier, WorkspaceDocInfo
from app.analytics.engine import PandasAnalyticalEngine
from app.analytics.exceptions import AnalyticsValidationError
from app.analytics.loader import DatasetSchemaSummary, SpreadsheetDataLoader
from app.analytics.plan_builder import AnalyticalPlanBuilder
from app.analytics.schemas import (
    AnalyticalPlan,
    AnalyticalQueryResponse,
    QueryClassificationResult,
    QueryRouteType,
)
from app.core.config import Settings, get_settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import ResourceNotFoundError
from app.models.document import Document
from app.models.workspace import Workspace


class AnalyticalService:
    """Coordinates classification, data loading, plan building, execution, and charting."""

    def __init__(
        self,
        db: Session,
        *,
        loader: SpreadsheetDataLoader | None = None,
        classifier: QueryClassifier | None = None,
        plan_builder: AnalyticalPlanBuilder | None = None,
        engine: PandasAnalyticalEngine | None = None,
        chart_generator: ChartSpecGenerator | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._loader = loader or SpreadsheetDataLoader(db, settings=self._settings)
        self._classifier = classifier or QueryClassifier()
        self._plan_builder = plan_builder or AnalyticalPlanBuilder()
        self._engine = engine or PandasAnalyticalEngine(settings=self._settings)
        self._charts = chart_generator or ChartSpecGenerator(settings=self._settings)

    def _get_workspace_docs(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
    ) -> list[WorkspaceDocInfo]:
        workspace = self._db.scalar(
            select(Workspace).where(
                Workspace.id == workspace_id,
                Workspace.user_id == user_id,
            )
        )
        if workspace is None:
            raise ResourceNotFoundError("Workspace not found.")

        docs = list(
            self._db.scalars(
                select(Document).where(
                    Document.workspace_id == workspace_id,
                    Document.user_id == user_id,
                    Document.status == DocumentStatus.COMPLETED,
                )
            ).all()
        )
        return [
            WorkspaceDocInfo(
                id=d.id,
                original_filename=d.original_filename,
                file_extension=d.file_extension,
            )
            for d in docs
        ]

    def classify_query(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        question: str,
        document_ids: list[uuid.UUID] | None = None,
        sheet_name: str | None = None,
    ) -> QueryClassificationResult:
        """Classify a user query against authorized workspace documents."""
        docs = self._get_workspace_docs(user_id=user_id, workspace_id=workspace_id)
        return self._classifier.classify(
            question=question,
            workspace_documents=docs,
            selected_document_ids=document_ids,
            explicit_sheet_name=sheet_name,
        )

    def inspect_document_schema(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        document_id: uuid.UUID,
        sheet_name: str | None = None,
    ) -> DatasetSchemaSummary:
        """Load and inspect schema for an authorized XLSX/CSV document."""
        loaded = self._loader.load_document(
            user_id=user_id,
            workspace_id=workspace_id,
            document_id=document_id,
            sheet_name=sheet_name,
        )
        return loaded.schema

    def run_query(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        question: str,
        document_id: uuid.UUID | None = None,
        sheet_name: str | None = None,
        plan: AnalyticalPlan | None = None,
        include_chart: bool = True,
    ) -> AnalyticalQueryResponse:
        """Classify and execute an analytical query on a workspace spreadsheet."""
        doc_scope = [document_id] if document_id is not None else None
        classification = self.classify_query(
            user_id=user_id,
            workspace_id=workspace_id,
            question=question,
            document_ids=doc_scope,
            sheet_name=sheet_name,
        )

        # If caller supplied an explicit plan + document_id, allow direct analytical execution.
        if plan is not None and document_id is not None:
            classification = classification.model_copy(
                update={
                    "route": QueryRouteType.DATA_ANALYSIS_QUERY,
                    "target_document_ids": [document_id],
                    "target_sheet_name": sheet_name or plan.sheet_name,
                }
            )

        if classification.route in {QueryRouteType.DOCUMENT_QUERY, QueryRouteType.AMBIGUOUS_QUERY}:
            return AnalyticalQueryResponse(
                workspace_id=workspace_id,
                route=classification.route,
                classification=classification,
                warnings=(
                    [classification.clarification_prompt]
                    if classification.clarification_prompt
                    else []
                ),
            )

        if not classification.target_document_ids:
            raise AnalyticsValidationError("No target spreadsheet document could be resolved.")

        target_doc_id = classification.target_document_ids[0]
        target_sheet = sheet_name or classification.target_sheet_name
        loaded = self._loader.load_document(
            user_id=user_id,
            workspace_id=workspace_id,
            document_id=target_doc_id,
            sheet_name=target_sheet,
        )

        exec_plan = plan or self._plan_builder.build_plan(
            question=question,
            dataset=loaded,
            use_llm_fallback=True,
        )
        result = self._engine.execute(
            dataset=loaded,
            plan=exec_plan,
            question=question,
        )

        warnings = list(result.warnings)
        if include_chart:
            try:
                chart_spec = self._charts.generate(result=result, question=question)
                if chart_spec is not None:
                    result = result.model_copy(update={"chart_spec": chart_spec})
            except AnalyticsValidationError as exc:
                warnings.append(f"Chart skipped: {exc.message}")

        return AnalyticalQueryResponse(
            workspace_id=workspace_id,
            route=classification.route,
            classification=classification,
            dataset_schema=loaded.schema,
            result=result,
            warnings=list(dict.fromkeys(warnings)),
        )
