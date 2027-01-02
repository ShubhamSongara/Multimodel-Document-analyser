"""Phase 11.5 controlled chart specification generator and validator."""

import re

from app.analytics.exceptions import AnalyticsValidationError
from app.analytics.schemas import (
    AnalyticalExecutionResult,
    AnalyticalOperationType,
    ChartSeriesItem,
    ChartSpecification,
    ChartType,
)
from app.core.config import Settings, get_settings

_PIE_RE = re.compile(r"\b(pie\s+chart|share|percentage\s+of\s+total)\b", re.IGNORECASE)
_LINE_RE = re.compile(r"\b(line\s+chart|trend|over\s+time|monthly|yearly)\b", re.IGNORECASE)
_SCATTER_RE = re.compile(r"\b(scatter|correlation|vs\.?)\b", re.IGNORECASE)


class ChartSpecGenerator:
    """Builds and validates controlled ChartSpecification objects from analytical results."""

    def __init__(self, *, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def generate(
        self,
        *,
        result: AnalyticalExecutionResult,
        question: str,
        requested_chart_type: ChartType | None = None,
    ) -> ChartSpecification | None:
        """Generate a validated ChartSpecification, or None if result is single-scalar."""
        if not result.rows or len(result.columns) < 2:
            return None

        # Single-row aggregate or descriptive stats don't need a multi-point chart unless requested
        if len(result.rows) < 2 and requested_chart_type is None:
            return None

        if len(result.rows) > self._settings.ANALYTICS_MAX_CHART_POINTS:
            raise AnalyticsValidationError(
                f"Chart data has {len(result.rows)} points, exceeding the maximum allowed "
                f"({self._settings.ANALYTICS_MAX_CHART_POINTS}). Apply a filter or limit."
            )

        chart_type = requested_chart_type or self._infer_chart_type(result, question)
        x_field = result.columns[0]
        # Pick first numeric-valued column after x_field for y_axis_field
        y_field = self._pick_y_field(result, x_field)
        if y_field is None:
            return None

        valid_rows = [
            row
            for row in result.rows
            if row.get(x_field) is not None and isinstance(row.get(y_field), (int, float))
        ]
        if not valid_rows:
            return None

        labels = [str(row[x_field]) for row in valid_rows]
        title = f"{y_field.replace('_', ' ').title()} by {x_field.replace('_', ' ').title()}"
        if result.sheet_name:
            title = f"{title} ({result.sheet_name})"

        return ChartSpecification(
            chart_type=chart_type,
            title=title,
            x_axis_field=x_field,
            x_axis_label=x_field.replace("_", " ").title(),
            y_axis_field=y_field,
            y_axis_label=y_field.replace("_", " ").title(),
            series=[ChartSeriesItem(key=y_field, label=y_field.replace("_", " ").title())],
            labels=labels,
            data=valid_rows,
            source_file=result.file_name,
            sheet_name=result.sheet_name,
            source_references=result.source_references,
        )

    def _infer_chart_type(self, result: AnalyticalExecutionResult, question: str) -> ChartType:
        if result.plan.operation == AnalyticalOperationType.DATE_ANALYSIS or _LINE_RE.search(
            question
        ):
            return ChartType.LINE
        if (
            result.plan.operation == AnalyticalOperationType.PERCENTAGE_OF_TOTAL
            or _PIE_RE.search(question)
        ) and len(result.rows) <= 10:
            return ChartType.PIE
        if _SCATTER_RE.search(question):
            return ChartType.SCATTER
        return ChartType.BAR

    def _pick_y_field(self, result: AnalyticalExecutionResult, x_field: str) -> str | None:
        # Prefer percentage_of_total for pie/percentage results if present
        if "percentage_of_total" in result.columns and x_field != "percentage_of_total":
            return "percentage_of_total"
        for col in result.columns:
            if col == x_field or col == "source_row":
                continue
            if any(isinstance(r.get(col), (int, float)) for r in result.rows):
                return col
        return None
