"""Pydantic schemas and controlled operation contracts for Phase 11 Analytical Engine."""

import uuid
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ColumnDataType(StrEnum):
    """Normalized column data types detected by schema inspection."""

    NUMERIC = "numeric"
    TEXT = "text"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    MIXED = "mixed"
    EMPTY = "empty"


class ColumnSchemaInfo(BaseModel):
    """Inspected schema metadata for a single spreadsheet/CSV column."""

    model_config = ConfigDict(extra="forbid")

    original_name: str
    internal_name: str
    position: int = Field(ge=1)
    data_type: ColumnDataType
    non_null_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    is_duplicate_name: bool = False


class DatasetSchemaSummary(BaseModel):
    """Schema inspection summary for a loaded XLSX worksheet or CSV file."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID
    workspace_id: uuid.UUID
    user_id: uuid.UUID
    file_name: str
    file_type: Literal["xlsx", "csv"]
    sheet_name: str | None = None
    available_sheets: list[str] = Field(default_factory=list)
    total_rows: int = Field(ge=0)
    total_columns: int = Field(ge=0)
    columns: list[ColumnSchemaInfo] = Field(default_factory=list)
    numeric_columns: list[str] = Field(default_factory=list)
    text_columns: list[str] = Field(default_factory=list)
    boolean_columns: list[str] = Field(default_factory=list)
    datetime_columns: list[str] = Field(default_factory=list)
    mixed_columns: list[str] = Field(default_factory=list)
    encoding: str | None = None
    delimiter: str | None = None
    source_row_note: str = ""
    warnings: list[str] = Field(default_factory=list)


class QueryRouteType(StrEnum):
    """Phase 11.2 query classification routes."""

    DOCUMENT_QUERY = "DOCUMENT_QUERY"
    DATA_ANALYSIS_QUERY = "DATA_ANALYSIS_QUERY"
    MIXED_QUERY = "MIXED_QUERY"
    AMBIGUOUS_QUERY = "AMBIGUOUS_QUERY"


class QueryClassificationResult(BaseModel):
    """Validated classification output from QueryClassifier."""

    model_config = ConfigDict(extra="forbid")

    route: QueryRouteType
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    target_document_ids: list[uuid.UUID] = Field(default_factory=list)
    target_sheet_name: str | None = None
    wants_chart: bool = False
    clarification_prompt: str | None = None


class AnalyticalOperationType(StrEnum):
    """Allowlisted Phase 11.3 analytical operations."""

    FILTER = "filter"
    SORT = "sort"
    AGGREGATE = "aggregate"
    GROUP_AGGREGATE = "group_aggregate"
    PERCENTAGE_OF_TOTAL = "percentage_of_total"
    PERCENTAGE_CHANGE = "percentage_change"
    DATE_ANALYSIS = "date_analysis"
    DESCRIPTIVE_STATS = "descriptive_stats"


class FilterOperator(StrEnum):
    """Allowlisted filter comparison operators."""

    EQ = "eq"
    NEQ = "neq"
    GT = "gt"
    GTE = "gte"
    LT = "lt"
    LTE = "lte"
    CONTAINS = "contains"
    STARTS_WITH = "starts_with"
    ENDS_WITH = "ends_with"
    DATE_RANGE = "date_range"


class AggregationFunction(StrEnum):
    """Allowlisted aggregation functions."""

    SUM = "sum"
    MEAN = "mean"
    MEDIAN = "median"
    MIN = "min"
    MAX = "max"
    COUNT = "count"
    STD = "std"


class SortDirection(StrEnum):
    """Sort direction."""

    ASC = "asc"
    DESC = "desc"


class DateGranularity(StrEnum):
    """Supported date grouping granularities."""

    MONTH = "month"
    YEAR = "year"


class FilterCondition(BaseModel):
    """Single validated filter predicate."""

    model_config = ConfigDict(extra="forbid")

    column: str = Field(min_length=1)
    operator: FilterOperator
    value: Any
    end_value: Any | None = None


class SortSpec(BaseModel):
    """Single validated sort clause."""

    model_config = ConfigDict(extra="forbid")

    column: str = Field(min_length=1)
    direction: SortDirection = SortDirection.ASC


class AggregationSpec(BaseModel):
    """Single validated aggregation clause."""

    model_config = ConfigDict(extra="forbid")

    column: str = Field(min_length=1)
    function: AggregationFunction
    alias: str | None = None


class AnalyticalPlan(BaseModel):
    """Strict Pydantic analytical execution plan (no arbitrary code allowed)."""

    model_config = ConfigDict(extra="forbid")

    operation: AnalyticalOperationType
    sheet_name: str | None = None
    filters: list[FilterCondition] = Field(default_factory=list)
    group_by: list[str] = Field(default_factory=list)
    aggregations: list[AggregationSpec] = Field(default_factory=list)
    sort_by: list[SortSpec] = Field(default_factory=list)
    value_column: str | None = None
    date_column: str | None = None
    date_granularity: DateGranularity | None = None
    limit: int | None = Field(default=None, ge=1, le=5000)


class SourceRowRef(BaseModel):
    """Explicit original source-row reference preserved across operations."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID
    file_name: str
    sheet_name: str | None = None
    row_numbers: list[int] = Field(default_factory=list)
    total_matching_rows: int = Field(default=0, ge=0)
    truncated: bool = False
    note: str | None = None


class CalculationExplanation(BaseModel):
    """Reproducible explanation of how a calculation was performed."""

    model_config = ConfigDict(extra="forbid")

    question: str
    document_id: uuid.UUID
    file_name: str
    sheet_name: str | None = None
    operation: AnalyticalOperationType
    columns_used: list[str] = Field(default_factory=list)
    filters_applied: list[str] = Field(default_factory=list)
    grouping: list[str] = Field(default_factory=list)
    aggregations: list[str] = Field(default_factory=list)
    missing_value_handling: str
    records_considered: int = Field(ge=0)
    records_excluded: int = Field(ge=0)
    summary_text: str


class ChartType(StrEnum):
    """Supported Phase 11.5 visualization types."""

    BAR = "bar"
    LINE = "line"
    PIE = "pie"
    SCATTER = "scatter"


class ChartSeriesItem(BaseModel):
    """Single Y-axis series definition for a chart."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1)
    label: str = Field(min_length=1)


class ChartSpecification(BaseModel):
    """Controlled, validated chart specification returned to React."""

    model_config = ConfigDict(extra="forbid")

    chart_type: ChartType
    title: str = Field(min_length=1)
    x_axis_field: str = Field(min_length=1)
    x_axis_label: str = Field(min_length=1)
    y_axis_field: str = Field(min_length=1)
    y_axis_label: str = Field(min_length=1)
    series: list[ChartSeriesItem] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)
    data: list[dict[str, Any]] = Field(default_factory=list)
    source_file: str
    sheet_name: str | None = None
    source_references: SourceRowRef | None = None


class AnalyticalExecutionResult(BaseModel):
    """Complete result returned by PandasAnalyticalEngine."""

    model_config = ConfigDict(extra="forbid")

    document_id: uuid.UUID
    file_name: str
    sheet_name: str | None = None
    plan: AnalyticalPlan
    answer_text: str
    scalar_value: float | int | str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    total_output_rows: int = Field(ge=0)
    truncated: bool = False
    explanation: CalculationExplanation
    source_references: SourceRowRef
    chart_spec: ChartSpecification | None = None
    warnings: list[str] = Field(default_factory=list)


class AnalyticalQueryRequest(BaseModel):
    """API request payload for POST /workspaces/{workspace_id}/analytics/query."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, max_length=2000)
    document_id: uuid.UUID | None = None
    sheet_name: str | None = Field(default=None, max_length=255)
    plan: AnalyticalPlan | None = None
    include_chart: bool = True

    @field_validator("question")
    @classmethod
    def validate_question_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank.")
        return cleaned


class AnalyticalQueryResponse(BaseModel):
    """API response payload for analytical queries."""

    model_config = ConfigDict(extra="forbid")

    workspace_id: uuid.UUID
    route: QueryRouteType
    classification: QueryClassificationResult
    dataset_schema: DatasetSchemaSummary | None = None
    result: AnalyticalExecutionResult | None = None
    warnings: list[str] = Field(default_factory=list)
