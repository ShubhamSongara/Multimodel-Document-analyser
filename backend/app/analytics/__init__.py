"""Phase 11 Excel and CSV Analytical Engine package."""

from app.analytics.charts import ChartSpecGenerator
from app.analytics.classifier import QueryClassifier, WorkspaceDocInfo
from app.analytics.engine import PandasAnalyticalEngine
from app.analytics.exceptions import AnalyticsExecutionError as AnalyticsExecutionError
from app.analytics.exceptions import AnalyticsValidationError as AnalyticsValidationError
from app.analytics.loader import LoadedDataset, SpreadsheetDataLoader
from app.analytics.plan_builder import AnalyticalPlanBuilder
from app.analytics.schemas import (
    AggregationFunction,
    AggregationSpec,
    AnalyticalExecutionResult,
    AnalyticalOperationType,
    AnalyticalPlan,
    AnalyticalQueryRequest,
    AnalyticalQueryResponse,
    CalculationExplanation,
    ChartSeriesItem,
    ChartSpecification,
    ChartType,
    ColumnDataType,
    ColumnSchemaInfo,
    DatasetSchemaSummary,
    DateGranularity,
    FilterCondition,
    FilterOperator,
    QueryClassificationResult,
    QueryRouteType,
    SortDirection,
    SortSpec,
    SourceRowRef,
)
from app.analytics.service import AnalyticalService

__all__ = [
    "AggregationFunction",
    "AggregationSpec",
    "AnalyticalExecutionError",
    "AnalyticalExecutionResult",
    "AnalyticalOperationType",
    "AnalyticalPlan",
    "AnalyticalPlanBuilder",
    "AnalyticalQueryRequest",
    "AnalyticalQueryResponse",
    "AnalyticalService",
    "AnalyticalValidationError",
    "CalculationExplanation",
    "ChartSeriesItem",
    "ChartSpecGenerator",
    "ChartSpecification",
    "ChartType",
    "ColumnDataType",
    "ColumnSchemaInfo",
    "DatasetSchemaSummary",
    "DateGranularity",
    "FilterCondition",
    "FilterOperator",
    "LoadedDataset",
    "PandasAnalyticalEngine",
    "QueryClassificationResult",
    "QueryClassifier",
    "QueryRouteType",
    "SortDirection",
    "SortSpec",
    "SourceRowRef",
    "SpreadsheetDataLoader",
    "WorkspaceDocInfo",
]
