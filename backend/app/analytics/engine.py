"""Phase 11.3 & 11.4 controlled Pandas analytical engine with safety and provenance."""

import math
import time
from typing import Any

import pandas as pd

from app.analytics.exceptions import AnalyticsExecutionError, AnalyticsValidationError
from app.analytics.loader import SOURCE_ROW_COL, LoadedDataset
from app.analytics.schemas import (
    AggregationFunction,
    AggregationSpec,
    AnalyticalExecutionResult,
    AnalyticalOperationType,
    AnalyticalPlan,
    CalculationExplanation,
    ColumnDataType,
    DateGranularity,
    FilterCondition,
    FilterOperator,
    SortDirection,
    SortSpec,
    SourceRowRef,
)
from app.core.config import Settings, get_settings

_NUMERIC_AGG_FNS = {
    AggregationFunction.SUM,
    AggregationFunction.MEAN,
    AggregationFunction.MEDIAN,
    AggregationFunction.STD,
}


def _parse_timestamp(value: Any, *, col: str) -> pd.Timestamp:
    """Parse a scalar date/datetime filter value into a validated pd.Timestamp."""
    if isinstance(value, (list, tuple, dict, set)):
        raise AnalyticsValidationError(f"Invalid date value for column '{col}'.")
    parsed = pd.to_datetime(value, errors="coerce")
    if not isinstance(parsed, pd.Timestamp) or pd.isna(parsed):
        raise AnalyticsValidationError(
            f"Filter value '{value}' is not a valid date for column '{col}'."
        )
    return parsed


def _to_json_scalar(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        return round(val, 6)
    if isinstance(val, (int, bool, str)):
        return val
    if hasattr(val, "item"):
        return _to_json_scalar(val.item())
    if isinstance(val, pd.Timestamp):
        return val.isoformat()
    return str(val)


class PandasAnalyticalEngine:
    """Executes validated, allowlisted Pandas analytical plans with full provenance."""

    def __init__(self, *, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def execute(
        self,
        *,
        dataset: LoadedDataset,
        plan: AnalyticalPlan,
        question: str,
    ) -> AnalyticalExecutionResult:
        """Validate plan against dataset schema, execute safely, and build provenance."""
        started = time.monotonic()
        self._validate_plan(dataset, plan)

        df = dataset.df.copy()
        warnings: list[str] = list(dataset.schema.warnings)
        filter_descriptions: list[str] = []

        # 1. Apply validated filters while preserving SOURCE_ROW_COL
        for cond in plan.filters:
            df, desc = self._apply_filter(df, dataset, cond)
            filter_descriptions.append(desc)
            self._check_timeout(started)

        if len(df) == 0:
            raise AnalyticsValidationError("No rows matched the specified filter condition(s).")

        # 2. Dispatch to allowlisted operation handler
        if plan.operation == AnalyticalOperationType.FILTER:
            return self._exec_filter_or_sort(
                df=df,
                dataset=dataset,
                plan=plan,
                question=question,
                filter_descriptions=filter_descriptions,
                warnings=warnings,
                started=started,
            )

        if plan.operation == AnalyticalOperationType.SORT:
            return self._exec_filter_or_sort(
                df=df,
                dataset=dataset,
                plan=plan,
                question=question,
                filter_descriptions=filter_descriptions,
                warnings=warnings,
                started=started,
            )

        if plan.operation == AnalyticalOperationType.AGGREGATE:
            return self._exec_aggregate(
                df=df,
                dataset=dataset,
                plan=plan,
                question=question,
                filter_descriptions=filter_descriptions,
                warnings=warnings,
                started=started,
            )

        if plan.operation == AnalyticalOperationType.GROUP_AGGREGATE:
            return self._exec_group_aggregate(
                df=df,
                dataset=dataset,
                plan=plan,
                question=question,
                filter_descriptions=filter_descriptions,
                warnings=warnings,
                started=started,
            )

        if plan.operation == AnalyticalOperationType.PERCENTAGE_OF_TOTAL:
            return self._exec_percentage_of_total(
                df=df,
                dataset=dataset,
                plan=plan,
                question=question,
                filter_descriptions=filter_descriptions,
                warnings=warnings,
                started=started,
            )

        if plan.operation == AnalyticalOperationType.PERCENTAGE_CHANGE:
            return self._exec_percentage_change(
                df=df,
                dataset=dataset,
                plan=plan,
                question=question,
                filter_descriptions=filter_descriptions,
                warnings=warnings,
                started=started,
            )

        if plan.operation == AnalyticalOperationType.DATE_ANALYSIS:
            return self._exec_date_analysis(
                df=df,
                dataset=dataset,
                plan=plan,
                question=question,
                filter_descriptions=filter_descriptions,
                warnings=warnings,
                started=started,
            )

        if plan.operation == AnalyticalOperationType.DESCRIPTIVE_STATS:
            return self._exec_descriptive_stats(
                df=df,
                dataset=dataset,
                plan=plan,
                question=question,
                filter_descriptions=filter_descriptions,
                warnings=warnings,
                started=started,
            )

        raise AnalyticsValidationError(f"Unsupported analytical operation: {plan.operation}")

    def _check_timeout(self, started: float) -> None:
        if time.monotonic() - started > self._settings.ANALYTICS_MAX_PROCESSING_SECONDS:
            raise AnalyticsExecutionError(
                "Analytical query exceeded the maximum configured processing time."
            )

    def _resolve_col(self, dataset: LoadedDataset, col_name: str) -> str:
        if col_name in dataset.column_by_internal:
            return col_name
        if col_name in dataset.original_to_internal:
            return dataset.original_to_internal[col_name]
        # Case-insensitive fallback
        lowered = col_name.strip().lower()
        for internal in dataset.column_by_internal:
            if internal.lower() == lowered:
                return internal
        raise AnalyticsValidationError(
            f"Column '{col_name}' does not exist in '{dataset.schema.file_name}'."
        )

    def _validate_plan(self, dataset: LoadedDataset, plan: AnalyticalPlan) -> None:
        for cond in plan.filters:
            internal = self._resolve_col(dataset, cond.column)
            col_info = dataset.column_by_internal[internal]
            if (
                cond.operator == FilterOperator.DATE_RANGE
                and col_info.data_type != ColumnDataType.DATETIME
            ):
                raise AnalyticsValidationError(
                    f"Operator 'date_range' requires a datetime column, "
                    f"but '{internal}' is {col_info.data_type.value}."
                )
            if cond.operator in {
                FilterOperator.CONTAINS,
                FilterOperator.STARTS_WITH,
                FilterOperator.ENDS_WITH,
            } and col_info.data_type not in {ColumnDataType.TEXT, ColumnDataType.MIXED}:
                raise AnalyticsValidationError(
                    f"Text operator '{cond.operator.value}' is incompatible with "
                    f"{col_info.data_type.value} column '{internal}'."
                )

        for col in plan.group_by:
            self._resolve_col(dataset, col)

        for agg in plan.aggregations:
            internal = self._resolve_col(dataset, agg.column)
            col_info = dataset.column_by_internal[internal]
            if agg.function in _NUMERIC_AGG_FNS and col_info.data_type != ColumnDataType.NUMERIC:
                raise AnalyticsValidationError(
                    f"Aggregation '{agg.function.value}' requires a numeric column, "
                    f"but '{internal}' is {col_info.data_type.value}."
                )

        if plan.value_column is not None:
            internal = self._resolve_col(dataset, plan.value_column)
            col_info = dataset.column_by_internal[internal]
            if col_info.data_type != ColumnDataType.NUMERIC:
                raise AnalyticsValidationError(
                    f"Operation '{plan.operation.value}' requires a numeric value column, "
                    f"but '{internal}' is {col_info.data_type.value}."
                )

        if plan.date_column is not None:
            internal = self._resolve_col(dataset, plan.date_column)
            col_info = dataset.column_by_internal[internal]
            if col_info.data_type != ColumnDataType.DATETIME:
                raise AnalyticsValidationError(
                    f"Date analysis requires a datetime column, "
                    f"but '{internal}' is {col_info.data_type.value}."
                )

        if plan.operation == AnalyticalOperationType.DATE_ANALYSIS and plan.date_column is None:
            raise AnalyticsValidationError("date_analysis requires 'date_column'.")
        if plan.operation == AnalyticalOperationType.GROUP_AGGREGATE and (
            not plan.group_by or not plan.aggregations
        ):
            raise AnalyticsValidationError(
                "group_aggregate requires 'group_by' and 'aggregations'."
            )
        if plan.operation == AnalyticalOperationType.AGGREGATE and not plan.aggregations:
            raise AnalyticsValidationError("aggregate requires at least one aggregation.")

    def _apply_filter(
        self, df: pd.DataFrame, dataset: LoadedDataset, cond: FilterCondition
    ) -> tuple[pd.DataFrame, str]:
        col = self._resolve_col(dataset, cond.column)
        col_info = dataset.column_by_internal[col]
        series: pd.Series = df[col]
        op = cond.operator

        if op in {FilterOperator.EQ, FilterOperator.NEQ}:
            if col_info.data_type == ColumnDataType.NUMERIC:
                try:
                    target = float(cond.value)
                except (TypeError, ValueError) as exc:
                    raise AnalyticsValidationError(
                        f"Filter value '{cond.value}' is not a valid number for column '{col}'."
                    ) from exc
                mask = (
                    (series == target)
                    if op == FilterOperator.EQ
                    else (series.notna() & (series != target))
                )
            elif col_info.data_type == ColumnDataType.DATETIME:
                target_dt = _parse_timestamp(cond.value, col=col)
                mask = (
                    (series == target_dt)
                    if op == FilterOperator.EQ
                    else (series.notna() & (series != target_dt))
                )
            else:
                val_str = str(cond.value).strip().lower()
                lowered = series.astype("string").str.strip().str.lower()
                mask = (
                    (lowered == val_str)
                    if op == FilterOperator.EQ
                    else (series.notna() & (lowered != val_str))
                )
            filtered = df.loc[mask.fillna(False)].copy()
            return filtered, f"{col} {op.value} {cond.value}"

        if op in {FilterOperator.GT, FilterOperator.GTE, FilterOperator.LT, FilterOperator.LTE}:
            if col_info.data_type == ColumnDataType.NUMERIC:
                try:
                    target = float(cond.value)
                except (TypeError, ValueError) as exc:
                    raise AnalyticsValidationError(
                        f"Numeric filter value '{cond.value}' is invalid for column '{col}'."
                    ) from exc
                cmp_map = {
                    FilterOperator.GT: series > target,
                    FilterOperator.GTE: series >= target,
                    FilterOperator.LT: series < target,
                    FilterOperator.LTE: series <= target,
                }
                return df.loc[cmp_map[op].fillna(False)].copy(), f"{col} {op.value} {cond.value}"
            if col_info.data_type == ColumnDataType.DATETIME:
                target_dt = _parse_timestamp(cond.value, col=col)
                cmp_map = {
                    FilterOperator.GT: series > target_dt,
                    FilterOperator.GTE: series >= target_dt,
                    FilterOperator.LT: series < target_dt,
                    FilterOperator.LTE: series <= target_dt,
                }
                return df.loc[cmp_map[op].fillna(False)].copy(), f"{col} {op.value} {cond.value}"
            raise AnalyticsValidationError(
                f"Comparison operator '{op.value}' requires numeric or datetime column '{col}'."
            )

        if op == FilterOperator.DATE_RANGE:
            start_dt = _parse_timestamp(cond.value, col=col)
            end_dt = _parse_timestamp(cond.end_value, col=col)
            mask = (series >= start_dt) & (series <= end_dt)
            return (
                df.loc[mask.fillna(False)].copy(),
                f"{col} between {cond.value} and {cond.end_value}",
            )

        text_series = series.astype("string").str.lower()
        needle = str(cond.value).strip().lower()
        if op == FilterOperator.CONTAINS:
            mask = text_series.str.contains(needle, regex=False, na=False)
        elif op == FilterOperator.STARTS_WITH:
            mask = text_series.str.startswith(needle, na=False)
        elif op == FilterOperator.ENDS_WITH:
            mask = text_series.str.endswith(needle, na=False)
        else:
            raise AnalyticsValidationError(f"Unsupported filter operator: {op}")
        return df.loc[mask.fillna(False)].copy(), f"{col} {op.value} '{cond.value}'"

    def _build_source_refs(
        self, dataset: LoadedDataset, row_numbers: list[int], *, note: str | None = None
    ) -> SourceRowRef:
        cap = self._settings.ANALYTICS_MAX_SOURCE_ROWS_PER_RESULT
        unique_sorted = sorted({int(r) for r in row_numbers})
        return SourceRowRef(
            document_id=dataset.schema.document_id,
            file_name=dataset.schema.file_name,
            sheet_name=dataset.schema.sheet_name,
            row_numbers=unique_sorted[:cap],
            total_matching_rows=len(unique_sorted),
            truncated=len(unique_sorted) > cap,
            note=note,
        )

    def _apply_sort(
        self, df: pd.DataFrame, sort_specs: list[SortSpec], valid_cols: set[str]
    ) -> pd.DataFrame:
        if not sort_specs:
            return df
        cols = [s.column for s in sort_specs if s.column in valid_cols]
        if not cols:
            return df
        ascending = [s.direction == SortDirection.ASC for s in sort_specs if s.column in valid_cols]
        return df.sort_values(by=cols, ascending=ascending, kind="mergesort")

    def _exec_filter_or_sort(
        self,
        *,
        df: pd.DataFrame,
        dataset: LoadedDataset,
        plan: AnalyticalPlan,
        question: str,
        filter_descriptions: list[str],
        warnings: list[str],
        started: float,
    ) -> AnalyticalExecutionResult:
        valid_cols = set(dataset.column_by_internal.keys())
        resolved_sorts = [
            SortSpec(column=self._resolve_col(dataset, s.column), direction=s.direction)
            for s in plan.sort_by
        ]
        sorted_df = self._apply_sort(df, resolved_sorts, valid_cols)
        self._check_timeout(started)

        max_rows = min(
            plan.limit or self._settings.ANALYTICS_MAX_OUTPUT_ROWS,
            self._settings.ANALYTICS_MAX_OUTPUT_ROWS,
        )
        truncated = len(sorted_df) > max_rows
        out_df = sorted_df.head(max_rows)
        display_cols = [c.internal_name for c in dataset.schema.columns]
        rows = [
            {
                **{col: _to_json_scalar(row[col]) for col in display_cols},
                "source_row": int(row[SOURCE_ROW_COL]),
            }
            for _, row in out_df.iterrows()
        ]
        src_ref = self._build_source_refs(
            dataset,
            sorted_df[SOURCE_ROW_COL].tolist(),
            note="Individual matching source rows preserved.",
        )
        explanation = CalculationExplanation(
            question=question,
            document_id=dataset.schema.document_id,
            file_name=dataset.schema.file_name,
            sheet_name=dataset.schema.sheet_name,
            operation=plan.operation,
            columns_used=display_cols,
            filters_applied=filter_descriptions,
            grouping=[],
            aggregations=[],
            missing_value_handling="Missing values preserved as null (not replaced with zero).",
            records_considered=len(sorted_df),
            records_excluded=dataset.schema.total_rows - len(sorted_df),
            summary_text=f"Returned {len(rows)} row(s) from {len(sorted_df)} matching record(s).",
        )
        return AnalyticalExecutionResult(
            document_id=dataset.schema.document_id,
            file_name=dataset.schema.file_name,
            sheet_name=dataset.schema.sheet_name,
            plan=plan,
            answer_text=f"Found {len(sorted_df)} matching row(s) in {dataset.schema.file_name}.",
            columns=[*display_cols, "source_row"],
            rows=rows,
            total_output_rows=len(rows),
            truncated=truncated,
            explanation=explanation,
            source_references=src_ref,
            warnings=warnings,
        )

    def _compute_series_agg(
        self, series: pd.Series, fn: AggregationFunction
    ) -> tuple[float | int | None, int, int]:
        non_null = series.dropna()
        considered = len(non_null)
        excluded = len(series) - considered
        if considered == 0:
            return None, 0, excluded
        if fn == AggregationFunction.COUNT:
            return int(considered), considered, excluded
        if fn == AggregationFunction.SUM:
            return float(non_null.sum()), considered, excluded
        if fn == AggregationFunction.MEAN:
            return float(non_null.mean()), considered, excluded
        if fn == AggregationFunction.MEDIAN:
            return float(non_null.median()), considered, excluded
        if fn == AggregationFunction.MIN:
            return _to_json_scalar(non_null.min()), considered, excluded
        if fn == AggregationFunction.MAX:
            return _to_json_scalar(non_null.max()), considered, excluded
        if fn == AggregationFunction.STD:
            if considered < 2:
                return 0.0, considered, excluded
            return float(non_null.std(ddof=1)), considered, excluded
        raise AnalyticsValidationError(f"Unsupported aggregation: {fn}")

    def _exec_aggregate(
        self,
        *,
        df: pd.DataFrame,
        dataset: LoadedDataset,
        plan: AnalyticalPlan,
        question: str,
        filter_descriptions: list[str],
        warnings: list[str],
        started: float,
    ) -> AnalyticalExecutionResult:
        row_out: dict[str, Any] = {}
        agg_descs: list[str] = []
        used_cols: list[str] = []
        total_considered = 0
        total_excluded = 0
        contributing_rows: list[int] = []
        first_scalar: float | int | str | None = None

        for idx, agg in enumerate(plan.aggregations):
            col = self._resolve_col(dataset, agg.column)
            used_cols.append(col)
            alias = agg.alias or f"{agg.function.value}_{col}"
            val, considered, excluded = self._compute_series_agg(df[col], agg.function)
            row_out[alias] = _to_json_scalar(val)
            if idx == 0:
                first_scalar = row_out[alias]
            agg_descs.append(f"{agg.function.value}({col})")
            total_considered = max(total_considered, considered)
            total_excluded = max(total_excluded, excluded)
            contributing_rows.extend(df.loc[df[col].notna(), SOURCE_ROW_COL].tolist())
            self._check_timeout(started)

        if total_considered == 0:
            raise AnalyticsValidationError(
                "All matching rows had missing values for the requested aggregation column(s)."
            )

        src_ref = self._build_source_refs(
            dataset,
            contributing_rows,
            note="Aggregate computed across all contributing source rows listed.",
        )
        answer_parts = [f"{k}: {v}" for k, v in row_out.items()]
        answer_text = (
            f"Calculation result from {dataset.schema.file_name}"
            f"{f' (sheet {dataset.schema.sheet_name})' if dataset.schema.sheet_name else ''}: "
            + ", ".join(answer_parts)
            + "."
        )
        explanation = CalculationExplanation(
            question=question,
            document_id=dataset.schema.document_id,
            file_name=dataset.schema.file_name,
            sheet_name=dataset.schema.sheet_name,
            operation=plan.operation,
            columns_used=list(dict.fromkeys(used_cols)),
            filters_applied=filter_descriptions,
            grouping=[],
            aggregations=agg_descs,
            missing_value_handling=(
                "Missing/null values are excluded from numeric aggregations "
                "and not replaced with 0."
            ),
            records_considered=total_considered,
            records_excluded=total_excluded,
            summary_text=answer_text,
        )
        return AnalyticalExecutionResult(
            document_id=dataset.schema.document_id,
            file_name=dataset.schema.file_name,
            sheet_name=dataset.schema.sheet_name,
            plan=plan,
            answer_text=answer_text,
            scalar_value=first_scalar,
            columns=list(row_out.keys()),
            rows=[row_out],
            total_output_rows=1,
            truncated=False,
            explanation=explanation,
            source_references=src_ref,
            warnings=warnings,
        )

    def _exec_group_aggregate(
        self,
        *,
        df: pd.DataFrame,
        dataset: LoadedDataset,
        plan: AnalyticalPlan,
        question: str,
        filter_descriptions: list[str],
        warnings: list[str],
        started: float,
    ) -> AnalyticalExecutionResult:
        group_cols = [self._resolve_col(dataset, g) for g in plan.group_by]
        work_df = df.dropna(subset=group_cols)
        excluded_group_na = len(df) - len(work_df)
        if len(work_df) == 0:
            raise AnalyticsValidationError("All rows have missing values in grouping column(s).")

        grouped = work_df.groupby(group_cols, dropna=True, sort=False)
        if grouped.ngroups > self._settings.ANALYTICS_MAX_GROUP_COMBINATIONS:
            raise AnalyticsExecutionError(
                f"Grouping produced {grouped.ngroups} combinations, exceeding limit "
                f"({self._settings.ANALYTICS_MAX_GROUP_COMBINATIONS})."
            )

        out_rows: list[dict[str, Any]] = []
        agg_cols: list[str] = []
        agg_descs: list[str] = []
        for agg in plan.aggregations:
            col = self._resolve_col(dataset, agg.column)
            alias = agg.alias or f"{agg.function.value}_{col}"
            agg_cols.append(alias)
            agg_descs.append(f"{agg.function.value}({col})")

        for group_key, group_df in grouped:
            self._check_timeout(started)
            key_tuple = group_key if isinstance(group_key, tuple) else (group_key,)
            row_dict: dict[str, Any] = {
                g_col: _to_json_scalar(g_val)
                for g_col, g_val in zip(group_cols, key_tuple, strict=True)
            }
            for agg, alias in zip(plan.aggregations, agg_cols, strict=True):
                col = self._resolve_col(dataset, agg.column)
                val, _, _ = self._compute_series_agg(group_df[col], agg.function)
                row_dict[alias] = _to_json_scalar(val)
            out_rows.append(row_dict)

        res_df = pd.DataFrame(out_rows)
        res_df = self._apply_sort(res_df, plan.sort_by, set(res_df.columns))
        max_rows = min(
            plan.limit or self._settings.ANALYTICS_MAX_OUTPUT_ROWS,
            self._settings.ANALYTICS_MAX_OUTPUT_ROWS,
        )
        truncated = len(res_df) > max_rows
        res_df = res_df.head(max_rows)
        final_rows: list[dict[str, Any]] = [
            {str(k): v for k, v in rec.items()} for rec in res_df.to_dict(orient="records")
        ]

        src_ref = self._build_source_refs(
            dataset,
            work_df[SOURCE_ROW_COL].tolist(),
            note="Grouped aggregate computed across contributing source rows listed.",
        )
        top_row = final_rows[0]
        answer_text = (
            f"Grouped calculation across {len(final_rows)} group(s) in {dataset.schema.file_name}: "
            f"top entry is {', '.join(f'{k}={v}' for k, v in top_row.items())}."
        )
        explanation = CalculationExplanation(
            question=question,
            document_id=dataset.schema.document_id,
            file_name=dataset.schema.file_name,
            sheet_name=dataset.schema.sheet_name,
            operation=plan.operation,
            columns_used=list(
                dict.fromkeys(
                    [
                        *group_cols,
                        *(self._resolve_col(dataset, a.column) for a in plan.aggregations),
                    ]
                )
            ),
            filters_applied=filter_descriptions,
            grouping=group_cols,
            aggregations=agg_descs,
            missing_value_handling=(
                "Rows with missing grouping keys or missing metric values are excluded "
                "(not zero-filled)."
            ),
            records_considered=len(work_df),
            records_excluded=excluded_group_na + (dataset.schema.total_rows - len(df)),
            summary_text=answer_text,
        )
        return AnalyticalExecutionResult(
            document_id=dataset.schema.document_id,
            file_name=dataset.schema.file_name,
            sheet_name=dataset.schema.sheet_name,
            plan=plan,
            answer_text=answer_text,
            columns=[*group_cols, *agg_cols],
            rows=final_rows,
            total_output_rows=len(final_rows),
            truncated=truncated,
            explanation=explanation,
            source_references=src_ref,
            warnings=warnings,
        )

    def _exec_percentage_of_total(
        self,
        *,
        df: pd.DataFrame,
        dataset: LoadedDataset,
        plan: AnalyticalPlan,
        question: str,
        filter_descriptions: list[str],
        warnings: list[str],
        started: float,
    ) -> AnalyticalExecutionResult:
        if not plan.value_column:
            raise AnalyticsValidationError("percentage_of_total requires 'value_column'.")
        val_col = self._resolve_col(dataset, plan.value_column)
        work_df = df.dropna(subset=[val_col])
        if len(work_df) == 0:
            raise AnalyticsValidationError(f"No non-missing values in '{val_col}'.")

        grand_total = float(work_df[val_col].sum())
        if grand_total == 0.0:
            raise AnalyticsValidationError(
                f"Cannot compute percentage of total because sum({val_col}) is 0 "
                "(zero denominator)."
            )

        group_cols = [self._resolve_col(dataset, g) for g in plan.group_by]
        if group_cols:
            work_df = work_df.dropna(subset=group_cols)
            grouped = (
                work_df.groupby(group_cols, dropna=True, sort=False)[val_col].sum().reset_index()
            )
            grouped["percentage_of_total"] = (grouped[val_col] / grand_total) * 100.0
            grouped = grouped.sort_values(
                by="percentage_of_total", ascending=False, kind="mergesort"
            )
            rows = [
                {str(k): _to_json_scalar(v) for k, v in rec.items()}
                for rec in grouped.head(self._settings.ANALYTICS_MAX_OUTPUT_ROWS).to_dict(
                    orient="records"
                )
            ]
            cols = [*group_cols, val_col, "percentage_of_total"]
        else:
            rows = [
                {
                    "source_row": int(row[SOURCE_ROW_COL]),
                    val_col: _to_json_scalar(row[val_col]),
                    "percentage_of_total": _to_json_scalar(
                        (float(row[val_col]) / grand_total) * 100.0
                    ),
                }
                for _, row in work_df.head(self._settings.ANALYTICS_MAX_OUTPUT_ROWS).iterrows()
            ]
            cols = ["source_row", val_col, "percentage_of_total"]

        self._check_timeout(started)
        src_ref = self._build_source_refs(dataset, work_df[SOURCE_ROW_COL].tolist())
        answer_text = (
            f"Computed percentage of total for '{val_col}' "
            f"(grand total = {_to_json_scalar(grand_total)}) across {len(rows)} row(s)/group(s)."
        )
        explanation = CalculationExplanation(
            question=question,
            document_id=dataset.schema.document_id,
            file_name=dataset.schema.file_name,
            sheet_name=dataset.schema.sheet_name,
            operation=plan.operation,
            columns_used=list(dict.fromkeys([*group_cols, val_col])),
            filters_applied=filter_descriptions,
            grouping=group_cols,
            aggregations=[f"sum({val_col})", f"share_of_total({val_col})"],
            missing_value_handling="Missing values excluded before computing total and shares.",
            records_considered=len(work_df),
            records_excluded=dataset.schema.total_rows - len(work_df),
            summary_text=answer_text,
        )
        return AnalyticalExecutionResult(
            document_id=dataset.schema.document_id,
            file_name=dataset.schema.file_name,
            sheet_name=dataset.schema.sheet_name,
            plan=plan,
            answer_text=answer_text,
            columns=cols,
            rows=rows,
            total_output_rows=len(rows),
            truncated=False,
            explanation=explanation,
            source_references=src_ref,
            warnings=warnings,
        )

    def _exec_percentage_change(
        self,
        *,
        df: pd.DataFrame,
        dataset: LoadedDataset,
        plan: AnalyticalPlan,
        question: str,
        filter_descriptions: list[str],
        warnings: list[str],
        started: float,
    ) -> AnalyticalExecutionResult:
        if not plan.value_column:
            raise AnalyticsValidationError("percentage_change requires 'value_column'.")
        val_col = self._resolve_col(dataset, plan.value_column)
        work_df = df.dropna(subset=[val_col]).copy()
        if plan.date_column:
            dt_col = self._resolve_col(dataset, plan.date_column)
            work_df = work_df.dropna(subset=[dt_col]).sort_values(by=dt_col, kind="mergesort")

        if len(work_df) < 2:
            raise AnalyticsValidationError("percentage_change requires at least 2 valid records.")

        vals = work_df[val_col].tolist()
        src_rows = work_df[SOURCE_ROW_COL].tolist()
        out_rows: list[dict[str, Any]] = []
        zero_denom_hits = 0

        for idx in range(1, len(vals)):
            prev_v = float(vals[idx - 1])
            curr_v = float(vals[idx])
            if prev_v == 0.0:
                pct = None
                zero_denom_hits += 1
            else:
                pct = ((curr_v - prev_v) / abs(prev_v)) * 100.0
            out_rows.append(
                {
                    "period_index": idx,
                    "source_row": int(src_rows[idx]),
                    val_col: _to_json_scalar(curr_v),
                    "previous_value": _to_json_scalar(prev_v),
                    "percentage_change": _to_json_scalar(pct),
                }
            )

        if zero_denom_hits:
            warnings.append(
                f"{zero_denom_hits} period comparison(s) had a zero baseline value; "
                "percentage_change set to null."
            )

        self._check_timeout(started)
        src_ref = self._build_source_refs(dataset, src_rows)
        explanation = CalculationExplanation(
            question=question,
            document_id=dataset.schema.document_id,
            file_name=dataset.schema.file_name,
            sheet_name=dataset.schema.sheet_name,
            operation=plan.operation,
            columns_used=[val_col],
            filters_applied=filter_descriptions,
            grouping=[],
            aggregations=[f"pct_change({val_col})"],
            missing_value_handling=(
                "Missing values excluded; zero baseline denominators yield null (never infinity)."
            ),
            records_considered=len(work_df),
            records_excluded=dataset.schema.total_rows - len(work_df),
            summary_text=f"Computed {len(out_rows)} period-over-period percentage change step(s).",
        )
        return AnalyticalExecutionResult(
            document_id=dataset.schema.document_id,
            file_name=dataset.schema.file_name,
            sheet_name=dataset.schema.sheet_name,
            plan=plan,
            answer_text=f"Computed {len(out_rows)} percentage change step(s) for '{val_col}'.",
            columns=["period_index", "source_row", val_col, "previous_value", "percentage_change"],
            rows=out_rows[: self._settings.ANALYTICS_MAX_OUTPUT_ROWS],
            total_output_rows=min(len(out_rows), self._settings.ANALYTICS_MAX_OUTPUT_ROWS),
            truncated=len(out_rows) > self._settings.ANALYTICS_MAX_OUTPUT_ROWS,
            explanation=explanation,
            source_references=src_ref,
            warnings=warnings,
        )

    def _exec_date_analysis(
        self,
        *,
        df: pd.DataFrame,
        dataset: LoadedDataset,
        plan: AnalyticalPlan,
        question: str,
        filter_descriptions: list[str],
        warnings: list[str],
        started: float,
    ) -> AnalyticalExecutionResult:
        dt_col = self._resolve_col(dataset, plan.date_column or "")
        work_df = df.dropna(subset=[dt_col]).copy()
        if len(work_df) == 0:
            raise AnalyticsValidationError(f"No valid dates found in '{dt_col}'.")

        gran = plan.date_granularity or DateGranularity.MONTH
        if gran == DateGranularity.YEAR:
            work_df["_period"] = work_df[dt_col].dt.strftime("%Y")
        else:
            work_df["_period"] = work_df[dt_col].dt.strftime("%Y-%m")

        aggs = plan.aggregations or [
            AggregationSpec(column=dt_col, function=AggregationFunction.COUNT)
        ]
        grouped = work_df.groupby("_period", sort=True)
        out_rows: list[dict[str, Any]] = []
        agg_cols: list[str] = []
        for agg in aggs:
            col = self._resolve_col(dataset, agg.column)
            agg_cols.append(agg.alias or f"{agg.function.value}_{col}")

        for period, grp in grouped:
            self._check_timeout(started)
            rec: dict[str, Any] = {"period": str(period)}
            for agg, alias in zip(aggs, agg_cols, strict=True):
                col = self._resolve_col(dataset, agg.column)
                val, _, _ = self._compute_series_agg(grp[col], agg.function)
                rec[alias] = _to_json_scalar(val)
            out_rows.append(rec)

        src_ref = self._build_source_refs(dataset, work_df[SOURCE_ROW_COL].tolist())
        explanation = CalculationExplanation(
            question=question,
            document_id=dataset.schema.document_id,
            file_name=dataset.schema.file_name,
            sheet_name=dataset.schema.sheet_name,
            operation=plan.operation,
            columns_used=[dt_col, *(self._resolve_col(dataset, a.column) for a in aggs)],
            filters_applied=filter_descriptions,
            grouping=[f"{gran.value}({dt_col})"],
            aggregations=[f"{a.function.value}({a.column})" for a in aggs],
            missing_value_handling="Rows with missing dates or metrics are excluded.",
            records_considered=len(work_df),
            records_excluded=dataset.schema.total_rows - len(work_df),
            summary_text=f"Computed {gran.value}-wise breakdown across {len(out_rows)} period(s).",
        )
        return AnalyticalExecutionResult(
            document_id=dataset.schema.document_id,
            file_name=dataset.schema.file_name,
            sheet_name=dataset.schema.sheet_name,
            plan=plan,
            answer_text=f"Computed {gran.value}-wise analysis across {len(out_rows)} period(s).",
            columns=["period", *agg_cols],
            rows=out_rows[: self._settings.ANALYTICS_MAX_OUTPUT_ROWS],
            total_output_rows=min(len(out_rows), self._settings.ANALYTICS_MAX_OUTPUT_ROWS),
            truncated=len(out_rows) > self._settings.ANALYTICS_MAX_OUTPUT_ROWS,
            explanation=explanation,
            source_references=src_ref,
            warnings=warnings,
        )

    def _exec_descriptive_stats(
        self,
        *,
        df: pd.DataFrame,
        dataset: LoadedDataset,
        plan: AnalyticalPlan,
        question: str,
        filter_descriptions: list[str],
        warnings: list[str],
        started: float,
    ) -> AnalyticalExecutionResult:
        if not plan.value_column:
            raise AnalyticsValidationError("descriptive_stats requires 'value_column'.")
        col = self._resolve_col(dataset, plan.value_column)
        non_null = df[col].dropna()
        if len(non_null) == 0:
            raise AnalyticsValidationError(f"No non-missing numeric values in '{col}'.")

        stats_row = {
            "column": col,
            "count": int(len(non_null)),
            "missing": int(len(df) - len(non_null)),
            "sum": _to_json_scalar(float(non_null.sum())),
            "mean": _to_json_scalar(float(non_null.mean())),
            "median": _to_json_scalar(float(non_null.median())),
            "std": _to_json_scalar(float(non_null.std(ddof=1)) if len(non_null) >= 2 else 0.0),
            "min": _to_json_scalar(float(non_null.min())),
            "max": _to_json_scalar(float(non_null.max())),
        }
        self._check_timeout(started)
        src_ref = self._build_source_refs(dataset, df.loc[df[col].notna(), SOURCE_ROW_COL].tolist())
        answer_text = (
            f"Descriptive statistics for '{col}' in {dataset.schema.file_name}: "
            f"count={stats_row['count']}, mean={stats_row['mean']}, median={stats_row['median']}, "
            f"std={stats_row['std']}, min={stats_row['min']}, max={stats_row['max']}."
        )
        explanation = CalculationExplanation(
            question=question,
            document_id=dataset.schema.document_id,
            file_name=dataset.schema.file_name,
            sheet_name=dataset.schema.sheet_name,
            operation=plan.operation,
            columns_used=[col],
            filters_applied=filter_descriptions,
            grouping=[],
            aggregations=[f"describe({col})"],
            missing_value_handling=(
                "Missing values counted separately and excluded from statistics."
            ),
            records_considered=len(non_null),
            records_excluded=len(df) - len(non_null),
            summary_text=answer_text,
        )
        return AnalyticalExecutionResult(
            document_id=dataset.schema.document_id,
            file_name=dataset.schema.file_name,
            sheet_name=dataset.schema.sheet_name,
            plan=plan,
            answer_text=answer_text,
            columns=list(stats_row.keys()),
            rows=[stats_row],
            total_output_rows=1,
            truncated=False,
            explanation=explanation,
            source_references=src_ref,
            warnings=warnings,
        )
