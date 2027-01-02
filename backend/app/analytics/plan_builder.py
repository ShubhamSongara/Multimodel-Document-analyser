"""Deterministic-first AnalyticalPlan builder with strict Pydantic validation."""

import json
import re

from app.analytics.exceptions import AnalyticsValidationError
from app.analytics.loader import LoadedDataset
from app.analytics.schemas import (
    AggregationFunction,
    AggregationSpec,
    AnalyticalOperationType,
    AnalyticalPlan,
    ColumnDataType,
    DateGranularity,
    FilterCondition,
    FilterOperator,
    SortDirection,
    SortSpec,
)
from app.core.logging import get_logger
from app.generation.llm_service import GeminiGenerationService
from app.generation.schemas import LLMGenerationConfig

logger = get_logger(__name__)

_STATS_RE = re.compile(
    r"\b(descriptive\s+stats|descriptive\s+statistics|summary\s+statistics|"
    r"statistical\s+summary|describe)\b",
    re.IGNORECASE,
)
_PCT_TOTAL_RE = re.compile(
    r"\b(percentage\s+of\s+total|percent\s+of\s+total|%\s*of\s*total|share\s+of)\b",
    re.IGNORECASE,
)
_PCT_CHANGE_RE = re.compile(
    r"\b(percentage\s+change|percent\s+change|%\s*change|growth\s+rate|"
    r"period[- ]over[- ]period)\b",
    re.IGNORECASE,
)
_MONTH_RE = re.compile(r"\b(month[- ]wise|monthly|by\s+month|per\s+month)\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(year[- ]wise|yearly|annual|by\s+year|per\s+year)\b", re.IGNORECASE)
_TOP_N_RE = re.compile(
    r"\b(top|highest|largest|most|bottom|lowest|smallest)\s*(\d+)?\b", re.IGNORECASE
)
_GROUP_RE = re.compile(
    r"\b(?:by|per|for\s+each|grouped\s+by)\s+([A-Za-z0-9_ -]{1,50})", re.IGNORECASE
)
_FILTER_EQ_RE = re.compile(
    r"\bfor\s+(?:the\s+)?([A-Za-z0-9_.-]+)\s+([A-Za-z0-9_.-]+)\b",
    re.IGNORECASE,
)
_COMP_FILTER_RE = re.compile(
    r"\b([A-Za-z0-9_ ]{1,40}?)\s*(=|==|!=|>=|<=|>|<)\s*['\"]?([A-Za-z0-9_.,:-]+)['\"]?",
)


class AnalyticalPlanBuilder:
    """Converts a natural-language question + dataset schema into a validated AnalyticalPlan."""

    def __init__(self, *, llm_service: GeminiGenerationService | None = None) -> None:
        self._llm = llm_service

    def build_plan(
        self,
        *,
        question: str,
        dataset: LoadedDataset,
        use_llm_fallback: bool = False,
    ) -> AnalyticalPlan:
        """Build a strict, allowlisted AnalyticalPlan without generating executable code."""
        cleaned = (question or "").strip()
        if not cleaned:
            raise AnalyticsValidationError("Analytical question must not be empty.")

        plan = self._build_deterministic(cleaned, dataset)
        if plan is not None:
            return plan

        if use_llm_fallback and self._llm is not None:
            llm_plan = self._build_via_llm(cleaned, dataset)
            if llm_plan is not None:
                return llm_plan

        raise AnalyticsValidationError(
            "Could not map the question to a supported analytical operation "
            "on the available columns."
        )

    def _match_columns_in_text(self, text: str, dataset: LoadedDataset) -> list[str]:
        lowered = text.lower()
        candidates = sorted(
            dataset.schema.columns,
            key=lambda c: len(c.internal_name),
            reverse=True,
        )
        matched: list[str] = []
        for col in candidates:
            name_l = col.internal_name.lower()
            orig_l = col.original_name.lower()
            if re.search(rf"\b{re.escape(name_l)}\b", lowered) or re.search(
                rf"\b{re.escape(orig_l)}\b", lowered
            ):
                if col.internal_name not in matched:
                    matched.append(col.internal_name)
        return matched

    def _infer_agg_function(self, text: str) -> AggregationFunction:
        lowered = text.lower()
        if re.search(r"\b(average|avg|mean)\b", lowered):
            return AggregationFunction.MEAN
        if re.search(r"\bmedian\b", lowered):
            return AggregationFunction.MEDIAN
        if re.search(r"\b(std|standard\s+deviation)\b", lowered):
            return AggregationFunction.STD
        if re.search(r"\b(min|minimum|lowest|smallest)\b", lowered):
            return AggregationFunction.MIN
        if re.search(r"\b(max|maximum|highest|largest)\b", lowered):
            return AggregationFunction.MAX
        if re.search(r"\b(count|how\s+many|number\s+of)\b", lowered):
            return AggregationFunction.COUNT
        return AggregationFunction.SUM

    def _extract_inline_filters(self, text: str, dataset: LoadedDataset) -> list[FilterCondition]:
        filters: list[FilterCondition] = []
        col_lookup = {c.internal_name.lower(): c.internal_name for c in dataset.schema.columns}
        for raw_col, op_str, raw_val in _COMP_FILTER_RE.findall(text):
            col_key = raw_col.strip().lower()
            if col_key not in col_lookup:
                continue
            op_map = {
                "=": FilterOperator.EQ,
                "==": FilterOperator.EQ,
                "!=": FilterOperator.NEQ,
                ">": FilterOperator.GT,
                ">=": FilterOperator.GTE,
                "<": FilterOperator.LT,
                "<=": FilterOperator.LTE,
            }
            filters.append(
                FilterCondition(
                    column=col_lookup[col_key],
                    operator=op_map[op_str],
                    value=raw_val.strip(),
                )
            )

        if not filters:
            # Match "<value> <text_col>" or "for <value> <text_col>" e.g. "for the West region"
            lowered = text.lower()
            for col in dataset.schema.columns:
                if col.data_type != ColumnDataType.TEXT:
                    continue
                unique_vals = (
                    dataset.df[col.internal_name].dropna().astype(str).unique().tolist()[:200]
                )
                for val in sorted(unique_vals, key=len, reverse=True):
                    val_s = val.strip()
                    if len(val_s) >= 2 and re.search(rf"\b{re.escape(val_s.lower())}\b", lowered):
                        filters.append(
                            FilterCondition(
                                column=col.internal_name,
                                operator=FilterOperator.EQ,
                                value=val_s,
                            )
                        )
                        break
        return filters

    def _build_deterministic(self, question: str, dataset: LoadedDataset) -> AnalyticalPlan | None:
        schema = dataset.schema
        matched_cols = self._match_columns_in_text(question, dataset)
        matched_numeric = [c for c in matched_cols if c in schema.numeric_columns]
        matched_text = [c for c in matched_cols if c in schema.text_columns]
        matched_dt = [c for c in matched_cols if c in schema.datetime_columns]

        target_num = (
            matched_numeric[0]
            if matched_numeric
            else (schema.numeric_columns[0] if len(schema.numeric_columns) == 1 else None)
        )
        filters = self._extract_inline_filters(question, dataset)
        sheet_name = schema.sheet_name

        # 1. Descriptive statistics
        if _STATS_RE.search(question):
            val_col = target_num or (schema.numeric_columns[0] if schema.numeric_columns else None)
            if val_col is None:
                return None
            return AnalyticalPlan(
                operation=AnalyticalOperationType.DESCRIPTIVE_STATS,
                sheet_name=sheet_name,
                filters=filters,
                value_column=val_col,
            )

        # 2. Percentage change
        if _PCT_CHANGE_RE.search(question):
            if target_num is None:
                return None
            return AnalyticalPlan(
                operation=AnalyticalOperationType.PERCENTAGE_CHANGE,
                sheet_name=sheet_name,
                filters=filters,
                value_column=target_num,
                date_column=matched_dt[0]
                if matched_dt
                else (schema.datetime_columns[0] if schema.datetime_columns else None),
            )

        # 3. Date analysis (monthly / yearly)
        if (_MONTH_RE.search(question) or _YEAR_RE.search(question)) and (
            matched_dt or schema.datetime_columns
        ):
            dt_col = matched_dt[0] if matched_dt else schema.datetime_columns[0]
            granularity = (
                DateGranularity.YEAR if _YEAR_RE.search(question) else DateGranularity.MONTH
            )
            agg_fn = self._infer_agg_function(question)
            aggs = (
                [AggregationSpec(column=target_num, function=agg_fn)]
                if target_num is not None
                else [AggregationSpec(column=dt_col, function=AggregationFunction.COUNT)]
            )
            return AnalyticalPlan(
                operation=AnalyticalOperationType.DATE_ANALYSIS,
                sheet_name=sheet_name,
                filters=filters,
                date_column=dt_col,
                date_granularity=granularity,
                aggregations=aggs,
            )

        # 4. Percentage of total
        if _PCT_TOTAL_RE.search(question) and target_num is not None:
            group_cols = matched_text[:1] or (
                [schema.text_columns[0]] if len(schema.text_columns) == 1 else []
            )
            return AnalyticalPlan(
                operation=AnalyticalOperationType.PERCENTAGE_OF_TOTAL,
                sheet_name=sheet_name,
                filters=filters,
                group_by=group_cols,
                value_column=target_num,
            )

        # 5. Group aggregate (including "which <group> has the highest/lowest <metric>")
        has_group_cue = bool(_GROUP_RE.search(question)) or bool(_TOP_N_RE.search(question))
        if has_group_cue and matched_text and target_num is not None:
            group_col = matched_text[0]
            agg_fn = self._infer_agg_function(question)
            # "which region has the highest revenue" -> sum or mean by region, sorted DESC
            if agg_fn in {AggregationFunction.MAX, AggregationFunction.MIN} and re.search(
                r"\bwhich\b", question, re.IGNORECASE
            ):
                direction = (
                    SortDirection.ASC if agg_fn == AggregationFunction.MIN else SortDirection.DESC
                )
                agg_fn = AggregationFunction.SUM
            else:
                top_match = _TOP_N_RE.search(question)
                direction = (
                    SortDirection.ASC
                    if top_match and top_match.group(1).lower() in {"bottom", "lowest", "smallest"}
                    else SortDirection.DESC
                )
            alias = f"{agg_fn.value}_{target_num}"
            top_match = _TOP_N_RE.search(question)
            limit = int(top_match.group(2)) if (top_match and top_match.group(2)) else None
            return AnalyticalPlan(
                operation=AnalyticalOperationType.GROUP_AGGREGATE,
                sheet_name=sheet_name,
                filters=filters,
                group_by=[group_col],
                aggregations=[AggregationSpec(column=target_num, function=agg_fn, alias=alias)],
                sort_by=[SortSpec(column=alias, direction=direction)],
                limit=limit,
            )

        # 6. Scalar aggregate
        agg_fn = self._infer_agg_function(question)
        if agg_fn == AggregationFunction.COUNT:
            col = matched_cols[0] if matched_cols else schema.columns[0].internal_name
            return AnalyticalPlan(
                operation=AnalyticalOperationType.AGGREGATE,
                sheet_name=sheet_name,
                filters=filters,
                aggregations=[AggregationSpec(column=col, function=AggregationFunction.COUNT)],
            )

        if target_num is not None:
            return AnalyticalPlan(
                operation=AnalyticalOperationType.AGGREGATE,
                sheet_name=sheet_name,
                filters=filters,
                aggregations=[AggregationSpec(column=target_num, function=agg_fn)],
            )

        # 7. Fallback filter/sort if explicit filters or sort requested
        if filters:
            return AnalyticalPlan(
                operation=AnalyticalOperationType.FILTER,
                sheet_name=sheet_name,
                filters=filters,
            )

        return None

    def _build_via_llm(self, question: str, dataset: LoadedDataset) -> AnalyticalPlan | None:
        if self._llm is None:
            return None
        cols_desc = [
            f"{c.internal_name} ({c.data_type.value})" for c in dataset.schema.columns[:50]
        ]
        prompt = (
            "Convert the user's analytical question into a JSON AnalyticalPlan using ONLY "
            "the provided columns and allowlisted operations.\n"
            f"Available columns: {', '.join(cols_desc)}\n"
            f"Question: {question}"
        )
        try:
            res = self._llm.generate(
                system_instruction=(
                    "You are a structured query planner. Output ONLY valid JSON matching "
                    "AnalyticalPlan. Never output Python code."
                ),
                user_prompt=prompt,
                config=LLMGenerationConfig(
                    model_name=self._llm.default_config().model_name,
                    temperature=0.0,
                    max_output_tokens=512,
                ),
                response_schema=AnalyticalPlan,
            )
            return AnalyticalPlan.model_validate(json.loads(res.text))
        except Exception as exc:
            logger.warning("LLM analytical plan fallback failed (%s).", exc.__class__.__name__)
            return None
