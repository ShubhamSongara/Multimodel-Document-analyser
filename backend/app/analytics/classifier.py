"""Phase 11.2 deterministic-first query classifier and document resolver."""

import re
import uuid
from dataclasses import dataclass

from app.analytics.schemas import QueryClassificationResult, QueryRouteType

_SPREADSHEET_EXTENSIONS = {".xlsx", ".csv"}

_ANALYTICAL_CUE_PATTERN = re.compile(
    r"\b(sum|total|average|mean|median|min|minimum|max|maximum|count|how many|"
    r"std|standard deviation|calculate|compute|highest|lowest|top\s+\d+|bottom\s+\d+|"
    r"group\s+by|grouped\s+by|per\s+\w+|by\s+month|monthly|month-wise|by\s+year|yearly|"
    r"year-wise|percentage|percent|%\s*of|growth|descriptive\s+stats|statistics|"
    r"filter|sort|order\s+by|chart|plot|graph|pie\s+chart|bar\s+chart|line\s+chart|"
    r"scatter\s+plot|visualize)\b",
    re.IGNORECASE,
)
_CHART_CUE_PATTERN = re.compile(
    r"\b(chart|plot|graph|visuali[sz]e|visualization|bar\s+chart|line\s+chart|"
    r"pie\s+chart|scatter)\b",
    re.IGNORECASE,
)
_NARRATIVE_DOC_CUE_PATTERN = re.compile(
    r"\b(report|pdf|annual\s+report|policy|whitepaper|manual|contract|memo|docx|"
    r"document|article|essay|explain\s+why|reason|reasons|narrative|text)\b",
    re.IGNORECASE,
)
_MIXED_COMPARISON_PATTERN = re.compile(
    r"\b(compare|comparison|versus|vs\.?|explain|why|along\s+with|and\s+the\s+report|"
    r"with\s+the\s+annual\s+report|with\s+the\s+pdf)\b",
    re.IGNORECASE,
)
_SHEET_MENTION_PATTERN = re.compile(
    r"\b(?:sheet|worksheet)\s+['\"]?([A-Za-z0-9 _.-]{1,80})['\"]?",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class WorkspaceDocInfo:
    """Lightweight document info used by QueryClassifier."""

    id: uuid.UUID
    original_filename: str
    file_extension: str


class QueryClassifier:
    """Classifies user questions into DOCUMENT, DATA_ANALYSIS, MIXED, or AMBIGUOUS routes."""

    def classify(
        self,
        *,
        question: str,
        workspace_documents: list[WorkspaceDocInfo],
        selected_document_ids: list[uuid.UUID] | None = None,
        explicit_sheet_name: str | None = None,
    ) -> QueryClassificationResult:
        """Deterministically classify a query and resolve target spreadsheet(s)."""
        cleaned = (question or "").strip()
        wants_chart = bool(_CHART_CUE_PATTERN.search(cleaned))

        # Scope documents if user explicitly selected document_ids
        if selected_document_ids:
            selected_set = set(selected_document_ids)
            scoped_docs = [d for d in workspace_documents if d.id in selected_set]
        else:
            scoped_docs = list(workspace_documents)

        spreadsheets = [
            d for d in scoped_docs if (d.file_extension or "").lower() in _SPREADSHEET_EXTENSIONS
        ]
        non_spreadsheets = [
            d
            for d in scoped_docs
            if (d.file_extension or "").lower() not in _SPREADSHEET_EXTENSIONS
        ]

        # Match explicit filenames mentioned in the question
        lowered_q = cleaned.lower()
        mentioned_spreadsheets = [
            d
            for d in spreadsheets
            if d.original_filename.lower() in lowered_q
            or (
                "." in d.original_filename
                and len(d.original_filename.rsplit(".", 1)[0]) >= 4
                and d.original_filename.rsplit(".", 1)[0].lower() in lowered_q
            )
        ]
        mentioned_non_spreadsheets = [
            d
            for d in non_spreadsheets
            if d.original_filename.lower() in lowered_q
            or (
                "." in d.original_filename
                and len(d.original_filename.rsplit(".", 1)[0]) >= 4
                and d.original_filename.rsplit(".", 1)[0].lower() in lowered_q
            )
        ]

        target_sheet = explicit_sheet_name.strip() if explicit_sheet_name else None
        if not target_sheet:
            sheet_match = _SHEET_MENTION_PATTERN.search(cleaned)
            if sheet_match:
                candidate = sheet_match.group(1).strip().rstrip(".,?!")
                if candidate.lower() not in {"the", "a", "an", "this", "that"}:
                    target_sheet = candidate

        has_analytical_cue = bool(_ANALYTICAL_CUE_PATTERN.search(cleaned))
        has_narrative_cue = bool(_NARRATIVE_DOC_CUE_PATTERN.search(cleaned))
        has_mixed_cue = bool(_MIXED_COMPARISON_PATTERN.search(cleaned))

        # No analytical cues -> pure document RAG query
        if not has_analytical_cue and not mentioned_spreadsheets:
            return QueryClassificationResult(
                route=QueryRouteType.DOCUMENT_QUERY,
                confidence=0.92,
                reason="No structured numerical or spreadsheet analytical cues detected.",
                wants_chart=False,
            )

        # Mixed query: combines spreadsheet + narrative document comparison/explanation
        if (
            spreadsheets
            and (mentioned_spreadsheets or has_analytical_cue)
            and (mentioned_non_spreadsheets or (has_narrative_cue and non_spreadsheets))
            and has_mixed_cue
        ):
            resolved = mentioned_spreadsheets or spreadsheets
            if len(resolved) == 1 or selected_document_ids:
                return QueryClassificationResult(
                    route=QueryRouteType.MIXED_QUERY,
                    confidence=0.88,
                    reason=(
                        "Question requires both spreadsheet calculation and narrative "
                        "document evidence."
                    ),
                    target_document_ids=[resolved[0].id],
                    target_sheet_name=target_sheet,
                    wants_chart=wants_chart,
                )

        # Narrative/meaning question even when a spreadsheet exists without calculation cues
        if not has_analytical_cue and mentioned_spreadsheets and not wants_chart:
            return QueryClassificationResult(
                route=QueryRouteType.DOCUMENT_QUERY,
                confidence=0.82,
                reason=(
                    "Question asks for descriptive/narrative meaning without numerical calculation."
                ),
                target_document_ids=[d.id for d in mentioned_spreadsheets],
                target_sheet_name=target_sheet,
                wants_chart=False,
            )

        # Analytical question, but no spreadsheets available in scope
        if not spreadsheets:
            return QueryClassificationResult(
                route=QueryRouteType.AMBIGUOUS_QUERY,
                confidence=0.88,
                reason=(
                    "Analytical question detected, but no processed XLSX or CSV files are in scope."
                ),
                wants_chart=wants_chart,
                clarification_prompt=(
                    "No processed XLSX or CSV spreadsheets were found in the current scope. "
                    "Please upload or select an XLSX/CSV file to run calculations."
                ),
            )

        # Resolve target spreadsheet(s)
        resolved_spreadsheets = mentioned_spreadsheets or spreadsheets
        if (
            len(resolved_spreadsheets) > 1
            and not mentioned_spreadsheets
            and not selected_document_ids
        ):
            names = ", ".join(d.original_filename for d in resolved_spreadsheets[:5])
            return QueryClassificationResult(
                route=QueryRouteType.AMBIGUOUS_QUERY,
                confidence=0.85,
                reason=(
                    "Multiple spreadsheets exist in workspace and none was explicitly specified."
                ),
                wants_chart=wants_chart,
                clarification_prompt=(
                    f"Multiple spreadsheets are available ({names}). "
                    "Please specify which file or select a single spreadsheet in the "
                    "document scope."
                ),
            )

        target_ids = [resolved_spreadsheets[0].id]

        # Mixed query: combines spreadsheet analytics with narrative/non-spreadsheet documents
        if (
            mentioned_non_spreadsheets or (has_narrative_cue and non_spreadsheets)
        ) and has_mixed_cue:
            return QueryClassificationResult(
                route=QueryRouteType.MIXED_QUERY,
                confidence=0.88,
                reason=(
                    "Question requires both spreadsheet calculation and narrative "
                    "document evidence."
                ),
                target_document_ids=target_ids,
                target_sheet_name=target_sheet,
                wants_chart=wants_chart,
            )

        return QueryClassificationResult(
            route=QueryRouteType.DATA_ANALYSIS_QUERY,
            confidence=0.93,
            reason="Structured numerical/analytical query routed to Pandas analytical engine.",
            target_document_ids=target_ids,
            target_sheet_name=target_sheet,
            wants_chart=wants_chart,
        )
