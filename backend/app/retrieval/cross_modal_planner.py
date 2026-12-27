"""Cross-modal query understanding and planning for Phase 10 Stage 10.4."""

import re
import uuid
from dataclasses import dataclass

from app.retrieval.cross_modal_schemas import (
    CrossModalOperation,
    CrossModalQueryPlan,
    ModalityGroup,
    modality_for_extension,
)

_COMPARISON_PATTERN = re.compile(
    r"\b(compare|comparison|versus|vs\.?|difference|differences|discrepanc(?:y|ies)|"
    r"mismatch|mismatches|match|matches|consistent|consistency|contrast|align|alignment)\b",
    re.IGNORECASE,
)
_EXPLANATION_PATTERN = re.compile(
    r"\b(explain|why|reason|reasons|describe|clarify|interpret|elaborate|cause|causes)\b",
    re.IGNORECASE,
)
_SUMMARIZATION_PATTERN = re.compile(
    r"\b(summarize|summary|overview|synthesize|synthesis|combine|combined|across all|"
    r"all documents|all files|overall)\b",
    re.IGNORECASE,
)
_COMBINATION_PATTERN = re.compile(
    r"\b(both|together|combine|cross[- ]reference|along with|as well as|using both|"
    r"from the .* and (?:the )?)\b",
    re.IGNORECASE,
)

_MODALITY_PATTERNS: dict[ModalityGroup, re.Pattern[str]] = {
    ModalityGroup.SPREADSHEET: re.compile(
        r"\b(excel|xlsx|xls|spreadsheet|spreadsheets|workbook|workbooks|sheet|sheets|"
        r"worksheet|worksheets|csv|row|rows|column|columns)\b",
        re.IGNORECASE,
    ),
    ModalityGroup.PDF: re.compile(
        r"\b(pdf|pdfs|report|reports|whitepaper|manual|policy|contract|page|pages)\b",
        re.IGNORECASE,
    ),
    ModalityGroup.IMAGE: re.compile(
        r"\b(image|images|chart|charts|diagram|diagrams|graph|graphs|screenshot|screenshots|"
        r"photo|photos|picture|pictures|png|jpg|jpeg|visual|visuals)\b",
        re.IGNORECASE,
    ),
    ModalityGroup.DOCX: re.compile(
        r"\b(docx|word|doc|proposal|proposals|specification|specs)\b",
        re.IGNORECASE,
    ),
    ModalityGroup.TEXT: re.compile(
        r"\b(txt|markdown|md|notes|readme|text file)\b",
        re.IGNORECASE,
    ),
}

_SHEET_PATTERNS = (
    re.compile(r"\bsheet\s+['\"]([^'\"]{1,100})['\"]", re.IGNORECASE),
    re.compile(r"\bsheet\s+([A-Za-z0-9_.-]{1,64})\b", re.IGNORECASE),
    re.compile(r"\b([A-Za-z0-9_.-]{1,64})\s+sheet\b", re.IGNORECASE),
)
_SECTION_PATTERNS = (
    re.compile(r"\bsection\s+['\"]([^'\"]{1,120})['\"]", re.IGNORECASE),
    re.compile(r"\bsection\s+([A-Za-z0-9_.-]{1,64})\b", re.IGNORECASE),
)
_FOLLOWUP_PRONOUN_PATTERN = re.compile(
    r"\b(it|its|that|those|these|they|them|both|the two|same)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class DocumentDescriptor:
    """Lightweight document descriptor used by CrossModalQueryPlanner."""

    id: uuid.UUID
    original_filename: str
    file_extension: str


class CrossModalQueryPlanner:
    """Detects cross-modal intent, target modalities, filenames, and source groups."""

    def plan(
        self,
        *,
        query: str,
        documents: list[DocumentDescriptor],
        conversation_context: str | None = None,
        explicit_sheet_name: str | None = None,
    ) -> CrossModalQueryPlan:
        """Analyze query and workspace documents to build a deterministic CrossModalQueryPlan."""
        cleaned_query = query.strip()
        combined_text = cleaned_query
        if conversation_context and _FOLLOWUP_PRONOUN_PATTERN.search(cleaned_query):
            combined_text = f"{cleaned_query}\n{conversation_context.strip()}"

        available_modalities: list[ModalityGroup] = []
        for doc in documents:
            mod = modality_for_extension(doc.file_extension)
            if mod is not None and mod not in available_modalities:
                available_modalities.append(mod)

        target_filenames = self._match_filenames(cleaned_query, documents)
        if not target_filenames and combined_text != cleaned_query:
            target_filenames = self._match_filenames(combined_text, documents)

        target_modalities = self._detect_modalities(cleaned_query)
        if not target_modalities and combined_text != cleaned_query:
            target_modalities = self._detect_modalities(combined_text)

        # Infer modalities from explicitly matched filenames.
        for doc in documents:
            if doc.original_filename in target_filenames:
                mod = modality_for_extension(doc.file_extension)
                if mod is not None and mod not in target_modalities:
                    target_modalities.append(mod)

        # Keep only modalities that actually exist in the eligible workspace documents,
        # unless the user explicitly asked for a missing modality (keep it so coverage reports it!).
        operation = self._classify_operation(
            cleaned_query,
            num_target_modalities=len(target_modalities),
            num_target_filenames=len(target_filenames),
        )

        # For workspace-wide comparison / summarization / combination when <2 modalities were named,
        # expand to all available modalities in the workspace so every source type is represented.
        if (
            operation
            in {
                CrossModalOperation.COMPARISON,
                CrossModalOperation.SUMMARIZATION,
                CrossModalOperation.COMBINATION,
            }
            and len(target_modalities) < 2
            and len(available_modalities) >= 2
        ):
            for mod in available_modalities:
                if mod not in target_modalities:
                    target_modalities.append(mod)

        target_sheet_names = self._extract_matches(_SHEET_PATTERNS, cleaned_query)
        if explicit_sheet_name and explicit_sheet_name.strip():
            sheet_val = explicit_sheet_name.strip()
            if sheet_val not in target_sheet_names:
                target_sheet_names.insert(0, sheet_val)

        target_sections = self._extract_matches(_SECTION_PATTERNS, cleaned_query)

        is_multi_source = (
            len(target_modalities) >= 2
            or len(target_filenames) >= 2
            or (
                operation
                in {
                    CrossModalOperation.COMPARISON,
                    CrossModalOperation.SUMMARIZATION,
                    CrossModalOperation.COMBINATION,
                }
                and len(documents) >= 2
            )
            or (
                operation == CrossModalOperation.EXPLANATION
                and len(available_modalities) >= 2
                and len(target_modalities) >= 1
                and bool(_COMBINATION_PATTERN.search(cleaned_query))
            )
        )

        sub_queries: dict[str, str] = {}
        if is_multi_source:
            for mod in target_modalities:
                sub_queries[mod.value] = cleaned_query

        return CrossModalQueryPlan(
            operation=operation,
            is_multi_source=is_multi_source,
            target_modalities=target_modalities,
            target_filenames=target_filenames,
            target_sheet_names=target_sheet_names,
            target_sections=target_sections,
            sub_queries=sub_queries,
            planner_source="deterministic",
        )

    def _classify_operation(
        self,
        query: str,
        *,
        num_target_modalities: int,
        num_target_filenames: int,
    ) -> CrossModalOperation:
        if _COMPARISON_PATTERN.search(query):
            return CrossModalOperation.COMPARISON
        if _SUMMARIZATION_PATTERN.search(query):
            return CrossModalOperation.SUMMARIZATION
        if _EXPLANATION_PATTERN.search(query):
            if num_target_modalities >= 2 or num_target_filenames >= 2:
                return CrossModalOperation.EXPLANATION
            return CrossModalOperation.EXPLANATION
        if (
            num_target_modalities >= 2
            or num_target_filenames >= 2
            or _COMBINATION_PATTERN.search(query)
        ):
            return CrossModalOperation.COMBINATION
        return CrossModalOperation.SINGLE_SOURCE

    def _detect_modalities(self, text: str) -> list[ModalityGroup]:
        detected: list[ModalityGroup] = []
        for modality, pattern in _MODALITY_PATTERNS.items():
            if pattern.search(text) and modality not in detected:
                detected.append(modality)
        return detected

    def _match_filenames(
        self, text: str, documents: list[DocumentDescriptor]
    ) -> list[str]:
        lowered = text.lower()
        matched: list[str] = []
        for doc in documents:
            name = doc.original_filename
            stem = name.rsplit(".", 1)[0] if "." in name else name
            if name.lower() in lowered or (len(stem) >= 4 and stem.lower() in lowered):
                if name not in matched:
                    matched.append(name)
        return matched

    def _extract_matches(
        self, patterns: tuple[re.Pattern[str], ...], text: str
    ) -> list[str]:
        results: list[str] = []
        stop_words = {"the", "a", "an", "this", "that", "each", "every", "all", "and", "or"}
        for pattern in patterns:
            for match in pattern.findall(text):
                candidate = match.strip()
                if (
                    candidate
                    and candidate.lower() not in stop_words
                    and candidate not in results
                ):
                    results.append(candidate)
        return results
