"""Cross-modal multi-source retrieval orchestrator for Phase 10 Stage 10.4."""

import logging
import math
import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import (
    AppException,
    ResourceNotFoundError,
    RetrievalValidationError,
)
from app.models.document import Document
from app.models.workspace import Workspace
from app.retrieval.cross_modal_planner import CrossModalQueryPlanner, DocumentDescriptor
from app.retrieval.cross_modal_schemas import (
    CrossModalQueryPlan,
    CrossModalRetrievalResponse,
    ModalityGroup,
    SourceCoverageItem,
    modality_for_extension,
)
from app.retrieval.hybrid_service import HybridRetrievalService
from app.retrieval.schemas import HybridRetrievedChunkItem

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _RetrievalBucket:
    label: str
    modality: ModalityGroup | None
    document_ids: list[uuid.UUID]
    query: str
    sheet_name: str | None = None


class CrossModalRetrievalService:
    """Orchestrates multi-source, multi-format retrieval reusing HybridRetrievalService."""

    def __init__(
        self,
        db: Session,
        *,
        hybrid_service: HybridRetrievalService,
        planner: CrossModalQueryPlanner | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._db = db
        self._hybrid = hybrid_service
        self._planner = planner or CrossModalQueryPlanner()
        self._settings = settings or get_settings()

    def retrieve(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        query: str,
        document_ids: list[uuid.UUID] | None = None,
        top_k: int | None = None,
        allow_partial: bool | None = None,
        sheet_name: str | None = None,
        conversation_context: str | None = None,
    ) -> CrossModalRetrievalResponse:
        """Plan and execute cross-modal retrieval across authorized workspace sources."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise RetrievalValidationError("Retrieval query must not be blank.")

        effective_top_k = (
            top_k if top_k is not None else self._settings.RETRIEVAL_DEFAULT_TOP_K
        )
        if effective_top_k < 1 or effective_top_k > self._settings.RETRIEVAL_MAX_TOP_K:
            raise RetrievalValidationError(
                f"top_k must be between 1 and {self._settings.RETRIEVAL_MAX_TOP_K}."
            )

        effective_allow_partial = (
            self._settings.HYBRID_ALLOW_PARTIAL_DEFAULT
            if allow_partial is None
            else allow_partial
        )

        workspace = self._db.scalar(
            select(Workspace).where(
                Workspace.id == workspace_id,
                Workspace.user_id == user_id,
            )
        )
        if workspace is None:
            raise ResourceNotFoundError("Workspace not found.")

        doc_stmt = select(Document).where(
            Document.workspace_id == workspace_id,
            Document.user_id == user_id,
            Document.status == DocumentStatus.COMPLETED,
        )
        if document_ids:
            unique_doc_ids = list(dict.fromkeys(document_ids))
            doc_stmt = doc_stmt.where(Document.id.in_(unique_doc_ids))
        else:
            unique_doc_ids = None

        eligible_docs = list(self._db.scalars(doc_stmt).all())
        if unique_doc_ids and len(eligible_docs) != len(unique_doc_ids):
            found_ids = {doc.id for doc in eligible_docs}
            missing = [str(doc_id) for doc_id in unique_doc_ids if doc_id not in found_ids]
            # Let HybridRetrievalService enforce exact validation if unowned/non-existent,
            # or if documents exist but aren't PROCESSED yet, still validate ownership.
            owned_any = list(
                self._db.scalars(
                    select(Document.id).where(
                        Document.workspace_id == workspace_id,
                        Document.user_id == user_id,
                        Document.id.in_(unique_doc_ids),
                    )
                ).all()
            )
            if len(owned_any) != len(unique_doc_ids):
                raise RetrievalValidationError(
                    f"One or more document_ids do not belong to workspace {workspace_id}: "
                    f"{', '.join(missing)}."
                )

        descriptors = [
            DocumentDescriptor(
                id=doc.id,
                original_filename=doc.original_filename,
                file_extension=doc.file_extension,
            )
            for doc in eligible_docs
        ]
        plan = self._planner.plan(
            query=cleaned_query,
            documents=descriptors,
            conversation_context=conversation_context,
            explicit_sheet_name=sheet_name,
        )

        if not plan.is_multi_source or len(eligible_docs) <= 1:
            return self._run_single_source(
                user_id=user_id,
                workspace_id=workspace_id,
                query=cleaned_query,
                document_ids=unique_doc_ids,
                top_k=effective_top_k,
                allow_partial=effective_allow_partial,
                sheet_name=sheet_name,
                plan=plan,
                eligible_docs=eligible_docs,
            )

        buckets, missing_modality_items = self._build_buckets(
            plan=plan,
            eligible_docs=eligible_docs,
            query=cleaned_query,
            explicit_sheet_name=sheet_name,
        )

        if not buckets:
            return self._run_single_source(
                user_id=user_id,
                workspace_id=workspace_id,
                query=cleaned_query,
                document_ids=unique_doc_ids,
                top_k=effective_top_k,
                allow_partial=effective_allow_partial,
                sheet_name=sheet_name,
                plan=plan,
                eligible_docs=eligible_docs,
            )

        per_bucket_top_k = max(
            3, min(effective_top_k, math.ceil(effective_top_k / len(buckets)) + 1)
        )
        bucket_results: list[tuple[_RetrievalBucket, list[HybridRetrievedChunkItem]]] = []
        source_coverage: list[SourceCoverageItem] = list(missing_modality_items)
        warnings: list[str] = []
        for item in missing_modality_items:
            warnings.append(
                f"No processed documents found for requested source '{item.source_label}'."
            )

        for bucket in buckets:
            try:
                response = self._hybrid.retrieve(
                    user_id=user_id,
                    workspace_id=workspace_id,
                    query=bucket.query,
                    document_ids=bucket.document_ids,
                    top_k=per_bucket_top_k,
                    allow_partial=True,
                    sheet_name=bucket.sheet_name,
                )
            except AppException as exc:
                logger.warning(
                    "Cross-modal retrieval bucket failed: label=%s workspace_id=%s error=%s",
                    bucket.label,
                    workspace_id,
                    exc.message,
                )
                source_coverage.append(
                    SourceCoverageItem(
                        source_label=bucket.label,
                        modality=bucket.modality,
                        document_ids=bucket.document_ids,
                        retrieved_count=0,
                        status="failed",
                        error=exc.message,
                    )
                )
                warnings.append(f"Retrieval failed for source '{bucket.label}': {exc.message}")
                continue

            if response.warnings:
                warnings.extend(response.warnings)

            if not response.results:
                source_coverage.append(
                    SourceCoverageItem(
                        source_label=bucket.label,
                        modality=bucket.modality,
                        document_ids=bucket.document_ids,
                        retrieved_count=0,
                        status="missing",
                    )
                )
                warnings.append(f"No relevant evidence found in source '{bucket.label}'.")
                continue

            bucket_results.append((bucket, response.results))
            source_coverage.append(
                SourceCoverageItem(
                    source_label=bucket.label,
                    modality=bucket.modality,
                    document_ids=bucket.document_ids,
                    retrieved_count=len(response.results),
                    status="covered",
                )
            )

        requested_sources = [item.source_label for item in source_coverage]
        covered_sources = [
            item.source_label for item in source_coverage if item.status == "covered"
        ]
        missing_sources = [
            item.source_label for item in source_coverage if item.status == "missing"
        ]
        failed_sources = [
            item.source_label for item in source_coverage if item.status == "failed"
        ]

        if failed_sources and not covered_sources and not effective_allow_partial:
            raise RetrievalValidationError(
                "All cross-modal retrieval sources failed."
            )

        consolidated = self._consolidate_results(
            bucket_results=bucket_results,
            top_k=effective_top_k,
        )

        return CrossModalRetrievalResponse(
            workspace_id=workspace_id,
            query=cleaned_query,
            top_k=effective_top_k,
            total_results=len(consolidated),
            plan=plan,
            requested_sources=requested_sources,
            covered_sources=covered_sources,
            missing_sources=missing_sources,
            failed_sources=failed_sources,
            source_coverage=source_coverage,
            is_partial=bool(missing_sources or failed_sources),
            warnings=list(dict.fromkeys(warnings)),
            results=consolidated,
        )

    def _run_single_source(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        query: str,
        document_ids: list[uuid.UUID] | None,
        top_k: int,
        allow_partial: bool,
        sheet_name: str | None,
        plan: CrossModalQueryPlan,
        eligible_docs: list[Document],
    ) -> CrossModalRetrievalResponse:
        effective_sheet = sheet_name or (
            plan.target_sheet_names[0] if len(plan.target_sheet_names) == 1 else None
        )
        response = self._hybrid.retrieve(
            user_id=user_id,
            workspace_id=workspace_id,
            query=query,
            document_ids=document_ids,
            top_k=top_k,
            allow_partial=allow_partial,
            sheet_name=effective_sheet,
        )
        label = (
            f"modality:{plan.target_modalities[0].value}"
            if len(plan.target_modalities) == 1
            else "workspace:all"
        )
        status_val = "covered" if response.results else "missing"
        coverage = [
            SourceCoverageItem(
                source_label=label,
                modality=plan.target_modalities[0]
                if len(plan.target_modalities) == 1
                else None,
                document_ids=[d.id for d in eligible_docs],
                retrieved_count=len(response.results),
                status=status_val,
            )
        ]
        return CrossModalRetrievalResponse(
            workspace_id=workspace_id,
            query=query,
            top_k=top_k,
            total_results=response.total_results,
            plan=plan,
            requested_sources=[label],
            covered_sources=[label] if status_val == "covered" else [],
            missing_sources=[label] if status_val == "missing" else [],
            failed_sources=[],
            source_coverage=coverage,
            is_partial=response.is_partial,
            warnings=list(response.warnings),
            results=response.results,
        )

    def _build_buckets(
        self,
        *,
        plan: CrossModalQueryPlan,
        eligible_docs: list[Document],
        query: str,
        explicit_sheet_name: str | None,
    ) -> tuple[list[_RetrievalBucket], list[SourceCoverageItem]]:
        buckets: list[_RetrievalBucket] = []
        missing_items: list[SourceCoverageItem] = []

        # Case 1: Multiple specific filenames targeted (e.g. comparing two PDFs or files).
        if len(plan.target_filenames) >= 2:
            by_name = {doc.original_filename: doc for doc in eligible_docs}
            for filename in plan.target_filenames:
                doc = by_name.get(filename)
                if doc is None:
                    missing_items.append(
                        SourceCoverageItem(
                            source_label=f"document:{filename}",
                            modality=None,
                            document_ids=[],
                            retrieved_count=0,
                            status="missing",
                        )
                    )
                    continue
                mod = modality_for_extension(doc.file_extension)
                sheet = (
                    explicit_sheet_name
                    or (plan.target_sheet_names[0] if len(plan.target_sheet_names) == 1 else None)
                    if mod == ModalityGroup.SPREADSHEET
                    else None
                )
                buckets.append(
                    _RetrievalBucket(
                        label=f"document:{doc.original_filename}",
                        modality=mod,
                        document_ids=[doc.id],
                        query=query,
                        sheet_name=sheet,
                    )
                )
            return buckets, missing_items

        # Case 2: Multiple modalities targeted (e.g. Excel + PDF, Image + Spreadsheet).
        docs_by_mod: dict[ModalityGroup, list[Document]] = {}
        for doc in eligible_docs:
            mod = modality_for_extension(doc.file_extension)
            if mod is not None:
                docs_by_mod.setdefault(mod, []).append(doc)

        target_mods = list(plan.target_modalities) or list(docs_by_mod.keys())
        for mod in target_mods:
            mod_docs = docs_by_mod.get(mod, [])
            if not mod_docs:
                missing_items.append(
                    SourceCoverageItem(
                        source_label=f"modality:{mod.value}",
                        modality=mod,
                        document_ids=[],
                        retrieved_count=0,
                        status="missing",
                    )
                )
                continue
            sheet = (
                explicit_sheet_name
                or (plan.target_sheet_names[0] if len(plan.target_sheet_names) == 1 else None)
                if mod == ModalityGroup.SPREADSHEET
                else None
            )
            buckets.append(
                _RetrievalBucket(
                    label=f"modality:{mod.value}",
                    modality=mod,
                    document_ids=[doc.id for doc in mod_docs],
                    query=plan.sub_queries.get(mod.value, query),
                    sheet_name=sheet,
                )
            )

        # Case 3: Multi-document single modality (e.g. "compare all PDFs").
        if len(buckets) == 1 and len(buckets[0].document_ids) >= 2:
            only_bucket = buckets[0]
            doc_map = {doc.id: doc for doc in eligible_docs}
            split_buckets: list[_RetrievalBucket] = []
            for doc_id in only_bucket.document_ids:
                doc = doc_map[doc_id]
                split_buckets.append(
                    _RetrievalBucket(
                        label=f"document:{doc.original_filename}",
                        modality=only_bucket.modality,
                        document_ids=[doc.id],
                        query=only_bucket.query,
                        sheet_name=only_bucket.sheet_name,
                    )
                )
            return split_buckets, missing_items

        return buckets, missing_items

    def _consolidate_results(
        self,
        *,
        bucket_results: list[tuple[_RetrievalBucket, list[HybridRetrievedChunkItem]]],
        top_k: int,
    ) -> list[HybridRetrievedChunkItem]:
        """Round-robin interleave across covered sources, deduplicating by chunk_id."""
        if not bucket_results:
            return []

        selected: list[HybridRetrievedChunkItem] = []
        seen_chunk_ids: set[uuid.UUID] = set()
        max_len = max(len(items) for _, items in bucket_results)

        for idx in range(max_len):
            for _, items in bucket_results:
                if idx >= len(items):
                    continue
                item = items[idx]
                if item.chunk_id in seen_chunk_ids:
                    continue
                seen_chunk_ids.add(item.chunk_id)
                selected.append(
                    item.model_copy(update={"final_rank": len(selected) + 1})
                )
                if len(selected) >= top_k:
                    return selected

        return selected
