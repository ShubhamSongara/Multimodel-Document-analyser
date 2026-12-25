"""Versioned grounded evaluation dataset for Phase 7 Stage 7.5."""

import uuid
from dataclasses import dataclass

from app.retrieval.evaluation.schemas import EvaluationDataset, EvaluationQueryItem

EVALUATION_DATASET_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class EvaluationCorpusChunk:
    """Controlled grounded chunk fixture for reproducible retrieval evaluation."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    source_file: str
    chunk_index: int
    content: str
    page_number: int | None = None
    sheet_name: str | None = None
    row_start: int | None = None
    row_end: int | None = None
    section_heading: str | None = None
    chunk_type: str = "text"


@dataclass(frozen=True, slots=True)
class EvaluationCorpusFixture:
    """Complete grounded corpus + versioned queries for reproducible evaluation."""

    workspace_id: uuid.UUID
    document_ids: list[uuid.UUID]
    chunks: list[EvaluationCorpusChunk]
    dataset: EvaluationDataset


def build_default_evaluation_fixture() -> EvaluationCorpusFixture:
    """Build deterministic grounded corpus and 9-category evaluation dataset v1.0.0."""
    ws_id = uuid.UUID("77000000-0000-0000-0000-000000000001")
    doc_fin = uuid.UUID("77000000-0000-0000-0000-000000000101")
    doc_arch = uuid.UUID("77000000-0000-0000-0000-000000000102")
    doc_sheet = uuid.UUID("77000000-0000-0000-0000-000000000103")

    c_fin_1 = uuid.UUID("77000000-0000-0000-0000-000000001001")
    c_fin_2 = uuid.UUID("77000000-0000-0000-0000-000000001002")
    c_arch_1 = uuid.UUID("77000000-0000-0000-0000-000000001003")
    c_arch_2 = uuid.UUID("77000000-0000-0000-0000-000000001004")
    c_arch_3 = uuid.UUID("77000000-0000-0000-0000-000000001005")
    c_sheet_1 = uuid.UUID("77000000-0000-0000-0000-000000001006")
    c_fin_3 = uuid.UUID("77000000-0000-0000-0000-000000001007")

    chunks = [
        EvaluationCorpusChunk(
            chunk_id=c_fin_1,
            document_id=doc_fin,
            source_file="annual_financial_report_2026.pdf",
            chunk_index=0,
            page_number=2,
            section_heading="Executive Revenue Summary",
            content=(
                "Apex Meridian Technologies reported annual recurring revenue growth of 98.75% "
                "for fiscal period ending 2026-12-25, driven by enterprise document automation."
            ),
        ),
        EvaluationCorpusChunk(
            chunk_id=c_fin_2,
            document_id=doc_fin,
            source_file="annual_financial_report_2026.pdf",
            chunk_index=1,
            page_number=5,
            section_heading="Vendor Settlement Ledger",
            content=(
                "Invoice INV-2026-0045 issued to Dr. Aarav Deshmukh at PICT Pune was settled "
                "for ₹12,50,000 covering annual multimodal indexing infrastructure."
            ),
        ),
        EvaluationCorpusChunk(
            chunk_id=c_fin_3,
            document_id=doc_fin,
            source_file="annual_financial_report_2026.pdf",
            chunk_index=2,
            page_number=7,
            section_heading="Cloud Cost Breakdown",
            content=(
                "Enterprise document automation reduced manual review overhead by 42% across "
                "quarterly compliance audits."
            ),
        ),
        EvaluationCorpusChunk(
            chunk_id=c_arch_1,
            document_id=doc_arch,
            source_file="rag_architecture_spec.md",
            chunk_index=0,
            section_heading="Embedding Layer",
            content=(
                "Dense semantic vectors are generated with gemini-embedding-001 at 768 "
                "dimensions using RETRIEVAL_DOCUMENT and RETRIEVAL_QUERY task types."
            ),
        ),
        EvaluationCorpusChunk(
            chunk_id=c_arch_2,
            document_id=doc_arch,
            source_file="rag_architecture_spec.md",
            chunk_index=1,
            section_heading="Native Runtime Modules",
            content=(
                "High-throughput PDF parsing extensions leverage C++ bindings and FastAPI "
                "workers backed by PostgreSQL and ChromaDB."
            ),
        ),
        EvaluationCorpusChunk(
            chunk_id=c_arch_3,
            document_id=doc_arch,
            source_file="rag_architecture_spec.md",
            chunk_index=2,
            section_heading="Legacy Fallback",
            content=(
                "Deprecated module XQ-ZETA-9918 remains documented only for archival "
                "compatibility audits."
            ),
        ),
        EvaluationCorpusChunk(
            chunk_id=c_sheet_1,
            document_id=doc_sheet,
            source_file="product_sku_catalog.xlsx",
            chunk_index=0,
            sheet_name="SKU_Pricing",
            row_start=2,
            row_end=15,
            section_heading="SKU_Pricing",
            chunk_type="excel_sheet",
            content=(
                "SKU-DOC-409 Enterprise OCR Pack | Tier: Gold | Price: ₹12,50,000 | "
                "SLA Uptime: 99.95%"
            ),
        ),
    ]

    queries = [
        EvaluationQueryItem(
            question_id="q01_natural_language",
            query="How did enterprise document automation impact revenue and compliance?",
            category="natural_language",
            workspace_id=ws_id,
            expected_relevant_chunk_ids=[c_fin_1, c_fin_3],
            expected_relevant_document_ids=[doc_fin],
            expected_page_numbers=[2, 7],
            relevance_judgments={c_fin_1: 2, c_fin_3: 2},
        ),
        EvaluationQueryItem(
            question_id="q02_exact_name",
            query="Dr. Aarav Deshmukh Apex Meridian Technologies",
            category="exact_name",
            workspace_id=ws_id,
            expected_relevant_chunk_ids=[c_fin_2, c_fin_1],
            expected_relevant_document_ids=[doc_fin],
            expected_page_numbers=[5, 2],
            relevance_judgments={c_fin_2: 2, c_fin_1: 1},
        ),
        EvaluationQueryItem(
            question_id="q03_technical_term",
            query="gemini-embedding-001",
            category="technical_terminology",
            workspace_id=ws_id,
            expected_relevant_chunk_ids=[c_arch_1],
            expected_relevant_document_ids=[doc_arch],
            relevance_judgments={c_arch_1: 2},
        ),
        EvaluationQueryItem(
            question_id="q04_invoice_id",
            query="INV-2026-0045",
            category="id_or_product_code",
            workspace_id=ws_id,
            expected_relevant_chunk_ids=[c_fin_2],
            expected_relevant_document_ids=[doc_fin],
            expected_page_numbers=[5],
            relevance_judgments={c_fin_2: 2},
        ),
        EvaluationQueryItem(
            question_id="q05_financial_value",
            query="₹12,50,000",
            category="financial_value",
            workspace_id=ws_id,
            expected_relevant_chunk_ids=[c_fin_2, c_sheet_1],
            expected_relevant_document_ids=[doc_fin, doc_sheet],
            expected_page_numbers=[5],
            expected_sheet_names=["SKU_Pricing"],
            expected_row_ranges=[(2, 15)],
            relevance_judgments={c_fin_2: 2, c_sheet_1: 2},
        ),
        EvaluationQueryItem(
            question_id="q06_date_and_percentage",
            query="98.75% 2026-12-25",
            category="date_and_percentage",
            workspace_id=ws_id,
            expected_relevant_chunk_ids=[c_fin_1],
            expected_relevant_document_ids=[doc_fin],
            expected_page_numbers=[2],
            relevance_judgments={c_fin_1: 2},
        ),
        EvaluationQueryItem(
            question_id="q07_rare_keyword",
            query="XQ-ZETA-9918",
            category="rare_keyword",
            workspace_id=ws_id,
            expected_relevant_chunk_ids=[c_arch_3],
            expected_relevant_document_ids=[doc_arch],
            relevance_judgments={c_arch_3: 2},
        ),
        EvaluationQueryItem(
            question_id="q08_multi_chunk",
            query="PostgreSQL ChromaDB C++ FastAPI multimodal",
            category="multi_chunk",
            workspace_id=ws_id,
            expected_relevant_chunk_ids=[c_arch_2, c_fin_2],
            expected_relevant_document_ids=[doc_arch, doc_fin],
            relevance_judgments={c_arch_2: 2, c_fin_2: 1},
        ),
        EvaluationQueryItem(
            question_id="q09_no_relevant_answer",
            query="quantum_photonic_cryostat_calibration_404",
            category="no_relevant_answer",
            workspace_id=ws_id,
            expected_relevant_chunk_ids=[],
            expected_relevant_document_ids=[],
            relevance_judgments={},
        ),
    ]

    dataset = EvaluationDataset(
        dataset_version=EVALUATION_DATASET_VERSION,
        description=(
            "Controlled multimodal retrieval evaluation dataset covering natural language, "
            "exact names, technical terms, IDs, financial figures, dates/percentages, "
            "rare keywords, multi-chunk queries, and unanswerable queries."
        ),
        grounding_notes=(
            "Every relevance judgment maps directly to exact token/semantic content "
            "in the corresponding EvaluationCorpusChunk."
        ),
        queries=queries,
    )
    return EvaluationCorpusFixture(
        workspace_id=ws_id,
        document_ids=[doc_fin, doc_arch, doc_sheet],
        chunks=chunks,
        dataset=dataset,
    )
