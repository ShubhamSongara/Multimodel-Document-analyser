"""Unit tests for Stage 10.4 CrossModalQueryPlanner."""

import uuid

from app.retrieval.cross_modal_planner import CrossModalQueryPlanner, DocumentDescriptor
from app.retrieval.cross_modal_schemas import CrossModalOperation, ModalityGroup


def _sample_docs() -> list[DocumentDescriptor]:
    return [
        DocumentDescriptor(
            id=uuid.uuid4(),
            original_filename="q4_sales.xlsx",
            file_extension=".xlsx",
        ),
        DocumentDescriptor(
            id=uuid.uuid4(),
            original_filename="annual_report.pdf",
            file_extension=".pdf",
        ),
        DocumentDescriptor(
            id=uuid.uuid4(),
            original_filename="revenue_chart.png",
            file_extension=".png",
        ),
        DocumentDescriptor(
            id=uuid.uuid4(),
            original_filename="executive_brief.docx",
            file_extension=".docx",
        ),
    ]


def test_planner_detects_excel_and_pdf_explanation() -> None:
    planner = CrossModalQueryPlanner()
    plan = planner.plan(
        query=(
            "Find the Q4 revenue in the Excel sheet and explain why it dropped "
            "using the PDF report."
        ),
        documents=_sample_docs(),
    )
    assert plan.is_multi_source is True
    assert plan.operation == CrossModalOperation.EXPLANATION
    assert ModalityGroup.SPREADSHEET in plan.target_modalities
    assert ModalityGroup.PDF in plan.target_modalities


def test_planner_detects_spreadsheet_and_image_comparison() -> None:
    planner = CrossModalQueryPlanner()
    plan = planner.plan(
        query="Compare the spreadsheet revenue figures with the revenue_chart.png chart.",
        documents=_sample_docs(),
    )
    assert plan.is_multi_source is True
    assert plan.operation == CrossModalOperation.COMPARISON
    assert ModalityGroup.SPREADSHEET in plan.target_modalities
    assert ModalityGroup.IMAGE in plan.target_modalities
    assert "revenue_chart.png" in plan.target_filenames


def test_planner_detects_multi_source_summarization_across_all_documents() -> None:
    planner = CrossModalQueryPlanner()
    plan = planner.plan(
        query="Summarize the key findings across all documents in this workspace.",
        documents=_sample_docs(),
    )
    assert plan.is_multi_source is True
    assert plan.operation == CrossModalOperation.SUMMARIZATION
    assert len(plan.target_modalities) == 4


def test_planner_extracts_sheet_name_and_sections() -> None:
    planner = CrossModalQueryPlanner()
    plan = planner.plan(
        query=(
            "Compare sheet 'Q4_Summary' in q4_sales.xlsx with section 'Outlook' "
            "in annual_report.pdf."
        ),
        documents=_sample_docs(),
    )
    assert plan.is_multi_source is True
    assert "Q4_Summary" in plan.target_sheet_names
    assert "Outlook" in plan.target_sections
    assert "q4_sales.xlsx" in plan.target_filenames
    assert "annual_report.pdf" in plan.target_filenames


def test_planner_resolves_followup_pronouns_from_conversation_context() -> None:
    planner = CrossModalQueryPlanner()
    plan = planner.plan(
        query="Do those two match?",
        documents=_sample_docs(),
        conversation_context="User previously asked about q4_sales.xlsx and annual_report.pdf.",
    )
    assert plan.is_multi_source is True
    assert plan.operation == CrossModalOperation.COMPARISON
    assert "q4_sales.xlsx" in plan.target_filenames
    assert "annual_report.pdf" in plan.target_filenames


def test_planner_keeps_single_source_query_focused() -> None:
    planner = CrossModalQueryPlanner()
    plan = planner.plan(
        query="What is the company holiday policy?",
        documents=_sample_docs(),
    )
    assert plan.is_multi_source is False
    assert plan.operation == CrossModalOperation.SINGLE_SOURCE
