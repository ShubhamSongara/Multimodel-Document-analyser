"""Synthetic multi-format evaluation corpus and retrieval Q&A dataset for Stage 5.4."""

from dataclasses import dataclass
from pathlib import Path

import pymupdf
from docx import Document as create_docx
from openpyxl import Workbook
from PIL import Image, ImageDraw

from app.chunking.evaluation.schemas import RetrievalEvalCase


@dataclass(frozen=True, slots=True)
class EvaluationDocumentSpec:
    """Metadata for a synthetic evaluation document on disk."""

    label: str
    filename: str
    extension: str
    mime_type: str
    size_category: str  # "small" or "large"
    file_path: Path


def build_synthetic_evaluation_corpus(
    root_dir: Path,
) -> tuple[list[EvaluationDocumentSpec], list[RetrievalEvalCase]]:
    """Generate small and large test documents across all formats plus retrieval Q&A cases."""
    root_dir.mkdir(parents=True, exist_ok=True)
    specs: list[EvaluationDocumentSpec] = []

    # 1. Small TXT
    small_txt = root_dir / "small_note.txt"
    small_txt.write_text(
        "Project Apollo launched in January 2026 with a core team of five engineers.",
        encoding="utf-8",
    )
    specs.append(
        EvaluationDocumentSpec(
            label="small_txt",
            filename=small_txt.name,
            extension="txt",
            mime_type="text/plain",
            size_category="small",
            file_path=small_txt,
        )
    )

    # 2. Large TXT
    large_txt = root_dir / "large_essay.txt"
    paragraphs = [
        f"Paragraph {i}: Distributed caching reduces database read latency across regional "
        f"clusters while maintaining eventual consistency for analytical workloads in zone {i}."
        for i in range(1, 20)
    ]
    large_txt.write_text("\n\n".join(paragraphs), encoding="utf-8")
    specs.append(
        EvaluationDocumentSpec(
            label="large_txt",
            filename=large_txt.name,
            extension="txt",
            mime_type="text/plain",
            size_category="large",
            file_path=large_txt,
        )
    )

    # 3. Small Markdown & Large Markdown
    small_md = root_dir / "small_readme.md"
    small_md.write_text("# Quick Start\n\nRun pytest to verify the suite.", encoding="utf-8")
    specs.append(
        EvaluationDocumentSpec(
            label="small_md",
            filename=small_md.name,
            extension="md",
            mime_type="text/markdown",
            size_category="small",
            file_path=small_md,
        )
    )

    large_md = root_dir / "large_manual.md"
    md_sections = [
        "# System Architecture\n\n"
        "The ingestion pipeline validates uploads before storing them securely.\n",
        "## Authentication Layer\n\n"
        + " ".join(
            f"Argon2 hashing protects credential record {i} against brute force attacks."
            for i in range(1, 14)
        ),
        "## Retrieval Pipeline\n\n"
        + " ".join(
            f"Hybrid search combines dense vectors with sparse lexical signal {i}."
            for i in range(1, 14)
        ),
    ]
    large_md.write_text("\n\n".join(md_sections), encoding="utf-8")
    specs.append(
        EvaluationDocumentSpec(
            label="large_md",
            filename=large_md.name,
            extension="md",
            mime_type="text/markdown",
            size_category="large",
            file_path=large_md,
        )
    )

    # 4. Small PDF & Multi-page Large PDF
    small_pdf = root_dir / "small_brief.pdf"
    p_doc = pymupdf.open()
    p_doc.new_page().insert_text((72, 72), "Executive brief: Q1 uptime reached 99.98%.")
    p_doc.save(small_pdf)
    p_doc.close()
    specs.append(
        EvaluationDocumentSpec(
            label="small_pdf",
            filename=small_pdf.name,
            extension="pdf",
            mime_type="application/pdf",
            size_category="small",
            file_path=small_pdf,
        )
    )

    large_pdf = root_dir / "multi_page_report.pdf"
    m_doc = pymupdf.open()
    page_topics = [
        "Page 1 covers cloud infrastructure spending and Kubernetes cluster utilization.",
        "Page 2 details quarterly security audits and zero-trust network policies.",
        "Page 3 summarizes customer retention metrics reaching 94 percent.",
        "Page 4 outlines the 2027 disaster recovery drill schedule.",
    ]
    for topic in page_topics:
        m_doc.new_page().insert_text((72, 72), topic)
    m_doc.save(large_pdf)
    m_doc.close()
    specs.append(
        EvaluationDocumentSpec(
            label="large_pdf",
            filename=large_pdf.name,
            extension="pdf",
            mime_type="application/pdf",
            size_category="large",
            file_path=large_pdf,
        )
    )

    # 5. Mixed DOCX (headings + paragraphs + table with empty cell)
    mixed_docx = root_dir / "mixed_audit.docx"
    d_doc = create_docx()
    d_doc.add_heading("Compliance Summary", level=1)
    d_doc.add_paragraph("All production endpoints enforce TLS 1.3 and strict CORS.")
    tbl = d_doc.add_table(rows=4, cols=3)
    headers = ["Control", "Owner", "Status"]
    for c_idx, h in enumerate(headers):
        tbl.cell(0, c_idx).text = h
    rows = [
        ["Encryption", "Security", "Verified"],
        ["Backups", "", "Scheduled"],
        ["Logging", "Platform", "Verified"],
    ]
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            tbl.cell(r_idx, c_idx).text = val
    d_doc.save(mixed_docx)
    specs.append(
        EvaluationDocumentSpec(
            label="mixed_docx",
            filename=mixed_docx.name,
            extension="docx",
            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            size_category="large",
            file_path=mixed_docx,
        )
    )

    # 6. Multi-sheet XLSX
    xlsx_path = root_dir / "financial_workbook.xlsx"
    wb = Workbook()
    ws1 = wb.active
    assert ws1 is not None
    ws1.title = "Revenue"
    ws1.append(["Quarter", "Region", "Amount"])
    for q_idx in range(1, 31):
        ws1.append([f"Q{(q_idx % 4) + 1}", f"Zone-{q_idx}", 1000 * q_idx])
    ws2 = wb.create_sheet("Expenses")
    ws2.append(["Category", "Budget"])
    ws2.append(["Compute", 45000])
    ws2.append(["Storage", 12000])
    wb.save(xlsx_path)
    specs.append(
        EvaluationDocumentSpec(
            label="multi_sheet_xlsx",
            filename=xlsx_path.name,
            extension="xlsx",
            mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            size_category="large",
            file_path=xlsx_path,
        )
    )

    # 7. Large CSV with quoted commas and empty cells
    csv_path = root_dir / "transactions.csv"
    csv_lines = ["tx_id,description,amount"]
    for i in range(1, 36):
        desc = f'"Payment, batch {i}"' if i % 2 == 0 else ""
        csv_lines.append(f"TX-{i:03d},{desc},{i * 15}")
    csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    specs.append(
        EvaluationDocumentSpec(
            label="large_csv",
            filename=csv_path.name,
            extension="csv",
            mime_type="text/csv",
            size_category="large",
            file_path=csv_path,
        )
    )

    # 8. Images (PNG, JPG, JPEG)
    for img_name, ext, fmt in [
        ("chart_scan.png", "png", "PNG"),
        ("photo_scan.jpg", "jpg", "JPEG"),
        ("doc_scan.jpeg", "jpeg", "JPEG"),
    ]:
        img_path = root_dir / img_name
        img = Image.new("RGB", (320, 100), color=(255, 255, 255))
        ImageDraw.Draw(img).text((20, 35), f"SCAN {ext.upper()} 2026", fill=(0, 0, 0))
        img.save(img_path, format=fmt)
        specs.append(
            EvaluationDocumentSpec(
                label=f"image_{ext}",
                filename=img_path.name,
                extension=ext,
                mime_type="image/png" if ext == "png" else "image/jpeg",
                size_category="small",
                file_path=img_path,
            )
        )

    eval_cases = [
        RetrievalEvalCase(
            question_id="q_txt_apollo",
            question="When did Project Apollo launch?",
            category="paragraph",
            expected_substrings=["Project Apollo", "January 2026"],
            expected_source_file="small_note.txt",
        ),
        RetrievalEvalCase(
            question_id="q_md_argon2",
            question="How does the authentication layer protect credentials?",
            category="heading_section",
            expected_substrings=["Argon2 hashing", "brute force"],
            expected_source_file="large_manual.md",
            expected_section_heading="Authentication Layer",
        ),
        RetrievalEvalCase(
            question_id="q_pdf_retention",
            question="What were the customer retention metrics on page 3?",
            category="pdf_page",
            expected_substrings=["customer retention", "94 percent"],
            expected_source_file="multi_page_report.pdf",
            expected_page_number=3,
        ),
        RetrievalEvalCase(
            question_id="q_docx_table",
            question="What is the status of Encryption control in the audit table?",
            category="table",
            expected_substrings=["Encryption", "Security", "Verified"],
            expected_source_file="mixed_audit.docx",
        ),
        RetrievalEvalCase(
            question_id="q_xlsx_expenses",
            question="What is the Compute budget in Expenses?",
            category="excel_sheet",
            expected_substrings=["Compute", "45000"],
            expected_source_file="financial_workbook.xlsx",
            expected_sheet_name="Expenses",
        ),
        RetrievalEvalCase(
            question_id="q_csv_tx",
            question="Which transaction has Payment batch 10?",
            category="csv_rows",
            expected_substrings=["TX-010", "Payment, batch 10"],
            expected_source_file="transactions.csv",
        ),
        RetrievalEvalCase(
            question_id="q_img_ocr",
            question="What does the scanned PNG chart image show?",
            category="image_multimodal",
            expected_substrings=["CHART", "2026"],
            expected_source_file="chart_scan.png",
        ),
    ]

    return specs, eval_cases
