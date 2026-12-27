"""Structured PDF table extraction using PyMuPDF find_tables (ruled & borderless)."""

import uuid

import pymupdf

from app.extraction.schemas import ExtractedTable, SourceLocation


def _clean_cell(val: object) -> str:
    if val is None:
        return ""
    # Preserve multi-line cell structure while normalizing excessive spaces per line
    lines = [line.strip() for line in str(val).splitlines()]
    return "\n".join(line for line in lines if line)


def _is_valid_table_matrix(matrix: list[list[str]]) -> bool:
    if len(matrix) < 2:
        return False
    col_count = max((len(r) for r in matrix), default=0)
    if col_count < 2:
        return False
    non_empty = sum(1 for r in matrix for c in r if c.strip())
    return non_empty >= 3


def extract_tables_from_page(
    page: pymupdf.Page,
    *,
    document_id: uuid.UUID,
    page_number: int,
) -> list[ExtractedTable]:
    """Extract ruled and borderless tables from a single PDF page."""
    extracted: list[ExtractedTable] = []
    seen_bboxes: list[list[float]] = []

    for strategy, method_label in (
        ("lines", "pymupdf_lines"),
        ("text", "pymupdf_text_aligned"),
    ):
        try:
            finder = page.find_tables(strategy=strategy)
            tables = list(getattr(finder, "tables", []) or [])
        except Exception:
            continue

        for tbl in tables:
            raw_bbox = list(getattr(tbl, "bbox", None) or [])
            if len(raw_bbox) == 4:
                bbox = [round(float(x), 2) for x in raw_bbox]
                # Skip duplicate table already captured by stricter strategy
                if any(
                    abs(bbox[0] - sb[0]) < 15.0
                    and abs(bbox[1] - sb[1]) < 15.0
                    and abs(bbox[2] - sb[2]) < 15.0
                    and abs(bbox[3] - sb[3]) < 15.0
                    for sb in seen_bboxes
                ):
                    continue
            else:
                bbox = []

            try:
                raw_rows = tbl.extract() or []
            except Exception:
                continue

            cleaned_rows = [[_clean_cell(cell) for cell in row] for row in raw_rows]
            if not _is_valid_table_matrix(cleaned_rows):
                continue

            col_count = max(len(r) for r in cleaned_rows)
            normalized_rows = [
                r + [""] * (col_count - len(r)) for r in cleaned_rows
            ]
            # Drop completely empty artifact columns (e.g. spacer gaps from line edges)
            non_empty_col_indices = [
                c_idx
                for c_idx in range(col_count)
                if any(row[c_idx].strip() for row in normalized_rows)
            ]
            if len(non_empty_col_indices) < 2:
                continue
            normalized_rows = [
                [row[c_idx] for c_idx in non_empty_col_indices]
                for row in normalized_rows
            ]
            col_count = len(non_empty_col_indices)
            headers = normalized_rows[0]
            data_rows = normalized_rows[1:]
            if not any(cell.strip() for cell in headers):
                continue

            if bbox:
                seen_bboxes.append(bbox)

            table_idx = len(extracted)
            extracted.append(
                ExtractedTable(
                    table_id=f"{document_id}-p{page_number}-t{table_idx}",
                    document_id=document_id,
                    table_index=table_idx,
                    row_count=len(normalized_rows),
                    col_count=col_count,
                    headers=headers,
                    rows=data_rows,
                    location=SourceLocation(
                        page_number=page_number,
                        row_start=1,
                        row_end=len(normalized_rows),
                        col_start=1,
                        col_end=col_count,
                        column_names=headers,
                        bbox=bbox or None,
                    ),
                    extraction_method=method_label,
                )
            )

    return extracted
