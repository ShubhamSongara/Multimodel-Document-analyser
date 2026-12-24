"""Shared row-group table formatting and chunking helper for Table, Excel, and CSV."""

from typing import Any

from app.chunking.schemas import ChunkStrategyType, GeneratedChunk
from app.chunking.tokenizer import TokenCounter
from app.extraction.schemas import ExtractedTable, SourceLocation


def _format_cell(value: str) -> str:
    """Escape pipes and collapse embedded newlines so Markdown table rows stay intact."""
    return value.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").strip()


def _format_markdown_table(
    headers: list[str],
    rows: list[list[str]],
    *,
    header_prefix: str = "",
) -> str:
    """Render headers and rows into a clean, unambiguous Markdown table string."""
    col_count = max(
        len(headers),
        max((len(r) for r in rows), default=0),
    )
    if col_count == 0:
        return ""

    norm_headers = [
        _format_cell(headers[i]) if i < len(headers) else f"col_{i + 1}"
        for i in range(col_count)
    ]
    header_line = "| " + " | ".join(norm_headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in range(col_count)) + " |"

    body_lines: list[str] = []
    for row in rows:
        padded = [_format_cell(row[i]) if i < len(row) else "" for i in range(col_count)]
        body_lines.append("| " + " | ".join(padded) + " |")

    table_block = "\n".join([header_line, sep_line, *body_lines])
    if header_prefix:
        return f"{header_prefix}\n{table_block}"
    return table_block


def chunk_single_table(
    table: ExtractedTable,
    *,
    strategy_type: ChunkStrategyType,
    row_group_size: int,
    max_tokens: int,
    token_counter: TokenCounter,
    start_chunk_index: int,
    header_prefix: str = "",
    extra_context: dict[str, Any] | None = None,
) -> list[GeneratedChunk]:
    """Split a single ExtractedTable into row-group chunks without breaking any row."""
    if not table.headers and not table.rows:
        return []

    base_row_start = (
        table.location.row_start if table.location and table.location.row_start else 1
    )
    # First data row is right after header row when headers exist
    data_start_offset = 1 if table.headers else 0

    def _build_location(group_start_idx: int, group_end_idx: int) -> list[SourceLocation]:
        if table.location is None:
            return []
        loc = table.location.model_copy(deep=True)
        if table.rows:
            loc.row_start = base_row_start + data_start_offset + group_start_idx
            loc.row_end = base_row_start + data_start_offset + group_end_idx - 1
        return [loc]

    def _make_chunk(
        chunk_idx: int,
        group_rows: list[list[str]],
        g_start: int,
        g_end: int,
        *,
        oversized_row: bool = False,
    ) -> GeneratedChunk:
        content = _format_markdown_table(
            table.headers, group_rows, header_prefix=header_prefix
        )
        ctx: dict[str, Any] = {
            "row_count": len(group_rows),
            "column_count": len(table.headers),
            "headers": list(table.headers),
        }
        if table.caption:
            ctx["table_caption"] = table.caption
        if oversized_row:
            ctx["oversized_single_row"] = True
        if extra_context:
            ctx.update(extra_context)

        return GeneratedChunk(
            chunk_index=chunk_idx,
            content=content,
            strategy=strategy_type,
            estimated_token_count=max(1, token_counter.count_tokens(content)),
            token_count_is_exact=token_counter.is_exact,
            source_locations=_build_location(g_start, g_end),
            context=ctx,
        )

    if not table.rows:
        return [_make_chunk(start_chunk_index, [], 0, 0)]

    chunks: list[GeneratedChunk] = []
    group_start = 0

    while group_start < len(table.rows):
        current_rows: list[list[str]] = []
        idx = group_start

        while idx < len(table.rows) and len(current_rows) < row_group_size:
            candidate_rows = [*current_rows, table.rows[idx]]
            candidate_text = _format_markdown_table(
                table.headers, candidate_rows, header_prefix=header_prefix
            )
            if current_rows and token_counter.count_tokens(candidate_text) > max_tokens:
                break
            current_rows = candidate_rows
            idx += 1

        oversized = (
            len(current_rows) == 1
            and token_counter.count_tokens(
                _format_markdown_table(
                    table.headers, current_rows, header_prefix=header_prefix
                )
            )
            > max_tokens
        )
        chunks.append(
            _make_chunk(
                start_chunk_index + len(chunks),
                current_rows,
                group_start,
                idx,
                oversized_row=oversized,
            )
        )
        group_start = idx

    return chunks
