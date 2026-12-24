"""Shared recursive splitting, overlap, and provenance helpers for chunking strategies."""

import re

from app.chunking.tokenizer import EstimatedTokenCounter, TokenCounter
from app.extraction.schemas import SourceLocation

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def resolve_token_counter(token_counter: TokenCounter | None) -> TokenCounter:
    """Return the provided TokenCounter or the default EstimatedTokenCounter."""
    return token_counter if token_counter is not None else EstimatedTokenCounter()


def deduplicate_locations(locations: list[SourceLocation | None]) -> list[SourceLocation]:
    """Return unique SourceLocation copies preserving first-seen order."""
    seen: list[SourceLocation] = []
    for loc in locations:
        if loc is None:
            continue
        if loc not in seen:
            seen.append(loc.model_copy(deep=True))
    return seen


def _split_oversized_piece(
    piece: str,
    *,
    budget: int,
    token_counter: TokenCounter,
    level: int = 0,
) -> list[str]:
    """Recursively break an oversized text piece along meaningful boundaries."""
    stripped = piece.strip()
    if not stripped:
        return []
    if token_counter.count_tokens(stripped) <= budget:
        return [stripped]

    if level == 0:
        parts = [p.strip() for p in stripped.split("\n\n") if p.strip()]
        joiner = "\n\n"
    elif level == 1:
        parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(stripped) if p.strip()]
        joiner = " "
    elif level == 2:
        parts = [p.strip() for p in stripped.split("\n") if p.strip()]
        joiner = "\n"
    elif level == 3:
        parts = [p.strip() for p in stripped.split(" ") if p.strip()]
        joiner = " "
    else:
        # Character-slice fallback when a single token has no whitespace
        step = max(1, budget * 2)
        return [stripped[i : i + step] for i in range(0, len(stripped), step)]

    if len(parts) <= 1:
        return _split_oversized_piece(
            stripped, budget=budget, token_counter=token_counter, level=level + 1
        )

    atomic: list[str] = []
    for part in parts:
        if token_counter.count_tokens(part) <= budget:
            atomic.append(part)
        else:
            atomic.extend(
                _split_oversized_piece(
                    part, budget=budget, token_counter=token_counter, level=level + 1
                )
            )

    # Re-pack atomic pieces greedily up to budget using joiner
    packed: list[str] = []
    current: list[str] = []
    for unit in atomic:
        candidate = joiner.join([*current, unit]) if current else unit
        if current and token_counter.count_tokens(candidate) > budget:
            packed.append(joiner.join(current))
            current = [unit]
        else:
            current.append(unit)
    if current:
        packed.append(joiner.join(current))
    return packed


def _build_overlap_units(
    units: list[str],
    *,
    overlap_tokens: int,
    max_body_tokens: int,
    next_unit: str,
    token_counter: TokenCounter,
) -> list[str]:
    """Select trailing units for overlap without exceeding overlap_tokens or max_body_tokens."""
    if overlap_tokens <= 0 or len(units) <= 1:
        return []

    selected: list[str] = []
    for unit in reversed(units[1:]):
        candidate_overlap = " ".join([unit, *selected]) if selected else unit
        if token_counter.count_tokens(candidate_overlap) > overlap_tokens:
            break
        candidate_next = f"{candidate_overlap} {next_unit}"
        if token_counter.count_tokens(candidate_next) > max_body_tokens:
            break
        selected.insert(0, unit)
    return selected


def split_text_recursively(
    text: str,
    *,
    target_tokens: int,
    max_tokens: int,
    overlap_tokens: int,
    token_counter: TokenCounter,
    prefix: str = "",
) -> list[str]:
    """Split text along paragraph/sentence/line/word boundaries with optional overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []

    prefix_clean = prefix.strip()
    prefix_tokens = token_counter.count_tokens(prefix_clean) if prefix_clean else 0
    body_max = max(16, max_tokens - prefix_tokens - (2 if prefix_clean else 0))
    body_target = min(body_max, max(16, target_tokens - prefix_tokens - (2 if prefix_clean else 0)))

    full_text = f"{prefix_clean}\n\n{cleaned}" if prefix_clean else cleaned
    if token_counter.count_tokens(full_text) <= max_tokens:
        return [full_text]

    # Break into paragraphs first, then sentences/lines/words only for oversized paragraphs
    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if token_counter.count_tokens(para) <= body_target:
            units.append(para)
        else:
            units.extend(
                _split_oversized_piece(
                    para, budget=body_target, token_counter=token_counter, level=1
                )
            )

    if not units:
        return []

    chunks: list[str] = []
    current_units: list[str] = []

    for unit in units:
        candidate = "\n\n".join([*current_units, unit]) if current_units else unit
        cand_tokens = token_counter.count_tokens(candidate)

        if current_units and cand_tokens > body_target:
            chunks.append("\n\n".join(current_units))
            overlap = _build_overlap_units(
                current_units,
                overlap_tokens=overlap_tokens,
                max_body_tokens=body_max,
                next_unit=unit,
                token_counter=token_counter,
            )
            current_units = [*overlap, unit]
        else:
            current_units.append(unit)

    if current_units:
        chunks.append("\n\n".join(current_units))

    if prefix_clean:
        return [f"{prefix_clean}\n\n{chunk}" for chunk in chunks if chunk.strip()]
    return [chunk for chunk in chunks if chunk.strip()]
