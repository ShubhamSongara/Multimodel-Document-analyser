"""Consistent BM25 tokenization and preprocessing for document chunks and queries."""

import re
import unicodedata

# Order matters: more specific technical/numeric/identifier patterns match first.
_CURRENCY_SYMBOLS = "₹$€£¥"
_WORD_CHAR = r"(?:[^\W_]|[\u0300-\u036f\u0900-\u097f])"
_TOKEN_PATTERN = re.compile(
    rf"""
    (?:[^\W\d_]\+\+|[^\W\d_]\#)                                   # C++, C#, F#
    | (?:[{_CURRENCY_SYMBOLS}]\d+(?:,\d+)*(?:\.\d+)?%?)          # ₹12,50,000 | $99.50
    | (?:\d+(?:,\d+)+(?:\.\d+)?%?)                                # 12,50,000
    | (?:\d+(?:\.\d+)?%)                                          # 98.75%
    | (?:{_WORD_CHAR}+(?:[-_.]{_WORD_CHAR}+)+)                    # INV-2026-0045 | 2026-12-25
    | (?:{_WORD_CHAR}+)                                           # Standard Unicode words/numbers
    """,
    re.VERBOSE | re.UNICODE,
)
_NUMERIC_COMMAS_PATTERN = re.compile(
    rf"^([{_CURRENCY_SYMBOLS}]?)(\d+(?:,\d+)+(?:\.\d+)?%?)$"
)


class BM25Tokenizer:
    """Deterministic, Unicode-safe tokenizer shared by BM25 indexing and querying.

    Preserves technical expressions (C++, C#), hyphenated/dotted/underscored IDs
    (INV-2026-0045, gemini-embedding-001, API-123, 2026-12-25), percentages (98.75%),
    and currency-prefixed or comma-grouped numbers (₹12,50,000 -> ₹1250000 and 1250000)
    without aggressive stopword removal or stemming.
    """

    def tokenize(self, text: str) -> list[str]:
        """Convert raw text into a list of normalized BM25 tokens."""
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        if not text or not text.strip():
            return []

        normalized = unicodedata.normalize("NFC", text).lower()
        tokens: list[str] = []

        for raw_token in _TOKEN_PATTERN.findall(normalized):
            comma_match = _NUMERIC_COMMAS_PATTERN.match(raw_token)
            if comma_match:
                currency_prefix, numeric_part = comma_match.groups()
                clean_num = numeric_part.replace(",", "")
                if currency_prefix:
                    tokens.append(f"{currency_prefix}{clean_num}")
                tokens.append(clean_num)
                continue

            if raw_token[0] in _CURRENCY_SYMBOLS and len(raw_token) > 1:
                tokens.append(raw_token)
                tokens.append(raw_token[1:])
                continue

            tokens.append(raw_token)

        return tokens
