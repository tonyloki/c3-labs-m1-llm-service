"""Page classification for PDFs containing text, tables, and scanned images."""

from __future__ import annotations

from typing import Any, Literal

PageType = Literal["table", "scanned", "text"]


def classify_page(text: str, tables: list[list[list[Any]]], min_text_words: int = 20) -> PageType:
    """Classify a PDF page into 'table', 'scanned', or 'text'.

    - Pages with detected non-empty tables -> 'table'
    - Pages with fewer than `min_text_words` extracted words -> 'scanned'
    - All other pages -> 'text'
    """
    has_non_empty_table = any(
        any(any((cell or "").strip() for cell in row) for row in table)
        for table in tables
    )
    if has_non_empty_table:
        return "table"

    word_count = len((text or "").split())
    if word_count < min_text_words:
        return "scanned"

    return "text"
