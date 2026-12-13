"""Extraction quality checks for ingested document chunks."""

from __future__ import annotations

import re


def check_chunk_quality(
    section: str,
    content: str,
    extraction_type: str,
) -> tuple[bool, list[str]]:
    """Evaluate extracted section title and content, returning (needs_human_review, reasons)."""
    reasons: list[str] = []
    title = (section or "").strip()
    body = (content or "").strip()

    if not body:
        reasons.append("empty_content")

    if title and title.isdigit():
        reasons.append("numeric_only_title")

    letter_count = len(re.findall(r"[A-Za-z\u0B80-\u0BFF]", title))
    if letter_count < 3:
        reasons.append("title_fewer_than_3_letters")

    if extraction_type == "table":
        if "|" not in body or "---" not in body:
            reasons.append("table_structure_lost")

    if extraction_type == "scanned_unverified":
        reasons.append("scanned_page_missing_ocr_or_vision")

    if body and len(re.findall(r"[^\x00-\x7F\u0B80-\u0BFF₹×−–—•]", body)) > max(10, len(body) * 0.25):
        reasons.append("possible_malformed_encoding")

    return (len(reasons) > 0), reasons
