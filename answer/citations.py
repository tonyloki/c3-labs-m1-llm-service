"""Server-side citation construction and verification against retrieved chunks."""

from __future__ import annotations

import re
from typing import Any

from answer.schemas import Citation

_PAGE_TAG_RE = re.compile(r"\[p\.(\d+)\]", re.IGNORECASE)


def _clean_quote(text: str, max_len: int = 240) -> str:
    compact = " ".join((text or "").split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3].rstrip() + "..."


def build_verified_citations(
    answer_text: str,
    supplied_chunks: list[dict[str, Any]],
) -> tuple[str, bool, list[Citation]]:
    """Validate [p.X] tags in answer_text and build citations strictly from supplied_chunks.

    Returns (cleaned_answer, found, verified_citations).
    """
    stripped = (answer_text or "").strip()
    lower = stripped.lower()
    if lower.startswith("i don't know") or lower.startswith("i do not know"):
        return stripped, False, []

    chunks_by_page: dict[int, dict[str, Any]] = {}
    for ch in supplied_chunks:
        page = int(ch["page"])
        if page not in chunks_by_page:
            chunks_by_page[page] = ch

    cited_pages_in_order: list[int] = []

    def _filter_tag(match: re.Match[str]) -> str:
        page_num = int(match.group(1))
        if page_num not in chunks_by_page:
            return ""
        if page_num not in cited_pages_in_order:
            cited_pages_in_order.append(page_num)
        return f"[p.{page_num}]"

    cleaned_answer = _PAGE_TAG_RE.sub(_filter_tag, stripped)
    cleaned_answer = re.sub(r"\s{2,}", " ", cleaned_answer).strip()

    if not cited_pages_in_order and supplied_chunks:
        cited_pages_in_order.append(int(supplied_chunks[0]["page"]))

    citations = [
        Citation(
            source=str(chunks_by_page[p]["document"]),
            page=p,
            quote=_clean_quote(str(chunks_by_page[p]["content"])),
        )
        for p in cited_pages_in_order
        if p in chunks_by_page
    ]
    return cleaned_answer, True, citations
