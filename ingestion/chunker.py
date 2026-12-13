"""Chunking logic (~120 words, 30-word overlap) that never splits tables mid-structure."""

from __future__ import annotations

from dataclasses import dataclass

from ingestion.parser import ParsedPage
from ingestion.quality import check_chunk_quality


@dataclass
class DocumentChunk:
    """Indexed document chunk with required metadata."""

    document: str
    section: str
    page: int
    chunk_id: str
    content: str
    extraction_type: str
    needs_human_review: bool

    def to_dict(self) -> dict:
        return {
            "document": self.document,
            "section": self.section,
            "page": self.page,
            "chunk_id": self.chunk_id,
            "content": self.content,
            "extraction_type": self.extraction_type,
            "needs_human_review": self.needs_human_review,
        }


def _split_words_with_overlap(text: str, chunk_words: int, overlap_words: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]
    step = max(1, chunk_words - overlap_words)
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_words)
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return chunks


def _split_oversized_table_by_rows(table_md: str, max_words: int = 400) -> list[str]:
    """Keep tables intact unless unusually large; if oversized, split only at row boundaries repeating header."""
    if len(table_md.split()) <= max_words:
        return [table_md]
    lines = table_md.splitlines()
    if len(lines) <= 3:
        return [table_md]
    header_block = lines[:2]
    data_rows = lines[2:]
    parts: list[str] = []
    current = list(header_block)
    for row in data_rows:
        candidate = "\n".join(current + [row])
        if len(candidate.split()) > max_words and len(current) > 2:
            parts.append("\n".join(current))
            current = list(header_block) + [row]
        else:
            current.append(row)
    if len(current) > 2:
        parts.append("\n".join(current))
    return parts or [table_md]


def chunk_pages(
    pages: list[ParsedPage],
    chunk_words: int = 120,
    overlap_words: int = 30,
) -> list[DocumentChunk]:
    """Convert parsed pages into overlapping text chunks and intact table chunks."""
    results: list[DocumentChunk] = []

    for parsed in pages:
        stem = parsed.document.rsplit(".", 1)[0]
        counter = 0

        if parsed.page_type == "table" and parsed.tables_markdown:
            for tbl_md in parsed.tables_markdown:
                for tbl_part in _split_oversized_table_by_rows(tbl_md):
                    counter += 1
                    content = f"{parsed.section}\n{tbl_part}".strip()
                    flagged, _ = check_chunk_quality(parsed.section, content, "table")
                    results.append(
                        DocumentChunk(
                            document=parsed.document,
                            section=parsed.section,
                            page=parsed.page,
                            chunk_id=f"{stem}_p{parsed.page}_t{counter}",
                            content=content,
                            extraction_type="table",
                            needs_human_review=parsed.needs_human_review or flagged,
                        )
                    )
            continue

        ext_type = parsed.extraction_method if parsed.page_type == "scanned" else "text"
        text_chunks = _split_words_with_overlap(parsed.text, chunk_words, overlap_words)
        if not text_chunks:
            counter += 1
            flagged, _ = check_chunk_quality(parsed.section, "", ext_type)
            results.append(
                DocumentChunk(
                    document=parsed.document,
                    section=parsed.section,
                    page=parsed.page,
                    chunk_id=f"{stem}_p{parsed.page}_c{counter}",
                    content="",
                    extraction_type=ext_type,
                    needs_human_review=True if flagged or parsed.needs_human_review else False,
                )
            )
            continue

        for chunk_text in text_chunks:
            counter += 1
            flagged, _ = check_chunk_quality(parsed.section, chunk_text, ext_type)
            results.append(
                DocumentChunk(
                    document=parsed.document,
                    section=parsed.section,
                    page=parsed.page,
                    chunk_id=f"{stem}_p{parsed.page}_c{counter}",
                    content=chunk_text,
                    extraction_type=ext_type,
                    needs_human_review=parsed.needs_human_review or flagged,
                )
            )

    return results
