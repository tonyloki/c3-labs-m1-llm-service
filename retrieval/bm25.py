"""BM25 keyword retrieval over indexed document chunks."""

from __future__ import annotations

import re
from typing import Any

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric / Tamil terms."""
    return re.findall(r"[a-z0-9\u0B80-\u0BFF]+", (text or "").lower())


class BM25Retriever:
    """In-memory BM25Okapi lexical retriever."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self._corpus_tokens = [tokenize(ch.get("content", "")) for ch in chunks]
        self._bm25 = BM25Okapi(self._corpus_tokens) if self._corpus_tokens else None

    def search(self, query: str, top_k: int = 20) -> list[tuple[dict[str, Any], float, int]]:
        """Return [(chunk, bm25_score, 1-based_rank)] sorted descending."""
        if not self._bm25 or not self.chunks:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(
            range(len(scores)), key=lambda idx: float(scores[idx]), reverse=True
        )[:top_k]
        results: list[tuple[dict[str, Any], float, int]] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            score = float(scores[idx])
            if score > 0:
                results.append((self.chunks[idx], score, rank))
        return results
