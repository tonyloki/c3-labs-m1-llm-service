"""Reciprocal Rank Fusion (RRF) for combining BM25 and vector retrieval lists."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class FusedCandidate:
    """Chunk candidate after RRF merging."""

    chunk: dict[str, Any]
    rrf_score: float
    original_rank: int
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float = 0.0
    reranked_position: int | None = None


def reciprocal_rank_fusion(
    bm25_results: list[tuple[dict[str, Any], float, int]],
    vector_results: list[tuple[dict[str, Any], float, int]],
    k: int = 60,
    top_n: int = 20,
) -> list[FusedCandidate]:
    """Merge BM25 and vector results using RRF(d) = sum(1 / (k + rank(d)))."""
    merged: dict[str, FusedCandidate] = {}

    for chunk, _score, rank in bm25_results:
        cid = chunk["chunk_id"]
        entry = merged.get(cid)
        if entry is None:
            entry = FusedCandidate(chunk=chunk, rrf_score=0.0, original_rank=rank, bm25_rank=rank)
            merged[cid] = entry
        else:
            entry.bm25_rank = rank
            entry.original_rank = min(entry.original_rank, rank)
        entry.rrf_score += 1.0 / (k + rank)

    for chunk, _score, rank in vector_results:
        cid = chunk["chunk_id"]
        entry = merged.get(cid)
        if entry is None:
            entry = FusedCandidate(chunk=chunk, rrf_score=0.0, original_rank=rank, vector_rank=rank)
            merged[cid] = entry
        else:
            entry.vector_rank = rank
            entry.original_rank = min(entry.original_rank, rank)
        entry.rrf_score += 1.0 / (k + rank)

    ranked = sorted(merged.values(), key=lambda item: item.rrf_score, reverse=True)[:top_n]
    for pos, item in enumerate(ranked, start=1):
        item.original_rank = pos
    return ranked
