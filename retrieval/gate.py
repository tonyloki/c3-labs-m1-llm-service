"""Relevance gate enforcing abstention when retrieved evidence is insufficient."""

from __future__ import annotations

import os
from dataclasses import dataclass

from retrieval.fusion import FusedCandidate

DEFAULT_RELEVANCE_THRESHOLD = 0.38


@dataclass(frozen=True)
class GateDecision:
    """Outcome of the post-reranking relevance threshold check."""

    passed: bool
    best_score: float
    threshold: float


def get_relevance_threshold() -> float:
    """Return configured relevance threshold (RELEVANCE_THRESHOLD)."""
    raw = os.getenv("RELEVANCE_THRESHOLD")
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    return DEFAULT_RELEVANCE_THRESHOLD


def check_relevance_gate(
    reranked: list[FusedCandidate],
    threshold: float | None = None,
) -> GateDecision:
    """Pass only if at least one reranked chunk meets or exceeds the threshold."""
    cutoff = get_relevance_threshold() if threshold is None else threshold
    best = max((c.rerank_score for c in reranked), default=0.0)
    return GateDecision(passed=bool(reranked) and best >= cutoff, best_score=best, threshold=cutoff)
