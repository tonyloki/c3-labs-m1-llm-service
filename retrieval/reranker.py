"""Reranking component (NVIDIA NIM reranker with deterministic lexical cross-score fallback)."""

from __future__ import annotations

import os
import re
from typing import Any

import httpx

from retrieval.fusion import FusedCandidate

DEFAULT_RERANK_MODEL = "nvidia/llama-3.2-nv-rerankqa-1b-v2"

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "of", "for",
    "to", "and", "or", "what", "when", "where", "who", "which", "how", "many",
    "much", "does", "do", "did", "can", "could", "about", "with", "from", "by",
}


def _content_terms(text: str) -> list[str]:
    return [
        t for t in re.findall(r"[a-z0-9\u0B80-\u0BFF]+", (text or "").lower())
        if t not in _STOPWORDS and len(t) > 1
    ]


def lexical_cross_score(query: str, chunk: dict[str, Any], rrf_score: float) -> float:
    """Deterministic query-chunk relevance score in [0.0, 1.0] combining term/bigram overlap and RRF."""
    q_terms = _content_terms(query)
    if not q_terms:
        return 0.0
    content = (chunk.get("content") or "").lower()
    c_terms = set(_content_terms(content))
    if not c_terms:
        return 0.0

    # Exact token coverage + exact substring/code bonus
    matched = sum(1 for t in q_terms if t in c_terms)
    coverage = matched / len(q_terms)

    # Bigram overlap bonus
    q_bigrams = {f"{q_terms[i]} {q_terms[i+1]}" for i in range(len(q_terms) - 1)}
    bigram_hits = sum(1 for bg in q_bigrams if bg in content) if q_bigrams else 0
    bigram_bonus = (bigram_hits / len(q_bigrams)) * 0.2 if q_bigrams else 0.0

    # RRF normalization (max possible RRF with k=60 is ~2/61 = 0.0328)
    rrf_norm = min(1.0, rrf_score / 0.0328)
    score = 0.65 * coverage + 0.20 * rrf_norm + bigram_bonus
    return round(min(1.0, score), 4)


async def _nvidia_rerank(
    client: httpx.AsyncClient,
    query: str,
    candidates: list[FusedCandidate],
    model: str,
) -> list[float] | None:
    api_key = (os.getenv("NVIDIA_API_KEY") or "").strip()
    if not api_key:
        return None
    url = "https://ai.api.nvidia.com/v1/retrieval/nvidia/llama-3_2-nv-rerankqa-1b-v2/reranking"
    payload = {
        "model": model,
        "query": {"text": query},
        "passages": [{"text": c.chunk.get("content", "")[:2000]} for c in candidates],
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        resp = await client.post(url, json=payload, headers=headers, timeout=20.0)
        if resp.status_code >= 400:
            return None
        rankings = resp.json().get("rankings", [])
        scores = [0.0] * len(candidates)
        for item in rankings:
            idx = int(item["index"])
            # Map logit to (0, 1) via sigmoid-like normalization
            logit = float(item["logit"])
            scores[idx] = round(1.0 / (1.0 + pow(2.718281828, -logit)), 4)
        return scores
    except Exception:
        return None


async def rerank_candidates(
    query: str,
    candidates: list[FusedCandidate],
    client: httpx.AsyncClient | None = None,
    top_k: int = 5,
    mode: str | None = None,
) -> list[FusedCandidate]:
    """Rerank top-20 fused candidates and retain the best `top_k` (default 5)."""
    if not candidates:
        return []

    rerank_mode = (mode or os.getenv("RERANK_MODE") or "auto").strip().lower()
    model = (os.getenv("RERANK_MODEL") or DEFAULT_RERANK_MODEL).strip()

    scores: list[float] | None = None
    if rerank_mode != "lexical" and client is not None:
        scores = await _nvidia_rerank(client, query, candidates, model)

    if scores is None:
        scores = [lexical_cross_score(query, c.chunk, c.rrf_score) for c in candidates]

    for cand, sc in zip(candidates, scores):
        cand.rerank_score = float(sc)

    reranked = sorted(candidates, key=lambda c: c.rerank_score, reverse=True)[:top_k]
    for pos, cand in enumerate(reranked, start=1):
        cand.reranked_position = pos
    return reranked
