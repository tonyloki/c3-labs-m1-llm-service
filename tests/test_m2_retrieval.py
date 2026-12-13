"""Tests for M2 hybrid retrieval: BM25, vector search, RRF, reranking, and relevance gate."""

from __future__ import annotations

import asyncio
from pathlib import Path

from retrieval.bm25 import BM25Retriever
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.gate import check_relevance_gate
from retrieval.reranker import rerank_candidates
from retrieval.vector_search import VectorIndex


def test_bm25_and_vector_hybrid_rrf_deduplication() -> None:
    index = VectorIndex()
    assert index.is_ready()
    bm25 = BM25Retriever(index.chunks)

    query = "Discrete Structures 24BSMA201 credits"
    b_hits = bm25.search(query, top_k=20)
    v_hits = index.search(query, top_k=20)

    assert any(c["page"] == 7 for c, _s, _r in b_hits[:5])
    assert any(c["page"] == 7 for c, _s, _r in v_hits[:5])

    fused = reciprocal_rank_fusion(b_hits, v_hits, k=60, top_n=20)
    assert len(fused) <= 20
    ids = [c.chunk["chunk_id"] for c in fused]
    assert len(ids) == len(set(ids))
    assert fused[0].chunk["page"] == 7


def test_reranker_top5_and_relevance_gate() -> None:
    index = VectorIndex()
    bm25 = BM25Retriever(index.chunks)

    async def _run() -> None:
        # Answerable query
        q_ok = "What is the weekday hostel curfew time?"
        fused_ok = reciprocal_rank_fusion(
            bm25.search(q_ok, top_k=20), index.search(q_ok, top_k=20), k=60, top_n=20
        )
        reranked_ok = await rerank_candidates(q_ok, fused_ok, top_k=5, mode="lexical")
        assert len(reranked_ok) == 5
        assert reranked_ok[0].reranked_position == 1
        assert reranked_ok[0].chunk["page"] == 15
        gate_ok = check_relevance_gate(reranked_ok, threshold=0.38)
        assert gate_ok.passed is True

        # Unanswerable query
        q_bad = "What is the Wi-Fi password for the campus guest network?"
        fused_bad = reciprocal_rank_fusion(
            bm25.search(q_bad, top_k=20), index.search(q_bad, top_k=20), k=60, top_n=20
        )
        reranked_bad = await rerank_candidates(q_bad, fused_bad, top_k=5, mode="lexical")
        gate_bad = check_relevance_gate(reranked_bad, threshold=0.38)
        assert gate_bad.passed is False

    asyncio.run(_run())
