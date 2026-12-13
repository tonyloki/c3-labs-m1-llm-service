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


def test_embedding_model_and_dimension_mismatch_rejected(monkeypatch, tmp_path: Path) -> None:
    """Verify default Nemotron models, mismatched EMBEDDING_MODEL/dim, and Render offline guard."""
    import json
    import numpy as np
    import pytest
    from ingestion.embedder import DEFAULT_EMBEDDING_MODEL, embed_texts
    from retrieval.reranker import DEFAULT_RERANK_MODEL

    assert DEFAULT_EMBEDDING_MODEL == "gemini-embedding-001"
    assert DEFAULT_RERANK_MODEL == "nvidia/llama-nemotron-rerank-1b-v2"

    # 1. Explicit EMBEDDING_MODEL mismatch against manifest.json
    idx = VectorIndex()
    monkeypatch.setenv("EMBEDDING_MODEL", "gemini-embedding-001")
    with pytest.raises(RuntimeError, match="does not match indexed manifest model"):
        idx.search("test query")
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)

    # 2. Corrupted/mismatched embedding_dim in manifest.json
    (tmp_path / "chunks.json").write_text(json.dumps([{"chunk_id": "c1", "page": 1, "content": "hi"}]))
    np.save(tmp_path / "vectors.npy", np.ones((1, 384), dtype=np.float32))
    (tmp_path / "manifest.json").write_text(
        json.dumps({"embedding_model": "local-hash-384", "embedding_dim": 2048})
    )
    bad_idx = VectorIndex(index_dir=tmp_path)
    with pytest.raises(RuntimeError, match="Index dimension mismatch"):
        bad_idx.search("test query")

    # 3. Render production guard blocks local-hash-384 unless ALLOW_OFFLINE_EMBEDDINGS=true
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("ALLOW_OFFLINE_EMBEDDINGS", raising=False)
    with pytest.raises(RuntimeError, match="Refusing to use offline test embeddings"):
        embed_texts(["hello"], model="local-hash-384")


def test_vector_index_sync_embedding_model(monkeypatch, tmp_path: Path) -> None:
    """Verify sync_embedding_model re-embeds persisted chunks when EMBEDDING_MODEL changes."""
    import json
    import numpy as np
    import retrieval.vector_search as vs_mod

    (tmp_path / "chunks.json").write_text(
        json.dumps([{"chunk_id": "c1", "page": 1, "content": "Discrete Structures 4 credits"}])
    )
    np.save(tmp_path / "vectors.npy", np.ones((1, 384), dtype=np.float32))
    (tmp_path / "manifest.json").write_text(
        json.dumps({"embedding_model": "local-hash-384", "embedding_dim": 384})
    )

    monkeypatch.setattr(
        vs_mod,
        "embed_texts",
        lambda texts, model=None, input_type="passage": (
            np.ones((len(texts), 2048), dtype=np.float32),
            "nvidia/llama-nemotron-embed-1b-v2",
        ),
    )

    idx = VectorIndex(index_dir=tmp_path)
    changed = idx.sync_embedding_model("nvidia/llama-nemotron-embed-1b-v2")
    assert changed is True
    assert idx.embedding_model == "nvidia/llama-nemotron-embed-1b-v2"
    assert idx.vectors.shape == (1, 2048)
    assert idx.sync_embedding_model("nvidia/llama-nemotron-embed-1b-v2") is False


def test_embedding_fallback_on_410_gone(monkeypatch) -> None:
    """Verify embed_texts_with_fallback falls back to gemini-embedding-001 when NVIDIA returns 410."""
    import numpy as np
    import ingestion.embedder as emb_mod

    tried: list[str] = []

    def fake_embed(texts, model=None, input_type="passage"):
        tried.append(model)
        if model != "gemini-embedding-001":
            raise RuntimeError(f"HTTP 410 Gone for {model}")
        return np.ones((len(texts), 3072), dtype=np.float32), "gemini-embedding-001"

    monkeypatch.setattr(emb_mod, "embed_texts", fake_embed)
    vecs, used = emb_mod.embed_texts_with_fallback(
        ["test"], preferred_model="nvidia/llama-nemotron-embed-1b-v2"
    )
    assert used == "gemini-embedding-001"
    assert vecs.shape == (1, 3072)
    assert tried == [
        "nvidia/llama-nemotron-embed-1b-v2",
        "gemini-embedding-001",
    ]
