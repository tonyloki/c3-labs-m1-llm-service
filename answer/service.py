"""End-to-end RAG orchestration service for POST /answer."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from answer.citations import build_verified_citations
from answer.generator import generate_grounded_answer
from answer.rewrite import rewrite_followup_question
from answer.schemas import AnswerRequest, AnswerResponse
from llm import FallbackRouter, TTLCache
from retrieval.bm25 import BM25Retriever
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.gate import check_relevance_gate, get_relevance_threshold
from retrieval.reranker import rerank_candidates
from retrieval.vector_search import VectorIndex

ABSTENTION_ANSWER = "I don't know. I could not find this in the document."


@dataclass
class AnswerService:
    """Coordinates query rewriting, hybrid retrieval, RRF, reranking, gating, generation, and caching."""

    router: FallbackRouter
    index: VectorIndex
    bm25: BM25Retriever = field(init=False)
    top_k_candidates: int = 20
    top_k_final: int = 5
    rrf_k: int = 60

    def __post_init__(self) -> None:
        self.bm25 = BM25Retriever(self.index.chunks)

    def reload_index(self) -> None:
        """Reload persisted vector index and rebuild BM25 index."""
        self.index.reload()
        self.bm25 = BM25Retriever(self.index.chunks)

    def ensure_index_synced(self) -> None:
        """Ensure persisted vectors match an active embedding model when API keys are available."""
        env_model = (os.getenv("EMBEDDING_MODEL") or "").strip()
        if not env_model and (
            (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
            or (os.getenv("NVIDIA_API_KEY") or "").strip()
        ):
            env_model = "gemini-embedding-001"
        if env_model and env_model != self.index.embedding_model:
            self.index.sync_embedding_model(env_model, allow_fallback=True)

    def _answer_cache_key(self, rewritten_question: str, provider: str, threshold: float) -> str:
        return TTLCache.make_key(
            "answer:v1",
            {
                "question": " ".join(rewritten_question.strip().split()).lower(),
                "dataset_version": self.index.dataset_version,
                "embedding_model": self.index.embedding_model,
                "threshold": threshold,
                "provider": provider,
            },
        )

    async def answer(self, req: AnswerRequest) -> AnswerResponse:
        """Execute full M2 RAG pipeline and return verified AnswerResponse."""
        start = time.perf_counter()
        threshold = get_relevance_threshold()

        if not self.index.is_ready():
            return AnswerResponse(
                answer=ABSTENTION_ANSWER,
                found=False,
                citations=[],
                rewritten_question=req.question.strip(),
                provider="none",
                cached=False,
                latency_s=round(time.perf_counter() - start, 3),
                best_score=0.0,
                fallback_chain=[],
            )

        self.ensure_index_synced()

        rewritten = await rewrite_followup_question(
            self.router, req.question, req.history, provider=req.provider
        )

        cache_key = self._answer_cache_key(rewritten, req.provider, threshold)
        if req.use_cache:
            cached = await self.router.cache.get(cache_key)
            if isinstance(cached, dict):
                return AnswerResponse(
                    **cached,
                    cached=True,
                    latency_s=round(time.perf_counter() - start, 3),
                )

        bm25_hits = self.bm25.search(rewritten, top_k=self.top_k_candidates)
        vector_hits = self.index.search(
            rewritten, top_k=self.top_k_candidates, enforce_env_match=False
        )
        fused = reciprocal_rank_fusion(
            bm25_hits, vector_hits, k=self.rrf_k, top_n=self.top_k_candidates
        )
        reranked = await rerank_candidates(
            rewritten, fused, client=self.router.client, top_k=self.top_k_final
        )
        decision = check_relevance_gate(reranked, threshold=threshold)

        if not decision.passed:
            result_payload = {
                "answer": ABSTENTION_ANSWER,
                "found": False,
                "citations": [],
                "rewritten_question": rewritten,
                "provider": "relevance_gate",
                "best_score": decision.best_score,
                "fallback_chain": [],
            }
            if req.use_cache:
                await self.router.cache.set(cache_key, result_payload)
            return AnswerResponse(
                **result_payload,
                cached=False,
                latency_s=round(time.perf_counter() - start, 3),
            )

        top_chunks = [c.chunk for c in reranked]
        raw_answer, provider_used, fallback_chain = await generate_grounded_answer(
            self.router, rewritten, top_chunks, provider=req.provider
        )
        cleaned_answer, found, citations = build_verified_citations(raw_answer, top_chunks)
        if not found:
            cleaned_answer = ABSTENTION_ANSWER

        result_payload = {
            "answer": cleaned_answer,
            "found": found,
            "citations": [c.model_dump() for c in citations],
            "rewritten_question": rewritten,
            "provider": provider_used,
            "best_score": decision.best_score,
            "fallback_chain": fallback_chain,
        }
        if req.use_cache:
            await self.router.cache.set(cache_key, result_payload)

        return AnswerResponse(
            **result_payload,
            cached=False,
            latency_s=round(time.perf_counter() - start, 3),
        )
