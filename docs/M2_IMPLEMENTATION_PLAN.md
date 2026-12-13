# C3 Labs M2 — Implementation Plan

## 1. Existing Architecture & Reusable Modules
- **`main.py`**: FastAPI entry point (`lifespan`, CORS, static UI mount at `/static`, `/health`, `/api/status`, `/api/cache/clear`, `/chat`, `/extract`).
- **`llm.py`**: `FallbackRouter` (Gemini → Groq → NVIDIA), `TTLCache` (asyncio-safe bounded LRU + TTL), `ProviderHealth` circuit breaker, `httpx.AsyncClient` lifecycle, `get_api_key()`, `sanitize_error_text()`.
- **`static/`**: Vanilla HTML/CSS/JS workspace UI.
- **`test_app.py`**: 19 passing Lab 1 unit and regression tests.

## 2. Missing M2 Capabilities
- Local PDF ingestion pipeline (`ingestion/`): parser comparison, page classification (text / table / scanned), quality checks (`needs_human_review`), 120-word/30-overlap chunking (preserving tables intact), embedding pipeline with model-version tracking, and persistent index storage.
- Hybrid retrieval (`retrieval/`): BM25 lexical search, dense vector cosine search, Reciprocal Rank Fusion (`k=60`), top-20 candidate selection, reranking, top-5 selection, and relevance gate.
- Document QA (`answer/`): `POST /answer` endpoint, follow-up query rewriting, strict grounded generation using Lab 1's `FallbackRouter`, server-constructed verified citations (`source`, `page`, `quote`), and document-versioned answer caching.
- Evaluation & CI (`evaluation/`, `.github/workflows/eval.yml`): 30-question `golden.json`, `eval.py` (baseline vs improved + `--n 10 --min-score 0.70`), `report.md`, and GitHub Actions workflow.

## 3. Proposed Architecture & Storage Strategy
- **Persistent Storage**: Versioned `data/index/chunks.json`, `data/index/vectors.npy`, and `data/index/manifest.json` committed to the repository so Render and CI access the exact indexed dataset without external DB setup or ephemeral filesystem loss.
- **Embedding Model**: Configured centrally via `EMBEDDING_MODEL` (default `nvidia/llama-3.2-nv-embedqa-1b-v2`, 2,048 dimensions, with `gemini-embedding-001` fallback/override support). Model mismatches trigger index invalidation and full re-embedding.
- **Reranking**: Configured via `RERANK_MODEL` (default `nvidia/llama-3.2-nv-rerankqa-1b-v2` via NVIDIA NIM ranking API, with cross-provider LLM relevance-scoring fallback when NIM rerank is unavailable).

## 4. Workflows
- **Ingestion (Local)**: `python -m ingestion.ingest --input ./documents` (and `--rebuild` to force re-index).
- **Retrieval & Answer (Render)**: `POST /answer` → query rewrite (if history) → BM25 + Vector → RRF (`k=60`) → Top 20 → Rerank → Top 5 → Relevance Gate → Grounded `FallbackRouter` generation → Verified Citations + `TTLCache`.
- **Evaluation & CI**: `python evaluation/eval.py` and `python evaluation/eval.py --n 10 --min-score 0.70` via `.github/workflows/eval.yml`.
