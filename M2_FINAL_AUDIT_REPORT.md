# C3 Labs M2 — Final Audit Report

**Audit Date:** 2026-12-13  
**Repository:** `https://github.com/tonyloki/c3-labs-m1-llm-service`  
**Environment:** Python `3.11.9` (`.venv`), no local `.env` / API keys, no local `tesseract` binary, no local `docker` CLI  

---

## 1. Component Verification Matrix

| Component | Classification | Evidence & Real vs. Offline/Mocked Notes |
| :--- | :--- | :--- |
| **`ingestion/classifier.py`** | **VERIFIED** | Classifies `text`, `table`, and `scanned` (`< 20` words) pages; verified on all 15 pages of `documents/sairam_ai_ds_handbook.pdf` and `test_page_classification_text_table_and_scanned`. |
| **`ingestion/parser.py`** | **PARTIALLY VERIFIED** | Text (`PyMuPDF`) and table (`pdfplumber` Markdown) extraction **VERIFIED** on real PDF. Pages 13–15 are genuine image-only scans (`text_len=0, images=1`), but because `GEMINI_API_KEY` and `tesseract` binary are absent locally, `parse_pdf()` used the human-reviewed `documents/sairam_ai_ds_handbook.scans.json` fallback (`extraction_method="human_reviewed_scan"`), **not** automated OCR/Vision. |
| **`ingestion/quality.py`** | **VERIFIED** | Flags numeric-only titles, `< 3` letter titles, empty content, lost table structure, and unverified scans; verified in `test_quality_checks_flag_invalid_titles_and_empty_content`. |
| **`ingestion/chunker.py`** | **VERIFIED** | 120-word chunks with 30-word overlap and intact Markdown tables verified in `test_chunking_overlap_and_intact_tables`. |
| **`ingestion/embedder.py`** | **PARTIALLY VERIFIED** | Migrated default from EOL `nvidia/llama-3.2-nv-embedqa-1b-v2` (HTTP 410 Gone) to **`nvidia/llama-nemotron-embed-1b-v2`** (`2048`-dim, `https://integrate.api.nvidia.com/v1/embeddings`, `input_type="passage"|"query"`). Added `EXPECTED_EMBEDDING_DIMS` shape validation and `RENDER` offline guard. Live NVIDIA API call is **NOT VERIFIED** locally (`NVIDIA_API_KEY` unset). |
| **`retrieval/bm25.py`** | **VERIFIED** | `BM25Okapi` lexical search verified against the 15-chunk index in `test_bm25_and_vector_hybrid_rrf_deduplication`. |
| **`retrieval/vector_search.py`** | **VERIFIED** | Persisted `chunks.json` + `vectors.npy` + `manifest.json` loading and model/dimension validation verified. Currently stores `local-hash-384` vectors (`384`-dim). |
| **`retrieval/fusion.py`** | **VERIFIED** | `RRF(d) = Σ 1/(60 + rank)` deduplication by `chunk_id` and top-20 selection verified in `test_bm25_and_vector_hybrid_rrf_deduplication`. |
| **`retrieval/reranker.py`** | **PARTIALLY VERIFIED** | Migrated default from `nvidia/llama-3.2-nv-rerankqa-1b-v2` to **`nvidia/llama-nemotron-rerank-1b-v2`** (`https://ai.api.nvidia.com/v1/retrieval/nvidia/llama-nemotron-rerank-1b-v2/reranking`). Top-20 → Top-5 reranking and rank/score metadata retention **VERIFIED** using deterministic `lexical_cross_score` (not a neural cross-encoder). Live NVIDIA NIM reranking is **NOT VERIFIED** locally (`NVIDIA_API_KEY` unset). |
| **`retrieval/gate.py`** | **VERIFIED** | Tuned `RELEVANCE_THRESHOLD=0.38` from the 30-question sweep; rejects unanswerable queries without calling the LLM (`test_answer_endpoint_unanswerable_skips_llm`, `test_reranker_top5_and_relevance_gate`). |
| **`answer/rewrite.py`** | **VERIFIED (Mocked LLM)** | Follow-up rewriting via `FallbackRouter` + heuristic fallback verified with mocked `llm.stream_chat` in `test_answer_endpoint_followup_rewriting`. |
| **`answer/generator.py` & `answer/service.py` & `answer/routes.py`** | **VERIFIED (Mocked LLM)** | `POST /answer` schema, caching (`X-Cache: HIT/MISS`), dataset-versioned keys, and `503` error redaction verified via `TestClient` with mocked `llm.stream_chat`. Live LLM generation **NOT VERIFIED** without API keys. |
| **`answer/citations.py`** | **VERIFIED** | Adversarial tests (`test_adversarial_citation_enforcement`, `test_citation_verification_strips_unsupported_pages`) confirm unretrieved `[p.99]` tags are stripped and `source`/`quote` are constructed strictly server-side from supplied chunks. |
| **`evaluation/golden.json` & `evaluation/eval.py`** | **VERIFIED (Offline Mode)** | Confirmed `30` questions (`12` text, `6` table, `6` scan, `6` unanswerable). `eval.py` achieved `28/30` (`93.33%`) and `10/10` (`100%`) in `offline_deterministic` mode (extractive chunk text, no LLM judge/generator) and exited with code `1` when `--min-score 1.01` was tested. |
| **`.github/workflows/eval.yml`** | **VERIFIED (Fixed)** | **Confirmed defect found & fixed**: `eval.yml` previously omitted `requirements-ingest.txt`, which would fail `tests/test_m2_ingestion.py` (`pymupdf`/`pdfplumber`) in clean CI. Updated `eval.yml` to install `pip install -r requirements.txt -r requirements-ingest.txt pytest`. Remote GitHub Actions execution is **NOT VERIFIED** (not pushed). |
| **Render Readiness (`Dockerfile`, `requirements.txt`, `main.py`)** | **PARTIALLY VERIFIED** | `requirements.txt` excludes heavy OCR/PDF packages (`pymupdf`, `pdfplumber`, `pytesseract`). `Dockerfile` copies `main.py`, `llm.py`, `ingestion/`, `retrieval/`, `answer/`, `data/`, `static/`. Live Render deployment is **NOT VERIFIED** (not pushed/deployed). |

---

## 2. Files Inspected & Modified During Audit

- **Inspected**: `ingestion/{parser.py,classifier.py,chunker.py,embedder.py}`, `retrieval/{bm25.py,vector_search.py,fusion.py,reranker.py,gate.py}`, `answer/{schemas.py,rewrite.py,generator.py,citations.py,service.py,routes.py}`, `evaluation/{eval.py,golden.json}`, `.github/workflows/eval.yml`, `Dockerfile`, `requirements.txt`, `main.py`, `documents/sairam_ai_ds_handbook.pdf`, `data/index/manifest.json`.
- **Modified (Audit Fixes)**:
  1. [`.github/workflows/eval.yml`](file:///c:/Users/Logesh/Documents/task/c3-labs-m1-llm-service/.github/workflows/eval.yml): Added `-r requirements-ingest.txt` to CI `pip install` so `tests/test_m2_ingestion.py` runs in clean runners.
  2. [`ingestion/embedder.py`](file:///c:/Users/Logesh/Documents/task/c3-labs-m1-llm-service/ingestion/embedder.py): Added `RENDER` guard preventing accidental use of `local-hash-384` in Render production unless `ALLOW_OFFLINE_EMBEDDINGS=true`.
  3. [`retrieval/vector_search.py`](file:///c:/Users/Logesh/Documents/task/c3-labs-m1-llm-service/retrieval/vector_search.py): Added explicit `manifest.embedding_dim` validation and `EMBEDDING_MODEL` env-var consistency check in `VectorIndex.search()` so mismatched models/dimensions fail fast with `RuntimeError` instead of silently mixing models.
  4. [`tests/test_m2_answer_and_api.py`](file:///c:/Users/Logesh/Documents/task/c3-labs-m1-llm-service/tests/test_m2_answer_and_api.py): Added `test_adversarial_citation_enforcement` testing fake source names, fabricated quotes, and unretrieved `[p.99]` citations.
  5. [`tests/test_m2_ingestion.py`](file:///c:/Users/Logesh/Documents/task/c3-labs-m1-llm-service/tests/test_m2_ingestion.py): Added `test_ocr_extraction_and_fallback_distinction` and `test_model_change_invalidates_old_vectors`.
  6. [`tests/test_m2_retrieval.py`](file:///c:/Users/Logesh/Documents/task/c3-labs-m1-llm-service/tests/test_m2_retrieval.py): Added `test_embedding_model_and_dimension_mismatch_rejected`.

---

## 3. Commands Executed & Actual Outputs

1. **PDF Scan & Golden Set & Manifest Inspection**:
   - `Page 13: text_len=0, images=1`
   - `Page 14: text_len=0, images=1`
   - `Page 15: text_len=0, images=1`
   - `Golden total: 30 Counts: {'text': 12, 'table': 6, 'scan': 6, 'unanswerable': 6}`
   - `Manifest: {'embedding_model': 'local-hash-384', 'embedding_dim': 384, 'dataset_version': '2b0da89badfd1d61', 'chunk_count': 15, ...}`
2. **Evaluation Gate Failure Check**:
   - `.\.venv\Scripts\python.exe evaluation/eval.py --n 10 --min-score 1.01` → `FAIL: score 1.0000 < min-score 1.0100`, `Exit code when below min-score: 1`.
3. **Full Test Suite (After Pre-Deployment Audit Fixes)**:
   - `.\.venv\Scripts\python.exe -m pytest -v` → **`35 passed, 1 warning in 19.35s`** (19 Lab 1 tests + 16 M2 tests).
   - `.\.venv\Scripts\python.exe evaluation/eval.py --n 10 --min-score 0.70` → **`overall_score: 1.0` (`10/10`)**, exited `0` (`offline_deterministic` mode).
4. **Local OCR & Live Embedding Limitations**:
   - `C:\Program Files\Tesseract-OCR\tesseract.exe`: `False` (Tesseract binary not installed locally).
   - `GEMINI_API_KEY` / `NVIDIA_API_KEY`: `False` (no local `.env` credentials). Live Gemini Vision OCR, live `nvidia/llama-nemotron-embed-1b-v2` (2,048-dim) embedding, and live `nvidia/llama-nemotron-rerank-1b-v2` reranking remain **NOT VERIFIED** locally.

---

## 4. Required Environment Variables & Deployment Steps

### Required Environment Variables (Render & GitHub Actions)
- **Provider Keys**: `GEMINI_API_KEY`, `GROQ_API_KEY`, `NVIDIA_API_KEY`
- **M2 Config**:
  - `EMBEDDING_MODEL` (default `nvidia/llama-nemotron-embed-1b-v2`, or set `ALLOW_OFFLINE_EMBEDDINGS=true` on Render if intentionally deploying the committed `local-hash-384` index)
  - `RERANK_MODEL` (default `nvidia/llama-nemotron-rerank-1b-v2`)
  - `RELEVANCE_THRESHOLD` (default `0.38`)

### Exact GitHub Push & Render Deployment Steps
1. *(Optional, for neural 2,048-dim vectors)* With `NVIDIA_API_KEY` set locally, run:
   ```powershell
   .\.venv\Scripts\python.exe -m ingestion.ingest --input ./documents --rebuild
   ```
2. Stage and commit all M2 files (never committing `.env` or `.venv/`), then push from your trusted terminal:
   ```powershell
   git status
   git add -A
   git commit -m "feat(m2): implement hybrid RAG /answer, ingestion, evaluation, and CI"
   git push origin main
   ```
3. In GitHub repository **Settings → Secrets and variables → Actions**, add `NVIDIA_API_KEY`, `GEMINI_API_KEY`, and `GROQ_API_KEY`, then verify the green run (and perform the controlled red-run / revert demonstration).
4. In **Render**, ensure `GEMINI_API_KEY`, `GROQ_API_KEY`, `NVIDIA_API_KEY` (and `ALLOW_OFFLINE_EMBEDDINGS=true` if keeping the `local-hash-384` index) are set, trigger a deploy, and verify `GET /health` (`rag_index.ready == true`) and `POST /answer`.
