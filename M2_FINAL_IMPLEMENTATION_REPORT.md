# C3 Labs M2 — Final Implementation Report

## 1. Features Implemented
- **Document Ingestion Pipeline (`ingestion/`)**: Unified page classifier (`text` / `table` / `scanned`), `PyMuPDF` text extraction, `pdfplumber` Markdown table extraction, `Gemini Vision` → `pytesseract` → `.scans.json` scanned-page handling, quality checks (`needs_human_review`), `120`-word / `30`-word overlap chunking (never splitting tables mid-structure), embedding pipeline with model-version invalidation, and persistent `data/index/` storage (`chunks.json`, `vectors.npy`, `manifest.json`).
- **Hybrid Retrieval & Relevance Gate (`retrieval/`)**: `BM25Okapi` keyword search, cosine vector similarity search, Reciprocal Rank Fusion (`k=60`, top `20`), `NVIDIA NIM` / deterministic lexical cross-score reranker (top `5`), and calibrated relevance gate (`RELEVANCE_THRESHOLD=0.38`).
- **Document Q&A Endpoint (`answer/`, `main.py`)**: `POST /answer` with `AnswerRequest`/`AnswerResponse`, follow-up question rewriting (`rewrite.py`), strict `<context>` grounded generation via Lab 1's `FallbackRouter`, server-constructed & verified `[p.X]` citations (`citations.py`), and dataset-versioned `TTLCache` caching.
- **Evaluation & CI (`evaluation/`, `.github/workflows/eval.yml`)**: 30-question `golden.json` (`12` text, `6` table, `6` scan, `6` unanswerable), `eval.py` (baseline vs improved + `--n 10 --min-score 0.70`), `report.md`, and GitHub Actions workflow.

## 2. Files Created & Modified
- **Created**:
  - `docs/M2_IMPLEMENTATION_PLAN.md`, `docs/PARSER_COMPARISON.md`, `docs/M2_PROGRESS.md`
  - `documents/sairam_ai_ds_handbook.pdf` (15 pages), `documents/sairam_ai_ds_handbook.scans.json`
  - `data/index/chunks.json`, `data/index/vectors.npy`, `data/index/manifest.json`
  - `ingestion/{__init__.py,classifier.py,quality.py,parser.py,chunker.py,embedder.py,ingest.py}`
  - `retrieval/{__init__.py,bm25.py,vector_search.py,fusion.py,reranker.py,gate.py}`
  - `answer/{__init__.py,schemas.py,rewrite.py,citations.py,generator.py,service.py,routes.py}`
  - `evaluation/{__init__.py,golden.json,eval.py,report.md}`
  - `tests/{test_m2_ingestion.py,test_m2_retrieval.py,test_m2_answer_and_api.py}`
  - `.github/workflows/eval.yml`, `requirements-ingest.txt`, `M2_FINAL_IMPLEMENTATION_REPORT.md`
- **Modified**:
  - `main.py`, `requirements.txt`, `Dockerfile`, `README.md`

## 3. Parser Comparison, Ingestion & Retrieval Summary
- **Parser Comparison**: `PyMuPDF` selected for normal text, `pdfplumber` selected for tables (preserves 2D grid vs flattened lines), and `Gemini Vision → pytesseract → .scans.json` for scanned pages (`0` selectable words in `PyMuPDF`).
- **Ingestion**: `15` chunks indexed from `documents/sairam_ai_ds_handbook.pdf` (`needs_human_review_count=0`, `dataset_version=2b0da89badfd1d61`).
- **Evaluation (`offline_deterministic`)**:
  - Baseline (Vector-only): `21/24` right page in top 5, `18/24` right page cited, `18/30` answer correct, `0/6` correct abstention.
  - Improved (Hybrid + RRF + Rerank + Gate `0.38`): `24/24` right page in top 5, `24/24` right page cited, `28/30` answer correct (`93.33%`), `5/6` correct abstention, `0/24` wrong abstention.
  - 10-question CI gate (`--n 10 --min-score 0.70`): `10/10` (`100.0%`), exited `0`.

## 4. Test Execution Summary
- `.\.venv\Scripts\python.exe -m pytest -v`: **31 passed, 0 failed** (`19` Lab 1 tests + `12` M2 tests).
- `.\.venv\Scripts\python.exe evaluation/eval.py`: **Passed** (`28/30` = `93.33%`).
- `.\.venv\Scripts\python.exe evaluation/eval.py --n 10 --min-score 0.70`: **Passed** (`10/10` = `100%`, exit `0`).

## 5. Deployment, CI Status & Manual Actions Required
- **`/answer` locally**: Working (verified via `TestClient` in `tests/test_m2_answer_and_api.py`).
- **`/answer` live on Render**: Not yet deployed (requires pushing to GitHub and Render redeploying).
- **GitHub Actions (Green & Red Run)**: `.github/workflows/eval.yml` is created, but remote GitHub Actions runs have **not** been executed because changes have not been pushed (`git push` is blocked in this environment by Windows Schannel `SEC_E_UNTRUSTED_ROOT`).
- **Manual Actions Required**:
  1. Push the branch to GitHub (`git push origin main`) from a trusted terminal.
  2. Configure GitHub Actions repository secrets (`NVIDIA_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`) and execute the green/red CI demonstration.
  3. Optionally re-run `python -m ingestion.ingest --input ./documents --rebuild` with `NVIDIA_API_KEY` set if you want 2,048-dim `nvidia/llama-3.2-nv-embedqa-1b-v2` vectors committed instead of `local-hash-384`, then commit and deploy on Render.
