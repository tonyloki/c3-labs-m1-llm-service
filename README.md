# C3 Labs – M1 LLM Service

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Render](https://img.shields.io/badge/Render-Web%20Service-46E3B7?logo=render&logoColor=black)](https://render.com/)
[![Repository](https://img.shields.io/badge/GitHub-c3--labs--m1--llm--service-181717?logo=github)](https://github.com/tonyloki/c3-labs-m1-llm-service)

A FastAPI-based LLM inference and structured extraction service with automatic multi-provider failover (**Gemini → Groq → NVIDIA**), Server-Sent Events (SSE) streaming, bounded in-memory TTL/LRU caching, a per-provider circuit breaker, and a static web UI for interactive chat and JSON extraction.

---

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Key Features](#2-key-features)
- [3. System Architecture](#3-system-architecture)
- [4. Technology Stack](#4-technology-stack)
- [5. Project Structure](#5-project-structure)
- [6. Installation and Setup](#6-installation-and-setup)
- [7. Environment Variables](#7-environment-variables)
- [8. API Documentation](#8-api-documentation)
- [9. LLM Provider Fallback](#9-llm-provider-fallback)
- [10. Caching Architecture](#10-caching-architecture)
- [11. Model Performance and Latency Comparison](#11-model-performance-and-latency-comparison)
- [12. Testing and Verification](#12-testing-and-verification)
- [13. Docker Setup](#13-docker-setup)
- [14. Render Deployment](#14-render-deployment)
- [15. Frontend Architecture](#15-frontend-architecture)
- [16. Limitations and Future Improvements](#16-limitations-and-future-improvements)

---

## 1. Project Overview

**C3 Labs – M1 LLM Service** provides a unified HTTP API and web interface over three upstream LLM providers: Google Gemini, Groq, and NVIDIA NIM. It exposes:

- **`/chat`**: Conversational completion with optional conversation history, custom system prompt, SSE token streaming (`stream: true`), or single JSON response (`stream: false`).
- **`/extract`**: Structured entity extraction from unstructured text into a strict JSON schema (`name`, `amount`, `date`).
- **`/health`**, **`/api/status`**, and **`/api/cache/clear`**: Operational observability and cache management endpoints.
- **`/`**: A single-page web UI served from `static/` supporting Chat and Extract modes, provider routing selection, and live provider/cache status monitoring.

---

## 2. Key Features

- **Automatic Multi-Provider Failover**: Routes requests across `gemini` → `groq` → `nvidia` in `auto` mode, or pins requests to a specific provider (`gemini`, `groq`, `nvidia`).
- **Circuit Breaker Protection**: Tracks consecutive failures per provider and temporarily deprioritizes unhealthy providers after 2 consecutive failures for a configurable cooldown window.
- **SSE Streaming & Cache Replay**: Streams tokens in real time via `text/event-stream` (`meta`, `token`, `done`, `error` events) and replays cached chat responses word-by-word (`8 ms` per word).
- **Bounded TTL + LRU Cache**: Uses an `asyncio.Lock`-protected `OrderedDict` with SHA-256 request keys, automatic TTL expiration, and LRU eviction at capacity.
- **Structured Extraction**: Enforces JSON extraction of `name`, `amount`, and `date` fields with markdown code-fence stripping and Pydantic schema validation.
- **Web UI**: Vanilla HTML/CSS/JS light-theme interface with `localStorage` chat thread history (up to 30 threads), Markdown/code-block rendering, abortable streams, and cold-start wake detection.

---

## 3. System Architecture

```mermaid
flowchart TD
    Client["Web UI (static/index.html + app.js) / HTTP Client"] -->|HTTP / SSE| FastAPI["FastAPI App (main.py)"]
    FastAPI -->|GET /| Static["StaticFiles (static/)"]
    FastAPI -->|POST /chat, /extract| Router["FallbackRouter (llm.py)"]
    FastAPI -->|GET /health, /api/status| Router
    FastAPI -->|POST /api/cache/clear| Cache["TTLCache (OrderedDict + asyncio.Lock)"]

    Router <-->|Lookup / Store| Cache
    Router -->|Check Health| CB["ProviderHealth Circuit Breaker"]
    Router -->|1. Primary| Gemini["Google Gemini API (v1beta)"]
    Router -->|2. Fallback| Groq["Groq OpenAI-Compatible API"]
    Router -->|3. Final Fallback| Nvidia["NVIDIA Integrate API"]
```

---

## 4. Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Web Framework** | FastAPI (`>=0.115.0`) | ASGI API server, routing, CORS middleware, `StreamingResponse` |
| **ASGI Server** | Uvicorn (`uvicorn[standard]>=0.30.0`) | HTTP/1.1 & async worker runtime |
| **HTTP Client** | HTTPX (`>=0.27.0`) | Shared `httpx.AsyncClient` for upstream streaming and POST calls |
| **Validation** | Pydantic (`>=2.7.0`) | Request/response schemas and extracted JSON validation |
| **Configuration** | python-dotenv (`>=1.0.1`) | Loading `.env` environment variables at startup |
| **Frontend** | HTML5, CSS3, Vanilla JS | Chat & Extract UI (`static/index.html`, `static/styles.css`, `static/app.js`) |
| **Container / Hosting** | Docker, Render | Containerized deployment (`Dockerfile`) and Render Web Service |

---

## 5. Project Structure

```text
c3-labs-m1-llm-service/
├── main.py              # FastAPI app, lifespan setup, CORS, static mount, API routes
├── llm.py               # Pydantic schemas, TTLCache, provider adapters, FallbackRouter
├── test_app.py          # Mocked pytest unit tests and live benchmark/sample runner (--live)
├── static/
│   ├── index.html       # Web UI layout and window.APP_CONFIG bootstrap
│   ├── styles.css       # Light-theme styling and responsive Chat/Extract layout
│   └── app.js           # SSE client, localStorage threads, markdown renderer, extraction UI
├── requirements.txt     # Python runtime dependencies
├── .env.example         # Environment variable template
├── Dockerfile           # Python 3.11-slim container image running uvicorn
├── .dockerignore        # Files excluded from Docker build context
└── README.md            # Project documentation
```

---

## 6. Installation and Setup

### Prerequisites

- Python **3.11+**
- At least one valid API key for Gemini, Groq, or NVIDIA (all three recommended for full failover).

### Windows (PowerShell)

```powershell
git clone https://github.com/tonyloki/c3-labs-m1-llm-service.git
cd c3-labs-m1-llm-service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and add your API keys
uvicorn main:app --reload --port 8000
```

### Linux and macOS (Bash/Zsh)

```bash
git clone https://github.com/tonyloki/c3-labs-m1-llm-service.git
cd c3-labs-m1-llm-service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your API keys
uvicorn main:app --reload --port 8000
```

Once running, open `http://127.0.0.1:8000` in a browser for the web UI, or `http://127.0.0.1:8000/docs` for the FastAPI OpenAPI documentation.

---

## 7. Environment Variables

Variables are loaded from `.env` via `python-dotenv` in `main.py` and read in `main.py` and `llm.py`.

| Variable | Required | Default | Description |
| :--- | :---: | :--- | :--- |
| `GEMINI_API_KEY` | Yes* | `""` | Google Gemini API key (`GOOGLE_API_KEY` is also accepted as a fallback) |
| `GROQ_API_KEY` | Yes* | `""` | Groq API key |
| `NVIDIA_API_KEY` | Yes* | `""` | NVIDIA NIM API key |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Override default Gemini model ID |
| `GROQ_MODEL` | No | `openai/gpt-oss-20b` | Override default Groq model ID |
| `NVIDIA_MODEL` | No | `nvidia/nemotron-3.5-bolt-e4b` | Override default NVIDIA model ID |
| `ALLOWED_ORIGINS` | No | `*` | Comma-separated CORS allowed origins for external clients |
| `CACHE_TTL_SECONDS` | No | `3600` | Cache entry time-to-live in seconds (minimum clamped to `1`) |
| `CACHE_MAX_ITEMS` | No | `500` | Maximum cached entries before LRU eviction (minimum clamped to `1`) |
| `PROVIDER_TIMEOUT_SECONDS` | No | `20` | HTTPX request timeout in seconds (connect timeout is fixed at `10.0s`) |
| `CIRCUIT_BREAKER_COOLDOWN_SECONDS` | No | `60` | Cooldown duration in seconds after a provider hits 2 consecutive failures |
| `PORT` | No | `8000` | Listening port used by the Docker container `CMD` |

*\*At least one configured provider key is needed to serve live requests; all three are required for full 3-tier failover.*

---

## 8. API Documentation

### Endpoints Summary

| Method | Path | Description | Response Type |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Serves `static/index.html` (or JSON status if `static/index.html` is absent) | `text/html` / `application/json` |
| `GET` | `/health` | Returns service status, provider fallback order, and cache stats | `application/json` |
| `GET` | `/api/status` | Returns detailed per-provider configuration, circuit breaker state, and cache metrics | `application/json` |
| `POST` | `/api/cache/clear` | Clears all cached entries and resets hit/miss counters | `application/json` |
| `POST` | `/chat` | Chat completion via SSE stream (`stream: true`) or JSON (`stream: false`) | `text/event-stream` / `application/json` |
| `POST` | `/extract` | Extracts `name`, `amount`, and `date` JSON fields from messy text | `application/json` |

---

### `GET /health`

**Curl Example:**
```bash
curl -s http://127.0.0.1:8000/health
```

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "fallback_order": ["gemini", "groq", "nvidia"],
  "cache": {
    "entries": 0,
    "max_items": 500,
    "ttl_seconds": 3600,
    "hits": 0,
    "misses": 0,
    "hit_rate_pct": 0.0
  }
}
```

---

### `GET /api/status`

**Curl Example:**
```bash
curl -s http://127.0.0.1:8000/api/status
```

**Response (`200 OK`):**
```json
{
  "order": ["gemini", "groq", "nvidia"],
  "providers": {
    "gemini": {
      "model": "gemini-3.5-flash-lite",
      "configured": true,
      "circuit_open": false,
      "consecutive_failures": 0,
      "total_requests": 4,
      "total_failures": 0,
      "last_error": null
    },
    "groq": {
      "model": "openai/gpt-oss-20b",
      "configured": true,
      "circuit_open": false,
      "consecutive_failures": 0,
      "total_requests": 0,
      "total_failures": 0,
      "last_error": null
    },
    "nvidia": {
      "model": "nvidia/nemotron-3.5-bolt-e4b",
      "configured": true,
      "circuit_open": false,
      "consecutive_failures": 0,
      "total_requests": 0,
      "total_failures": 0,
      "last_error": null
    }
  },
  "cache": {
    "entries": 1,
    "max_items": 500,
    "ttl_seconds": 3600,
    "hits": 2,
    "misses": 1,
    "hit_rate_pct": 66.7
  }
}
```

---

### `POST /api/cache/clear`

**Curl Example:**
```bash
curl -s -X POST http://127.0.0.1:8000/api/cache/clear
```

**Response (`200 OK`):**
```json
{
  "cleared": 3
}
```

---

### `POST /chat`

#### Request Schema (`ChatRequest`)

| Field | Type | Required | Default | Constraints / Notes |
| :--- | :--- | :---: | :--- | :--- |
| `message` | `string` | Yes | — | `min_length=1`, `max_length=12000` |
| `history` | `list[ChatMessage]` | No | `[]` | `max_length=30`; each item has `role` (`"user" \| "assistant" \| "system"`) and `content` (`1..12000` chars) |
| `system_prompt` | `string \| null` | No | `null` | `max_length=2000`; defaults internally to `DEFAULT_CHAT_SYSTEM_PROMPT` |
| `provider` | `string` | No | `"auto"` | `"auto" \| "gemini" \| "groq" \| "nvidia"` |
| `use_cache` | `boolean` | No | `true` | Enables/bypasses cache lookup and storage |
| `stream` | `boolean` | No | `true` | `true` returns SSE (`text/event-stream`); `false` returns JSON (`ChatResponse`) |

#### Non-Streaming Mode (`stream: false`)

**Curl Example:**
```bash
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Give a 1-line summary of what FastAPI is.", "stream": false}'
```

**Response (`200 OK`, `ChatResponse`):**
```json
{
  "reply": "FastAPI is a modern, high-performance Python web framework for building APIs quickly, based on standard Python type hints.",
  "provider": "gemini",
  "model": "gemini-3.5-flash-lite",
  "cached": false,
  "latency_s": 0.62,
  "fallback_chain": ["gemini"]
}
```

If all attempted providers fail in non-streaming mode, the endpoint returns **`503 Service Unavailable`** with `{"detail": "All providers failed for /chat: ..."}`.

#### Streaming Mode (`stream: true`, SSE Behaviour)

**Curl Example:**
```bash
curl -N -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Count 1 to 5 separated by commas.", "stream": true}'
```

Response headers include `Cache-Control: no-cache`, `Connection: keep-alive`, and `X-Accel-Buffering: no`. The stream emits standard SSE frames (`event: <type>\ndata: <json>\n\n`):

1. **`meta`**: Emitted once the first non-empty token is received from a provider (or immediately on cache hit). Because the router waits for the first token before emitting `meta`, failover happens transparently before the client receives any content.
   ```text
   event: meta
   data: {"provider": "gemini", "model": "gemini-3.5-flash-lite", "cached": false, "fallback_chain": ["gemini"]}
   ```
2. **`token`**: Emitted for each upstream text chunk (or each space-delimited word every `0.008s` when replaying a cached response).
   ```text
   event: token
   data: {"token": "1,"}
   ```
3. **`done`**: Emitted after the full response is collected and (if `use_cache: true`) stored in the cache.
   ```text
   event: done
   data: {"provider": "gemini", "model": "gemini-3.5-flash-lite", "cached": false, "latency_s": 0.54, "fallback_chain": ["gemini"]}
   ```
4. **`error`**: Emitted if all providers fail before completing the stream (HTTP status remains `200` because the SSE stream has already started).
   ```text
   event: error
   data: {"message": "All providers failed: ..."}
   ```

---

### `POST /extract`

#### Request Schema (`ExtractRequest`)

| Field | Type | Required | Default | Constraints / Notes |
| :--- | :--- | :---: | :--- | :--- |
| `text` | `string` | Yes | — | `min_length=1`, `max_length=8000` |
| `provider` | `string` | No | `"auto"` | `"auto" \| "gemini" \| "groq" \| "nvidia"` |
| `use_cache` | `boolean` | No | `true` | Enables/bypasses cache lookup and storage |

**Curl Example:**
```bash
curl -s -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"text": "Rahul paid 500 rupees on 3 Dec"}'
```

**Response (`200 OK`, `ExtractResponse`):**
```json
{
  "name": "Rahul",
  "amount": "500 rupees",
  "date": "3 Dec",
  "provider": "gemini",
  "model": "gemini-3.5-flash-lite",
  "cached": false,
  "latency_s": 0.592,
  "fallback_chain": ["gemini"]
}
```

- Upstream calls use `temperature: 0` and `max_tokens: 400` (`maxOutputTokens: 400` and `responseMimeType: "application/json"` for Gemini).
- Responses are stripped of optional Markdown fences, matched for the first JSON object, and validated against `ExtractedData` (`name`, `amount`, `date`).
- Returns **`503 Service Unavailable`** if all providers fail.

---

## 9. LLM Provider Fallback

### Routing Order and Provider Adapters

`FallbackRouter` in `llm.py` defines `PROVIDER_ORDER = ("gemini", "groq", "nvidia")`:

1. **Gemini** (`gemini-3.5-flash-lite`): Calls `generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse` (chat) or `:generateContent` (extract) using `x-goog-api-key`. Thought parts (`p.get("thought")`) are filtered out.
2. **Groq** (`openai/gpt-oss-20b`): Calls `https://api.groq.com/openai/v1/chat/completions` with Bearer auth. Automatically adds `reasoning_effort: "low"` when the model name starts with `openai/gpt-oss`.
3. **NVIDIA** (`nvidia/nemotron-3.5-bolt-e4b`): Calls `https://integrate.api.nvidia.com/v1/chat/completions` with Bearer auth.

When `provider` is set to a specific provider (`gemini`, `groq`, or `nvidia`), only that provider is attempted. When `provider` is `"auto"`, providers are ordered with healthy providers first and circuit-tripped providers last (`healthy + tripped`), so tripped providers are still available as a last resort if all healthy providers fail.

### Circuit Breaker Implementation

Each provider has a `ProviderHealth` state:
- **Failure threshold**: `2` consecutive failures (`threshold=2` in `ProviderHealth.record_failure`).
- **Cooldown**: When `consecutive_failures >= 2`, `cooldown_until` is set to `time.monotonic() + CIRCUIT_BREAKER_COOLDOWN_SECONDS` (default `60s`).
- **Recovery**: Any successful call resets `consecutive_failures = 0`, `cooldown_until = 0.0`, and `last_error = None`. Once `time.monotonic() >= cooldown_until`, `is_tripped()` returns `False` and the provider returns to its normal priority position.

### Fallback Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant Router as FallbackRouter
    participant Cache as TTLCache
    participant Gemini as Gemini API
    participant Groq as Groq API
    participant Nvidia as NVIDIA API

    Client->>Router: POST /chat or /extract (provider="auto")
    Router->>Cache: get(sha256_key)
    alt Cache Hit
        Cache-->>Router: Cached payload
        Router-->>Client: Response (cached=true, fallback_chain=[])
    else Cache Miss
        Cache-->>Router: None
        Router->>Gemini: Request (Primary)
        Gemini--xRouter: ProviderError (HTTP 429 / Timeout / Network)
        Note over Router: Gemini failure recorded (threshold=2 opens circuit)
        Router->>Groq: Request (Fallback 1)
        Groq--xRouter: ProviderError (HTTP 503)
        Note over Router: Groq failure recorded
        Router->>Nvidia: Request (Fallback 2)
        Nvidia-->>Router: Success response
        Note over Router: Nvidia success resets its failure count
        Router->>Cache: set(sha256_key, payload)
        Router-->>Client: Response (provider="nvidia", fallback_chain=["gemini","groq","nvidia"])
    end
```

---

## 10. Caching Architecture

Caching is implemented in `TTLCache` (`llm.py`) and instantiated once per application lifespan in `main.py`.

### Cache Key Generation

Keys are deterministic SHA-256 hashes (`<namespace>:<sha256>`) over canonical JSON (`sort_keys=True`, `separators=(",", ":")`):
- **`/chat` (`chat:v1`)**: Hashes `message.strip()`, `history` (with trimmed `content`), `system_prompt.strip()`, and `provider`. Note that `stream` is not part of the key, so streaming and non-streaming requests share cached responses.
- **`/extract` (`extract:v1`)**: Hashes whitespace-normalized `text` (`" ".join(req.text.split())`) and `provider`.

### Expiration, Eviction, and Persistence

- **Concurrency**: All `get`, `set`, and `clear` operations acquire an `asyncio.Lock`.
- **TTL Expiration**: Each `_CacheEntry` stores `expires_at = time.monotonic() + ttl_seconds` (default `3600s`). Expiration is checked lazily on `get()`: expired entries are deleted, `misses` is incremented, and `None` is returned.
- **LRU Eviction**: Backed by `collections.OrderedDict`. On a cache hit, `move_to_end(key)` marks the entry as most recently used. On `set()`, if `len(self._store) > self.max_items` (default `500`), the least recently used entry is evicted via `popitem(last=False)`.
- **Persistence**: The cache is **in-memory only**. All cached entries and hit/miss counters are lost on server restart or when `POST /api/cache/clear` is called.

---

## 11. Model Performance and Latency Comparison

The table below reflects the live benchmark measurements recorded in the repository from running `python3 test_app.py --live` against the default models:

| Provider | Default Model | Chat TTFT | Chat Total | Extract Total | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **gemini** | `gemini-3.5-flash-lite` | `1.18s` | `1.25s` | `0.62s` | OK |
| **groq** | `openai/gpt-oss-20b` | `0.66s` | `0.66s` | `0.62s` | OK |
| **nvidia** | `nvidia/nemotron-3.5-bolt-e4b` | `0.37s` | `0.54s` | `0.78s` | OK |

*Notes:*
- *Chat TTFT (Time to First Token) and Chat Total are averages across two prompts in `_bench_providers()` (`test_app.py`).*
- *Extract Total measures a single structured extraction request (`"Rahul paid 500 rupees on 3 Dec"`).*
- *Actual latencies depend on network conditions, upstream provider load, and prompt length.*

---

## 12. Testing and Verification

`test_app.py` contains two distinct test modes:

### 1. Mocked Unit Tests (`pytest`)

These tests use `monkeypatch` to replace `llm.extract_structured` and `llm.stream_chat` with deterministic fakes—**no external API keys or network calls are required**:

- `test_extract_fallback_and_cache`: Verifies Gemini `429` failover to Groq and zero-provider-call cache hit on repeat.
- `test_chat_stream_fallback_and_cache`: Verifies SSE streaming failover (`gemini` → `groq` → `nvidia`) and cached SSE replay.
- `test_circuit_breaker_prioritizes_healthy_provider`: Verifies that 2 consecutive Gemini failures open its circuit breaker (`circuit_open: true` in `/api/status`) and route the next request directly to Groq.
- `test_ui_and_health_routes`: Verifies `/`, `/static/styles.css`, `/static/app.js`, and `/health`.

Run the unit tests:
```bash
pytest -v test_app.py
```

*(Note: Ensure compatible `starlette` / `httpx` versions in your virtual environment if using `TestClient`.)*

### 2. Live Provider Benchmark & Sample Suite (`--live`)

Runs `_bench_providers()` and `_run_live_samples()` directly against the live Gemini, Groq, and NVIDIA APIs using keys from `.env`:

```bash
python test_app.py --live
```
*(Use `python3 test_app.py --live` on Linux/macOS.)*

---

## 13. Docker Setup

The `Dockerfile` uses `python:3.11-slim`, installs `requirements.txt`, copies `main.py`, `llm.py`, and `static/`, and starts `uvicorn` on `${PORT:-8000}`.

```bash
# Build the image
docker build -t c3-labs-m1-llm-service .

# Run the container with your .env file
docker run --rm -p 8000:8000 --env-file .env c3-labs-m1-llm-service
```

`.dockerignore` excludes `.env`, `.env.local`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.git/`, and `.DS_Store` from the image context.

---

## 14. Render Deployment

The entire application—both the FastAPI backend and the `static/` frontend UI—is deployed together as a single **Render Web Service**.

1. Connect the repository to a new **Web Service** in Render (or deploy via Docker).
2. Configure the **Python** runtime settings:
   - **Runtime**: Python
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
3. Configure API keys and optional settings in **Render Environment Variables**:
   - Required provider keys: `GEMINI_API_KEY`, `GROQ_API_KEY`, `NVIDIA_API_KEY`
   - Optional overrides: `GEMINI_MODEL`, `GROQ_MODEL`, `NVIDIA_MODEL`, `ALLOWED_ORIGINS`, `CACHE_TTL_SECONDS`, `CACHE_MAX_ITEMS`, `PROVIDER_TIMEOUT_SECONDS`, `CIRCUIT_BREAKER_COOLDOWN_SECONDS`
4. **Cold-start UX**: `static/app.js` displays the `#wakeBanner` (`"Waking up the server, please wait..."`) if a request takes longer than `2200 ms` to begin responding, which handles free-tier Render cold starts.

---

## 15. Frontend Architecture

The frontend is bundled in `static/` and served directly alongside the FastAPI application from the same Render Web Service:

- **FastAPI Static Serving (`main.py`)**:
  - Mounts `static/` at `/static` via `StaticFiles`.
  - Serves `static/index.html` at `GET /` via `FileResponse` (falling back to a JSON status object if `static/index.html` is absent).
- **Frontend Capabilities (`static/index.html`, `static/styles.css`, `static/app.js`)**:
  - Supports **Chat** (`POST /chat` with SSE streaming and Markdown/code-block copy buttons) and **Extract** (`POST /extract` with a 3-field result panel and Copy JSON button) modes.
  - Persists up to 30 conversation threads (`c3_llm_threads_v2`) in `localStorage`.
  - Allows selecting `auto` or pinning a specific provider (`gemini`, `groq`, `nvidia`), toggling `use_cache`, aborting active streams, and clearing the server cache via `POST /api/cache/clear`.
  - Reads `window.APP_CONFIG.API_BASE_URL` (defaulting to `""` for same-origin requests served by FastAPI).

---

## 16. Limitations and Future Improvements

- **In-Memory Cache & Circuit State**: `TTLCache` and `ProviderHealth` are stored in process memory; scaling to multiple workers/instances or restarting the container resets cache entries and circuit breaker state. Using Redis for shared state would enable horizontal scaling.
- **Fixed Extraction Schema**: `/extract` currently extracts only `name`, `amount`, and `date`. Supporting caller-defined JSON schemas or Pydantic models would generalize extraction use cases.
- **No Request Authentication or Rate Limiting**: API endpoints (including `POST /api/cache/clear`) do not enforce API key authentication or per-client rate limiting. Adding bearer auth or rate-limiting middleware is recommended for public deployments.
- **Token-Level Usage Metrics**: Responses report `latency_s` and `cached` status, but do not yet surface prompt/completion token counts from upstream providers.
- **Pinned Provider Fallback**: Selecting a specific provider (`gemini`, `groq`, or `nvidia`) bypasses failover by design; adding an optional "preferred provider with fallback" mode could improve resilience when a user has a preference.

---

## 17. Lab 2 — Chat With Your Document (Milestone M2)

### A. Project Overview

Lab 2 extends the Lab 1 service with a complete **Retrieval-Augmented Generation (RAG)** document question-answering pipeline via `POST /answer`. PDF documents containing normal text, tables, and scanned pages are parsed, classified, quality-checked, chunked, embedded, and persisted locally into `data/index/`. At runtime on Render, `POST /answer` rewrites follow-up questions using conversation history, runs hybrid BM25 + vector retrieval merged via Reciprocal Rank Fusion (RRF), reranks the top 20 candidates down to 5, applies a relevance gate (`RELEVANCE_THRESHOLD=0.38`), and generates strictly grounded answers with server-verified page-level citations through the Lab 1 `FallbackRouter` and `TTLCache`.

### B. Pipeline Diagram

```mermaid
flowchart LR
    subgraph Local ["Local Ingestion Pipeline (ingestion/)"]
        PDF["PDF Documents"] --> Parse["Parse (PyMuPDF / pdfplumber / OCR)"]
        Parse --> Classify["Classify Page (text / table / scanned)"]
        Classify --> Chunk["Chunk (120w, 30w overlap, intact tables)"]
        Chunk --> Embed["Embed (EMBEDDING_MODEL)"]
        Embed --> Store["Persist (data/index/chunks.json + vectors.npy)"]
    end

    subgraph Render ["Render Runtime Pipeline (retrieval/ + answer/)"]
        Store --> Search["BM25 + Vector Search"]
        Search --> RRF["RRF (k=60, Top 20)"]
        RRF --> Rerank["Rerank Top 20 -> Top 5"]
        Rerank --> Gate{"Relevance Gate (>= 0.38)"}
        Gate -- "Pass" --> Router["Lab 1 FallbackRouter"]
        Router --> Answer["Grounded Answer + Verified Citations"]
        Gate -- "Fail" --> IDK["I don't know (found=false, citations=[])"]
    end
```

### C. Parser Comparison

| Page type | Tool | Extracted output | Problems | Selected tool |
| :--- | :--- | :--- | :--- | :--- |
| **Normal text** | `PyMuPDF` (`get_text("text")`) | Clean paragraph text | Minor em-dash glyph replacement in `helv` | **PyMuPDF** |
| **Table** | `PyMuPDF` (`get_text("text")`) | Flattened cell-by-cell lines | Loses row/column alignment | — |
| **Table** | `pdfplumber` (`extract_tables()`) | Structured 2D row/column arrays → Markdown | Requires bordered/aligned cells | **pdfplumber** |
| **Scanned** | `PyMuPDF` (`get_text("text")`) | Empty string (`0` words) | No selectable text layer | — |
| **Scanned** | `Gemini Vision` / `pytesseract` / `.scans.json` | Full notice/circular text | Needs `GEMINI_API_KEY` or `tesseract` binary; flags `needs_human_review=True` if unavailable | **Gemini Vision → pytesseract → Human-review** |

### D. `POST /answer` API Documentation

- **Request Schema (`AnswerRequest`)**:
  ```json
  {
    "question": "What about its credits?",
    "history": [
      { "role": "user", "content": "What is 24BSMA201 about?" },
      { "role": "assistant", "content": "It is Discrete Structures [p.7]." }
    ],
    "provider": "auto",
    "use_cache": true
  }
  ```
- **Response Schema (`AnswerResponse`, `found: true`)**:
  ```json
  {
    "answer": "24BSMA201 has 4 credits [p.7].",
    "found": true,
    "citations": [
      {
        "source": "sairam_ai_ds_handbook.pdf",
        "page": 7,
        "quote": "7. Semester 3 & 4 Core Course Catalog | Code | Course Title | ..."
      }
    ],
    "rewritten_question": "How many credits does 24BSMA201 have?",
    "provider": "gemini",
    "cached": false,
    "latency_s": 0.41,
    "best_score": 0.72,
    "fallback_chain": ["gemini"]
  }
  ```
- **Unanswerable Behaviour (`found: false`)**: When the relevance gate score is below `RELEVANCE_THRESHOLD`, the generation model is **not** called and `/answer` returns `{"answer": "I don't know. I could not find this in the document.", "found": false, "citations": []}`.
- **Citation Verification**: Citations are constructed server-side from the 5 supplied chunks only; any unsupported `[p.XX]` tag emitted by the model is stripped.

### E. Setup, Ingestion & Evaluation Instructions

```bash
# 1. Install runtime dependencies (Render + local)
pip install -r requirements.txt

# 2. Install local ingestion dependencies (PDF/table/OCR)
pip install -r requirements-ingest.txt

# 3. Ingest PDFs into data/index/ (use --rebuild to force re-indexing)
python -m ingestion.ingest --input ./documents --model local-hash-384
# Or with NVIDIA embeddings when NVIDIA_API_KEY is set:
python -m ingestion.ingest --input ./documents --rebuild

# 4. Run full automated test suite (31 tests)
pytest -v

# 5. Run 30-question evaluation & 10-question CI gate
python evaluation/eval.py
python evaluation/eval.py --n 10 --min-score 0.70
```

### F. Evaluation Results (`evaluation/report.md`, `offline_deterministic` mode)

| Metric | Baseline (Vector-only) | Improved (Hybrid + RRF + Rerank + Gate) |
| :--- | :---: | :---: |
| Right page in top 5 (of 24 answerable) | 21/24 | 24/24 |
| Right page cited in answer | 18/24 | 24/24 |
| Answer correct (of 30 total) | 18/30 | 28/30 |
| Correct "I don't know" on unanswerable (of 6) | 0/6 | 5/6 |
| Wrong "I don't know" on answerable (of 24) | 0/24 | 0/24 |
| Median response time | 0.0003s | 0.0024s |
| p95 response time | 0.0004s | 0.0029s |
| Est. tokens per question | 479.7 | 401.1 |

### G. Deployment & CI Configuration

- **Render**: Uses `requirements.txt` (without heavy ingestion packages) and `uvicorn main:app --host 0.0.0.0 --port $PORT`. Versioned `data/index/` (`chunks.json`, `vectors.npy`, `manifest.json`) is committed in the repo so Render has immediate persistent access without ephemeral-filesystem loss.
- **Environment Variables (M2)**: `EMBEDDING_MODEL` (default `nvidia/llama-nemotron-embed-1b-v2`), `RERANK_MODEL` (default `nvidia/llama-nemotron-rerank-1b-v2`), `RERANK_MODE`, `RELEVANCE_THRESHOLD` (default `0.38`), `COURSE_CATALOG_PATH`.
- **GitHub Actions (`.github/workflows/eval.yml`)**: Runs `pytest -q` and `python evaluation/eval.py --n 10 --min-score 0.70` on every `push` using repository secrets `NVIDIA_API_KEY`, `GEMINI_API_KEY`, and `GROQ_API_KEY`.
