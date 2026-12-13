"""FastAPI application entry point for the C3 Labs M1 LLM Service."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from answer.routes import router as answer_router
from answer.service import AnswerService
from llm import (
    ChatRequest,
    ChatResponse,
    ExtractRequest,
    ExtractResponse,
    FallbackRouter,
    ProviderError,
    TTLCache,
    ValidationErrorResponse,
    is_time_sensitive_query,
    sanitize_error_text,
)
from retrieval.vector_search import VectorIndex

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class RouterSettings:
    """Runtime configuration parsed from environment variables."""

    provider_timeout_seconds: float
    cache_ttl_seconds: int
    cache_max_items: int
    circuit_breaker_cooldown_seconds: float

    @classmethod
    def from_env(cls) -> RouterSettings:
        """Load router settings from environment variables with defaults."""
        return cls(
            provider_timeout_seconds=float(os.getenv("PROVIDER_TIMEOUT_SECONDS", "20")),
            cache_ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", "3600")),
            cache_max_items=int(os.getenv("CACHE_MAX_ITEMS", "500")),
            circuit_breaker_cooldown_seconds=float(
                os.getenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "60")
            ),
        )


def _parse_allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize and clean up the shared HTTP client and FallbackRouter."""
    settings = RouterSettings.from_env()
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(settings.provider_timeout_seconds, connect=10.0),
        headers={"User-Agent": "C3-Labs-LLM-Service/1.0"},
    )
    router = FallbackRouter(
        client=client,
        cache=TTLCache(
            max_items=settings.cache_max_items,
            ttl_seconds=settings.cache_ttl_seconds,
        ),
        cooldown_seconds=settings.circuit_breaker_cooldown_seconds,
    )
    app.state.router = router
    app.state.answer_service = AnswerService(router=router, index=VectorIndex())
    try:
        yield
    finally:
        await client.aclose()


app = FastAPI(
    title="C3 Labs M1 LLM Service",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

app.include_router(answer_router)


def _get_router(request: Request) -> FallbackRouter:
    return request.app.state.router


@app.get("/")
async def serve_ui() -> Response:
    """Serve the static web UI when present, or a basic service JSON payload."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse({"service": "C3 Labs M1 LLM Service", "status": "ok"})


@app.get("/health")
async def health(request: Request) -> dict[str, Any]:
    """Return service health, provider fallback order, cache stats, and RAG index status."""
    snapshot = _get_router(request).status_snapshot()
    idx = request.app.state.answer_service.index
    return {
        "status": "ok",
        "fallback_order": snapshot["order"],
        "cache": snapshot["cache"],
        "rag_index": {
            "ready": idx.is_ready(),
            "chunks": len(idx.chunks),
            "embedding_model": idx.embedding_model,
            "dataset_version": idx.dataset_version,
        },
    }


@app.get("/api/status")
async def api_status(request: Request) -> dict[str, Any]:
    """Return detailed per-provider health, circuit breaker state, and cache statistics."""
    return _get_router(request).status_snapshot()


@app.post("/api/cache/clear")
async def clear_cache(request: Request) -> dict[str, int]:
    """Clear all cached responses and return the number of evicted entries."""
    return {"cleared": await _get_router(request).cache.clear()}


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    payload: ChatRequest, request: Request, response: Response
) -> ChatResponse | StreamingResponse:
    """Handle chat completions as SSE streams or single JSON responses."""
    router = _get_router(request)
    if not payload.stream:
        try:
            result = await router.chat_once(payload)
        except ProviderError as exc:
            raise HTTPException(status_code=503, detail=sanitize_error_text(str(exc))) from exc

        cache_header = (
            "BYPASS"
            if not payload.use_cache or is_time_sensitive_query(payload.message)
            else ("HIT" if result.cached else "MISS")
        )
        response.headers["X-Cache"] = cache_header
        response.headers["X-Provider"] = result.provider
        return result

    async def event_generator() -> AsyncIterator[str]:
        async for event in router.chat_stream_events(payload):
            yield f"event: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/extract", response_model=ExtractResponse)
async def extract_endpoint(
    payload: ExtractRequest, request: Request, response: Response
) -> ExtractResponse:
    """Extract structured payment JSON fields from unstructured text."""
    try:
        result = await _get_router(request).extract(payload)
    except ValidationErrorResponse as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=503, detail=sanitize_error_text(str(exc))) from exc

    response.headers["X-Cache"] = "BYPASS" if not payload.use_cache else ("HIT" if result.cached else "MISS")
    response.headers["X-Provider"] = result.provider
    return result
