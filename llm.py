"""LLM provider adapters, bounded TTL/LRU cache, circuit breaker, and fallback router."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

logger = logging.getLogger("llm_service")

PROVIDER_ORDER: tuple[str, ...] = ("gemini", "groq", "nvidia")

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "groq": "openai/gpt-oss-20b",
    "nvidia": "nvidia/nemotron-3.5-bolt-e4b",
}

_OPENAI_PROVIDER_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "nvidia": "https://integrate.api.nvidia.com/v1/chat/completions",
}

DEFAULT_CHAT_SYSTEM_PROMPT = (
    "You are a helpful, concise, accurate AI assistant. "
    "Format responses cleanly in Markdown when helpful."
)

EXTRACT_SYSTEM_PROMPT = (
    "You extract structured data from messy text. "
    "Return ONLY a valid JSON object with exact keys: "
    '"name", "amount", "date". '
    'For "amount", preserve the number and currency if mentioned (e.g. "500 rupees"). '
    "Use null if a field is missing. Do not include markdown fences or commentary."
)

ProviderChoice = Literal["auto", "gemini", "groq", "nvidia"]


class ChatMessage(BaseModel):
    """Single message entry in a conversation history."""

    role: Literal["user", "assistant", "system"]
    content: str = Field(..., min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    """Request payload for POST /chat."""

    message: str = Field(..., min_length=1, max_length=12000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=30)
    system_prompt: str | None = Field(default=None, max_length=2000)
    provider: ProviderChoice = "auto"
    use_cache: bool = True
    stream: bool = True


class ChatResponse(BaseModel):
    """Response payload for non-streaming POST /chat."""

    reply: str
    provider: str
    model: str
    cached: bool
    latency_s: float
    fallback_chain: list[str] = Field(default_factory=list)


class ExtractRequest(BaseModel):
    """Request payload for POST /extract."""

    text: str = Field(..., min_length=1, max_length=8000)
    provider: ProviderChoice = "auto"
    use_cache: bool = True


class ExtractedData(BaseModel):
    """Structured fields extracted from unstructured input text."""

    name: str | None = None
    amount: str | int | float | None = None
    date: str | None = None


class ExtractResponse(ExtractedData):
    """Response payload for POST /extract."""

    provider: str
    model: str
    cached: bool
    latency_s: float
    fallback_chain: list[str] = Field(default_factory=list)


class ProviderError(Exception):
    """Raised when an upstream LLM provider call or response parsing fails."""

    def __init__(self, provider: str, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code


@dataclass
class _CacheEntry:
    value: object
    expires_at: float


class TTLCache:
    """Bounded LRU + TTL cache safe for asyncio concurrency."""

    def __init__(self, max_items: int = 500, ttl_seconds: int = 3600) -> None:
        self.max_items = max(1, max_items)
        self.ttl_seconds = max(1, ttl_seconds)
        self._store: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._lock = asyncio.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(namespace: str, payload: object) -> str:
        """Return a deterministic SHA-256 cache key for a namespace and JSON-serializable payload."""
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        digest = hashlib.sha256(f"{namespace}:{serialized}".encode("utf-8")).hexdigest()
        return f"{namespace}:{digest}"

    async def get(self, key: str) -> object | None:
        """Return cached value if present and unexpired; otherwise None."""
        async with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            if time.monotonic() >= entry.expires_at:
                del self._store[key]
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return entry.value

    async def set(self, key: str, value: object) -> None:
        """Insert or update a cache entry and evict the least recently used entry if over capacity."""
        async with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = _CacheEntry(value=value, expires_at=time.monotonic() + self.ttl_seconds)
            while len(self._store) > self.max_items:
                self._store.popitem(last=False)

    async def clear(self) -> int:
        """Clear all cache entries and reset hit/miss counters, returning the cleared count."""
        async with self._lock:
            count = len(self._store)
            self._store.clear()
            self.hits = 0
            self.misses = 0
            return count

    def stats(self) -> dict[str, Any]:
        """Return active entry count, capacity, TTL, and hit/miss statistics."""
        now = time.monotonic()
        active = sum(1 for entry in self._store.values() if entry.expires_at > now)
        total = self.hits + self.misses
        return {
            "entries": active,
            "max_items": self.max_items,
            "ttl_seconds": self.ttl_seconds,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate_pct": round((self.hits / total) * 100, 1) if total else 0.0,
        }


def get_model_name(provider: str) -> str:
    """Return the configured model identifier for a provider, falling back to DEFAULT_MODELS."""
    return os.getenv(f"{provider.upper()}_MODEL") or DEFAULT_MODELS[provider]


def get_api_key(provider: str) -> str:
    """Return the stripped API key for a provider or raise ProviderError if missing."""
    if provider == "gemini":
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    elif provider == "groq":
        key = os.getenv("GROQ_API_KEY") or ""
    elif provider == "nvidia":
        key = os.getenv("NVIDIA_API_KEY") or ""
    else:
        key = ""
    if not key.strip():
        raise ProviderError(provider, f"Missing API key for {provider}")
    return key.strip()


def _raise_for_status(provider: str, status_code: int, body_text: str) -> None:
    if status_code >= 400:
        raise ProviderError(provider, f"{provider} HTTP {status_code}: {body_text[:240]}", status_code)


def _openai_request_config(provider: str, model: str) -> tuple[str, dict[str, Any]]:
    url = _OPENAI_PROVIDER_URLS.get(provider)
    if not url:
        raise ProviderError(provider, f"Unsupported provider: {provider}")
    extra: dict[str, Any] = {}
    if provider == "groq" and model.startswith("openai/gpt-oss"):
        extra["reasoning_effort"] = "low"
    return url, extra


def _extract_gemini_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates") or [{}]
    parts = (candidates[0].get("content") or {}).get("parts", [])
    return "".join(part.get("text", "") for part in parts if not part.get("thought"))


def _build_openai_messages(
    message: str,
    history: list[ChatMessage],
    system_prompt: str,
) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(
        {"role": item.role, "content": item.content}
        for item in history
        if item.role in ("user", "assistant")
    )
    messages.append({"role": "user", "content": message})
    return messages


def _build_gemini_contents(message: str, history: list[ChatMessage]) -> list[dict[str, Any]]:
    contents = [
        {"role": "model" if item.role == "assistant" else "user", "parts": [{"text": item.content}]}
        for item in history
        if item.role in ("user", "assistant")
    ]
    contents.append({"role": "user", "parts": [{"text": message}]})
    return contents


def _parse_json_object(raw_text: str, provider: str) -> ExtractedData:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ProviderError(provider, f"No JSON object found in extract response: {cleaned[:120]}")
    try:
        return ExtractedData.model_validate(json.loads(match.group(0)))
    except Exception as exc:
        raise ProviderError(provider, f"Invalid JSON schema from {provider}: {exc}") from exc


async def _iter_sse_json(response: httpx.Response, provider: str) -> AsyncIterator[dict[str, Any]]:
    async for raw_line in response.aiter_lines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        if chunk.get("error"):
            raise ProviderError(provider, f"{provider} stream error: {chunk['error']}")
        yield chunk


async def _stream_openai(
    client: httpx.AsyncClient,
    provider: str,
    url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    extra: dict[str, Any] | None = None,
) -> AsyncIterator[str]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.4,
        "max_tokens": 1500,
        "stream": True,
        **(extra or {}),
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="ignore")
                _raise_for_status(provider, resp.status_code, body)
            async for chunk in _iter_sse_json(resp, provider):
                delta = ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                if delta:
                    yield delta
    except httpx.HTTPError as exc:
        raise ProviderError(provider, f"{provider} network error: {exc}") from exc


async def _stream_gemini(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    message: str,
    history: list[ChatMessage],
    system_prompt: str,
) -> AsyncIterator[str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": _build_gemini_contents(message, history),
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 1500},
    }
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    try:
        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="ignore")
                _raise_for_status("gemini", resp.status_code, body)
            async for chunk in _iter_sse_json(resp, "gemini"):
                text = _extract_gemini_text(chunk)
                if text:
                    yield text
    except httpx.HTTPError as exc:
        raise ProviderError("gemini", f"gemini network error: {exc}") from exc


async def stream_chat(
    client: httpx.AsyncClient,
    provider: str,
    message: str,
    history: list[ChatMessage] | None = None,
    system_prompt: str | None = None,
) -> AsyncIterator[str]:
    """Stream chat completion text chunks from the specified upstream provider."""
    model = get_model_name(provider)
    api_key = get_api_key(provider)
    resolved_system_prompt = system_prompt or DEFAULT_CHAT_SYSTEM_PROMPT
    resolved_history = history or []

    if provider == "gemini":
        async for chunk in _stream_gemini(
            client, api_key, model, message, resolved_history, resolved_system_prompt
        ):
            yield chunk
        return

    url, extra = _openai_request_config(provider, model)
    messages = _build_openai_messages(message, resolved_history, resolved_system_prompt)
    async for chunk in _stream_openai(client, provider, url, api_key, model, messages, extra):
        yield chunk


async def extract_structured(client: httpx.AsyncClient, provider: str, text: str) -> ExtractedData:
    """Extract structured (name, amount, date) fields from text using the specified provider."""
    model = get_model_name(provider)
    api_key = get_api_key(provider)

    if provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": EXTRACT_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": 400,
                "responseMimeType": "application/json",
            },
        }
        headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
        try:
            resp = await client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            raise ProviderError("gemini", f"gemini network error: {exc}") from exc
        _raise_for_status("gemini", resp.status_code, resp.text)
        raw = _extract_gemini_text(resp.json())
        return _parse_json_object(raw, "gemini")

    url, extra = _openai_request_config(provider, model)
    messages = [
        {"role": "system", "content": EXTRACT_SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 400,
        **extra,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        resp = await client.post(url, json=payload, headers=headers)
    except httpx.HTTPError as exc:
        raise ProviderError(provider, f"{provider} network error: {exc}") from exc
    _raise_for_status(provider, resp.status_code, resp.text)
    raw = (((resp.json().get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
    return _parse_json_object(raw, provider)


@dataclass
class ProviderHealth:
    """Per-provider failure counter and cooldown-based circuit breaker state."""

    consecutive_failures: int = 0
    cooldown_until: float = 0.0
    last_error: str | None = None
    total_requests: int = 0
    total_failures: int = 0

    def is_tripped(self) -> bool:
        """Return True while the provider circuit breaker is within its cooldown window."""
        return time.monotonic() < self.cooldown_until

    def record_success(self) -> None:
        """Record a successful request and reset consecutive failures and cooldown."""
        self.total_requests += 1
        self.consecutive_failures = 0
        self.cooldown_until = 0.0
        self.last_error = None

    def record_failure(self, error: str, cooldown_seconds: float, threshold: int = 2) -> None:
        """Record a failed request and open the circuit breaker once threshold is reached."""
        self.total_requests += 1
        self.total_failures += 1
        self.consecutive_failures += 1
        self.last_error = error
        if self.consecutive_failures >= threshold:
            self.cooldown_until = time.monotonic() + cooldown_seconds


@dataclass
class FallbackRouter:
    """Routes /chat and /extract across Gemini -> Groq -> NVIDIA with caching and circuit breaker."""

    client: httpx.AsyncClient
    cache: TTLCache
    cooldown_seconds: float = 60.0
    health: dict[str, ProviderHealth] = field(
        default_factory=lambda: {name: ProviderHealth() for name in PROVIDER_ORDER}
    )

    def _ordered_providers(self, requested: str) -> list[str]:
        if requested != "auto":
            return [requested]
        healthy = [provider for provider in PROVIDER_ORDER if not self.health[provider].is_tripped()]
        tripped = [provider for provider in PROVIDER_ORDER if self.health[provider].is_tripped()]
        return healthy + tripped

    def _record_provider_failure(self, provider: str, exc: ProviderError) -> str:
        error_text = str(exc)
        state = self.health[provider]
        was_tripped = state.is_tripped()
        state.record_failure(error_text, self.cooldown_seconds)
        logger.warning("Provider %s failed: %s", provider, error_text)
        if not was_tripped and state.is_tripped():
            logger.warning(
                "Circuit breaker opened for %s for %.1fs", provider, self.cooldown_seconds
            )
        return f"{provider}: {error_text}"

    @staticmethod
    def _chat_key(req: ChatRequest) -> str:
        history = [{"role": item.role, "content": item.content.strip()} for item in req.history]
        return TTLCache.make_key(
            "chat:v1",
            {
                "message": req.message.strip(),
                "history": history,
                "system_prompt": (req.system_prompt or "").strip(),
                "provider": req.provider,
            },
        )

    @staticmethod
    def _extract_key(req: ExtractRequest) -> str:
        return TTLCache.make_key(
            "extract:v1",
            {"text": " ".join(req.text.split()), "provider": req.provider},
        )

    def status_snapshot(self) -> dict[str, Any]:
        """Return provider configuration, circuit breaker state, and cache statistics."""
        providers: dict[str, dict[str, Any]] = {}
        for name in PROVIDER_ORDER:
            state = self.health[name]
            try:
                get_api_key(name)
                configured = True
            except ProviderError:
                configured = False
            providers[name] = {
                "model": get_model_name(name),
                "configured": configured,
                "circuit_open": state.is_tripped(),
                "consecutive_failures": state.consecutive_failures,
                "total_requests": state.total_requests,
                "total_failures": state.total_failures,
                "last_error": state.last_error,
            }
        return {"order": list(PROVIDER_ORDER), "providers": providers, "cache": self.cache.stats()}

    async def extract(self, req: ExtractRequest) -> ExtractResponse:
        """Execute structured extraction with cache lookup and provider fallback."""
        start = time.perf_counter()
        key = self._extract_key(req)
        if req.use_cache:
            cached = await self.cache.get(key)
            if isinstance(cached, dict):
                return ExtractResponse(
                    **cached,
                    cached=True,
                    latency_s=round(time.perf_counter() - start, 3),
                    fallback_chain=[],
                )

        attempts: list[str] = []
        errors: list[str] = []
        for provider in self._ordered_providers(req.provider):
            attempts.append(provider)
            try:
                data = await extract_structured(self.client, provider, req.text)
                model = get_model_name(provider)
                self.health[provider].record_success()
                payload = {
                    "name": data.name,
                    "amount": data.amount,
                    "date": data.date,
                    "provider": provider,
                    "model": model,
                }
                if req.use_cache:
                    await self.cache.set(key, payload)
                return ExtractResponse(
                    **payload,
                    cached=False,
                    latency_s=round(time.perf_counter() - start, 3),
                    fallback_chain=attempts,
                )
            except ProviderError as exc:
                errors.append(self._record_provider_failure(provider, exc))
        raise ProviderError("all", "All providers failed for /extract: " + " | ".join(errors))

    async def chat_once(self, req: ChatRequest) -> ChatResponse:
        """Execute non-streaming chat completion with cache lookup and provider fallback."""
        start = time.perf_counter()
        key = self._chat_key(req)
        if req.use_cache:
            cached = await self.cache.get(key)
            if isinstance(cached, dict):
                return ChatResponse(
                    **cached,
                    cached=True,
                    latency_s=round(time.perf_counter() - start, 3),
                    fallback_chain=[],
                )

        attempts: list[str] = []
        errors: list[str] = []
        for provider in self._ordered_providers(req.provider):
            attempts.append(provider)
            try:
                chunks = [
                    chunk
                    async for chunk in stream_chat(
                        self.client, provider, req.message, req.history, req.system_prompt
                    )
                ]
                reply = "".join(chunks).strip()
                if not reply:
                    raise ProviderError(provider, f"{provider} returned an empty response")
                model = get_model_name(provider)
                self.health[provider].record_success()
                payload = {"reply": reply, "provider": provider, "model": model}
                if req.use_cache:
                    await self.cache.set(key, payload)
                return ChatResponse(
                    **payload,
                    cached=False,
                    latency_s=round(time.perf_counter() - start, 3),
                    fallback_chain=attempts,
                )
            except ProviderError as exc:
                errors.append(self._record_provider_failure(provider, exc))
        raise ProviderError("all", "All providers failed for /chat: " + " | ".join(errors))

    async def chat_stream_events(self, req: ChatRequest) -> AsyncIterator[dict[str, Any]]:
        """Yield SSE event dictionaries (meta, token, done, error) for /chat."""
        start = time.perf_counter()
        key = self._chat_key(req)
        if req.use_cache:
            cached = await self.cache.get(key)
            if isinstance(cached, dict):
                yield {
                    "event": "meta",
                    "data": {
                        "provider": cached["provider"],
                        "model": cached["model"],
                        "cached": True,
                        "fallback_chain": [],
                    },
                }
                words = cached["reply"].split(" ")
                for index, word in enumerate(words):
                    token = word if index == len(words) - 1 else f"{word} "
                    yield {"event": "token", "data": {"token": token}}
                    await asyncio.sleep(0.008)
                yield {
                    "event": "done",
                    "data": {
                        "provider": cached["provider"],
                        "model": cached["model"],
                        "cached": True,
                        "latency_s": round(time.perf_counter() - start, 3),
                        "fallback_chain": [],
                    },
                }
                return

        attempts: list[str] = []
        errors: list[str] = []
        for provider in self._ordered_providers(req.provider):
            attempts.append(provider)
            stream = stream_chat(self.client, provider, req.message, req.history, req.system_prompt)
            try:
                first_chunk = ""
                async for chunk in stream:
                    if chunk:
                        first_chunk = chunk
                        break
                if not first_chunk:
                    raise ProviderError(provider, f"{provider} produced no tokens")

                model = get_model_name(provider)
                yield {
                    "event": "meta",
                    "data": {
                        "provider": provider,
                        "model": model,
                        "cached": False,
                        "fallback_chain": attempts,
                    },
                }
                collected = [first_chunk]
                yield {"event": "token", "data": {"token": first_chunk}}

                async for chunk in stream:
                    if chunk:
                        collected.append(chunk)
                        yield {"event": "token", "data": {"token": chunk}}

                reply = "".join(collected).strip()
                if not reply:
                    raise ProviderError(provider, f"{provider} returned empty response")

                self.health[provider].record_success()
                if req.use_cache:
                    await self.cache.set(key, {"reply": reply, "provider": provider, "model": model})
                yield {
                    "event": "done",
                    "data": {
                        "provider": provider,
                        "model": model,
                        "cached": False,
                        "latency_s": round(time.perf_counter() - start, 3),
                        "fallback_chain": attempts,
                    },
                }
                return
            except ProviderError as exc:
                errors.append(self._record_provider_failure(provider, exc))
            finally:
                aclose = getattr(stream, "aclose", None)
                if aclose is not None:
                    await aclose()

        yield {"event": "error", "data": {"message": "All providers failed: " + " | ".join(errors)}}
