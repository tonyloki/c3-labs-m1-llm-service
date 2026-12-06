"""Unit tests (mocked providers) and live benchmark/sample runner for C3 Labs M1 LLM Service."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi.testclient import TestClient

import llm
import main as app_main
from llm import ExtractedData, ProviderError, extract_structured, get_model_name, stream_chat

load_dotenv(Path(__file__).resolve().parent / ".env")


# ---------------------------------------------------------------------------
# Unit tests (run with: pytest -v test_app.py)
# ---------------------------------------------------------------------------


def test_extract_fallback_and_cache(monkeypatch: Any) -> None:
    """Verify /extract falls back from Gemini to Groq and serves repeat requests from cache."""
    calls: list[str] = []

    async def fake_extract(client: httpx.AsyncClient, provider: str, text: str) -> ExtractedData:
        calls.append(provider)
        if provider == "gemini":
            raise ProviderError("gemini", "429 rate limited", status_code=429)
        return ExtractedData(name="Rahul", amount="500 rupees", date="3 Dec")

    monkeypatch.setattr(llm, "extract_structured", fake_extract)

    with TestClient(app_main.app) as client:
        first_response = client.post("/extract", json={"text": "Rahul paid 500 rupees on 3 Dec"})
        assert first_response.status_code == 200
        body = first_response.json()
        assert body["name"] == "Rahul"
        assert body["amount"] == "500 rupees"
        assert body["date"] == "3 Dec"
        assert body["provider"] == "groq"
        assert body["cached"] is False
        assert body["fallback_chain"] == ["gemini", "groq"]

        # Identical second request must hit cache with 0 provider calls
        cached_response = client.post("/extract", json={"text": "Rahul paid 500 rupees on 3 Dec"})
        assert cached_response.status_code == 200
        assert cached_response.json()["cached"] is True
        assert calls == ["gemini", "groq"]


def test_chat_stream_fallback_and_cache(monkeypatch: Any) -> None:
    """Verify /chat SSE streaming falls back Gemini -> Groq -> NVIDIA and replays cached responses."""
    calls: list[str] = []

    async def fake_stream(
        client: httpx.AsyncClient,
        provider: str,
        message: str,
        history: Any = None,
        system_prompt: str | None = None,
    ):
        calls.append(provider)
        if provider == "gemini":
            raise ProviderError("gemini", "timeout")
        if provider == "groq":
            raise ProviderError("groq", "503 unavailable", status_code=503)
        for token in ["Hello ", "from ", "NVIDIA!"]:
            yield token

    monkeypatch.setattr(llm, "stream_chat", fake_stream)

    with TestClient(app_main.app) as client:
        with client.stream("POST", "/chat", json={"message": "Say hi"}) as response:
            assert response.status_code == 200
            raw_stream = response.read().decode("utf-8")

        assert '"provider": "nvidia"' in raw_stream
        assert '"token": "Hello "' in raw_stream
        assert '"cached": false' in raw_stream
        assert calls == ["gemini", "groq", "nvidia"]

        with client.stream("POST", "/chat", json={"message": "Say hi"}) as cached_stream:
            assert cached_stream.status_code == 200
            raw_cached = cached_stream.read().decode("utf-8")

        assert '"cached": true' in raw_cached
        assert calls == ["gemini", "groq", "nvidia"]


def test_circuit_breaker_prioritizes_healthy_provider(monkeypatch: Any) -> None:
    """Verify two consecutive Gemini failures open its circuit breaker and route directly to Groq."""
    calls: list[str] = []

    async def fake_extract(client: httpx.AsyncClient, provider: str, text: str) -> ExtractedData:
        calls.append(provider)
        if provider == "gemini":
            raise ProviderError("gemini", "down")
        return ExtractedData(name="Asha", amount="100", date="Today")

    monkeypatch.setattr(llm, "extract_structured", fake_extract)

    with TestClient(app_main.app) as client:
        client.post("/extract", json={"text": "Asha paid 100 Today"})
        client.post("/extract", json={"text": "Asha paid 200 Tomorrow"})
        calls.clear()

        third_response = client.post("/extract", json={"text": "Asha paid 300 Friday"})
        assert third_response.status_code == 200
        assert calls == ["groq"]
        assert client.get("/api/status").json()["providers"]["gemini"]["circuit_open"] is True


def test_ui_and_health_routes() -> None:
    """Verify static UI assets and /health route responses."""
    with TestClient(app_main.app) as client:
        index_response = client.get("/")
        assert index_response.status_code == 200
        assert "C3 LLM" in index_response.text
        assert "API Docs" not in index_response.text
        assert "modeChatBtn" in index_response.text
        assert "modeExtractBtn" in index_response.text
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/health").json()["status"] == "ok"


# ---------------------------------------------------------------------------
# Live benchmark + sample runner (run with: python3 test_app.py --live)
# ---------------------------------------------------------------------------


async def _bench_providers() -> None:
    prompts = [
        "In 1 short sentence, explain why caching helps an LLM server.",
        "What is 17 multiplied by 24? Reply with only the number.",
    ]
    sample_extract = "Rahul paid 500 rupees on 3 Dec"
    timeout = float(os.getenv("PROVIDER_TIMEOUT_SECONDS", "30"))

    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10.0)) as client:
        rows = []
        for provider in ("gemini", "groq", "nvidia"):
            ttfts: list[float] = []
            totals: list[float] = []
            chat_err: str | None = None

            for prompt in prompts:
                start_time = time.perf_counter()
                first_token_time: float | None = None
                chunks: list[str] = []
                try:
                    async for chunk in stream_chat(client, provider, prompt):
                        if chunk.strip() and first_token_time is None:
                            first_token_time = time.perf_counter() - start_time
                        chunks.append(chunk)
                    total_time = time.perf_counter() - start_time
                    if not "".join(chunks).strip():
                        raise RuntimeError("Empty stream")
                    ttfts.append(first_token_time or total_time)
                    totals.append(total_time)
                except Exception as exc:
                    chat_err = str(exc)
                    break

            extract_start = time.perf_counter()
            ext_err: str | None = None
            ext_json: dict[str, Any] | None = None
            try:
                result = await extract_structured(client, provider, sample_extract)
                extract_total = time.perf_counter() - extract_start
                ext_json = result.model_dump()
            except Exception as exc:
                extract_total = time.perf_counter() - extract_start
                ext_err = str(exc)

            rows.append(
                {
                    "provider": provider,
                    "model": get_model_name(provider),
                    "ttft": round(sum(ttfts) / len(ttfts), 2) if ttfts and not chat_err else None,
                    "chat_tot": round(sum(totals) / len(totals), 2) if totals and not chat_err else None,
                    "ext_tot": round(extract_total, 2) if not ext_err else None,
                    "ext_json": ext_json,
                    "err": chat_err or ext_err,
                }
            )

    print("\n=== Provider Latency Benchmark ===")
    print("| Provider | Model | Chat TTFT | Chat Total | Extract Total | Status |")
    print("| :--- | :--- | :---: | :---: | :---: | :--- |")
    for row in rows:
        print(
            f"| {row['provider']} | `{row['model']}` | "
            f"{(str(row['ttft']) + 's') if row['ttft'] else 'ERR'} | "
            f"{(str(row['chat_tot']) + 's') if row['chat_tot'] else 'ERR'} | "
            f"{(str(row['ext_tot']) + 's') if row['ext_tot'] else 'ERR'} | "
            f"{'OK' if not row['err'] else row['err']} |"
        )


def _run_live_samples() -> None:
    print("\n=== Live Sample Endpoint Tests ===")
    with TestClient(app_main.app) as client:
        # Sample 1: /chat (live) vs /chat (cached repeat)
        r1 = client.post(
            "/chat", json={"message": "Give a 1-line summary of what FastAPI is.", "stream": False}
        )
        print("Sample 1 (/chat miss):", json.dumps(r1.json(), ensure_ascii=False))
        r2 = client.post(
            "/chat", json={"message": "Give a 1-line summary of what FastAPI is.", "stream": False}
        )
        print("Sample 2 (/chat hit) :", json.dumps(r2.json(), ensure_ascii=False))

        # Sample 3 & 4: /extract on messy texts + cache hit
        for txt in [
            "Rahul paid 500 rupees on 3 Dec",
            "Invoice settled by Priya Sharma for $1,250.00 on 2026-11-18 via UPI",
            "Rahul paid 500 rupees on 3 Dec",
        ]:
            rx = client.post("/extract", json={"text": txt})
            print(f"Sample /extract ({txt!r}):", json.dumps(rx.json(), ensure_ascii=False))

        # Sample 5: Streaming SSE /chat
        with client.stream(
            "POST", "/chat", json={"message": "Count 1 to 5 separated by commas."}
        ) as rs:
            raw_sse = rs.read().decode("utf-8")
        print("Sample 5 (/chat SSE):", raw_sse.strip().replace("\n", " | ")[:260])


if __name__ == "__main__":
    if "--live" in sys.argv:
        asyncio.run(_bench_providers())
        _run_live_samples()
    else:
        import pytest

        raise SystemExit(pytest.main(["-v", __file__]))
