"""Tests for /answer API, citations, follow-up rewriting, caching, and Lab 1 regression."""

from __future__ import annotations

from typing import Any

import httpx
from fastapi.testclient import TestClient

import llm
import main as app_main
from answer.citations import build_verified_citations


def test_citation_verification_strips_unsupported_pages() -> None:
    supplied = [
        {"document": "handbook.pdf", "page": 7, "content": "24BSMA201 Discrete Structures 4 credits."},
    ]
    cleaned, found, citations = build_verified_citations(
        "It has 4 credits [p.7] and see also [p.99].", supplied
    )
    assert found is True
    assert "[p.7]" in cleaned
    assert "[p.99]" not in cleaned
    assert len(citations) == 1
    assert citations[0].source == "handbook.pdf"
    assert citations[0].page == 7


def test_answer_endpoint_grounded_citation_and_cache(monkeypatch: Any) -> None:
    llm_calls: list[str] = []

    async def fake_stream(
        client: httpx.AsyncClient,
        provider: str,
        message: str,
        history: Any = None,
        system_prompt: str | None = None,
    ):
        llm_calls.append(message)
        yield "24BSMA201 is Discrete Structures with 4 credits [p.7]."

    monkeypatch.setattr(llm, "stream_chat", fake_stream)

    with TestClient(app_main.app) as client:
        r1 = client.post("/answer", json={"question": "How many credits does 24BSMA201 have?"})
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["found"] is True
        assert b1["citations"][0]["page"] == 7
        assert r1.headers["X-Cache"] == "MISS"

        # Repeat request hits cache with 0 additional LLM calls
        r2 = client.post("/answer", json={"question": "How many credits does 24BSMA201 have?"})
        assert r2.status_code == 200
        assert r2.json()["cached"] is True
        assert r2.headers["X-Cache"] == "HIT"
        assert len(llm_calls) == 1


def test_answer_endpoint_unanswerable_skips_llm(monkeypatch: Any) -> None:
    llm_calls: list[str] = []

    async def fake_stream(
        client: httpx.AsyncClient,
        provider: str,
        message: str,
        history: Any = None,
        system_prompt: str | None = None,
    ):
        llm_calls.append(message)
        yield "Should not be called!"

    monkeypatch.setattr(llm, "stream_chat", fake_stream)

    with TestClient(app_main.app) as client:
        resp = client.post(
            "/answer", json={"question": "What is the Wi-Fi password for the campus guest network?"}
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["found"] is False
        assert body["citations"] == []
        assert body["answer"].startswith("I don't know")
        assert llm_calls == []


def test_answer_endpoint_followup_rewriting(monkeypatch: Any) -> None:
    seen_prompts: list[str] = []

    async def fake_stream(
        client: httpx.AsyncClient,
        provider: str,
        message: str,
        history: Any = None,
        system_prompt: str | None = None,
    ):
        seen_prompts.append(message)
        if "Standalone question:" in message:
            yield "How many credits does 24BSMA201 have?"
        else:
            yield "24BSMA201 has 4 credits [p.7]."

    monkeypatch.setattr(llm, "stream_chat", fake_stream)

    with TestClient(app_main.app) as client:
        resp = client.post(
            "/answer",
            json={
                "question": "What about its credits?",
                "history": [
                    {"role": "user", "content": "What is 24BSMA201 about?"},
                    {"role": "assistant", "content": "It is Discrete Structures [p.7]."},
                ],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["found"] is True
        assert body["rewritten_question"] == "How many credits does 24BSMA201 have?"
        assert body["citations"][0]["page"] == 7


def test_answer_validation_and_provider_error_redaction(monkeypatch: Any) -> None:
    async def failing_stream(
        client: httpx.AsyncClient,
        provider: str,
        message: str,
        history: Any = None,
        system_prompt: str | None = None,
    ):
        raise llm.ProviderError(provider, "Auth error AIzaSySecretKey123456789012345", status_code=401)
        yield ""  # pragma: no cover

    monkeypatch.setattr(llm, "stream_chat", failing_stream)

    with TestClient(app_main.app) as client:
        assert client.post("/answer", json={"question": ""}).status_code == 422
        assert (
            client.post(
                "/answer",
                json={"question": "Valid?", "history": [{"role": "invalid", "content": "hi"}]},
            ).status_code
            == 422
        )
        err_resp = client.post(
            "/answer", json={"question": "How many credits does 24BSMA201 have?", "use_cache": False}
        )
        assert err_resp.status_code == 503
        assert "AIzaSySecretKey" not in err_resp.text
        assert "[REDACTED]" in err_resp.text


def test_adversarial_citation_enforcement(monkeypatch: Any) -> None:
    """Verify server-side citation builder prevents fake sources, fake quotes, and unretrieved pages."""

    async def adversarial_stream(
        client: httpx.AsyncClient,
        provider: str,
        message: str,
        history: Any = None,
        system_prompt: str | None = None,
    ):
        # Model tries to cite a non-retrieved page [p.99], a fake document, and a fabricated quote
        yield (
            'According to fake_doc.pdf, "24BSMA201 has 99 credits" [p.7] and [p.99].'
        )

    monkeypatch.setattr(llm, "stream_chat", adversarial_stream)

    with TestClient(app_main.app) as client:
        resp = client.post(
            "/answer",
            json={"question": "How many credits does 24BSMA201 have?", "use_cache": False},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["found"] is True
        assert "[p.99]" not in body["answer"]
        assert "[p.7]" in body["answer"]
        assert len(body["citations"]) == 1
        assert body["citations"][0]["source"] == "sairam_ai_ds_handbook.pdf"
        assert body["citations"][0]["page"] == 7
        assert "Discrete Structures" in body["citations"][0]["quote"]
        assert "99 credits" not in body["citations"][0]["quote"]
