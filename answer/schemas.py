"""Pydantic request and response schemas for POST /answer."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from llm import ProviderChoice


class AnswerMessage(BaseModel):
    """Conversation turn used for follow-up question rewriting."""

    role: Literal["user", "assistant", "system"]
    content: str = Field(..., min_length=1, max_length=12000)


class AnswerRequest(BaseModel):
    """Request payload for POST /answer."""

    question: str = Field(..., min_length=1, max_length=4000)
    history: list[AnswerMessage] = Field(default_factory=list, max_length=30)
    provider: ProviderChoice = "auto"
    use_cache: bool = True


class Citation(BaseModel):
    """Server-verified citation pointing to an exact retrieved source page and quote."""

    source: str
    page: int
    quote: str


class AnswerResponse(BaseModel):
    """Response payload for POST /answer."""

    answer: str
    found: bool
    citations: list[Citation] = Field(default_factory=list)
    rewritten_question: str | None = None
    provider: str | None = None
    cached: bool = False
    latency_s: float = 0.0
    best_score: float = 0.0
    fallback_chain: list[str] = Field(default_factory=list)
