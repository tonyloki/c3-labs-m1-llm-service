"""Follow-up question rewriting using conversation history and Lab 1 FallbackRouter."""

from __future__ import annotations

import re

from answer.schemas import AnswerMessage
from llm import ChatRequest, FallbackRouter, ProviderChoice, ProviderError

REWRITE_SYSTEM_PROMPT = (
    "You rewrite a follow-up question into a self-contained standalone question using the conversation history.\n"
    "Rules:\n"
    "1. Preserve the exact entities, course codes, and intent from history.\n"
    "2. Do not invent missing entities.\n"
    "3. Output ONLY the rewritten standalone question on a single line, with no commentary."
)


def _heuristic_rewrite(question: str, history: list[AnswerMessage]) -> str:
    """Fallback rewrite if all LLM providers fail during rewrite."""
    q = question.strip()
    if not history:
        return q
    # Check if follow-up has pronouns/ellipsis and extract last user entity/code
    if re.search(r"\b(it|its|they|their|this|that|those|he|she)\b", q, re.IGNORECASE):
        for msg in reversed(history):
            if msg.role == "user":
                code_match = re.search(r"\b(\d{2}[A-Z]{2,5}\d{3})\b", msg.content, re.IGNORECASE)
                if code_match:
                    return f"{q} (regarding {code_match.group(1)})"
                return f"{msg.content.strip()} — {q}"
    return q


async def rewrite_followup_question(
    router: FallbackRouter,
    question: str,
    history: list[AnswerMessage],
    provider: ProviderChoice = "auto",
) -> str:
    """Rewrite follow-up question into a standalone query when history is non-empty."""
    cleaned = question.strip()
    if not history:
        return cleaned

    history_lines = "\n".join(
        f"{m.role.capitalize()}: {m.content.strip()}" for m in history[-6:]
    )
    prompt = f"Conversation history:\n{history_lines}\n\nFollow-up question: {cleaned}\nStandalone question:"

    try:
        req = ChatRequest(
            message=prompt,
            history=[],
            system_prompt=REWRITE_SYSTEM_PROMPT,
            provider=provider,
            use_cache=False,
            stream=False,
        )
        resp = await router.chat_once(req)
        rewritten = resp.reply.strip().splitlines()[0].strip().strip('"')
        return rewritten or _heuristic_rewrite(cleaned, history)
    except ProviderError:
        return _heuristic_rewrite(cleaned, history)
