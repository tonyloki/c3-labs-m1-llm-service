"""FastAPI route for POST /answer."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response

from answer.schemas import AnswerRequest, AnswerResponse
from llm import ProviderError, sanitize_error_text

router = APIRouter()


@router.post("/answer", response_model=AnswerResponse)
async def answer_endpoint(
    payload: AnswerRequest, request: Request, response: Response
) -> AnswerResponse:
    """Answer a document question using hybrid retrieval, reranking, gating, and citations."""
    service = request.app.state.answer_service
    try:
        result = await service.answer(payload)
    except ProviderError as exc:
        raise HTTPException(status_code=503, detail=sanitize_error_text(str(exc))) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=sanitize_error_text(str(exc))) from exc

    response.headers["X-Cache"] = "BYPASS" if not payload.use_cache else ("HIT" if result.cached else "MISS")
    response.headers["X-Provider"] = result.provider or "none"
    return result
