"""Embedding client and local-hash fallback with strict model-version tracking."""

from __future__ import annotations

import hashlib
import os
import re
import time
from typing import Sequence

import httpx
import numpy as np

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"

EMBEDDING_FALLBACK_ORDER: tuple[str, ...] = (
    "gemini-embedding-001",
    "baai/bge-m3",
)

EXPECTED_EMBEDDING_DIMS: dict[str, int] = {
    "gemini-embedding-001": 3072,
    "baai/bge-m3": 1024,
    "local-hash-384": 384,
}


def get_embedding_model() -> str:
    """Return the centrally configured embedding model identifier."""
    return (os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip()


def _local_hash_embed(texts: Sequence[str], dim: int = 384) -> np.ndarray:
    """Deterministic normalized bag-of-ngrams projection for offline/CI execution."""
    vectors = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        tokens = re.findall(r"[a-z0-9\u0B80-\u0BFF]+", text.lower())
        features = list(tokens)
        for i in range(len(tokens) - 1):
            features.append(f"{tokens[i]}_{tokens[i + 1]}")
        for tok in features:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vectors[row_idx, idx] += sign
        norm = float(np.linalg.norm(vectors[row_idx]))
        if norm > 0:
            vectors[row_idx] /= norm
    return vectors


def _embed_nvidia(
    texts: Sequence[str],
    model: str,
    input_type: str,
    batch_size: int = 32,
) -> np.ndarray:
    api_key = (os.getenv("NVIDIA_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Missing NVIDIA_API_KEY for NVIDIA embedding model")
    url = "https://integrate.api.nvidia.com/v1/embeddings"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    all_vecs: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        payload = {
            "input": batch,
            "model": model,
            "input_type": input_type,
            "encoding_format": "float",
            "truncate": "END",
        }
        for attempt in range(3):
            resp = httpx.post(url, json=payload, headers=headers, timeout=30)
            if resp.status_code == 429 and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"NVIDIA embed HTTP {resp.status_code}: {resp.text[:200]}")
            data = sorted(resp.json().get("data", []), key=lambda item: item["index"])
            all_vecs.extend(item["embedding"] for item in data)
            break
    return np.array(all_vecs, dtype=np.float32)


def _embed_gemini(texts: Sequence[str], model: str) -> np.ndarray:
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY for Gemini embedding model")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    all_vecs: list[list[float]] = []
    for start in range(0, len(texts), 50):
        batch = list(texts[start : start + 50])
        payload = {
            "requests": [
                {"model": f"models/{model}", "content": {"parts": [{"text": t}]}}
                for t in batch
            ]
        }
        resp = httpx.post(url, json=payload, headers=headers, timeout=30)
        if resp.status_code >= 400:
            raise RuntimeError(f"Gemini embed HTTP {resp.status_code}: {resp.text[:200]}")
        all_vecs.extend(item["values"] for item in resp.json().get("embeddings", []))
    return np.array(all_vecs, dtype=np.float32)


def embed_texts(
    texts: Sequence[str],
    model: str | None = None,
    input_type: str = "passage",
) -> tuple[np.ndarray, str]:
    """Embed texts using the configured model; returns (L2-normalized vectors, model_used)."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32), model or get_embedding_model()

    selected = model or get_embedding_model()
    if selected == "local-hash-384":
        if os.getenv("RENDER") and os.getenv("ALLOW_OFFLINE_EMBEDDINGS", "").lower() != "true":
            raise RuntimeError(
                "Refusing to use offline test embeddings ('local-hash-384') in Render production "
                "unless ALLOW_OFFLINE_EMBEDDINGS=true is explicitly set."
            )
        vecs = _local_hash_embed(texts)
        return vecs, selected
    if selected.startswith("gemini"):
        vecs = _embed_gemini(texts, selected)
    elif selected.startswith("nvidia/") or selected.startswith("baai/") or selected.startswith("snowflake/"):
        vecs = _embed_nvidia(texts, selected, input_type=input_type)
    else:
        raise ValueError(f"Unsupported embedding model: {selected}")

    expected_dim = EXPECTED_EMBEDDING_DIMS.get(selected)
    if vecs.ndim != 2 or vecs.shape[0] != len(texts) or (expected_dim and vecs.shape[1] != expected_dim):
        raise RuntimeError(
            f"Unexpected embedding shape {vecs.shape} for model '{selected}' "
            f"(expected ({len(texts)}, {expected_dim or 'any'}))"
        )

    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vecs / norms).astype(np.float32), selected


def embed_texts_with_fallback(
    texts: Sequence[str],
    preferred_model: str | None = None,
    input_type: str = "passage",
) -> tuple[np.ndarray, str]:
    """Try preferred_model, then fall back through active NVIDIA/Gemini embedding models on 410/errors."""
    candidates: list[str] = []
    for m in (preferred_model or get_embedding_model(), *EMBEDDING_FALLBACK_ORDER):
        if m and m not in candidates:
            candidates.append(m)

    errors: list[str] = []
    for candidate in candidates:
        try:
            return embed_texts(texts, model=candidate, input_type=input_type)
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")
    raise RuntimeError("All embedding providers failed: " + " | ".join(errors))
