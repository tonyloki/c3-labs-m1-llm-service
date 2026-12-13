"""Dense vector similarity retrieval over persisted numpy embeddings."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ingestion.embedder import embed_texts, embed_texts_with_fallback

logger = logging.getLogger("llm_service")

DEFAULT_INDEX_DIR = Path(__file__).resolve().parent.parent / "data" / "index"


class VectorIndex:
    """Loads persisted chunks, vectors, and manifest metadata for similarity search."""

    def __init__(self, index_dir: Path = DEFAULT_INDEX_DIR) -> None:
        self.index_dir = index_dir
        self.chunks: list[dict[str, Any]] = []
        self.vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.manifest: dict[str, Any] = {}
        self.reload()

    def reload(self) -> None:
        """Load chunks.json, vectors.npy, and manifest.json from disk."""
        chunks_path = self.index_dir / "chunks.json"
        vectors_path = self.index_dir / "vectors.npy"
        manifest_path = self.index_dir / "manifest.json"
        if not (chunks_path.exists() and vectors_path.exists() and manifest_path.exists()):
            self.chunks = []
            self.vectors = np.zeros((0, 0), dtype=np.float32)
            self.manifest = {}
            return
        self.chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.vectors = np.load(vectors_path)
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    @property
    def dataset_version(self) -> str:
        return str(self.manifest.get("dataset_version", "empty"))

    @property
    def embedding_model(self) -> str:
        return str(self.manifest.get("embedding_model", ""))

    def is_ready(self) -> bool:
        return bool(self.chunks) and self.vectors.ndim == 2 and len(self.chunks) == self.vectors.shape[0]

    def sync_embedding_model(self, target_model: str, allow_fallback: bool = False) -> bool:
        """Re-embed persisted chunks if target_model differs from manifest.embedding_model."""
        target = (target_model or "").strip()
        if not target or not self.chunks or target == self.embedding_model:
            return False
        texts = [str(ch.get("content", "")) for ch in self.chunks]
        if allow_fallback:
            vecs, used_model = embed_texts_with_fallback(
                texts, preferred_model=target, input_type="passage"
            )
        else:
            vecs, used_model = embed_texts(texts, model=target, input_type="passage")
        h = hashlib.sha256(used_model.encode("utf-8"))
        for ch in self.chunks:
            h.update(f"{ch.get('chunk_id', '')}:{ch.get('content', '')}".encode("utf-8"))
        new_manifest = {
            **self.manifest,
            "embedding_model": used_model,
            "embedding_dim": int(vecs.shape[1]) if vecs.ndim == 2 and vecs.size else 0,
            "dataset_version": h.hexdigest()[:16],
            "chunk_count": len(self.chunks),
            "indexed_at": datetime.now(timezone.utc).isoformat(),
        }
        np.save(self.index_dir / "vectors.npy", vecs)
        (self.index_dir / "manifest.json").write_text(
            json.dumps(new_manifest, indent=2), encoding="utf-8"
        )
        self.vectors = vecs
        self.manifest = new_manifest
        logger.info("Re-embedded %d chunks with model %s", len(self.chunks), used_model)
        return True

    def search(
        self,
        query: str,
        top_k: int = 20,
        enforce_env_match: bool = True,
    ) -> list[tuple[dict[str, Any], float, int]]:
        """Embed query with the index's exact embedding model and return top-k cosine hits."""
        if not self.is_ready():
            return []

        expected_dim = self.manifest.get("embedding_dim")
        if expected_dim is not None and int(expected_dim) != self.vectors.shape[1]:
            raise RuntimeError(
                f"Index dimension mismatch: manifest={expected_dim}, vectors={self.vectors.shape[1]}"
            )

        if enforce_env_match:
            env_model = (os.getenv("EMBEDDING_MODEL") or "").strip()
            if env_model and env_model != self.embedding_model:
                raise RuntimeError(
                    f"Configured EMBEDDING_MODEL '{env_model}' does not match indexed manifest model "
                    f"'{self.embedding_model}'. Rebuild index with: python -m ingestion.ingest --rebuild"
                )

        q_vecs, used_model = embed_texts([query], model=self.embedding_model, input_type="query")
        if used_model != self.embedding_model or q_vecs.shape[1] != self.vectors.shape[1]:
            raise RuntimeError(
                f"Embedding model/dimension mismatch: index={self.embedding_model} ({self.vectors.shape[1]}), "
                f"query={used_model} ({q_vecs.shape[1]})"
            )
        scores = self.vectors @ q_vecs[0]
        ranked_indices = np.argsort(-scores)[:top_k]
        return [
            (self.chunks[int(idx)], float(scores[int(idx)]), rank)
            for rank, idx in enumerate(ranked_indices, start=1)
        ]
