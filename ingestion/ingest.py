"""CLI entrypoint to ingest PDFs, chunk, embed, and persist the versioned index."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ingestion.chunker import DocumentChunk, chunk_pages
from ingestion.embedder import embed_texts, get_embedding_model
from ingestion.parser import parse_pdf

DEFAULT_INDEX_DIR = Path(__file__).resolve().parent.parent / "data" / "index"


def _compute_dataset_version(chunks: list[DocumentChunk], embedding_model: str) -> str:
    h = hashlib.sha256(embedding_model.encode("utf-8"))
    for ch in chunks:
        h.update(f"{ch.chunk_id}:{ch.content}".encode("utf-8"))
    return h.hexdigest()[:16]


def ingest_directory(
    input_dir: Path,
    output_dir: Path = DEFAULT_INDEX_DIR,
    embedding_model: str | None = None,
    rebuild: bool = False,
) -> dict:
    """Discover PDFs, parse, classify, quality-check, chunk, embed, and save index artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    chunks_path = output_dir / "chunks.json"
    vectors_path = output_dir / "vectors.npy"

    target_model = embedding_model or get_embedding_model()
    if manifest_path.exists() and not rebuild:
        try:
            old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if old_manifest.get("embedding_model") != target_model:
                # Model changed: invalidate old vectors and force full re-embed
                vectors_path.unlink(missing_ok=True)
                chunks_path.unlink(missing_ok=True)
                rebuild = True
        except Exception:
            rebuild = True

    pdfs = sorted(input_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {input_dir}")

    all_pages = []
    for pdf_path in pdfs:
        all_pages.extend(parse_pdf(pdf_path))

    chunks = chunk_pages(all_pages)
    texts = [ch.content for ch in chunks]
    vectors, used_model = embed_texts(texts, model=target_model, input_type="passage")

    version = _compute_dataset_version(chunks, used_model)
    manifest = {
        "embedding_model": used_model,
        "embedding_dim": int(vectors.shape[1]) if vectors.ndim == 2 and vectors.size else 0,
        "dataset_version": version,
        "chunk_count": len(chunks),
        "documents": [p.name for p in pdfs],
        "needs_human_review_count": sum(1 for c in chunks if c.needs_human_review),
        "indexed_at": datetime.now(timezone.utc).isoformat(),
    }

    chunks_path.write_text(
        json.dumps([c.to_dict() for c in chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    np.save(vectors_path, vectors)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDF documents into the C3 M2 index.")
    parser.add_argument("--input", type=Path, default=Path("documents"), help="Input directory with PDFs")
    parser.add_argument("--output", type=Path, default=DEFAULT_INDEX_DIR, help="Output index directory")
    parser.add_argument("--model", type=str, default=None, help="Override EMBEDDING_MODEL")
    parser.add_argument("--rebuild", action="store_true", help="Force full rebuild of vectors and chunks")
    args = parser.parse_args()

    summary = ingest_directory(
        input_dir=args.input,
        output_dir=args.output,
        embedding_model=args.model,
        rebuild=args.rebuild,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
