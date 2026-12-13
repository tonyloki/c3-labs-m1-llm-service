"""Tests for M2 document ingestion, classification, quality checks, chunking, and embedding."""

from __future__ import annotations

import json
from pathlib import Path

from ingestion.chunker import chunk_pages
from ingestion.classifier import classify_page
from ingestion.ingest import ingest_directory
from ingestion.parser import ParsedPage, parse_pdf
from ingestion.quality import check_chunk_quality


def test_page_classification_text_table_and_scanned() -> None:
    assert classify_page("word " * 25, []) == "text"
    assert classify_page("too short", []) == "scanned"
    assert classify_page("heading", [[["Col1", "Col2"], ["Val1", "Val2"]]]) == "table"


def test_quality_checks_flag_invalid_titles_and_empty_content() -> None:
    flagged_num, reasons_num = check_chunk_quality("12345", "Valid body text", "text")
    assert flagged_num is True
    assert "numeric_only_title" in reasons_num

    flagged_short, reasons_short = check_chunk_quality("AB", "Valid body text", "text")
    assert flagged_short is True
    assert "title_fewer_than_3_letters" in reasons_short

    flagged_empty, reasons_empty = check_chunk_quality("Valid Title", "", "text")
    assert flagged_empty is True
    assert "empty_content" in reasons_empty

    flagged_tbl, reasons_tbl = check_chunk_quality("Table Title", "no markdown pipes", "table")
    assert flagged_tbl is True
    assert "table_structure_lost" in reasons_tbl


def test_chunking_overlap_and_intact_tables() -> None:
    long_text = " ".join(f"w{i}" for i in range(250))
    table_md = "| Code | Credits |\n| --- | --- |\n" + "\n".join(
        f"| 24CS{i:03d} | 4 |" for i in range(40)
    )
    pages = [
        ParsedPage(document="doc.pdf", page=1, section="1. Intro", page_type="text", text=long_text),
        ParsedPage(
            document="doc.pdf",
            page=2,
            section="2. Courses",
            page_type="table",
            text="",
            tables_markdown=[table_md],
            extraction_method="pdfplumber_table",
        ),
    ]
    chunks = chunk_pages(pages, chunk_words=120, overlap_words=30)
    text_chunks = [c for c in chunks if c.extraction_type == "text"]
    table_chunks = [c for c in chunks if c.extraction_type == "table"]

    assert len(text_chunks) == 3
    assert len(text_chunks[0].content.split()) == 120
    # Verify 30-word overlap between chunk 0 and chunk 1
    assert text_chunks[0].content.split()[-30:] == text_chunks[1].content.split()[:30]
    # Verify table was kept intact as a single chunk
    assert len(table_chunks) == 1
    assert "24CS000" in table_chunks[0].content and "24CS039" in table_chunks[0].content


def test_parse_sample_pdf_preserves_pages_and_types() -> None:
    pdf_path = Path(__file__).resolve().parent.parent / "documents" / "sairam_ai_ds_handbook.pdf"
    pages = parse_pdf(pdf_path)
    assert len(pages) == 15
    assert pages[0].page == 1 and pages[0].page_type == "text"
    assert pages[6].page == 7 and pages[6].page_type == "table"
    assert pages[12].page == 13 and pages[12].page_type == "scanned"


def test_ingest_and_rebuild_on_model_change(tmp_path: Path) -> None:
    docs_dir = Path(__file__).resolve().parent.parent / "documents"
    out_dir = tmp_path / "idx"
    m1 = ingest_directory(docs_dir, output_dir=out_dir, embedding_model="local-hash-384")
    assert m1["chunk_count"] == 15
    assert m1["embedding_model"] == "local-hash-384"

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["embedding_dim"] == 384


def test_ocr_extraction_and_fallback_distinction(monkeypatch, tmp_path: Path) -> None:
    """Verify automated OCR/Vision methods are distinguished from .scans.json and unverified scans."""
    import shutil
    import ingestion.parser as parser_mod

    src_pdf = Path(__file__).resolve().parent.parent / "documents" / "sairam_ai_ds_handbook.pdf"
    tmp_pdf = tmp_path / "sample.pdf"
    shutil.copy2(src_pdf, tmp_pdf)

    # 1. Simulate Gemini Vision succeeding on scanned pages 13-15
    monkeypatch.setattr(parser_mod, "_ocr_with_gemini_vision", lambda _b: "Scanned Vision Text")
    monkeypatch.setattr(parser_mod, "_ocr_with_pytesseract", lambda _b: None)
    pages_vision = parser_mod.parse_pdf(tmp_pdf)
    assert pages_vision[12].page == 13
    assert pages_vision[12].extraction_method == "gemini_vision"
    assert pages_vision[12].needs_human_review is False

    # 2. Simulate Tesseract OCR succeeding when Vision is unavailable
    monkeypatch.setattr(parser_mod, "_ocr_with_gemini_vision", lambda _b: None)
    monkeypatch.setattr(parser_mod, "_ocr_with_pytesseract", lambda _b: "Tesseract OCR Text")
    pages_tess = parser_mod.parse_pdf(tmp_pdf)
    assert pages_tess[13].page == 14
    assert pages_tess[13].extraction_method == "pytesseract"
    assert pages_tess[13].needs_human_review is False

    # 3. Neither OCR nor Vision nor .scans.json -> flagged scanned_unverified
    monkeypatch.setattr(parser_mod, "_ocr_with_pytesseract", lambda _b: None)
    pages_unverified = parser_mod.parse_pdf(tmp_pdf)
    assert pages_unverified[14].page == 15
    assert pages_unverified[14].extraction_method == "scanned_unverified"
    assert pages_unverified[14].needs_human_review is True


def test_model_change_invalidates_old_vectors(monkeypatch, tmp_path: Path) -> None:
    """Verify changing embedding model invalidates old vectors and re-embeds all chunks."""
    import numpy as np
    import ingestion.ingest as ingest_mod

    docs_dir = Path(__file__).resolve().parent.parent / "documents"
    out_dir = tmp_path / "idx"
    ingest_directory(docs_dir, output_dir=out_dir, embedding_model="local-hash-384")

    # Mock a 2048-dim NVIDIA Nemotron model on rebuild
    monkeypatch.setattr(
        ingest_mod,
        "embed_texts",
        lambda texts, model=None, input_type="passage": (
            np.ones((len(texts), 2048), dtype=np.float32),
            "nvidia/llama-nemotron-embed-1b-v2",
        ),
    )
    m2 = ingest_directory(docs_dir, output_dir=out_dir, embedding_model="nvidia/llama-nemotron-embed-1b-v2")
    assert m2["embedding_model"] == "nvidia/llama-nemotron-embed-1b-v2"
    assert m2["embedding_dim"] == 2048
    assert np.load(out_dir / "vectors.npy").shape == (15, 2048)
