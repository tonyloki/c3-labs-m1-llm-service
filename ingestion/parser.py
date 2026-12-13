"""Unified PDF parser supporting normal text, tables, and scanned pages."""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pdfplumber
import pymupdf

from ingestion.classifier import PageType, classify_page


@dataclass
class ParsedPage:
    """Extracted representation of a single PDF page."""

    document: str
    page: int
    section: str
    page_type: PageType
    text: str
    tables_markdown: list[str] = field(default_factory=list)
    extraction_method: str = "pymupdf"
    needs_human_review: bool = False


def _table_to_markdown(rows: list[list[Any]]) -> str:
    cleaned_rows = [
        [(" ".join(str(cell or "").split())) for cell in row]
        for row in rows
        if any(str(cell or "").strip() for cell in row)
    ]
    if not cleaned_rows:
        return ""
    header = cleaned_rows[0]
    sep = ["---" for _ in header]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in cleaned_rows[1:]:
        padded = row + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(padded[: len(header)]) + " |")
    return "\n".join(lines)


def _extract_section_title(text: str, page_num: int) -> str:
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:120]
    return f"Page {page_num}"


def _ocr_with_gemini_vision(png_bytes: bytes) -> str | None:
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        return None
    model = os.getenv("GEMINI_VISION_MODEL") or os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Transcribe all visible text, headings, circular numbers, and tables from this scanned page "
                            "accurately. Return plain text only."
                        )
                    },
                    {
                        "inlineData": {
                            "mimeType": "image/png",
                            "data": base64.b64encode(png_bytes).decode("ascii"),
                        }
                    },
                ],
            }
        ],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 1500},
    }
    try:
        resp = httpx.post(
            url,
            json=payload,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            timeout=30,
        )
        if resp.status_code >= 400:
            return None
        parts = ((resp.json().get("candidates") or [{}])[0].get("content") or {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        return text or None
    except Exception:
        return None


def _ocr_with_pytesseract(png_bytes: bytes) -> str | None:
    try:
        import io
        from PIL import Image
        import pytesseract

        img = Image.open(io.BytesIO(png_bytes))
        text = pytesseract.image_to_string(img).strip()
        return text or None
    except Exception:
        return None


def _load_sidecar_scans(pdf_path: Path) -> dict[str, str]:
    sidecar = pdf_path.with_suffix(".scans.json")
    if not sidecar.exists():
        return {}
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except Exception:
        return {}


def parse_pdf(pdf_path: Path) -> list[ParsedPage]:
    """Parse a PDF file page-by-page using classification to pick the best extractor."""
    doc_name = pdf_path.name
    sidecar_scans = _load_sidecar_scans(pdf_path)
    parsed_pages: list[ParsedPage] = []

    fitz_doc = pymupdf.open(pdf_path)
    try:
        with pdfplumber.open(pdf_path) as plumber_doc:
            for idx in range(len(fitz_doc)):
                page_num = idx + 1
                fitz_page = fitz_doc[idx]
                plumber_page = plumber_doc.pages[idx]

                raw_text = (fitz_page.get_text("text") or "").strip()
                tables = plumber_page.extract_tables() or []
                page_type = classify_page(raw_text, tables)

                if page_type == "table":
                    md_tables = [t for tbl in tables if (t := _table_to_markdown(tbl))]
                    section = _extract_section_title(raw_text, page_num)
                    parsed_pages.append(
                        ParsedPage(
                            document=doc_name,
                            page=page_num,
                            section=section,
                            page_type="table",
                            text=raw_text,
                            tables_markdown=md_tables,
                            extraction_method="pdfplumber_table",
                        )
                    )
                elif page_type == "scanned":
                    pix = fitz_page.get_pixmap(dpi=200)
                    png_bytes = pix.tobytes("png")
                    ocr_text = _ocr_with_gemini_vision(png_bytes)
                    method = "gemini_vision"
                    needs_review = False

                    if not ocr_text:
                        ocr_text = _ocr_with_pytesseract(png_bytes)
                        method = "pytesseract"
                    if not ocr_text and str(page_num) in sidecar_scans:
                        ocr_text = sidecar_scans[str(page_num)].strip()
                        method = "human_reviewed_scan"
                    if not ocr_text:
                        ocr_text = ""
                        method = "scanned_unverified"
                        needs_review = True

                    section = _extract_section_title(ocr_text, page_num)
                    parsed_pages.append(
                        ParsedPage(
                            document=doc_name,
                            page=page_num,
                            section=section,
                            page_type="scanned",
                            text=ocr_text,
                            extraction_method=method,
                            needs_human_review=needs_review,
                        )
                    )
                else:
                    section = _extract_section_title(raw_text, page_num)
                    parsed_pages.append(
                        ParsedPage(
                            document=doc_name,
                            page=page_num,
                            section=section,
                            page_type="text",
                            text=raw_text,
                            extraction_method="pymupdf",
                        )
                    )
    finally:
        fitz_doc.close()

    return parsed_pages
