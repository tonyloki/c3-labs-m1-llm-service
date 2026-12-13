# Parser Comparison — Lab 2 Document Ingestion

Evaluated on `documents/sairam_ai_ds_handbook.pdf` (15 pages: 9 normal text pages, 3 vector-table pages, 3 image-only scanned pages).

| Page type | Tool | Extracted output | Problems | Selected tool |
| :--- | :--- | :--- | :--- | :--- |
| **Normal text** (Page 1) | `PyMuPDF` (`pymupdf.get_text("text")`) | `'1. Program Overview & Mission\nSri Sairam Engineering College...'` | Minor glyph replacement for em-dash (`?` in `helv` encoding) | **PyMuPDF** (fast, lightweight) |
| **Normal text** (Page 1) | `pdfplumber` (`page.extract_text()`) | `'1. Program Overview & Mission\nSri Sairam Engineering College...'` | Slower per-page layout analysis than PyMuPDF | — |
| **Table** (Page 7) | `PyMuPDF` (`get_text("text")`) | `'Code\nCourse Title\nCategory\n...\n24BSMA201\nDiscrete Structures\n...'` | Flattens cells line-by-line; loses row/column association | — |
| **Table** (Page 7) | `pdfplumber` (`page.extract_tables()`) | `[['Code', 'Course Title', 'Category', 'Credits', 'CIA / ESE'], ['24BSMA201', 'Discrete Structures', 'BS', '4', '40 / 60'], ...]` | Requires bordered/aligned cells; converts cleanly to Markdown tables | **pdfplumber** |
| **Scanned** (Page 13) | `PyMuPDF` (`get_text("text")`) | `''` (`0` words) | Cannot read rasterized image-only pages without OCR/Vision | — |
| **Scanned** (Page 13) | `Gemini Vision` (`GEMINI_API_KEY`) / `pytesseract` (`tesseract` OCR) | Extracts circular ref, headings, and rules from rendered 200-DPI PNG | Requires `GEMINI_API_KEY` or `tesseract` binary; flags `needs_human_review=True` when unavailable | **Gemini Vision → pytesseract OCR → Human-review fallback** |
