"""
Lightweight PDF helpers.

Dependencies (already in requirements.txt):
  pdfplumber  – text extraction per page
  PyMuPDF     – rasterise pages to PNG for vision-based LLM calls
"""

from __future__ import annotations
import base64
import io
from typing import Optional

import pdfplumber
import fitz  # PyMuPDF


# ── Text extraction ──────────────────────────────────────────────────────────

def extract_text_by_page(pdf_path: str) -> dict[int, str]:
    """Return {page_number: text} for all pages (1-indexed)."""
    result: dict[int, str] = {}
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            result[i] = page.extract_text() or ""
    return result


def extract_pages_text(pdf_path: str, page_numbers: list[int]) -> str:
    """Concatenate text from the specified pages (1-indexed)."""
    all_text = extract_text_by_page(pdf_path)
    parts: list[str] = []
    for n in sorted(page_numbers):
        text = all_text.get(n, "").strip()
        if text:
            parts.append(f"[Page {n}]\n{text}")
    return "\n\n".join(parts)


def page_count(pdf_path: str) -> int:
    with pdfplumber.open(pdf_path) as pdf:
        return len(pdf.pages)


# ── Image rasterisation (for vision LLM) ────────────────────────────────────

def page_to_base64_png(pdf_path: str, page_number: int, dpi: int = 150) -> Optional[str]:
    """
    Render a single page to a PNG and return base64-encoded bytes.
    page_number is 1-indexed.
    Returns None if the page index is out of range.
    """
    doc = fitz.open(pdf_path)
    idx = page_number - 1
    if idx < 0 or idx >= len(doc):
        doc.close()
        return None
    page = doc[idx]
    zoom = dpi / 72  # 72 dpi is PyMuPDF default
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    png_bytes = pix.tobytes("png")
    doc.close()
    return base64.b64encode(png_bytes).decode("utf-8")


def pages_to_base64_png_list(pdf_path: str, page_numbers: list[int], dpi: int = 150) -> list[str]:
    """Return list of base64 PNGs for the given pages."""
    results = []
    for n in sorted(page_numbers):
        b64 = page_to_base64_png(pdf_path, n, dpi=dpi)
        if b64:
            results.append(b64)
    return results
