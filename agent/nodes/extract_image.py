"""Extractor node for scanned images (PNG/JPG/TIFF) using Tesseract OCR (no LLM)."""
from __future__ import annotations

from typing import Any

from nodes.common import guarded
from database import audit_repo
from services.ocr import ocr_image
from state import InvoiceState


@guarded("extract_image")
def extract_image_node(state: InvoiceState) -> dict[str, Any]:
    text = ocr_image(state["file_path"])
    if not text.strip():
        raise ValueError("OCR found no text in the image")
    audit_repo.save_extraction(state["invoice_id"], "tesseract", text)
    return {"raw_text": text, "extraction_method": "tesseract"}
