"""Extractor node for PDFs (no LLM): text layer via pdfplumber, OCR fallback for scans."""
from __future__ import annotations

from typing import Any

from nodes.common import guarded
from database import audit_repo
from services.pdf_extractor import extract_pdf
from state import InvoiceState


@guarded("extract_pdf")
def extract_pdf_node(state: InvoiceState) -> dict[str, Any]:
    text, method = extract_pdf(state["file_path"])
    if not text.strip():
        raise ValueError("no text could be extracted from the PDF (even with OCR)")
    audit_repo.save_extraction(state["invoice_id"], method, text)  # raw text is stored before anything else
    return {"raw_text": text, "extraction_method": method}
