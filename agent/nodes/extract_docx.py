"""Extractor node for Word documents (no LLM)."""
from __future__ import annotations

from typing import Any

from nodes.common import guarded
from database import audit_repo
from services.docx_extractor import extract_docx
from state import InvoiceState


@guarded("extract_docx")
def extract_docx_node(state: InvoiceState) -> dict[str, Any]:
    text, method = extract_docx(state["file_path"])
    if not text.strip():
        raise ValueError("the DOCX file contains no text")
    audit_repo.save_extraction(state["invoice_id"], method, text)
    return {"raw_text": text, "extraction_method": method}
