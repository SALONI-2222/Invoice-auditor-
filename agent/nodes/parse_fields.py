"""Field parsing node (LLM: LLM_MODEL), with a regex fallback.

Reads the English text and turns it into typed fields: header columns, one row
per line item, and a JSONB bag for format-specific extras. The LLM only READS
values; it is told never to calculate. If the model is unreachable, a regex parser is
used and a warning is recorded.
"""
from __future__ import annotations

import logging
from typing import Any

from config.settings import get_settings
from nodes.common import guarded
from database import audit_repo
from services.field_mapper import normalize_extraction
from services.llm import LLMError, complete_json
from services.regex_parser import parse_with_regex
from config.rules import build_messages, get_rules
from state import InvoiceState

log = logging.getLogger(__name__)
MAX_PROMPT_CHARS = 12000


@guarded("parse_fields")
def parse_fields_node(state: InvoiceState) -> dict[str, Any]:
    settings = get_settings()
    text = state.get("translated_text") or state["raw_text"]
    warnings = list(state.get("warnings", []))

    try:
        messages = build_messages("parse_fields", text=text[:MAX_PROMPT_CHARS])
        data = complete_json(settings.reasoning_model, messages, max_tokens=3000)
        parser = "llm"
    except LLMError as exc:
        log.warning("LLM field parsing failed for %s, using regex fallback: %s", state.get("file_name"), exc)
        warnings.append(f"LLM field parsing failed ({exc}); regex fallback used")
        data = parse_with_regex(text)
        parser = "regex"

    header, line_items, extras = normalize_extraction(data, get_rules())
    extras["parser"] = parser
    audit_repo.save_parsed_fields(state["invoice_id"], header, line_items, extras)
    return {"invoice": header, "line_items": line_items, "extras": extras, "warnings": warnings}
