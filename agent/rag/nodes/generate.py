"""Generation Agent: answers from the assembled context through LiteLLM (settings.rag_model: Nova Lite or a local Ollama model)."""
from __future__ import annotations

from typing import Any

from config.settings import get_settings
from rag.state import RagState
from services.llm import complete
from config.rules import build_messages

NOT_FOUND = "I could not find that in the processed invoices."


def no_context_answer(state: RagState) -> str:
    if state.get("unknown_invoice"):
        return f"I could not find invoice {state['unknown_invoice']} among the processed invoices."
    if state.get("invoice_id"):
        return ("That invoice has no indexed text yet, so I cannot answer from its documents. "
                "Rebuild the search index (System page) and ask again.")
    if state.get("vendor"):
        return f"I found no indexed invoices for vendor {state['vendor']}."
    return NOT_FOUND


def generate_node(state: RagState) -> dict[str, Any]:
    if not state.get("context"):
        return {"answer": no_context_answer(state)}  # no LLM call: nothing to ground an answer on
    messages = build_messages("rag_generate", context=state["context"], question=state["question"])
    return {"answer": complete(get_settings().rag_model, messages, max_tokens=700)}
