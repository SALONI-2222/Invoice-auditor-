"""Retrieval Agent: embeds the query (Titan, cached in Redis) and searches Qdrant.

Filtered to one invoice or one vendor when the router found one. A filtered
search that finds nothing returns NOTHING; it never widens to other invoices,
because an answer about the wrong invoice is worse than no answer.
"""
from __future__ import annotations

from typing import Any

from rag.state import RagState
from services import vector_store
from services.embeddings import embed_texts


def retrieve_node(state: RagState) -> dict[str, Any]:
    if state.get("unknown_invoice"):
        return {"candidates": []}  # the named invoice does not exist; nothing to search
    vector = embed_texts([state["query"]])[0]
    limit = state["top_k"] * 2  # fetch extra; the augment node re-ranks and keeps the best
    candidates = vector_store.search(vector, limit=limit, invoice_id=state.get("invoice_id"),
                                     vendor=state.get("vendor"))
    return {"candidates": candidates}
