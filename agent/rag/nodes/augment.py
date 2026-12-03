"""Augmentation Agent: re-ranks retrieved chunks and assembles a numbered context.

Re-rank score = 0.7 x vector similarity + 0.3 x keyword overlap with the
question, plus a small boost for report chunks when the question asks "why"
(an invoice is flagged in its report, not in its own text).

The context holds the best `top_k` chunks. top_k starts at RAG_TOP_K (6) and the
rewrite node adds 4 on every retry, so each retry gives the generator MORE
evidence instead of the same chunks again.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

from rag.state import RagState

WHY_WORDS = {"why", "flag", "flagged", "discrepancy", "discrepancies", "reject", "rejected", "review", "mismatch"}
MAX_CONTEXT_CHUNKS = 24  # hard cap so the prompt stays small


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9\-]+", text.lower()) if len(t) > 2}


def rerank(question: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    q_tokens = _tokens(question)
    wants_report = bool(q_tokens & WHY_WORDS)
    seen, ranked = set(), []
    for cand in candidates:
        text = cand.get("chunk_text", "")
        if text in seen:
            continue
        seen.add(text)
        overlap = len(q_tokens & _tokens(text)) / max(len(q_tokens), 1)
        score = 0.7 * cand.get("score", 0.0) + 0.3 * overlap
        if wants_report and cand.get("source_type") == "report":
            score += 0.1
        ranked.append({**cand, "rerank_score": round(score, 4)})
    # Ties are broken by stable keys: Qdrant may return equal scores in any order, and a context that
    # changes order between two identical questions would miss the Redis cache.
    return sorted(ranked, key=lambda c: (-c["rerank_score"], c.get("invoice_no") or "", c.get("source_type") or "",
                                         c.get("chunk_index") or 0, c.get("chunk_text", "")))


def augment_node(state: RagState) -> dict[str, Any]:
    top = rerank(state["question"], state.get("candidates", []))[:min(MAX_CONTEXT_CHUNKS, state["top_k"])]
    blocks, sources = [], []
    for i, chunk in enumerate(top, start=1):
        blocks.append(f"[{i}] ({chunk.get('source_type')}, invoice {chunk.get('invoice_no')})\n{chunk['chunk_text']}")
        sources.append({"ref": i, "invoice_id": chunk.get("invoice_id"), "invoice_no": chunk.get("invoice_no"),
                        "source_type": chunk.get("source_type"), "score": chunk["rerank_score"]})
    # Which chunks were used (order-independent): lets the reflect node spot a retry that found nothing new.
    context_key = hashlib.sha256("\n".join(sorted(c["chunk_text"] for c in top)).encode("utf-8")).hexdigest()[:16]
    return {"context": "\n\n".join(blocks), "sources": sources, "context_key": context_key}
