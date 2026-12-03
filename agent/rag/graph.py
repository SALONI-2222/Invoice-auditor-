"""Question-answering graph.

    START -> router --sql--> sql_answer -> END
                    --rag--> retrieve -> augment -> generate -> reflect --done--> END
                                ^                                  |
                                +------------ rewrite <---retry----+   (max rag_max_retries)

Every LLM call uses LLM_MODEL (Nova Lite on Bedrock, or a local Ollama model) through LiteLLM and is cached
in Redis by prompt hash, and the query embedding is cached too, so asking the
same question again over the same index is answered from Redis, not the model.
"""
from __future__ import annotations

import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph

from rag.nodes.augment import augment_node
from rag.nodes.generate import generate_node
from rag.nodes.reflect import reflect_node, route_after_reflect
from rag.nodes.retrieve import retrieve_node
from rag.nodes.rewrite import rewrite_node
from rag.nodes.router import router_node
from rag.nodes.sql_answer import sql_answer_node
from rag.state import RagState
from database.checkpointer import durability_for


def build_rag_graph(checkpointer=None):
    g = StateGraph(RagState)
    g.add_node("router", router_node)
    g.add_node("sql_answer", sql_answer_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("augment", augment_node)
    g.add_node("generate", generate_node)
    g.add_node("reflect", reflect_node)
    g.add_node("rewrite", rewrite_node)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", lambda s: s["route"], {"sql": "sql_answer", "rag": "retrieve"})
    g.add_edge("sql_answer", END)
    g.add_edge("retrieve", "augment")
    g.add_edge("augment", "generate")
    g.add_edge("generate", "reflect")
    g.add_conditional_edges("reflect", route_after_reflect, {"done": END, "retry": "rewrite"})
    g.add_edge("rewrite", "retrieve")
    return g.compile(checkpointer=checkpointer)  # PostgresSaver in the app: every step is checkpointed


def answer_question(graph, question: str, invoice_id: str | None = None,
                    invoice_no: str | None = None) -> dict[str, Any]:
    thread_id = f"ask-{uuid.uuid4()}"
    state = graph.invoke(
        {"question": question.strip(), "invoice_id": invoice_id, "invoice_no": invoice_no},
        config={"configurable": {"thread_id": thread_id}},
        **durability_for(graph),  # "sync": each step's checkpoint is committed before the next step starts
    )
    return {
        "thread_id": thread_id,
        "answer": state.get("final_answer"),
        "route": state.get("route"),
        "filter": {"invoice_id": state.get("invoice_id"), "vendor": state.get("vendor")},
        "sources": state.get("final_sources", []),
        "score": state.get("final_score"),
        "scores": state.get("scores"),
        "attempts": state.get("attempt", 0),
        "low_confidence": state.get("low_confidence", False),
    }
