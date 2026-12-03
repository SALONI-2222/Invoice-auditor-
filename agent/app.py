"""FastAPI server for the agent container (long-running process on container port 8000).

Run:  uvicorn app:app --host 0.0.0.0 --port 8000

Startup order: logging -> rules -> dependency gate (+ Ollama models when LLM_PROVIDER=ollama) -> DB pools
-> checkpointer -> workflow + RAG graph -> Qdrant collection (auto re-index for a new embedding model)
-> folder watcher.

Endpoints
  GET  /health                              liveness + dependency status
  POST /process                             process one file already in the incoming folder
  POST /ask                                 natural-language question (SQL or RAG route, LLM_MODEL)
  POST /invoices/{invoice_id}/corrections   auditor corrections (INSERT into human_feedback) + re-validate
  POST /invoices/{invoice_id}/revalidate    re-run validation with existing corrections
  POST /admin/reindex                       rebuild Qdrant from PostgreSQL
  POST /admin/resume                        finish interrupted runs from their last checkpoint
  GET  /invoices/{invoice_id}/checkpoints   every LangGraph checkpoint saved for this invoice
  GET  /checkpoints/{thread_id}             checkpoints of any run (process-, revalidate-, ask- threads)

Both graphs use LangGraph's PostgresSaver (tables in the `langgraph` schema) with durability="sync":
the checkpoint of every step is committed to PostgreSQL before the next step starts.
streamlit-ui calls these at http://agent:8000; it never writes to the database itself.
"""
from __future__ import annotations

import logging
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from config.logging_setup import setup_logging
from config.rules import get_prompts, get_rules
from config.settings import get_settings
from database import audit_repo, connection
from rag.graph import answer_question, build_rag_graph
from schemas.api import AskRequest, CorrectionsRequest, ProcessRequest
from services import dependencies, indexer, vector_store
from services.folder_watcher import FolderWatcher
from database.checkpointer import build_postgres_checkpointer
from workflow import build_graph, checkpoint_history, process_file, resume_unfinished, revalidate

log = logging.getLogger("agent")
STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    try:
        get_rules(), get_prompts()
        dependencies.wait_for_dependencies(settings.startup_dependency_timeout)
        connection.init_pools()
        checkpointer = build_postgres_checkpointer()
        STATE["graph"] = build_graph(checkpointer)
        STATE["rag_graph"] = build_rag_graph(checkpointer)
        if vector_store.ensure_collection() and audit_repo.invoice_ids_for_index():
            # New embedding model (e.g. switched Bedrock <-> Ollama): fill its collection from PostgreSQL.
            log.info("new search index for %s: rebuilding it from PostgreSQL in the background",
                     settings.embedding_model)
            threading.Thread(target=indexer.rebuild_all, name="reindex", daemon=True).start()
    except Exception:
        log.exception("startup failed, exiting")
        sys.exit(1)  # fail clearly instead of serving in a broken state
    if settings.enable_watcher:
        watcher = FolderWatcher(lambda path: process_file(STATE["graph"], path), settings.incoming_dir,
                                settings.poll_interval_seconds, settings.file_settle_seconds,
                                on_start=lambda: resume_unfinished(STATE["graph"]))
        watcher.start()
        STATE["watcher"] = watcher
    log.info("agent ready")
    yield
    if "watcher" in STATE:
        STATE["watcher"].stop()
    connection.close_pools()


app = FastAPI(title="AI Invoice Auditor - agent", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> JSONResponse:
    checks = dependencies.check_all()
    core_ok = checks["postgres"] and checks["qdrant"]  # redis is a cache: degraded, not down
    settings = get_settings()
    return JSONResponse(status_code=200 if core_ok else 503,
                        content={"status": "ok" if core_ok else "degraded", "dependencies": checks,
                                 "llm": {"provider": settings.llm_provider, "model": settings.llm_model,
                                         "embedding_model": settings.embedding_model}})


@app.post("/process")
def process(req: ProcessRequest) -> dict[str, Any]:
    incoming = Path(get_settings().incoming_dir).resolve()
    path = (incoming / req.file_name).resolve()
    if incoming not in path.parents or not path.is_file():
        raise HTTPException(404, "file not found in the incoming folder")
    return process_file(STATE["graph"], str(path))


@app.post("/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    """Answer a question about processed invoices. Returns the answer, its sources, the RAG triad score,
    how many attempts it took, and low_confidence=true if no attempt scored above the threshold."""
    return answer_question(STATE["rag_graph"], req.question, req.invoice_id, req.invoice_no)


@app.post("/invoices/{invoice_id}/corrections")
def add_corrections(invoice_id: UUID, req: CorrectionsRequest) -> dict[str, Any]:
    invoice_id = str(invoice_id)
    saved = []
    try:
        for c in req.corrections:
            saved.append(audit_repo.insert_feedback(invoice_id, c.field_name, c.corrected_value, req.corrected_by,
                                                    c.line_number, c.comment))
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    result: dict[str, Any] = {"saved": len(saved)}
    if req.revalidate:
        result["revalidation"] = revalidate(STATE["graph"], invoice_id)
    return result


@app.post("/invoices/{invoice_id}/revalidate")
def revalidate_invoice(invoice_id: UUID) -> dict[str, Any]:
    invoice_id = str(invoice_id)
    if audit_repo.load_invoice(invoice_id) is None:
        raise HTTPException(404, "invoice not found")
    return revalidate(STATE["graph"], invoice_id)


@app.post("/admin/reindex")
def reindex() -> dict[str, int]:
    return indexer.rebuild_all()


@app.post("/admin/resume")
def resume() -> dict[str, Any]:
    """Finish any interrupted processing / re-validation runs from their last saved checkpoint."""
    results = resume_unfinished(STATE["graph"])
    return {"resumed": len(results), "runs": results}


@app.get("/invoices/{invoice_id}/checkpoints")
def invoice_checkpoints(invoice_id: UUID) -> dict[str, Any]:
    """The processing run and every re-validation of one invoice, step by step, as saved in PostgreSQL."""
    threads = audit_repo.thread_ids_for_invoice(str(invoice_id))
    if not threads:
        raise HTTPException(404, "invoice not found")
    return {"invoice_id": str(invoice_id),
            "threads": {t: checkpoint_history(STATE["graph"], t) for t in threads}}


@app.get("/checkpoints/{thread_id}")
def thread_checkpoints(thread_id: str) -> dict[str, Any]:
    graph = STATE["rag_graph"] if thread_id.startswith("ask-") else STATE["graph"]
    history = checkpoint_history(graph, thread_id)
    if not history:
        raise HTTPException(404, "no checkpoints for this thread")
    return {"thread_id": thread_id, "checkpoints": history}
