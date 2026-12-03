"""System status and maintenance actions (all performed by the agent)."""
import pandas as pd
import streamlit as st

from ui import agent_client, db

st.title("System")

health = agent_client.health()
st.subheader("Services")
deps = health.get("dependencies", {})
names = ["postgres", "qdrant", "redis", "mock-erp"] + (["ollama"] if "ollama" in deps else [])
cols = st.columns(len(names) + 1)
cols[0].metric("Agent", {"ok": "Online", "degraded": "Degraded"}.get(health.get("status"), "Unreachable"))
for col, name in zip(cols[1:], names):
    col.metric(name, "Up" if deps.get(name) else ("Down" if deps else "Unknown"))
llm = health.get("llm") or {}
if llm:
    where = "local Ollama on the host" if llm.get("provider") == "ollama" else "AWS Bedrock"
    short = lambda m: (m or "?").split("/", 1)[-1]  # "ollama_chat/qwen2.5:7b" -> "qwen2.5:7b"  # noqa: E731
    st.caption(f"Model: `{short(llm.get('model'))}` · embeddings: `{short(llm.get('embedding_model'))}` · {where}")
st.caption("Redis is only a cache: if it is down the system is slower, not broken.")
if "ollama" in deps and not deps["ollama"]:
    st.warning("The agent cannot reach Ollama. Start the Ollama app on your computer, then try again.")

st.subheader("Search index (Qdrant)")
status = db.index_status()
st.write(f"**{status['indexed']}** of **{status['processed']}** processed invoices are indexed for questions.")
st.caption("The index is built from the text and reports stored in PostgreSQL, so it can always be rebuilt "
           "without re-reading any invoice file.")
c1, c2 = st.columns(2)
if c1.button("Rebuild search index from the database", icon=":material/sync:"):
    with st.spinner("Re-chunking and re-embedding stored text…"):
        try:
            result = agent_client.reindex()
            st.success(f"Indexed {result['invoices']} invoices ({result['chunks']} chunks), "
                       f"{result['failed']} failed.")
        except agent_client.AgentError as exc:
            st.error(str(exc))
if c2.button("Resume interrupted runs", icon=":material/play_arrow:",
             help="Finishes any invoice whose processing stopped part-way, from its last saved checkpoint."):
    with st.spinner("Resuming…"):
        try:
            result = agent_client.resume()
            st.success(f"Resumed {result['resumed']} run(s).")
        except agent_client.AgentError as exc:
            st.error(str(exc))

st.subheader("Recent file activity")
events = db.file_events()
if events:
    st.dataframe(pd.DataFrame([{
        "When": e["created_at"], "Event": e["event"], "File": e["file_path"].rsplit("/", 1)[-1],
        "Detail": e["detail"] or "",
    } for e in events]), hide_index=True)
else:
    st.caption("No files detected yet.")
