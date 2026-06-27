"""RAG Document Q&A — Groq (Llama 3.3 70B) + FastEmbed + ChromaDB | v2.0 upgrade.

Indigo Knowledge theme, ChatGPT-style layout. v2.0 adds multi-format upload
(PDF/DOCX/TXT), a clickable chat-history sidebar, a document manager (chunk
counts + delete), per-source relevance badges, chat export (CSV/JSON), and a
clear-conversation control — all backed by SQLite. Heavy RAG dependencies are
imported lazily so the UI loads and degrades gracefully when they are absent.

Author: Avatar Putra Sigit | GitHub: qurrrrsebastian-prog
"""
import os
import json
from datetime import datetime
from typing import List, Tuple

import pandas as pd
import streamlit as st

import database as db
from security import sanitize_input, generate_session_token, file_hash
from ui_components import (PRIMARY, render_footer, render_header,
                           render_relevance_badge)

st.set_page_config(page_title="RAG Document Q&A", layout="wide", page_icon="📄")

DB_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

db.init_db()


# --------------------------------------------------------------------------- #
# RAG engine (all heavy imports are lazy)
# --------------------------------------------------------------------------- #
def rag_available() -> Tuple[bool, str]:
    """Check whether the RAG dependency stack is importable."""
    try:
        import langchain_groq  # noqa: F401
        import langchain_community  # noqa: F401
        import chromadb  # noqa: F401
        return True, ""
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


@st.cache_resource(show_spinner=False)
def get_embeddings():
    """Return cached local FastEmbed embeddings."""
    from langchain_community.embeddings import FastEmbedEmbeddings
    return FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")


def get_vectorstore():
    """Load (or create) the persistent Chroma vector store."""
    from langchain_community.vectorstores import Chroma
    return Chroma(persist_directory=DB_DIR, embedding_function=get_embeddings())


def get_llm(api_key: str):
    """Return a Groq chat model."""
    from langchain_groq import ChatGroq
    return ChatGroq(model="llama-3.3-70b-versatile", api_key=api_key, temperature=0.2)


def extract_text(name: str, data: bytes) -> str:
    """Extract plain text from a TXT/MD, PDF or DOCX upload."""
    lower = name.lower()
    if lower.endswith((".txt", ".md")):
        return data.decode("utf-8", errors="ignore")
    if lower.endswith(".pdf"):
        import io
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    if lower.endswith(".docx"):
        import io
        from docx import Document as Docx
        d = Docx(io.BytesIO(data))
        return "\n".join(p.text for p in d.paragraphs)
    return data.decode("utf-8", errors="ignore")


def ingest_files(files) -> int:
    """Index uploaded files into Chroma and record metadata. Returns chunks added."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    vectordb = get_vectorstore()
    total = 0
    for f in files:
        data = f.read()
        h = file_hash(data)
        text = extract_text(f.name, data)
        if not text.strip():
            continue
        chunks = splitter.split_documents(
            [Document(page_content=text, metadata={"source": f.name})])
        if db.add_uploaded_doc(f.name, len(data), len(chunks), h):
            vectordb.add_documents(chunks)
            total += len(chunks)
            db.add_log("ingest", f"{f.name} ({len(chunks)} chunks)")
    try:
        vectordb.persist()
    except Exception:  # noqa: BLE001
        pass
    return total


def seed_default_doc() -> None:
    """Index the bundled sample SOP if nothing has been ingested yet."""
    if db.doc_count() > 0:
        return
    path = os.path.join(DATA_DIR, "sample_sop.txt")
    if not os.path.exists(path):
        return
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split_documents(
        [Document(page_content=text, metadata={"source": "SOP_Pembersihan_Kaca"})])
    vectordb = get_vectorstore()
    vectordb.add_documents(chunks)
    try:
        vectordb.persist()
    except Exception:  # noqa: BLE001
        pass
    db.add_uploaded_doc("sample_sop.txt", len(text.encode()), len(chunks),
                        file_hash(text.encode()))


def answer_query(query: str, api_key: str) -> Tuple[str, List[dict]]:
    """Answer a question with RAG; return (answer, sources-with-scores)."""
    vectordb = get_vectorstore()
    try:
        scored = vectordb.similarity_search_with_relevance_scores(query, k=3)
    except Exception:  # noqa: BLE001
        scored = [(d, 0.0) for d in vectordb.similarity_search(query, k=3)]
    context = "\n\n".join(d.page_content for d, _ in scored)
    llm = get_llm(api_key)
    prompt = (
        "You are a helpful assistant. Use the context to answer the question. "
        "If you don't know, say \"I don't have enough information.\"\n\n"
        f"Context: {context}\n\nQuestion: {query}\n\nAnswer:")
    answer = llm.invoke(prompt).content
    sources = [{"source": d.metadata.get("source", "Unknown"),
                "snippet": d.page_content[:200], "score": max(0.0, min(1.0, s))}
               for d, s in scored]
    return answer, sources


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
if "session_id" not in st.session_state:
    st.session_state.session_id = generate_session_token()[:12]
if "messages" not in st.session_state:
    st.session_state.messages = []

available, reason = rag_available()

# --------------------------------------------------------------------------- #
# Sidebar — controls + clickable history (ChatGPT style)
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### 📄 RAG Knowledge")
    api_key = st.text_input("Groq API Key", type="password",
                            value=os.environ.get("GROQ_API_KEY", ""))
    if st.button("🆕 New conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = generate_session_token()[:12]
        st.rerun()
    if st.button("🗑️ Clear all history", use_container_width=True):
        db.clear_conversations()
        st.session_state.messages = []
        db.add_log("clear_history", "all")
        st.rerun()
    st.divider()
    st.markdown("##### 🕑 Chat history")
    history = db.get_conversations(limit=50)
    if history.empty:
        st.caption("No history yet.")
    for _, h in history.iterrows():
        label = (h["question"][:38] + "…") if len(h["question"]) > 38 else h["question"]
        if st.button(f"💬 {label}", key=f"hist_{h['id']}", use_container_width=True):
            st.session_state.messages = [
                {"role": "user", "content": h["question"]},
                {"role": "assistant", "content": h["answer"],
                 "sources": json.loads(h["sources"]) if h["sources"] else []},
            ]
            st.rerun()

# --------------------------------------------------------------------------- #
# Header + tabs
# --------------------------------------------------------------------------- #
render_header("📄 RAG Document Q&A",
              "Chat with your documents · source-grounded answers · v2.0 Indigo Knowledge")
if not available:
    st.warning(f"⚠️ RAG engine dependencies not installed ({reason.split(chr(10))[0]}). "
               "Install requirements.txt to enable indexing & answering. "
               "History, document manager and export remain available.")

tab_chat, tab_docs, tab_export = st.tabs(
    ["💬 Chat", "📁 Document Manager", "📜 History & Export"])

# --------------------------------------------------------------------------- #
# TAB — Chat
# --------------------------------------------------------------------------- #
with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for s in msg.get("sources", []):
                st.markdown(
                    f"{render_relevance_badge(s['score'])} **{s['source']}** — "
                    f"{s['snippet']}…", unsafe_allow_html=True)

    prompt = st.chat_input("Ask a question about your documents…")
    if prompt:
        q = sanitize_input(prompt, 1000)
        st.session_state.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        if not available:
            err = "RAG engine unavailable — install dependencies to ask questions."
            st.session_state.messages.append({"role": "assistant", "content": err})
            with st.chat_message("assistant"):
                st.error(err)
        elif not api_key:
            err = "Please provide a Groq API key in the sidebar."
            st.session_state.messages.append({"role": "assistant", "content": err})
            with st.chat_message("assistant"):
                st.warning(err)
        else:
            with st.chat_message("assistant"):
                with st.spinner("Searching documents…"):
                    try:
                        seed_default_doc()
                        answer, sources = answer_query(q, api_key)
                    except Exception as exc:  # noqa: BLE001
                        answer, sources = f"Error: {exc}", []
                st.markdown(answer)
                for s in sources:
                    st.markdown(
                        f"{render_relevance_badge(s['score'])} **{s['source']}** — "
                        f"{s['snippet']}…", unsafe_allow_html=True)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources})
            top = sources[0]["score"] if sources else 0.0
            db.add_conversation(st.session_state.session_id, q, answer,
                                json.dumps(sources), top)

# --------------------------------------------------------------------------- #
# TAB — Document manager
# --------------------------------------------------------------------------- #
with tab_docs:
    st.subheader("📁 Document Manager")
    uploads = st.file_uploader(
        "Upload PDF / DOCX / TXT (multiple allowed)",
        type=["pdf", "docx", "txt", "md"], accept_multiple_files=True,
        disabled=not available)
    if uploads and st.button("📥 Index documents", type="primary", disabled=not available):
        with st.spinner("Indexing…"):
            added = ingest_files(uploads)
        st.success(f"Indexed {added} chunks from {len(uploads)} file(s).")
        st.rerun()

    st.divider()
    docs = db.get_uploaded_docs()
    if docs.empty:
        st.caption("No documents indexed yet. The bundled sample SOP is indexed on "
                   "your first question.")
    else:
        st.metric("Indexed documents", len(docs))
        st.dataframe(docs[["filename", "upload_time", "doc_size", "chunk_count"]],
                     use_container_width=True, hide_index=True)
        del_id = st.selectbox("Delete document id", [None] + docs["id"].tolist())
        if del_id and st.button("🗑️ Delete document record"):
            db.delete_uploaded_doc(int(del_id))
            db.add_log("delete_doc", f"id={del_id}")
            st.info("Record removed. Re-index to fully rebuild the vector store.")
            st.rerun()

# --------------------------------------------------------------------------- #
# TAB — History & export
# --------------------------------------------------------------------------- #
with tab_export:
    st.subheader("📜 Conversation History")
    hist = db.get_conversations(limit=500)
    if hist.empty:
        st.caption("No conversations recorded yet.")
    else:
        st.dataframe(hist[["timestamp", "question", "answer", "relevance_score"]],
                     use_container_width=True, hide_index=True)
        e1, e2 = st.columns(2)
        e1.download_button("⬇️ Export CSV", hist.to_csv(index=False).encode("utf-8"),
                           file_name="chat_history.csv", mime="text/csv",
                           use_container_width=True)
        e2.download_button(
            "⬇️ Export JSON",
            hist.to_json(orient="records", date_format="iso").encode("utf-8"),
            file_name="chat_history.json", mime="application/json",
            use_container_width=True)

render_footer()
