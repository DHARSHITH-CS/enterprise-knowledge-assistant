"""Streamlit UI for the Enterprise Knowledge Assistant."""

import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from ingestor import DocumentIngestor
from retriever import KnowledgeRetriever
from llm import answer_question, format_sources

PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
DOCS_DIR = os.getenv("DOCS_DIR", "./documents")
TOP_K = int(os.getenv("TOP_K_RESULTS", "5"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

os.makedirs(DOCS_DIR, exist_ok=True)


@st.cache_resource(show_spinner="Loading knowledge base...")
def get_retriever() -> KnowledgeRetriever:
    return KnowledgeRetriever(persist_dir=PERSIST_DIR)


def ingest_uploaded_file(file, retriever: KnowledgeRetriever):
    suffix = Path(file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file.read())
        tmp_path = tmp.name

    ingestor = DocumentIngestor(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = ingestor.ingest_file(tmp_path)
    for c in chunks:
        c.source = file.name  # use original filename as source label

    os.unlink(tmp_path)

    if chunks:
        count = retriever.index_chunks(chunks)
        return count
    return 0


# ─── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="🏢",
    layout="wide",
)

st.title("🏢 Enterprise Knowledge Assistant")
st.caption("Ask questions about your enterprise documents — powered by Claude claude-opus-4-8 + RAG")

retriever = get_retriever()

# ─── Sidebar: document management ─────────────────────────────────────────────

with st.sidebar:
    st.header("📁 Knowledge Base")

    doc_count = retriever.document_count()
    sources = retriever.indexed_sources()
    st.metric("Indexed chunks", doc_count)

    if sources:
        with st.expander("Indexed documents", expanded=False):
            for s in sources:
                st.markdown(f"- {s}")

    st.divider()
    st.subheader("Upload Documents")
    uploaded = st.file_uploader(
        "PDF, DOCX, TXT, or MD files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded:
        if st.button("Index uploaded files", type="primary"):
            total = 0
            with st.spinner("Ingesting documents..."):
                for f in uploaded:
                    n = ingest_uploaded_file(f, retriever)
                    total += n
                    st.write(f"✅ {f.name}: {n} chunks")
            st.success(f"Indexed {total} chunks total.")
            st.cache_resource.clear()
            st.rerun()

    st.divider()
    if st.button("🗑️ Clear entire index", type="secondary"):
        retriever.clear_index()
        st.cache_resource.clear()
        st.success("Index cleared.")
        st.rerun()

    st.divider()
    st.caption("Settings")
    top_k = st.slider("Results to retrieve (top-K)", 1, 10, TOP_K)

# ─── Main: chat interface ──────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📎 Sources", expanded=False):
                st.markdown(msg["sources"])

if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if retriever.document_count() == 0:
            answer = (
                "⚠️ The knowledge base is empty. "
                "Please upload and index documents using the sidebar first."
            )
            st.markdown(answer)
            sources_md = ""
        else:
            hits = retriever.retrieve(question, top_k=top_k)
            sources_md = format_sources(hits)

            answer_placeholder = st.empty()
            full_answer = ""
            for chunk in answer_question(question, hits, stream=True):
                full_answer += chunk
                answer_placeholder.markdown(full_answer + "▌")
            answer_placeholder.markdown(full_answer)

            if sources_md:
                with st.expander("📎 Sources", expanded=False):
                    st.markdown(sources_md)

            answer = full_answer

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources_md}
    )
