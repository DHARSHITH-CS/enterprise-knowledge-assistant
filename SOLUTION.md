# Solution Documentation

## 1. Architecture Overview

The system is a classic **Retrieval-Augmented Generation (RAG)** pipeline:

```
Document Store → Ingestion → Chunking → Embedding → Vector DB
                                                         ↓
User Query → Embedding → Similarity Search → Top-K Chunks
                                                         ↓
                               LLM (Claude) + Context → Answer + Citations
```

Three layers map to three source files:

| Layer | File | Responsibility |
|---|---|---|
| Ingestion | `ingestor.py` | Read PDF/DOCX/TXT/MD, extract text, split into overlapping chunks |
| Retrieval | `retriever.py` | Embed chunks & queries, store/query ChromaDB, return ranked hits |
| Generation | `llm.py` | Build structured prompt, call Claude claude-opus-4-8 with streaming, surface citations |

The two UI files (`app.py`, `cli.py`) are thin wrappers that call these three layers.

---

## 2. Technology Choices

### Embedding Model — `sentence-transformers/all-MiniLM-L6-v2`
- 384-dimensional dense embeddings; fast CPU inference
- Strong semantic similarity for English enterprise text
- Runs locally — no additional API cost, no data leaves the machine

### Vector Store — ChromaDB (PersistentClient)
- Embedded Python library, no separate server process to manage
- Cosine-similarity HNSW index; performant up to millions of chunks
- Persists to disk automatically between sessions
- Easy to swap for Pinecone / Weaviate / pgvector without changing `retriever.py`

### LLM — Claude claude-opus-4-8 (Anthropic)
- Best-in-class reasoning for accurate, nuanced answers
- Adaptive thinking (`thinking: {type: "adaptive"}`) for structured multi-source synthesis
- Streaming output for responsive UX; `text_stream` helper keeps code clean
- Context window (1M tokens) far exceeds any realistic RAG context block

### Document Parsing
- **PyPDF2** — lightweight, no binary dependencies (vs pdfminer, pymupdf)
- **python-docx** — official OOXML parser; reliable paragraph extraction
- Plain-text / Markdown handled natively

### UI — Streamlit
- Zero-boilerplate web UI; `st.chat_message` gives a professional chat experience
- `st.cache_resource` keeps the `SentenceTransformer` and ChromaDB client alive across reruns
- File uploader + sidebar gives a self-contained demo in a single file

---

## 3. Design Decisions

### Chunking Strategy (fixed-size + overlap)
Simple fixed-size chunking (800 chars, 100 overlap) was chosen over recursive/semantic
chunking for predictability and speed. The 100-char overlap prevents relevant context
from being lost at chunk boundaries. For production, sentence-aware or paragraph-aware
chunking would improve retrieval precision.

### Source Deduplication in Citations
`format_sources()` in `llm.py` deduplicates by `(source, page)` so that a document
appearing multiple times in the top-K results is cited only once in the source list,
keeping the UI clean while still showing all unique references.

### Incremental Indexing
`build_index_from_directory()` checks `indexed_sources()` before re-ingesting.
Files already in the vector store are skipped, avoiding duplicate embeddings without
requiring a full re-index on each startup.

### No Chat History in LLM Call
Each query is stateless (single-turn). This keeps token usage predictable and avoids
the LLM getting confused by unrelated prior turns. The `st.session_state.messages`
history is display-only. Multi-turn memory could be added by including a summarized
conversation buffer in the system prompt.

---

## 4. Evaluation Approach

**Automated metrics (offline):**
- **Retrieval recall@K** — for a labelled Q&A set, check whether the gold-standard
  chunk appears in the top-K results.
- **Answer faithfulness** — use Claude as a judge: prompt it with `(question, answer,
  retrieved_chunks)` and ask whether every claim in the answer is supported by the chunks.
- **Answer relevance** — cosine similarity between the question embedding and the answer embedding.

**Manual spot-check** (included sample questions in README):
Ask the five sample questions and verify:
1. The correct factual answer is present.
2. All citations match actual document text.
3. No hallucinated information appears.

---

## 5. Limitations & Known Gaps

| Limitation | Impact | Mitigation |
|---|---|---|
| Fixed-size chunking | Context split at arbitrary boundaries | Increase overlap; consider sentence chunking |
| Single-embedding model | English-only; domain mismatch for highly technical text | Fine-tune or swap for a domain-specific model |
| No cross-chunk reasoning | Cannot synthesise info spanning >800 chars | Re-rank with cross-encoder; add map-reduce prompting |
| PDF layout extraction | Tables, columns, headers may extract incorrectly | Add pymupdf or Azure Form Recognizer for complex PDFs |
| Stateless conversation | Follow-up questions lose prior context | Add sliding-window conversation memory |
| No access control | All indexed content visible to all users | Add per-user collection namespacing in ChromaDB |
| Local embeddings only | Slower on first index of large document sets | Batch GPU inference or swap to Voyage AI embeddings API |
