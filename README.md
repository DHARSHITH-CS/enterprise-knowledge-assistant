# Enterprise Knowledge Assistant

An AI-powered knowledge assistant that answers questions from enterprise documents using **Retrieval-Augmented Generation (RAG)** and **Claude claude-opus-4-8**.

---

## Features

- **Document ingestion**: supports PDF, DOCX, TXT, and Markdown files
- **Semantic search**: ChromaDB vector store with `sentence-transformers` embeddings
- **LLM answers with citations**: Claude claude-opus-4-8 answers strictly from retrieved context and cites every source inline
- **Streaming responses**: real-time token streaming in both the Web UI and CLI
- **Two interfaces**: Streamlit web app and a command-line tool
- **Persistent index**: ChromaDB persists on disk — no re-indexing on restart

---

## Architecture

```
Documents (PDF / DOCX / TXT / MD)
        │
        ▼
  ┌─────────────┐
  │  Ingestor   │  – text extraction, overlapping chunking
  └─────┬───────┘
        │ chunks (text + metadata)
        ▼
  ┌─────────────────┐
  │  KnowledgeRetriever │  – sentence-transformer embeddings
  │  (ChromaDB)         │  – cosine similarity retrieval
  └─────┬───────────────┘
        │ top-K chunks
        ▼
  ┌─────────────┐
  │  LLM (llm.py) │  – Claude claude-opus-4-8 with adaptive thinking
  │               │  – structured prompt with context + citations
  └─────┬─────────┘
        │ streamed answer + source list
        ▼
  ┌──────────────────────────────┐
  │  Web UI (Streamlit)          │
  │  or CLI (cli.py)             │
  └──────────────────────────────┘
```

---

## Quick Start

### 1. Prerequisites

- Python 3.11+
- An Anthropic API key

### 2. Install dependencies

```bash
cd D:\EnterpriseKnowledgeAssistant
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate    # macOS/Linux

pip install -r requirements.txt
```

### 3. Configure environment

```bash
copy .env.example .env
# Edit .env and set ANTHROPIC_API_KEY=sk-ant-...
```

### 4. Add your documents

Drop PDF, DOCX, TXT, or MD files into the `documents/` folder.
Three sample documents (HR policy, IT security, Engineering handbook) are included.

---

## Usage

### Web Interface (Streamlit)

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

1. **Upload & index** documents using the sidebar.
2. **Ask questions** in the chat box.
3. Expand **📎 Sources** under each answer to see citations.

### Command-Line Interface

**Index documents:**
```bash
python cli.py index                       # indexes ./documents/
python cli.py index --directory D:\MyDocs
```

**Ask a single question:**
```bash
python cli.py query "How many days of annual leave do employees get?"
python cli.py query "What are the password requirements?" --top-k 3
```

**Interactive chat session:**
```bash
python cli.py chat
```

---

## Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | **Required.** Your Anthropic API key |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Directory for ChromaDB persistence |
| `DOCS_DIR` | `./documents` | Default documents directory for indexing |
| `CHUNK_SIZE` | `800` | Characters per text chunk |
| `CHUNK_OVERLAP` | `100` | Overlap between adjacent chunks |
| `TOP_K_RESULTS` | `5` | Number of context chunks retrieved per query |

---

## Project Structure

```
EnterpriseKnowledgeAssistant/
├── app.py               # Streamlit web interface
├── cli.py               # Command-line interface
├── ingestor.py          # Document ingestion & chunking
├── retriever.py         # ChromaDB vector store & retrieval
├── llm.py               # Claude API integration & prompting
├── requirements.txt
├── .env.example
├── documents/           # Drop your enterprise docs here
│   ├── sample_hr_policy.txt
│   ├── sample_it_security.txt
│   └── sample_engineering_handbook.txt
└── chroma_db/           # Auto-created: persistent vector store
```

---

## Evaluation

To evaluate answer quality, ask questions where the answer is unambiguously present
in the documents, then check:

- **Faithfulness**: Is every claim traceable to a cited excerpt?
- **Relevance**: Are the retrieved chunks actually relevant to the question?
- **Citation accuracy**: Do `[Source: X, Page Y]` references match actual document content?

Example test questions (against the sample documents):
1. "How many days of annual leave does a full-time employee get?"
2. "What happens if an employee's performance rating is below 2 for two years?"
3. "What is the minimum password length required?"
4. "What are the branching strategy rules?"
5. "How quickly must a P1 security incident be reported?"

---

## Limitations

- Text extraction from PDFs with complex layouts (tables, multi-column) may be imperfect.
- Chunk boundaries can split relevant context; increase `CHUNK_SIZE` or `CHUNK_OVERLAP` if answers seem incomplete.
- The assistant only answers from ingested documents — it will not draw on general knowledge.
- Very large documents may require more RAM during initial embedding.
