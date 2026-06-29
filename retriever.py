"""Vector indexing and RAG retrieval using ChromaDB + sentence-transformers."""

import os
import uuid
from typing import Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from ingestor import DocumentChunk, DocumentIngestor


COLLECTION_NAME = "enterprise_knowledge"


class KnowledgeRetriever:
    def __init__(
        self,
        persist_dir: str = "./chroma_db",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"[retriever] Loading embedding model '{embedding_model}'...")
        self.embedder = SentenceTransformer(embedding_model)
        print("[retriever] Embedding model ready.")

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return self.embedder.encode(texts, show_progress_bar=False).tolist()

    def index_chunks(self, chunks: list[DocumentChunk], batch_size: int = 64) -> int:
        """Add document chunks to the vector store. Returns count added."""
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        metadatas = [c.to_dict() for c in chunks]
        ids = [str(uuid.uuid4()) for _ in chunks]

        for i in range(0, len(chunks), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_meta = metadatas[i : i + batch_size]
            batch_ids = ids[i : i + batch_size]
            embeddings = self._embed(batch_texts)
            self.collection.add(
                ids=batch_ids,
                embeddings=embeddings,
                documents=batch_texts,
                metadatas=batch_meta,
            )
        return len(chunks)

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """Return top-k most relevant chunks for a query."""
        count = self.collection.count()
        if count == 0:
            return []

        query_embedding = self._embed([query])[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append(
                {
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "page": meta.get("page", 0),
                    "chunk_index": meta.get("chunk_index", 0),
                    "score": round(1 - dist, 4),  # cosine similarity
                }
            )
        return hits

    def document_count(self) -> int:
        return self.collection.count()

    def indexed_sources(self) -> list[str]:
        """Return unique source file names already indexed."""
        if self.collection.count() == 0:
            return []
        results = self.collection.get(include=["metadatas"])
        sources = {m.get("source", "") for m in results["metadatas"]}
        return sorted(sources - {""})

    def clear_index(self):
        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )


def build_index_from_directory(
    docs_dir: str,
    persist_dir: str = "./chroma_db",
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> KnowledgeRetriever:
    """Convenience function: ingest a folder and index everything."""
    retriever = KnowledgeRetriever(persist_dir=persist_dir)

    already_indexed = set(retriever.indexed_sources())
    ingestor = DocumentIngestor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    new_chunks: list[DocumentChunk] = []
    for chunk in ingestor.ingest_directory(docs_dir):
        if chunk.source not in already_indexed:
            new_chunks.append(chunk)

    if new_chunks:
        total = retriever.index_chunks(new_chunks)
        print(f"[retriever] Indexed {total} new chunks from {docs_dir}.")
    else:
        print("[retriever] No new documents to index.")

    return retriever
