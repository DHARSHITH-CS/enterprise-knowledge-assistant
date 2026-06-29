"""Document ingestion and processing pipeline."""

import os
import re
from pathlib import Path
from typing import Generator

import PyPDF2
import docx


class DocumentChunk:
    def __init__(self, text: str, source: str, page: int = 0, chunk_index: int = 0):
        self.text = text
        self.source = source
        self.page = page
        self.chunk_index = chunk_index

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "source": self.source,
            "page": self.page,
            "chunk_index": self.chunk_index,
        }


class DocumentIngestor:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _split_text(self, text: str, source: str) -> list[DocumentChunk]:
        """Split text into overlapping chunks."""
        text = re.sub(r"\s+", " ", text).strip()
        chunks = []
        start = 0
        idx = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(DocumentChunk(chunk_text, source, chunk_index=idx))
            start += self.chunk_size - self.chunk_overlap
            idx += 1
        return chunks

    def ingest_pdf(self, path: str) -> list[DocumentChunk]:
        chunks = []
        source = Path(path).name
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                page_chunks = self._split_text(text, source)
                for c in page_chunks:
                    c.page = page_num + 1
                chunks.extend(page_chunks)
        return chunks

    def ingest_docx(self, path: str) -> list[DocumentChunk]:
        source = Path(path).name
        doc = docx.Document(path)
        full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return self._split_text(full_text, source)

    def ingest_txt(self, path: str) -> list[DocumentChunk]:
        source = Path(path).name
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        return self._split_text(text, source)

    def ingest_md(self, path: str) -> list[DocumentChunk]:
        return self.ingest_txt(path)

    def ingest_file(self, path: str) -> list[DocumentChunk]:
        ext = Path(path).suffix.lower()
        if ext == ".pdf":
            return self.ingest_pdf(path)
        elif ext == ".docx":
            return self.ingest_docx(path)
        elif ext in (".txt", ".md", ".rst"):
            return self.ingest_txt(path)
        else:
            print(f"[ingestor] Skipping unsupported file type: {path}")
            return []

    def ingest_directory(self, directory: str) -> Generator[DocumentChunk, None, None]:
        """Yield chunks from all supported files in a directory."""
        for root, _, files in os.walk(directory):
            for fname in files:
                fpath = os.path.join(root, fname)
                chunks = self.ingest_file(fpath)
                for chunk in chunks:
                    yield chunk
