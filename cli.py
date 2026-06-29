"""CLI interface — index documents and query the knowledge assistant."""

import argparse
import os
import sys

from dotenv import load_dotenv

load_dotenv()

from ingestor import DocumentIngestor
from retriever import KnowledgeRetriever, build_index_from_directory
from llm import answer_question, format_sources

PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
DOCS_DIR = os.getenv("DOCS_DIR", "./documents")
TOP_K = int(os.getenv("TOP_K_RESULTS", "5"))


def cmd_index(args):
    directory = args.directory or DOCS_DIR
    if not os.path.isdir(directory):
        print(f"Directory not found: {directory}")
        sys.exit(1)
    retriever = build_index_from_directory(
        docs_dir=directory,
        persist_dir=PERSIST_DIR,
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "100")),
    )
    print(f"Total chunks in index: {retriever.document_count()}")
    print("Indexed sources:")
    for s in retriever.indexed_sources():
        print(f"  - {s}")


def cmd_query(args):
    retriever = KnowledgeRetriever(persist_dir=PERSIST_DIR)
    if retriever.document_count() == 0:
        print("Knowledge base is empty. Run `python cli.py index` first.")
        sys.exit(1)

    question = " ".join(args.question)
    top_k = args.top_k or TOP_K

    print(f"\nQuery: {question}\n{'─'*60}")
    hits = retriever.retrieve(question, top_k=top_k)

    print("Answer:\n")
    for chunk in answer_question(question, hits, stream=True):
        print(chunk, end="", flush=True)
    print(f"\n\n{'─'*60}\nSources:\n{format_sources(hits)}\n")


def cmd_interactive(args):
    retriever = KnowledgeRetriever(persist_dir=PERSIST_DIR)
    if retriever.document_count() == 0:
        print("Knowledge base is empty. Run `python cli.py index` first.")
        sys.exit(1)

    top_k = args.top_k or TOP_K
    print("Enterprise Knowledge Assistant — interactive mode")
    print("Type 'exit' or Ctrl-C to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            break

        hits = retriever.retrieve(question, top_k=top_k)
        print("\nAssistant: ", end="", flush=True)
        for chunk in answer_question(question, hits, stream=True):
            print(chunk, end="", flush=True)
        print(f"\n\nSources:\n{format_sources(hits)}\n")


def main():
    parser = argparse.ArgumentParser(description="Enterprise Knowledge Assistant CLI")
    sub = parser.add_subparsers(dest="command")

    p_index = sub.add_parser("index", help="Ingest and index documents")
    p_index.add_argument("--directory", "-d", help="Directory to ingest (default: DOCS_DIR)")
    p_index.set_defaults(func=cmd_index)

    p_query = sub.add_parser("query", help="Ask a single question")
    p_query.add_argument("question", nargs="+", help="The question to answer")
    p_query.add_argument("--top-k", "-k", type=int, help="Number of context chunks")
    p_query.set_defaults(func=cmd_query)

    p_chat = sub.add_parser("chat", help="Start interactive chat session")
    p_chat.add_argument("--top-k", "-k", type=int, help="Number of context chunks")
    p_chat.set_defaults(func=cmd_interactive)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(0)
    args.func(args)


if __name__ == "__main__":
    main()
