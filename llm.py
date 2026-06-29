"""LLM integration: Claude claude-opus-4-8 with source citation via streaming."""

import os
from typing import Generator

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-opus-4-8"
MAX_TOKENS = 2048

SYSTEM_PROMPT = """You are an Enterprise Knowledge Assistant. You answer questions
strictly based on the provided context excerpts from internal documents.

Guidelines:
- Answer only from the context. If the answer is not in the context, say so clearly.
- Always cite your sources using [Source: <filename>, Page <n>] inline.
- Be concise and factual. Prefer bullet points for multi-part answers.
- If multiple sources confirm a fact, cite all of them.
- Never fabricate information not present in the context."""


def _build_context_block(hits: list[dict]) -> str:
    parts = []
    for i, hit in enumerate(hits, 1):
        page_info = f", Page {hit['page']}" if hit.get("page") else ""
        parts.append(
            f"[Excerpt {i} | Source: {hit['source']}{page_info} | "
            f"Relevance: {hit['score']}]\n{hit['text']}"
        )
    return "\n\n---\n\n".join(parts)


def answer_question(
    question: str,
    hits: list[dict],
    stream: bool = True,
) -> Generator[str, None, None] | str:
    """
    Query Claude with retrieved context and return an answer with citations.
    If stream=True, yields text chunks. Otherwise returns the full answer string.
    """
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    if not hits:
        no_context = (
            "I could not find any relevant information in the knowledge base "
            "to answer your question. Please ensure the relevant documents have "
            "been ingested, or rephrase your query."
        )
        if stream:
            yield no_context
        else:
            return no_context
        return

    context_block = _build_context_block(hits)
    user_message = (
        f"Context from enterprise documents:\n\n{context_block}\n\n"
        f"Question: {question}"
    )

    if stream:
        with client.messages.stream(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            thinking={"type": "adaptive"},
            messages=[{"role": "user", "content": user_message}],
        ) as stream_obj:
            for text in stream_obj.text_stream:
                yield text
    else:
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            thinking={"type": "adaptive"},
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[-1].text


def format_sources(hits: list[dict]) -> str:
    """Format a deduplicated source list for display."""
    seen = set()
    lines = []
    for hit in hits:
        key = (hit["source"], hit.get("page", 0))
        if key not in seen:
            seen.add(key)
            page_info = f" (page {hit['page']})" if hit.get("page") else ""
            lines.append(f"- **{hit['source']}**{page_info}  — relevance: {hit['score']}")
    return "\n".join(lines) if lines else "_No sources_"
