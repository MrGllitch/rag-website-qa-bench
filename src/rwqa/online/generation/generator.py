"""Answer generation from retrieved chunks."""

from __future__ import annotations

from typing import Any

from rwqa.llm import build_client
from rwqa.registry import register
from rwqa.types import ScoredChunk, Usage

SYSTEM_PROMPT = (
    "You answer questions using only the provided web page excerpts. "
    "Answer briefly and precisely. If the excerpts do not contain the answer, "
    "reply exactly: I don't know"
)

USER_TEMPLATE = """Question: {question}
Query time: {query_time}

Context:
{context}"""

# Used when the classification step (B1) decided that no retrieval is needed.
CLOSED_BOOK_PROMPT = (
    "Answer the question from your own knowledge. Answer briefly and precisely. "
    "If you are not sure, reply exactly: I don't know"
)

CLOSED_BOOK_TEMPLATE = """Question: {question}
Query time: {query_time}"""


def format_context(chunks: list[ScoredChunk], max_words: int | None) -> str:
    """Number the chunks with their URL; cut at ``max_words`` (None = no cut)."""
    parts, used = [], 0
    for i, sc in enumerate(chunks, 1):
        words = sc.chunk.text.split()
        if max_words is not None and used + len(words) > max_words:
            words = words[: max(0, max_words - used)]
        if not words:
            break
        parts.append(f"[{i}] {sc.chunk.url}\n{' '.join(words)}")
        used += len(words)
    return "\n\n".join(parts)


@register("generation", "llm")
class LLMGenerator:
    def __init__(
        self,
        client: dict[str, Any],
        temperature: float = 0.0,
        max_output_tokens: int = 128,
        max_context_words: int = 1500,
        system_prompt: str = SYSTEM_PROMPT,
        closed_book_prompt: str = CLOSED_BOOK_PROMPT,
    ) -> None:
        self.client = build_client(client)
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_context_words = max_context_words
        self.system_prompt = system_prompt
        self.closed_book_prompt = closed_book_prompt

    def generate(
        self,
        question: str,
        chunks: list[ScoredChunk],
        query_time: str | None = None,
        closed_book: bool = False,
        context_is_final: bool = False,
    ) -> tuple[str, Usage]:
        """Answer from ``chunks``; with ``closed_book`` answer without context.

        ``context_is_final``: a context_assembly / compression step already chose the
        context, so it is not cut again at ``max_context_words``.
        """
        if closed_book:
            messages = [
                {"role": "system", "content": self.closed_book_prompt},
                {"role": "user", "content": CLOSED_BOOK_TEMPLATE.format(question=question, query_time=query_time or "unknown")},
            ]
        elif not chunks:
            return "I don't know", Usage(self.client.model)
        else:
            max_words = None if context_is_final else self.max_context_words
            messages = [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": USER_TEMPLATE.format(
                        question=question,
                        query_time=query_time or "unknown",
                        context=format_context(chunks, max_words),
                    ),
                },
            ]
        resp = self.client.chat(messages, temperature=self.temperature, max_tokens=self.max_output_tokens)
        return resp.text, resp.usage
