"""Answer generation from retrieved chunks."""

from __future__ import annotations

from typing import Any

from rwqa.generation.llm import build_client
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


def format_context(chunks: list[ScoredChunk], max_words: int) -> str:
    parts, used = [], 0
    for i, sc in enumerate(chunks, 1):
        words = sc.chunk.text.split()
        if used + len(words) > max_words:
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
    ) -> None:
        self.client = build_client(client)
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_context_words = max_context_words
        self.system_prompt = system_prompt

    def generate(self, question: str, chunks: list[ScoredChunk], query_time: str | None = None) -> tuple[str, Usage]:
        if not chunks:
            return "I don't know", Usage(self.client.model)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": USER_TEMPLATE.format(
                    question=question,
                    query_time=query_time or "unknown",
                    context=format_context(chunks, self.max_context_words),
                ),
            },
        ]
        resp = self.client.chat(messages, temperature=self.temperature, max_tokens=self.max_output_tokens)
        return resp.text, resp.usage
