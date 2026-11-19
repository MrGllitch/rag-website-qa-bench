"""Baseline chunking: fixed-size windows over whitespace tokens.

"Tokens" here are whitespace-separated words, not model tokens. That keeps the
baseline tokenizer-independent; the ratio to model tokens is reported separately
by the cost model.
"""

from __future__ import annotations

from rwqa.registry import register
from rwqa.types import Chunk, Document


@register("chunking", "fixed")
class FixedChunker:
    def __init__(self, size_tokens: int = 200, overlap_tokens: int = 0) -> None:
        if size_tokens <= 0:
            raise ValueError("size_tokens must be positive")
        if not 0 <= overlap_tokens < size_tokens:
            raise ValueError("overlap_tokens must be in [0, size_tokens)")
        self.size = size_tokens
        self.step = size_tokens - overlap_tokens

    def chunk(self, doc: Document) -> list[Chunk]:
        words = doc.text.split()
        chunks: list[Chunk] = []
        for i, start in enumerate(range(0, max(len(words), 1), self.step)):
            piece = words[start : start + self.size]
            if not piece:
                break
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{i}",
                    doc_id=doc.doc_id,
                    url=doc.url,
                    text=" ".join(piece),
                    meta={"title": doc.title, "start_token": start},
                )
            )
            if start + self.size >= len(words):
                break
        return chunks
