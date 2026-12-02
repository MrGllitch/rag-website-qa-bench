"""BM25 retriever: owns a BM25Index (built offline, see offline/indexing/bm25.py) and searches it."""

from __future__ import annotations

from rwqa.offline.indexing.bm25 import BM25Index
from rwqa.registry import register
from rwqa.types import Chunk, ScoredChunk


@register("retrieval", "bm25")
class BM25Retriever:
    def __init__(self, top_k: int = 5, k1: float = 1.5, b: float = 0.75) -> None:
        self.top_k = top_k
        self.k1 = k1
        self.b = b
        self._index: BM25Index | None = None

    def index(self, chunks: list[Chunk]) -> None:
        self._index = BM25Index(chunks, k1=self.k1, b=self.b)

    def search(self, query: str, top_k: int | None = None) -> list[ScoredChunk]:
        if self._index is None:
            raise RuntimeError("call index() before search()")
        return self._index.search(query, top_k or self.top_k)
