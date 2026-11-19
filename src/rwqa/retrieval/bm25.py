"""Okapi BM25 (sparse lexical retrieval), self-contained for transparency.

score(D, Q) = sum_q IDF(q) * f(q,D) * (k1 + 1) / (f(q,D) + k1 * (1 - b + b * |D| / avgdl))
IDF(q)      = ln(1 + (N - n(q) + 0.5) / (n(q) + 0.5))      (non-negative variant)
"""

from __future__ import annotations

import math
import re
from collections import Counter

from rwqa.registry import register
from rwqa.types import Chunk, ScoredChunk

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.tfs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        n = len(chunks)
        self.avgdl = (sum(self.lengths) / n) if n else 0.0
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def score(self, query: str) -> list[float]:
        terms = tokenize(query)
        scores = []
        for tf, length in zip(self.tfs, self.lengths):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / self.avgdl) if self.avgdl else self.k1
            for t in terms:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            scores.append(s)
        return scores

    def search(self, query: str, top_k: int) -> list[ScoredChunk]:
        scores = self.score(query)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:top_k]
        return [ScoredChunk(self.chunks[i], scores[i]) for i in order if scores[i] > 0]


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
