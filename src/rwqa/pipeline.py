"""Builds a candidate pipeline from a config and runs it on one question."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator

import rwqa.components  # noqa: F401  (registers all components)
from rwqa.registry import build
from rwqa.types import Chunk, PipelineResult, Question, Usage


@contextmanager
def _timer(timings: dict[str, float], stage: str) -> Iterator[None]:
    t0 = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = timings.get(stage, 0.0) + time.perf_counter() - t0


class Pipeline:
    """extraction -> chunking -> (query_rewrite) -> retrieval -> (rerank) -> generation.

    Indexing (extraction + chunking + index build) is timed separately from the
    online path so the cost model can split offline and online cost.
    """

    ONLINE_STAGES = ("query_rewrite", "retrieval", "rerank", "generation")

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.extractor = build("extraction", cfg["extraction"])
        self.chunker = build("chunking", cfg["chunking"])
        self.rewriter = build("query_rewrite", cfg.get("query_rewrite"))
        self.retriever = build("retrieval", cfg["retrieval"])
        self.reranker = build("rerank", cfg.get("rerank"))
        self.generator = build("generation", cfg["generation"])

    def index_pages(self, question: Question, timings: dict[str, float]) -> list[Chunk]:
        chunks: list[Chunk] = []
        with _timer(timings, "extraction"):
            docs = [self.extractor.extract(p, f"{question.qid}:{i}") for i, p in enumerate(question.pages)]
        with _timer(timings, "chunking"):
            for d in docs:
                chunks.extend(self.chunker.chunk(d))
        with _timer(timings, "index"):
            self.retriever.index(chunks)
        return chunks

    def run(self, question: Question) -> PipelineResult:
        timings: dict[str, float] = {}
        usage: dict[str, Usage] = {}
        self.index_pages(question, timings)

        query = question.query
        if self.rewriter is not None:
            with _timer(timings, "query_rewrite"):
                query, usage["query_rewrite"] = self.rewriter.rewrite(query)

        with _timer(timings, "retrieval"):
            hits = self.retriever.search(query)

        if self.reranker is not None:
            with _timer(timings, "rerank"):
                hits, rerank_usage = self.reranker.rerank(query, hits)
                if rerank_usage is not None:
                    usage["rerank"] = rerank_usage

        with _timer(timings, "generation"):
            answer, usage["generation"] = self.generator.generate(question.query, hits, question.query_time)

        timings["online_total"] = sum(timings.get(s, 0.0) for s in self.ONLINE_STAGES)
        timings["offline_total"] = sum(timings.get(s, 0.0) for s in ("extraction", "chunking", "index"))
        return PipelineResult(question.qid, answer, hits, timings, usage)
