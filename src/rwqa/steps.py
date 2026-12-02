"""The pipeline, step by step. This file is the single place that defines the order.

Every step has ONE name, and that name is used everywhere:

    folder      src/rwqa/<phase>/<name>/          e.g. src/rwqa/offline/chunking/
    YAML key    <name>:                           e.g. chunking: {method: fixed}
    timing key  timings_s["<name>"]               in results/<run>/records.jsonl
    usage key   usage["<name>"]                   tokens of the step, if it calls a model

Phases:
    offline   index the pages (A1-A6). Timed as ``offline_total``.
    online    answer one question (B1-B9). Timed as ``online_total``.

A step runs only if its component is configured in the YAML (``method: none`` or a
missing key = skipped). Steps marked ``required`` must be configured.

`classification` (B1) runs first, before the offline phase. If it decides that no
retrieval is needed, the offline phase and every step marked ``needs_retrieval`` are
skipped and the generator answers closed-book (from the model's own knowledge).
On CRAG the pages are indexed per question, so this skip really saves time and money;
in production the index is built ahead of time and only the online skip matters.

Adding a step = a folder with a component class + one ``Step(...)`` line in ``STEPS``
+ a small adapter function here that says how the component is called.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from rwqa.types import Chunk, Document, Page, Question, ScoredChunk, Usage

Phase = Literal["offline", "online"]


@dataclass
class State:
    """What flows through the steps for one question."""

    question: Question
    query: str
    pages: list[Page]
    docs: list[Document] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    chunk_vectors: Any = None  # set by `embedding`, read by `indexing`
    query_vector: Any = None  # set by `query_embedding`, read by `retrieval`
    hits: list[ScoredChunk] = field(default_factory=list)
    context: list[ScoredChunk] | None = None  # set by context_assembly / compression
    answer: str | None = None
    skip_retrieval: bool = False  # set by `classification`
    usage: dict[str, Usage] = field(default_factory=dict)


# An adapter calls the component and returns its Usage (or None if it called no model).
Run = Callable[[Any, State], "Usage | None"]


@dataclass(frozen=True)
class Step:
    name: str
    phase: Phase
    run: Run
    component: str | None = None  # YAML key of the component, if different from `name`
    required: bool = False
    needs_retrieval: bool = False  # skipped when `classification` says "no retrieval"
    runs_first: bool = False  # runs before the offline phase (only `classification`)

    @property
    def key(self) -> str:
        return self.component or self.name


# --- adapters: how each component is called ------------------------------------------------


def _source(c: Any, s: State) -> None:  # fetch(question) -> list[Page]
    s.pages = c.fetch(s.question)


def _extraction(c: Any, s: State) -> None:  # extract(page, doc_id) -> Document
    s.docs = [c.extract(p, f"{s.question.qid}:{i}") for i, p in enumerate(s.pages)]


def _metadata(c: Any, s: State) -> None:  # enrich(doc) -> Document
    s.docs = [c.enrich(d) for d in s.docs]


def _chunking(c: Any, s: State) -> None:  # chunk(doc) -> list[Chunk]
    s.chunks = [ch for d in s.docs for ch in c.chunk(d)]


def _embedding(c: Any, s: State) -> Usage | None:  # embed_chunks(chunks) -> (vectors, Usage | None)
    s.chunk_vectors, usage = c.embed_chunks(s.chunks)
    return usage


def _indexing(c: Any, s: State) -> None:  # the retriever builds its index
    if s.chunk_vectors is None:
        c.index(s.chunks)
    else:
        c.index(s.chunks, vectors=s.chunk_vectors)


def _classification(c: Any, s: State) -> Usage | None:  # classify(query) -> (needs_retrieval, Usage | None)
    needs_retrieval, usage = c.classify(s.query)
    s.skip_retrieval = not needs_retrieval
    return usage


def _query_transform(c: Any, s: State) -> Usage | None:  # transform(query) -> (query, Usage | None)
    s.query, usage = c.transform(s.query)
    return usage


def _query_embedding(c: Any, s: State) -> Usage | None:  # embed_query(query) -> (vector, Usage | None)
    s.query_vector, usage = c.embed_query(s.query)
    return usage


def _retrieval(c: Any, s: State) -> None:  # search(query[, vector=]) -> list[ScoredChunk]
    s.hits = c.search(s.query) if s.query_vector is None else c.search(s.query, vector=s.query_vector)


def _reranking(c: Any, s: State) -> Usage | None:  # rerank(query, hits) -> (hits, Usage | None)
    s.hits, usage = c.rerank(s.query, s.hits)
    return usage


def _context_assembly(c: Any, s: State) -> None:  # assemble(query, hits) -> list[ScoredChunk]
    s.context = c.assemble(s.query, s.hits)


def _compression(c: Any, s: State) -> Usage | None:  # compress(query, chunks) -> (chunks, Usage | None)
    s.context, usage = c.compress(s.query, _final_context(s))
    return usage


def _generation(c: Any, s: State) -> Usage | None:
    # generate(question, chunks, query_time, closed_book=, context_is_final=) -> (answer, Usage)
    s.answer, usage = c.generate(
        s.question.query,
        _final_context(s),
        s.question.query_time,
        closed_book=s.skip_retrieval,  # B1 said "no retrieval": answer from the model's own knowledge
        context_is_final=s.context is not None,  # B6/B7 already chose the context: do not cut it again
    )
    return usage


def _answer_check(c: Any, s: State) -> Usage | None:  # check(question, answer, chunks) -> (answer, Usage | None)
    s.answer, usage = c.check(s.question.query, s.answer, _final_context(s))
    return usage


def _final_context(s: State) -> list[ScoredChunk]:
    return s.hits if s.context is None else s.context


# --- THE ORDER -----------------------------------------------------------------------------

STEPS: tuple[Step, ...] = (
    # A - offline: index the pages
    Step("source", "offline", _source),  # A1  (CRAG supplies the pages, so it is skipped there)
    Step("extraction", "offline", _extraction, required=True),  # A2
    Step("metadata", "offline", _metadata),  # A3
    Step("chunking", "offline", _chunking, required=True),  # A4
    Step("embedding", "offline", _embedding),  # A5  (same component is used by query_embedding)
    Step("indexing", "offline", _indexing, component="retrieval", required=True),  # A6
    # B - online: answer one question
    Step("classification", "online", _classification, runs_first=True),  # B1  (runs before phase A)
    Step("query_transform", "online", _query_transform, needs_retrieval=True),  # B2
    Step("query_embedding", "online", _query_embedding, component="embedding", needs_retrieval=True),  # B3
    Step("retrieval", "online", _retrieval, required=True, needs_retrieval=True),  # B4
    Step("reranking", "online", _reranking, needs_retrieval=True),  # B5
    Step("context_assembly", "online", _context_assembly, needs_retrieval=True),  # B6
    Step("compression", "online", _compression, needs_retrieval=True),  # B7
    Step("generation", "online", _generation, required=True),  # B8
    Step("answer_check", "online", _answer_check),  # B9
)

OFFLINE_NAMES = tuple(s.name for s in STEPS if s.phase == "offline")
ONLINE_NAMES = tuple(s.name for s in STEPS if s.phase == "online")
COMPONENT_KEYS = tuple(dict.fromkeys(s.key for s in STEPS))  # YAML keys, in pipeline order
REQUIRED_KEYS = tuple(dict.fromkeys(s.key for s in STEPS if s.required))
