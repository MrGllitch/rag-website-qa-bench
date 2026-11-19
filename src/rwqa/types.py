"""Core data types shared by all pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Page:
    """A raw web page as delivered by a dataset or a crawler."""

    url: str
    html: str
    title: str = ""
    last_modified: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Document:
    """Text extracted from one page."""

    doc_id: str
    url: str
    text: str
    title: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    url: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


@dataclass
class Question:
    """One evaluation item (CRAG question, case-study query, ...)."""

    qid: str
    query: str
    pages: list[Page]
    answer: str | None = None
    alt_answers: list[str] = field(default_factory=list)
    query_time: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Usage:
    """Token usage of one model call (or a sum of calls)."""

    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        if self.model and other.model and self.model != other.model:
            raise ValueError(f"cannot add usage of different models: {self.model} vs {other.model}")
        return Usage(
            model=self.model or other.model,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            calls=self.calls + other.calls,
        )


@dataclass
class PipelineResult:
    qid: str
    answer: str
    retrieved: list[ScoredChunk]
    timings_s: dict[str, float]
    usage: dict[str, Usage]
    """Usage per stage (e.g. ``{"generation": Usage(...)}``)."""
