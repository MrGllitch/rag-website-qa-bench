"""Builds a candidate pipeline from a config and runs it on one question.

The steps and their order are defined in ``rwqa.steps``. This module builds the
components named in the config and runs the steps in that order, timing each one.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator

import rwqa.components  # noqa: F401  (registers all components)
from rwqa.registry import build
from rwqa.steps import COMPONENT_KEYS, OFFLINE_NAMES, ONLINE_NAMES, STEPS, State, Step
from rwqa.types import PipelineResult, Question


@contextmanager
def _timer(timings: dict[str, float], stage: str) -> Iterator[None]:
    t0 = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = timings.get(stage, 0.0) + time.perf_counter() - t0


class Pipeline:
    """offline: A1-A6 index the pages. online: B1-B9 answer the question (see rwqa.steps).

    Order: B1 classification (if configured) -> A1-A6 -> B2-B9.

    Offline and online parts are timed separately so the cost model can split them.
    Steps whose component is not configured are skipped; the baseline configures only
    extraction, chunking, retrieval (BM25) and generation.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        # one component per YAML key; steps that share a key (embedding / query_embedding,
        # indexing / retrieval) share the same object, so they always agree on the model.
        self.components = {key: build(key, cfg.get(key)) for key in COMPONENT_KEYS}
        for step in STEPS:
            if step.required and self.components[step.key] is None:
                raise ValueError(f"candidate '{cfg.get('id')}' needs a '{step.key}' step")

    def _run_steps(self, steps: list[Step], state: State, timings: dict[str, float]) -> None:
        for step in steps:
            component = self.components[step.key]
            if component is None or (state.skip_retrieval and step.needs_retrieval):
                continue
            with _timer(timings, step.name):
                usage = step.run(component, state)
            if usage is not None:
                state.usage[step.name] = usage

    def run(self, question: Question) -> PipelineResult:
        timings: dict[str, float] = {}
        state = State(question=question, query=question.query, pages=list(question.pages))
        self._run_steps([s for s in STEPS if s.runs_first], state, timings)  # B1 classification
        if not state.skip_retrieval:  # nothing to index if the answer comes from the model alone
            self._run_steps([s for s in STEPS if s.phase == "offline"], state, timings)
        self._run_steps([s for s in STEPS if s.phase == "online" and not s.runs_first], state, timings)
        timings["online_total"] = sum(timings.get(n, 0.0) for n in ONLINE_NAMES)
        timings["offline_total"] = sum(timings.get(n, 0.0) for n in OFFLINE_NAMES)
        return PipelineResult(question.qid, state.answer or "", state.hits, timings, state.usage)
