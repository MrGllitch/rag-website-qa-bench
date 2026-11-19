"""Answer, retrieval, latency and cost metrics."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

import numpy as np

from rwqa.evaluation.judge import DEFAULT_WEIGHTS, LABELS, normalize
from rwqa.types import ScoredChunk, Usage

# Gold answers that cannot be located in text by string matching.
_UNMATCHABLE = {"yes", "no", "invalid question", "true", "false"}


def truthfulness(labels: Iterable[str], weights: dict[str, float] | None = None) -> dict[str, Any]:
    weights = weights or DEFAULT_WEIGHTS
    counts = Counter(labels)
    judged = sum(counts[label] for label in LABELS)
    out: dict[str, Any] = {"n": sum(counts.values()), "n_judged": judged, "n_unjudged": counts.get("unjudged", 0)}
    if judged == 0:
        out["truthfulness"] = None
        return out
    out["truthfulness"] = sum(weights[label] * counts[label] for label in LABELS) / judged
    for label in LABELS:
        out[f"rate_{label}"] = counts[label] / judged
    return out


def evidence_rank(hits: list[ScoredChunk], gold: str | None, alts: list[str]) -> int | None:
    """1-based rank of the first chunk containing a gold answer string.

    Returns 0 if no retrieved chunk contains it, None if the answer is not
    string-matchable (yes/no, very short, 'invalid question'): such items are
    excluded from retrieval metrics. This is an approximation of evidence
    coverage because CRAG has no chunk-level relevance labels.
    """
    golds = [normalize(g) for g in [gold, *alts] if g]
    golds = [g for g in golds if g and g not in _UNMATCHABLE and len(g) >= 2]
    if not golds:
        return None
    for rank, sc in enumerate(hits, 1):
        text = normalize(sc.chunk.text)
        if any(g in text for g in golds):
            return rank
    return 0


def retrieval_metrics(ranks: Iterable[int | None], ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict[str, Any]:
    valid = [r for r in ranks if r is not None]
    out: dict[str, Any] = {"n_matchable": len(valid)}
    if not valid:
        return out
    for k in ks:
        out[f"recall@{k}"] = sum(1 for r in valid if 0 < r <= k) / len(valid)
    out["mrr"] = sum(1 / r for r in valid if r > 0) / len(valid)
    return out


def latency_stats(values_s: Iterable[float]) -> dict[str, float]:
    arr = np.asarray(list(values_s), dtype=float)
    if arr.size == 0:
        return {}
    return {
        "p50_s": float(np.percentile(arr, 50)),
        "p95_s": float(np.percentile(arr, 95)),
        "mean_s": float(arr.mean()),
        "max_s": float(arr.max()),
    }


def usage_cost(usage: Usage, prices: dict[str, dict[str, float]]) -> float | None:
    """Cost of one usage record. ``prices[model] = {"input_per_mtok": .., "output_per_mtok": ..}``."""
    if usage.calls == 0 and usage.input_tokens == 0:
        return 0.0
    p = prices.get(usage.model)
    if p is None:
        return None
    return (usage.input_tokens * p["input_per_mtok"] + usage.output_tokens * p["output_per_mtok"]) / 1_000_000
