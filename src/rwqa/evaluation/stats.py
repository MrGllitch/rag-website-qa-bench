"""Paired significance tests for comparing two candidates on the same questions."""

from __future__ import annotations

from math import comb
from typing import Sequence

import numpy as np


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_resamples: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> dict[str, float]:
    """Bootstrap CI of mean(a - b) over questions (resampled with replacement)."""
    a_arr, b_arr = np.asarray(a, float), np.asarray(b, float)
    if a_arr.shape != b_arr.shape or a_arr.size == 0:
        raise ValueError("a and b must be non-empty and paired")
    diff = a_arr - b_arr
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_resamples, diff.size))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "significant": bool(lo > 0 or hi < 0),
    }


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict[str, float]:
    """Exact (binomial) McNemar test on paired binary outcomes."""
    if len(a_correct) != len(b_correct):
        raise ValueError("paired inputs required")
    n01 = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    n10 = sum(1 for x, y in zip(a_correct, b_correct) if y and not x)
    n = n01 + n10
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    k = min(n01, n10)
    p = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return {"a_only": n01, "b_only": n10, "p_value": float(min(1.0, 2 * p))}


def holm(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Holm–Bonferroni correction for many ablation comparisons."""
    order = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(order)
    out, still = {}, True
    for i, (name, p) in enumerate(order):
        still = still and p <= alpha / (m - i)
        out[name] = still
    return out
