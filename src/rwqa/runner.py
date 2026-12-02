"""Runs one candidate on a set of questions, grades answers and writes results.

Output directory layout (``results/<candidate_id>__<split>__<hash>/``):
  config.json      resolved candidate + eval config
  records.jsonl    one line per question (resumable: finished qids are skipped)
  summary.json     aggregated metrics
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from rwqa.config import config_hash
from rwqa.evaluation.judge import Judge
from rwqa.evaluation.metrics import (
    evidence_rank,
    latency_stats,
    retrieval_metrics,
    truthfulness,
    usage_cost,
)
from rwqa.pipeline import Pipeline
from rwqa.steps import OFFLINE_NAMES, ONLINE_NAMES
from rwqa.types import Question


def run_dir(root: str | Path, cand: dict[str, Any], split: str, eval_cfg: dict[str, Any]) -> Path:
    h = config_hash({"candidate": cand, "split": split, "judge": eval_cfg.get("judge")})
    return Path(root) / f"{cand['id']}__{split}__{h}"


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as fh:
        return {json.loads(line)["qid"] for line in fh if line.strip()}


def _phase_cost(usage: dict[str, Any], names: tuple[str, ...], prices: dict[str, Any]) -> float | None:
    """Cost of the steps in `names` (None if a price is missing)."""
    total = 0.0
    for stage, u in usage.items():
        if stage not in names:
            continue
        c = usage_cost(u, prices)
        if c is None:
            return None
        total += c
    return total


def run_candidate(
    cand: dict[str, Any],
    eval_cfg: dict[str, Any],
    questions: Iterable[Question],
    out_root: str | Path = "results",
    split: str = "validation",
    fresh: bool = False,
) -> Path:
    out = run_dir(out_root, cand, split, eval_cfg)
    if fresh:  # never touch earlier results: write into a new timestamped directory
        out = out.with_name(f"{out.name}__{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(
        json.dumps({"candidate": cand, "eval": eval_cfg, "split": split}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    records_path = out / "records.jsonl"
    done = _done_ids(records_path)

    pipeline = Pipeline(cand)
    judge = Judge(eval_cfg.get("judge", {}).get("client"))
    prices = eval_cfg.get("prices", {})

    with records_path.open("a", encoding="utf-8") as fh:
        for q in questions:
            if q.qid in done:
                continue
            t0 = time.perf_counter()
            try:
                res = pipeline.run(q)
                error = None
            except Exception as exc:  # keep going; failures are reported, not hidden
                error = f"{type(exc).__name__}: {exc}"
                res = None
            if res is None:
                record = {"qid": q.qid, "meta": q.meta, "error": error, "label": "error"}
            else:
                label, reason, judge_usage = judge.grade(q.query, res.answer, q.answer, q.alt_answers)
                online_cost = _phase_cost(res.usage, ONLINE_NAMES, prices)
                offline_cost = _phase_cost(res.usage, OFFLINE_NAMES, prices)
                record = {
                    "qid": q.qid,
                    "meta": q.meta,
                    "query": q.query,
                    "gold": q.answer,
                    "answer": res.answer,
                    "label": label,
                    "judge_reason": reason,
                    "evidence_rank": evidence_rank(res.retrieved, q.answer, q.alt_answers),
                    "retrieved": [
                        {"chunk_id": h.chunk.chunk_id, "url": h.chunk.url, "score": round(h.score, 4)}
                        for h in res.retrieved
                    ],
                    "timings_s": {k: round(v, 5) for k, v in res.timings_s.items()},
                    "usage": {k: asdict(v) for k, v in res.usage.items()},
                    "online_cost": online_cost,
                    "offline_cost": offline_cost,
                    "judge_usage": asdict(judge_usage),
                    "wall_s": round(time.perf_counter() - t0, 5),
                }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

    summary = summarize(records_path, eval_cfg.get("weights"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_records(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.is_dir():
        path = path / "records.jsonl"
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _block(records: list[dict[str, Any]], weights: dict[str, float] | None) -> dict[str, Any]:
    ok = [r for r in records if r.get("label") != "error"]
    out = truthfulness([r["label"] for r in ok], weights)
    out["n_errors"] = len(records) - len(ok)
    out["retrieval"] = retrieval_metrics(r.get("evidence_rank") for r in ok)
    out["latency_online"] = latency_stats(r["timings_s"]["online_total"] for r in ok)
    out["latency_offline"] = latency_stats(r["timings_s"]["offline_total"] for r in ok)
    # cost per question: online = answering, offline = indexing the pages. On CRAG the pages
    # are indexed per question; on a real website offline cost is paid once per crawl.
    out["cost_per_query_mean"], out["cost_unknown_n"] = _mean_known(r.get("online_cost") for r in ok)
    out["offline_cost_per_query_mean"], out["offline_cost_unknown_n"] = _mean_known(
        r.get("offline_cost") for r in ok
    )
    stage_tokens: dict[str, dict[str, int]] = defaultdict(lambda: {"input_tokens": 0, "output_tokens": 0})
    for r in ok:
        for stage, u in r.get("usage", {}).items():
            stage_tokens[stage]["input_tokens"] += u["input_tokens"]
            stage_tokens[stage]["output_tokens"] += u["output_tokens"]
    out["tokens_by_stage"] = dict(stage_tokens)
    return out


def _mean_known(values: Iterable[float | None]) -> tuple[float | None, int]:
    """Mean of the known values and the number of unknown ones (missing price or old record)."""
    vals = list(values)
    known = [v for v in vals if v is not None]
    return (sum(known) / len(known)) if known else None, len(vals) - len(known)


def summarize(records_path: str | Path, weights: dict[str, float] | None = None) -> dict[str, Any]:
    records = load_records(records_path)
    summary: dict[str, Any] = {"overall": _block(records, weights)}
    non_rt = [r for r in records if not r.get("meta", {}).get("real_time")]
    rt = [r for r in records if r.get("meta", {}).get("real_time")]
    if rt:
        summary["excluding_real_time"] = _block(non_rt, weights)
        summary["real_time_only"] = _block(rt, weights)
    for key in ("domain", "question_type"):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            groups[str(r.get("meta", {}).get(key))].append(r)
        if len(groups) > 1:
            summary[f"by_{key}"] = {
                g: truthfulness([r["label"] for r in rs if r.get("label") != "error"], weights)
                for g, rs in sorted(groups.items())
            }
    return summary


def score_vector(records: list[dict[str, Any]], weights: dict[str, float] | None = None) -> dict[str, float]:
    from rwqa.evaluation.judge import DEFAULT_WEIGHTS

    w = weights or DEFAULT_WEIGHTS
    return {r["qid"]: w[r["label"]] for r in records if r.get("label") in w}
