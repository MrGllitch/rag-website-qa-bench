"""Loader for the CRAG benchmark (Yang et al., NeurIPS 2024), Task 1 & 2 format.

Expected file: ``crag_task_1_and_2_dev_v4.jsonl.bz2`` (or an uncompressed .jsonl)
from https://github.com/facebookresearch/CRAG (see data/README.md).

Schema used here (from the CRAG dataset docs):
  interaction_id, query_time, domain, question_type, static_or_dynamic, query,
  answer, alt_ans, split (0 = validation, 1 = public test), popularity,
  search_results[ {page_name, page_url, page_snippet, page_result, page_last_modified} ]

Only the attached HTML pages are used; CRAG's mock knowledge-graph APIs are not.
"""

from __future__ import annotations

import bz2
import json
from pathlib import Path
from typing import Iterator

from rwqa.types import Page, Question

SPLITS = {"validation": 0, "public_test": 1}

# Questions whose answers change in (near) real time: answers may not match the
# snapshot of the attached pages ("temporal mismatch"). Reported separately.
REAL_TIME_LABELS = {"real-time"}


def _open(path: Path):
    if path.suffix == ".bz2":
        return bz2.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def iter_crag(
    path: str | Path,
    split: str | None = "validation",
    exclude_real_time: bool = False,
    limit: int | None = None,
) -> Iterator[Question]:
    path = Path(path)
    want = None if split is None else SPLITS[split]
    n = 0
    with _open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            ex = json.loads(line)
            if want is not None and ex.get("split") != want:
                continue
            dyn = ex.get("static_or_dynamic", "")
            if exclude_real_time and dyn in REAL_TIME_LABELS:
                continue
            pages = [
                Page(
                    url=r.get("page_url", ""),
                    html=r.get("page_result", "") or "",
                    title=r.get("page_name", "") or "",
                    last_modified=r.get("page_last_modified"),
                    meta={"snippet": r.get("page_snippet", "")},
                )
                for r in ex.get("search_results", [])
            ]
            yield Question(
                qid=str(ex["interaction_id"]),
                query=ex["query"],
                pages=pages,
                answer=ex.get("answer"),
                alt_answers=list(ex.get("alt_ans") or []),
                query_time=ex.get("query_time"),
                meta={
                    "domain": ex.get("domain"),
                    "question_type": ex.get("question_type"),
                    "static_or_dynamic": dyn,
                    "real_time": dyn in REAL_TIME_LABELS,
                    "popularity": ex.get("popularity"),
                    "split": ex.get("split"),
                },
            )
            n += 1
            if limit is not None and n >= limit:
                return
