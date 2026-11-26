"""Command line interface.

  rwqa run --candidate configs/baseline.yaml --eval configs/eval.yaml \
           --data data/crag/crag_task_1_and_2_dev_v4.jsonl.bz2 --split validation --limit 100
  rwqa download-crag
  rwqa summarize results/<run>
  rwqa compare results/<run_a> results/<run_b>
"""

from __future__ import annotations

import argparse
import json
import sys

from rwqa.config import load_candidate, load_yaml
from rwqa.data.crag import iter_crag
from rwqa.generation.llm import LLMError
from rwqa.evaluation.stats import mcnemar_exact, paired_bootstrap
from rwqa.runner import load_records, run_candidate, score_vector, summarize


def _load_dotenv(path: str = ".env") -> None:
    import os

    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip())
    except FileNotFoundError:
        pass


def cmd_run(args: argparse.Namespace) -> int:
    if args.split == "public_test" and not args.final:
        print("refusing to run on public_test without --final (tune on validation only)", file=sys.stderr)
        return 2
    cand = load_candidate(args.candidate)
    eval_cfg = load_yaml(args.eval)
    questions = iter_crag(args.data, split=args.split, exclude_real_time=args.exclude_real_time, limit=args.limit)
    out = run_candidate(cand, eval_cfg, questions, out_root=args.out, split=args.split, fresh=args.fresh)
    print(out)
    print(json.dumps(json.loads((out / "summary.json").read_text())["overall"], indent=2))
    return 0


def cmd_summarize(args: argparse.Namespace) -> int:
    print(json.dumps(summarize(f"{args.run}/records.jsonl"), indent=2, ensure_ascii=False))
    return 0


def cmd_download_crag(args: argparse.Namespace) -> int:
    from rwqa.data.download import download_crag

    print(download_crag(args.dir, force=args.force))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    a, b = score_vector(load_records(args.run_a)), score_vector(load_records(args.run_b))
    common = sorted(set(a) & set(b))
    if not common:
        print("no common judged questions", file=sys.stderr)
        return 1
    va, vb = [a[q] for q in common], [b[q] for q in common]
    result = {
        "n_paired": len(common),
        "bootstrap_truthfulness_a_minus_b": paired_bootstrap(va, vb),
        "mcnemar_perfect_or_acceptable": mcnemar_exact([x > 0 for x in va], [y > 0 for y in vb]),
    }
    print(json.dumps(result, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    p = argparse.ArgumentParser(prog="rwqa")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run one candidate on CRAG")
    r.add_argument("--candidate", required=True)
    r.add_argument("--eval", default="configs/eval.yaml")
    r.add_argument("--data", default="data/crag/crag_task_1_and_2_dev_v4.jsonl.bz2")
    r.add_argument("--split", choices=["validation", "public_test"], default="validation")
    r.add_argument("--limit", type=int)
    r.add_argument("--exclude-real-time", action="store_true")
    r.add_argument("--final", action="store_true", help="required for public_test")
    r.add_argument("--out", default="results")
    r.add_argument(
        "--fresh",
        action="store_true",
        help="start a new timestamped results directory instead of resuming/reusing the existing one",
    )
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("summarize")
    s.add_argument("run")
    s.set_defaults(func=cmd_summarize)

    d = sub.add_parser("download-crag", help="download CRAG Task 1&2 (~740 MB) into data/crag/")
    d.add_argument("--dir", default="data/crag")
    d.add_argument("--force", action="store_true", help="download again even if the file exists")
    d.set_defaults(func=cmd_download_crag)

    c = sub.add_parser("compare", help="paired bootstrap + McNemar between two runs")
    c.add_argument("run_a")
    c.add_argument("run_b")
    c.set_defaults(func=cmd_compare)

    args = p.parse_args(argv)
    try:
        return args.func(args)
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
