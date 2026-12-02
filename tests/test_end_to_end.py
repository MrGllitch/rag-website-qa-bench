import json

import pytest

from rwqa.cli import main
from rwqa.config import ConfigError, load_candidate, validate_candidate
from rwqa.data.crag import iter_crag


def test_crag_loader_splits_and_real_time(crag_mini):
    val = list(iter_crag(crag_mini, split="validation"))
    assert [q.qid for q in val] == ["q1", "q2", "q3"]
    assert val[2].meta["real_time"] is True
    assert [q.qid for q in iter_crag(crag_mini, split="validation", exclude_real_time=True)] == ["q1", "q2"]
    assert [q.qid for q in iter_crag(crag_mini, split="public_test")] == ["q4"]
    assert len(val[0].pages) == 2


def test_extends_and_validation(configs):
    cfg = load_candidate(configs / "offline_smoke.yaml")
    assert cfg["retrieval"]["method"] == "bm25"
    assert cfg["generation"]["client"]["provider"] == "echo"
    bad = dict(cfg, reranking={"method": "x", "depth": 50})
    with pytest.raises(ConfigError):
        validate_candidate(bad)


def test_cli_run_offline(crag_mini, configs, tmp_path, capsys):
    code = main([
        "run", "--candidate", str(configs / "offline_smoke.yaml"), "--eval", str(configs / "eval_offline.yaml"),
        "--data", str(crag_mini), "--split", "validation", "--out", str(tmp_path),
    ])
    assert code == 0
    run = next(tmp_path.iterdir())
    records = [json.loads(line) for line in (run / "records.jsonl").read_text().splitlines()]
    assert len(records) == 3
    q1 = next(r for r in records if r["qid"] == "q1")
    assert q1["evidence_rank"] == 1
    assert "4.90 EUR" in q1["answer"]
    summary = json.loads((run / "summary.json").read_text())
    assert summary["overall"]["retrieval"]["recall@1"] > 0
    assert "p95_s" in summary["overall"]["latency_online"]
    assert "real_time_only" in summary
    # resumable: a second run adds nothing
    main(["run", "--candidate", str(configs / "offline_smoke.yaml"), "--eval", str(configs / "eval_offline.yaml"),
          "--data", str(crag_mini), "--out", str(tmp_path)])
    assert len((run / "records.jsonl").read_text().splitlines()) == 3


def test_public_test_requires_final(crag_mini, configs, tmp_path):
    assert main([
        "run", "--candidate", str(configs / "offline_smoke.yaml"), "--eval", str(configs / "eval_offline.yaml"),
        "--data", str(crag_mini), "--split", "public_test", "--out", str(tmp_path),
    ]) == 2


def test_summary_reports_online_and_offline_cost(crag_mini, configs, tmp_path):
    main([
        "run", "--candidate", str(configs / "offline_smoke.yaml"), "--eval", str(configs / "eval_offline.yaml"),
        "--data", str(crag_mini), "--out", str(tmp_path),
    ])
    run = next(tmp_path.iterdir())
    record = json.loads((run / "records.jsonl").read_text().splitlines()[0])
    assert record["online_cost"] == 0.0 and record["offline_cost"] == 0.0
    overall = json.loads((run / "summary.json").read_text())["overall"]
    assert overall["cost_per_query_mean"] == 0.0 and overall["offline_cost_per_query_mean"] == 0.0
    assert overall["offline_cost_unknown_n"] == 0
