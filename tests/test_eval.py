from rwqa.evaluation.judge import Judge, is_abstention
from rwqa.evaluation.metrics import evidence_rank, retrieval_metrics, truthfulness
from rwqa.evaluation.stats import holm, mcnemar_exact, paired_bootstrap
from rwqa.types import Chunk, ScoredChunk


def test_judge_rules_without_llm():
    j = Judge(None)
    assert j.grade("q", "I don't know", "x", [])[0] == "missing"
    assert j.grade("q", "30 Days.", "30 days", [])[0] == "perfect"
    assert j.grade("q", "thirty days", "30 days", ["thirty days"])[0] == "perfect"
    assert j.grade("q", "maybe 31", "30 days", [])[0] == "unjudged"
    assert is_abstention("")


def test_truthfulness_weights():
    out = truthfulness(["perfect", "acceptable", "missing", "incorrect", "unjudged"])
    assert out["n_judged"] == 4
    assert out["truthfulness"] == (1 + 0.5 + 0 - 1) / 4


def test_evidence_rank_and_recall():
    hits = [ScoredChunk(Chunk("a", "d", "u", "nothing here"), 2.0), ScoredChunk(Chunk("b", "d", "u", "it costs 4.90 EUR"), 1.0)]
    assert evidence_rank(hits, "4.90 EUR", []) == 2
    assert evidence_rank(hits, "no", []) is None
    assert evidence_rank(hits, "7 EUR", []) == 0
    m = retrieval_metrics([2, 0, None, 1], ks=(1, 3))
    assert m["n_matchable"] == 3 and m["recall@1"] == 1 / 3 and m["recall@3"] == 2 / 3


def test_stats():
    res = paired_bootstrap([1, 1, 1, 1, 0] * 20, [0, 0, 1, 0, 0] * 20, n_resamples=2000)
    assert res["significant"] and res["mean_diff"] > 0
    assert mcnemar_exact([True] * 10, [False] * 10)["p_value"] < 0.01
    assert mcnemar_exact([True, False], [True, False])["p_value"] == 1.0
    assert holm({"a": 0.001, "b": 0.04, "c": 0.5}) == {"a": True, "b": False, "c": False}
