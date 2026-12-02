import importlib
import importlib.util

import pytest

from rwqa import registry
from rwqa.config import ConfigError, load_candidate, validate_candidate
from rwqa.data.crag import iter_crag
from rwqa.online.generation.generator import CLOSED_BOOK_PROMPT, LLMGenerator
from rwqa.pipeline import Pipeline
from rwqa.steps import OFFLINE_NAMES, ONLINE_NAMES, REQUIRED_KEYS, STEPS
from rwqa.types import Chunk, ScoredChunk, Usage

ECHO = {"provider": "echo", "model": "echo"}


@pytest.fixture
def calls():
    return []


@pytest.fixture
def register(monkeypatch):
    """Register a test component only for one test (the global registry is restored after it)."""

    def _register(stage, name, cls):
        monkeypatch.setitem(registry._REGISTRY, stage, {**registry._REGISTRY.get(stage, {}), name: cls})

    return _register


@pytest.fixture
def smoke(configs):
    return load_candidate(configs / "offline_smoke.yaml")


@pytest.fixture
def question(crag_mini):
    return next(iter_crag(crag_mini, split="validation"))


def test_step_list_is_consistent():
    names = [s.name for s in STEPS]
    assert len(names) == len(set(names))
    phases = [s.phase for s in STEPS]
    assert phases == sorted(phases, key=["offline", "online"].index)  # all offline steps first
    assert set(REQUIRED_KEYS) == {"extraction", "chunking", "retrieval", "generation"}
    assert set(OFFLINE_NAMES) | set(ONLINE_NAMES) == set(names)
    assert [s.name for s in STEPS if s.runs_first] == ["classification"]


@pytest.mark.parametrize("step", STEPS, ids=lambda s: s.name)
def test_every_step_has_its_folder(step):
    # folder name == step name, under offline/ or online/
    importlib.import_module(f"rwqa.{step.phase}.{step.name}")


@pytest.mark.parametrize("old", ["chunking", "extraction", "retrieval", "generation"])
def test_old_stage_packages_are_gone(old):
    # a left-over folder (e.g. only __pycache__) would still import as a namespace package
    assert importlib.util.find_spec(f"rwqa.{old}") is None, f"delete the left-over folder src/rwqa/{old}/"


def test_baseline_runs_only_configured_steps(smoke, question):
    result = Pipeline(smoke).run(question)
    timed = set(result.timings_s) - {"online_total", "offline_total"}
    assert timed == {"extraction", "chunking", "indexing", "retrieval", "generation"}
    assert set(result.usage) == {"generation"}
    assert result.timings_s["offline_total"] > 0 and result.timings_s["online_total"] > 0


def test_classification_skips_indexing_and_answers_closed_book(smoke, question, register, calls):
    class NeverRetrieve:
        def classify(self, query):
            calls.append("classify")
            return False, None

    register("classification", "test_never_retrieve", NeverRetrieve)
    result = Pipeline(dict(smoke, classification={"method": "test_never_retrieve"})).run(question)
    assert calls == ["classify"]
    assert set(result.timings_s) - {"online_total", "offline_total"} == {"classification", "generation"}
    assert result.timings_s["offline_total"] == 0
    assert result.retrieved == []
    assert result.answer and result.answer != "I don't know"  # echo client answered, no abstention


def test_classification_that_retrieves_changes_nothing(smoke, question, register):
    class AlwaysRetrieve:
        def classify(self, query):
            return True, Usage("cls", 5, 1, 1)

    register("classification", "test_always", AlwaysRetrieve)
    base = Pipeline(smoke).run(question)
    result = Pipeline(dict(smoke, classification={"method": "test_always"})).run(question)
    assert result.answer == base.answer
    assert "classification" in result.usage and "indexing" in result.timings_s


def test_closed_book_prompt_has_no_context():
    seen = []

    class Recorder:
        model = "rec"

        def chat(self, messages, temperature=0.0, max_tokens=256):
            seen.append(messages)
            from rwqa.llm import ChatResponse

            return ChatResponse("Paris", Usage("rec", 1, 1, 1))

    gen = LLMGenerator(client=ECHO)
    gen.client = Recorder()
    answer, _ = gen.generate("Capital of France?", [], closed_book=True)
    assert answer == "Paris"
    assert seen[0][0]["content"] == CLOSED_BOOK_PROMPT and "Context:" not in seen[0][1]["content"]


def test_assembled_context_is_not_cut_again():
    gen = LLMGenerator(client=ECHO, max_context_words=3)
    chunks = [ScoredChunk(Chunk("a", "d", "u", "one two three four five six"), 1.0)]
    cut, _ = gen.generate("q", chunks)
    full, _ = gen.generate("q", chunks, context_is_final=True)
    assert cut == "one two three"
    assert full == "one two three four five six"


def test_embedding_is_shared_by_chunks_and_query(smoke, question, register, calls):
    class FakeEmbedder:
        def embed_chunks(self, chunks):
            calls.append("embed_chunks")
            return [[float(i)] for i, _ in enumerate(chunks)], Usage("emb", 10, 0, 1)

        def embed_query(self, query):
            calls.append("embed_query")
            return [0.5], Usage("emb", 2, 0, 1)

    class FakeVectorRetriever:
        def index(self, chunks, vectors=None):
            calls.append(f"index:{len(vectors)}")

        def search(self, query, vector=None):
            calls.append(f"search:{vector}")
            return []

    register("embedding", "test_embedder", FakeEmbedder)
    register("retrieval", "test_vector_retriever", FakeVectorRetriever)
    cfg = dict(smoke, embedding={"method": "test_embedder"}, retrieval={"method": "test_vector_retriever"})
    validate_candidate(cfg)  # a retriever that takes vectors is accepted
    result = Pipeline(cfg).run(question)
    assert calls[0] == "embed_chunks" and calls[1].startswith("index:")
    assert calls[2:] == ["embed_query", "search:[0.5]"]
    assert set(result.usage) >= {"embedding", "query_embedding", "generation"}


def test_embedding_with_bm25_is_rejected_at_load(smoke, register):
    class FakeEmbedder:
        pass

    register("embedding", "test_embedder", FakeEmbedder)
    with pytest.raises(ConfigError, match="dense or hybrid"):
        validate_candidate(dict(smoke, embedding={"method": "test_embedder"}))


def test_unknown_method_is_rejected_at_load(smoke):
    with pytest.raises(ConfigError, match="unknown chunking method 'semantik'"):
        validate_candidate(dict(smoke, chunking={"method": "semantik"}))


def test_required_step_missing(smoke):
    smoke.pop("chunking")
    with pytest.raises(ConfigError, match="chunking"):
        validate_candidate(smoke)


def test_renamed_and_unknown_keys_are_rejected(smoke):
    with pytest.raises(ConfigError, match="reranking"):
        validate_candidate(dict(smoke, rerank={"method": "none"}))
    with pytest.raises(ConfigError, match="query_transform"):
        validate_candidate(dict(smoke, query_rewrite={"method": "none"}))
    with pytest.raises(ConfigError, match="unknown"):
        validate_candidate(dict(smoke, typo_step={"method": "x"}))
