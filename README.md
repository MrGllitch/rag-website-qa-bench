# rag-website-qa-bench

Reproducible evaluation harness for **Retrieval-Augmented Generation (RAG) pipelines in website question answering**.
It compares pipeline configurations on three objectives at once: **answer quality, tail latency (p95) and cost**.

Research artefact of the diploma thesis *Searching for Best Practices in RAG for Website Question Answering*
(Mendel University in Brno, Faculty of Business and Economics, 2027/2028).

> Status: early development. The baseline pipeline, CRAG loader, grading and statistics work;
> further pipeline interventions are being added.

## What it does

- **Candidates are configs.** A candidate is one YAML file choosing a method for each stage:
  extraction → chunking → (query rewrite) → retrieval → (rerank) → generation.
  Ablations `extends:` the baseline and override one stage.
- **Baseline** (`configs/baseline.yaml`): plain-text extraction, fixed-size chunks, BM25, a compact generator at temperature 0.
- **Benchmark:** [CRAG](https://github.com/facebookresearch/CRAG) Task 1 & 2 (attached HTML pages only, no mock KG APIs).
  Official split: `validation` for development, `public_test` only for final runs (the CLI refuses it without `--final`).
  Real-time questions are flagged and reported separately.
- **Grading:** perfect / acceptable / missing / incorrect → CRAG truthfulness score.
  Abstentions and exact matches are graded by rules; everything else by an independent LLM judge.
- **Diagnostics:** evidence rank of the gold answer in retrieved chunks (Recall@k, MRR), per-stage latency,
  token usage and cost per query; offline (indexing) and online (query) parts measured separately.
- **Statistics:** paired bootstrap confidence intervals, exact McNemar test, Holm correction.

## How it fits together

![Repository structure and the flow of one run](docs/repo-structure.svg)

The top row is one `rwqa run`: configs and CRAG questions are loaded, `runner.py` sends every
question through the pipeline, grades the answer and writes the results. The bottom row is the
pipeline itself: each stage is a folder in `src/rwqa/`, each variant of a stage is a file in that folder.

## How one question flows through the pipeline

A worked example with the baseline on the bundled test fixture
(chunks shortened to 8 words so the output fits here; the baseline uses 200).

**Question:** *How much does shipping to Slovakia cost?* – gold answer `4.90 EUR`.

**1. Extraction** (`extraction/plain_text.py`) – HTML → plain text. Only `<script>`/`<style>` are removed;
navigation and footer stay in on purpose, because the baseline is naive.

```
Shipping
Home | Shop | Contact
Shipping
Shipping to Slovakia costs 4.90 EUR. Orders are shipped within two days.
(c) Example Shop
```

**2. Chunking** (`chunking/fixed.py`) – fixed windows of N whitespace tokens, ignoring sentences.

```
q1:0#0  'Shipping Home | Shop | Contact Shipping Shipping'
q1:0#1  'to Slovakia costs 4.90 EUR. Orders are shipped'
q1:0#2  'within two days. (c) Example Shop'
```

**3. Retrieval** (`retrieval/bm25.py`) – BM25 scores every chunk by the query words it contains,
how rare they are and how long the chunk is.

```
1. q1:0#0  2.602  'Shipping Home | Shop | Contact Shipping Shipping'
2. q1:0#1  2.590  'to Slovakia costs 4.90 EUR. Orders are shipped'
```

The menu chunk wins (it repeats "Shipping"), the answer is only second, and `cost` ≠ `costs`
because there is no stemming. These are exactly the weaknesses the interventions target:
HTML-aware extraction (drop boilerplate), structure-aware chunking (keep sentences whole),
dense/hybrid retrieval (match meaning) and reranking (reorder by relevance).

**4. Generation** (`generation/generator.py`, `generation/llm.py`) – the retrieved chunks go into a prompt
with the instruction to answer only from the context and to say exactly `I don't know` otherwise.
The model runs at temperature 0.

```
Question: How much does shipping to Slovakia cost?
Query time: 03/01/2024

Context:
[1] https://shop.example/shipping
Shipping Home | Shop | Contact Shipping Shipping

[2] https://shop.example/shipping
to Slovakia costs 4.90 EUR. Orders are shipped
```

**5. Grading** (`evaluation/judge.py`, `evaluation/metrics.py`)

- `I don't know` → **missing**; exact match with the gold answer → **perfect**;
  anything else → an independent LLM judge decides **perfect / acceptable / incorrect**.
- `evidence_rank = 2`: the gold answer appeared in the 2nd retrieved chunk, so this question counts
  for Recall@3 but not Recall@1.
- Per-stage time and token usage are stored, giving p50/p95 latency and cost per query.

**6. Summary** – after all questions, `summary.json` holds the truthfulness score, the four answer rates,
Recall@k / MRR, latency and cost, split by real-time questions, domain and question type.
`rwqa compare` then tells whether a difference between two runs is statistically significant.

## Reading the code

Suggested order (≈1 500 lines in total, `__init__.py` files are empty):

1. `configs/baseline.yaml`, `configs/eval.yaml` – what can be configured
2. `src/rwqa/types.py` – the data passed between stages
3. the stages: `extraction/`, `chunking/`, `retrieval/`, `generation/`
4. `registry.py`, `components.py`, `config.py`, then **`pipeline.py`** (the path of one question)
5. `evaluation/judge.py`, `metrics.py`, `stats.py`
6. `data/crag.py`, `runner.py`, `cli.py`
7. `tests/` – small examples of how every part is called

Tip: put a breakpoint at the start of `Pipeline.run` and step through the offline smoke run.

## Quick start

```bash
pip install -e ".[dev]"
pytest                                   # offline tests on a tiny synthetic fixture

# offline smoke run (no API calls)
rwqa run --candidate configs/offline_smoke.yaml --eval configs/eval_offline.yaml \
         --data tests/fixtures/crag_mini.jsonl

# real run: download CRAG (~740 MB) into data/crag/
rwqa download-crag
# copy .env.example to .env, set model names and prices in
# configs/baseline.yaml and configs/eval.yaml
rwqa run --candidate configs/baseline.yaml --eval configs/eval.yaml \
         --data data/crag/crag_task_1_and_2_dev_v4.jsonl.bz2 --split validation --limit 100

rwqa compare results/<run_a> results/<run_b>
```

Results land in `results/<candidate>__<split>__<hash>/` (`config.json`, `records.jsonl`, `summary.json`).
Runs are resumable: finished questions are skipped.

## Adding a pipeline variant

1. Write a class with the stage's method (`extract`, `chunk`, `index`/`search`, `rerank`, `generate`).
2. Decorate it with `@register("<stage>", "<name>")` and import its module in `src/rwqa/components.py`.
3. Create a config that `extends: baseline.yaml` and sets `method: <name>` for that stage.

## Layout

```
configs/          candidate and evaluation configs
src/rwqa/
  extraction/     HTML -> text
  chunking/
  retrieval/      BM25 (self-contained implementation)
  generation/     LLM clients (OpenAI-compatible HTTP, offline echo) and prompts
  data/           CRAG loader
  evaluation/     judge, metrics, statistics
  pipeline.py     builds a candidate from config
  runner.py       runs, grades, summarises
  cli.py          `rwqa` command
tests/            offline tests with a synthetic fixture
```

## Data and privacy

CRAG data are **not** redistributed here; download them from the official source under its license.
Case-study data (real customer queries) are never committed; only aggregated results are published.

## License

Code: [Apache-2.0](LICENSE). Published result tables and configs: CC BY 4.0.

## Citation

See [`CITATION.cff`](CITATION.cff).
