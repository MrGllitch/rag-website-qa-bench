# rag-website-qa-bench

Reproducible evaluation harness for **Retrieval-Augmented Generation (RAG) pipelines in website question answering**.
It compares pipeline configurations on three objectives at once: **answer quality, tail latency (p95) and cost**.

Research artefact of the diploma thesis *Searching for Best Practices in RAG for Website Question Answering*
(Mendel University in Brno, Faculty of Business and Economics, 2027/2028).

> Status: early development. The baseline pipeline, CRAG loader, grading and statistics work;
> further pipeline interventions are being added.

## What it does

- **Candidates are configs.** A candidate is one YAML file choosing a method for each stage:
  see [Pipeline steps](#pipeline-steps) (offline A1–A6, online B1–B9; most are optional).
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

**1. Extraction** (`offline/extraction/plain_text.py`) – HTML → plain text. Only `<script>`/`<style>` are removed;
navigation and footer stay in on purpose, because the baseline is naive.

```
Shipping
Home | Shop | Contact
Shipping
Shipping to Slovakia costs 4.90 EUR. Orders are shipped within two days.
(c) Example Shop
```

**2. Chunking** (`offline/chunking/fixed.py`) – fixed windows of N whitespace tokens, ignoring sentences.

```
q1:0#0  'Shipping Home | Shop | Contact Shipping Shipping'
q1:0#1  'to Slovakia costs 4.90 EUR. Orders are shipped'
q1:0#2  'within two days. (c) Example Shop'
```

**3. Indexing and retrieval** (`offline/indexing/bm25.py`, `online/retrieval/bm25.py`) – the BM25 index is built
from the chunks, then BM25 scores every chunk by the query words it contains,
how rare they are and how long the chunk is.

```
1. q1:0#0  2.602  'Shipping Home | Shop | Contact Shipping Shipping'
2. q1:0#1  2.590  'to Slovakia costs 4.90 EUR. Orders are shipped'
```

The menu chunk wins (it repeats "Shipping"), the answer is only second, and `cost` ≠ `costs`
because there is no stemming. These are exactly the weaknesses the interventions target:
HTML-aware extraction (drop boilerplate), structure-aware chunking (keep sentences whole),
dense/hybrid retrieval (match meaning) and reranking (reorder by relevance).

**4. Generation** (`online/generation/generator.py`, `llm.py`) – the retrieved chunks go into a prompt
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

Suggested order (≈1 500 lines in total; a step folder's `__init__.py` only describes what its component must do):

1. `configs/baseline.yaml`, `configs/eval.yaml` – what can be configured
2. `src/rwqa/types.py` – the data passed between stages
3. `src/rwqa/steps.py` – the step list and order, then the written steps:
   `offline/extraction/`, `offline/chunking/`, `offline/indexing/`, `online/retrieval/`, `online/generation/`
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
Timing keys in `records.jsonl` are the step names (`extraction`, …, `indexing`, `retrieval`, `generation`).
Runs are resumable: finished questions are skipped.

## Pipeline steps

One pipeline, two phases. Every step has **one name** that is also its folder, its YAML key and its timing key:
`src/rwqa/<phase>/<name>/`, `<name>:` in the candidate YAML, `timings_s["<name>"]` in `records.jsonl`.
The order is defined in one place: [`src/rwqa/steps.py`](src/rwqa/steps.py). A step runs only if it is configured in the YAML
(`method: none` or a missing key = skipped); the baseline configures the four required ones.

| | Step (folder = YAML key) | What it does | Written |
|---|---|---|---|
| **A – offline** | | index the pages | |
| A1 | `source` | get the pages (sitemap, feed, JS render); skipped on CRAG | – |
| A2 | `extraction` | HTML → text | `plain_text` |
| A3 | `metadata` | title, heading path, page type | – |
| A4 | `chunking` | text → chunks | `fixed` |
| A5 | `embedding` | chunks → vectors (dense / hybrid only) | – |
| A6 | `indexing` | build the index (BM25 index lives here) | `bm25` |
| **B – online** | | answer one question | |
| B1 | `classification` | retrieve at all? which index? Runs **before** phase A; if no, indexing is skipped and the generator answers closed-book | – |
| B2 | `query_transform` | rewrite / split the query | – |
| B3 | `query_embedding` | query → vector (same `embedding:` component as A5) | – |
| B4 | `retrieval` | query → top-k chunks | `bm25` |
| B5 | `reranking` | reorder the top-k | – |
| B6 | `context_assembly` | pick, dedupe, order, cut | – (baseline: the generator cuts at `max_context_words`) |
| B7 | `compression` | shorten the context | – |
| B8 | `generation` | prompt + model call | `llm` |
| B9 | `answer_check` | grounded? cited? abstain | – |

Each step folder's `__init__.py` documents the methods a component must have (its *contract*).
`embedding` is configured once and used by both A5 and B3, so chunks and queries always share a model;
it needs a retriever whose `index()` accepts `vectors=` (checked when the config is loaded).

Cost is recorded per phase: `online_cost` and `offline_cost` in `records.jsonl`,
`cost_per_query_mean` and `offline_cost_per_query_mean` in `summary.json`.
On CRAG the pages are indexed per question, so offline cost is per question too.

## Layout

```
configs/                    candidate and evaluation configs
src/rwqa/
  steps.py                  the step list: names, order, offline/online, required   <- start here
  pipeline.py               builds the components from the YAML, runs the steps, times them
  offline/                  A1–A6: index the pages
    source/ extraction/ metadata/ chunking/ embedding/ indexing/
  online/                   B1–B9: answer one question
    classification/ query_transform/ query_embedding/ retrieval/ reranking/
    context_assembly/ compression/ generation/ answer_check/
  llm.py                    LLM clients (OpenAI-compatible HTTP, offline echo); used by several steps and the judge
  data/                     CRAG loader and downloader
  evaluation/               judge, metrics, statistics
  runner.py                 runs, grades, summarises
  cli.py                    `rwqa` command
tests/                      offline tests with a synthetic fixture
```

## Adding a pipeline variant (a new method for an existing step)

1. Write a class in the step's folder, e.g. `src/rwqa/online/reranking/cross_encoder.py`, with the methods from that folder's `__init__.py`.
2. Decorate it with `@register("<step>", "<name>")` and import its module in `src/rwqa/components.py`.
3. Create a config that `extends: baseline.yaml` and sets `method: <name>` for that step.

## Adding a new step

1. Create `src/rwqa/<offline|online>/<name>/__init__.py` (describe the contract in its docstring).
2. Add one `Step(...)` line to `STEPS` in `src/rwqa/steps.py`, at the position where it should run, plus a small adapter function that calls the component.
3. Done: the YAML key, timing key and usage key are the step name. `tests/test_steps.py` checks that every step has its folder.


## Next steps

### Real websites (case study): `rwqa crawl <sitemap.xml>`

The pipeline works on CRAG, where every question comes with its pages. A real website
(e.g. `https://www.pizzatomato.cz/sitemap.xml`) needs two changes. Not written yet.

1. **A1 `source` step: `offline/source/sitemap.py`.** Reads `sitemap.xml` (and sitemap
   indexes), respects `robots.txt`, rate-limits, and stores the raw HTML as a dated snapshot:
   `data/sites/<domain>/<YYYY-MM-DD>/` (pages + `manifest.json` with URL, status, fetch time).
   Experiments always run on a snapshot, never on the live site, so results are reproducible
   and the snapshot date can be reported (threat to validity).
2. **Index once per site, not per question.** Split `Pipeline.run` into
   `build_index(site)` (phase A, once) and `answer(question)` (phase B, per question).
   Cache the index under a hash of the *offline* steps' config only, so ablations of
   online steps (reranking, query_transform, ...) reuse it.
3. **Questions file** `questions.jsonl`: `qid`, `query`, `site`, optional `answer`.
   Questions without a gold answer stay `unjudged` and are graded by two blind human
   raters (case study) or a calibrated LLM judge.
4. **CLI:**
   ```bash
   rwqa crawl https://www.pizzatomato.cz/sitemap.xml          # -> data/sites/pizzatomato.cz/<date>/
   rwqa run --site data/sites/pizzatomato.cz/<date> --questions questions.jsonl \
            --candidate configs/baseline.yaml --eval configs/eval.yaml
   ```
5. **Cost:** offline cost is paid once per crawl; report it per site, not divided per question.

Open issues to measure, not assume:

- **JavaScript rendering.** Menus, prices and order widgets are often loaded by JS, so the
  static HTML may not contain them. Measure how much text is missing against a rendered page;
  if a lot, add a `render_if_needed` source (headless browser only for pages that need it).
- **Czech in BM25.** The tokenizer has no stemming (`pizza` / `pizzy` / `pizzu` are different
  terms), so the baseline is expected to lose more on Czech sites than on CRAG.
- **Site terms and robots.txt.** Crawl politely and only sites we may crawl.

## Data and privacy

CRAG data are **not** redistributed here; download them from the official source under its license.
Case-study data (real customer queries) are never committed; only aggregated results are published.

## License

Code: [Apache-2.0](LICENSE). Published result tables and configs: CC BY 4.0.

## Citation

See [`CITATION.cff`](CITATION.cff).
