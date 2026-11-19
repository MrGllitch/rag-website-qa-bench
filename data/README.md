# Data

Nothing in this folder is committed except this file.

## CRAG (Task 1 & 2)

1. Get `crag_task_1_and_2_dev_v4.jsonl.bz2` from the official CRAG repository:
   https://github.com/facebookresearch/CRAG (see its `docs/dataset.md` for the download link and license).
2. Put it at `data/crag/crag_task_1_and_2_dev_v4.jsonl.bz2`.

The loader reads `.jsonl` or `.jsonl.bz2` directly. Split is taken from the `split` field
(0 = validation, 1 = public test).

## Case study

Real customer queries are anonymised and kept outside the repository (GDPR).
