# Data

Nothing in this folder is committed except this file.

## CRAG (Task 1 & 2)

Run `rwqa download-crag` from the repository root. It downloads
`crag_task_1_and_2_dev_v4.jsonl.bz2` (~740 MB) from the official CRAG repository
(https://github.com/facebookresearch/CRAG, see its `docs/dataset.md` and license) into
`data/crag/`, resumes an interrupted download and checks that the result is a bz2 file.

The loader reads `.jsonl` or `.jsonl.bz2` directly. Split is taken from the `split` field
(0 = validation, 1 = public test).

## Case study

Real customer queries are anonymised and kept outside the repository (GDPR).
