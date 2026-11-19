"""Download the CRAG Task 1 & 2 file from the official repository.

The file (~740 MB, bz2-compressed JSONL) is streamed to ``<dest>.part`` and renamed
only when complete, so an interrupted download never looks finished. An
interrupted ``.part`` is resumed with an HTTP Range request when possible.
"""

from __future__ import annotations

import shutil
import sys
import time
import urllib.request
from pathlib import Path

CRAG_TASK12_URL = (
    "https://github.com/facebookresearch/CRAG/raw/refs/heads/main/data/"
    "crag_task_1_and_2_dev_v4.jsonl.bz2?download="
)
CRAG_TASK12_NAME = "crag_task_1_and_2_dev_v4.jsonl.bz2"
BZ2_MAGIC = b"BZh"


def _progress(done: int, total: int | None, t0: float) -> None:
    mb = done / 1e6
    rate = mb / max(time.time() - t0, 1e-6)
    if total:
        sys.stderr.write(f"\r  {mb:8.1f} / {total / 1e6:.1f} MB  ({100 * done / total:5.1f} %)  {rate:5.1f} MB/s")
    else:
        sys.stderr.write(f"\r  {mb:8.1f} MB  {rate:5.1f} MB/s")
    sys.stderr.flush()


def download(url: str, dest: str | Path, force: bool = False, chunk_size: int = 1 << 20) -> Path:
    dest = Path(dest)
    if dest.exists() and not force:
        print(f"already present: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", file=sys.stderr)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    start = part.stat().st_size if part.exists() else 0

    req = urllib.request.Request(url, headers={"User-Agent": "rag-website-qa-bench"})
    if start:
        req.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        resumed = start and resp.status == 206
        if start and not resumed:
            start = 0  # server ignored Range: start over
        length = resp.headers.get("Content-Length")
        total = (int(length) + start) if length else None
        mode = "ab" if resumed else "wb"
        print(f"downloading {url}\n  -> {dest}" + (" (resuming)" if resumed else ""), file=sys.stderr)
        t0, done = time.time(), start
        with part.open(mode) as fh:
            while True:
                block = resp.read(chunk_size)
                if not block:
                    break
                fh.write(block)
                done += len(block)
                _progress(done, total, t0)
    sys.stderr.write("\n")

    with part.open("rb") as fh:
        head = fh.read(3)
    if head != BZ2_MAGIC:
        snippet = part.read_bytes()[:200].decode("utf-8", "replace")
        raise RuntimeError(f"download is not a bz2 file (got: {snippet!r}); left at {part}")
    if total and part.stat().st_size != total:
        raise RuntimeError(f"incomplete download ({part.stat().st_size} of {total} bytes); rerun to resume")
    shutil.move(part, dest)
    print(f"done: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", file=sys.stderr)
    return dest


def download_crag(data_dir: str | Path = "data/crag", force: bool = False) -> Path:
    return download(CRAG_TASK12_URL, Path(data_dir) / CRAG_TASK12_NAME, force=force)
