import bz2

import pytest

from rwqa.data.download import download


def test_download_file_url_and_skip(tmp_path):
    src = tmp_path / "src.jsonl.bz2"
    src.write_bytes(bz2.compress(b'{"a": 1}\n'))
    dest = tmp_path / "out" / "crag.jsonl.bz2"
    assert download(src.as_uri(), dest) == dest
    assert bz2.decompress(dest.read_bytes()) == b'{"a": 1}\n'
    mtime = dest.stat().st_mtime_ns
    download(src.as_uri(), dest)  # already present -> untouched
    assert dest.stat().st_mtime_ns == mtime


def test_download_rejects_non_bz2(tmp_path):
    src = tmp_path / "error.json"
    src.write_text('{"message": "access denied"}')
    with pytest.raises(RuntimeError, match="not a bz2"):
        download(src.as_uri(), tmp_path / "x.bz2")
    assert not (tmp_path / "x.bz2").exists()
