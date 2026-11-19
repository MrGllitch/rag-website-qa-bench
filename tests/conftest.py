from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def crag_mini() -> Path:
    return ROOT / "tests" / "fixtures" / "crag_mini.jsonl"


@pytest.fixture
def configs() -> Path:
    return ROOT / "configs"
