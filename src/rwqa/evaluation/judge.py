"""CRAG-style answer grading: perfect / acceptable / missing / incorrect.

Order of decisions (cheap -> expensive):
1. abstention ("I don't know") -> missing
2. normalised exact match with the gold answer or an alternative -> perfect
3. otherwise an LLM judge decides perfect / acceptable / incorrect

The judge must be *independent* of the generator (different model family) and is
calibrated against human labels on a subset (see ``calibration`` in metrics).
Score weights are configurable; defaults follow the CRAG paper's truthfulness
scoring (perfect 1, acceptable 0.5, missing 0, incorrect -1) – verify against the
paper before reporting.
"""

from __future__ import annotations

import json
import re
import string
from typing import Any

from rwqa.generation.llm import build_client
from rwqa.types import Usage

LABELS = ("perfect", "acceptable", "missing", "incorrect")
DEFAULT_WEIGHTS = {"perfect": 1.0, "acceptable": 0.5, "missing": 0.0, "incorrect": -1.0}

_ABSTAIN = re.compile(r"\b(i don'?t know|i do not know|cannot be determined|not enough information)\b", re.I)
_PUNCT = str.maketrans("", "", string.punctuation)

JUDGE_PROMPT = """You grade an answer to a question against the ground truth.
Labels:
- perfect: correct and contains no incorrect or hallucinated content
- acceptable: useful and essentially correct, but with minor errors or omissions that do not harm usefulness
- incorrect: wrong, irrelevant, or contains a harmful/major error

Question: {question}
Ground truth: {gold}
Alternative acceptable answers: {alts}
Answer to grade: {prediction}

Reply with JSON only: {{"label": "perfect" | "acceptable" | "incorrect", "reason": "<short>"}}"""


def normalize(text: str) -> str:
    return " ".join(text.lower().translate(_PUNCT).split())


def is_abstention(prediction: str) -> bool:
    return not prediction.strip() or bool(_ABSTAIN.search(prediction))


class Judge:
    def __init__(self, client: dict[str, Any] | None = None, max_tokens: int = 128) -> None:
        self.client = build_client(client) if client else None
        self.max_tokens = max_tokens

    def grade(self, question: str, prediction: str, gold: str | None, alts: list[str]) -> tuple[str, str, Usage]:
        """Return (label, reason, usage). Label 'unjudged' if no LLM judge is configured."""
        if is_abstention(prediction):
            return "missing", "abstained", Usage()
        golds = [g for g in [gold, *alts] if g]
        if any(normalize(prediction) == normalize(g) for g in golds):
            return "perfect", "exact match", Usage()
        if self.client is None:
            return "unjudged", "no judge configured", Usage()
        resp = self.client.chat(
            [
                {
                    "role": "user",
                    "content": JUDGE_PROMPT.format(
                        question=question, gold=gold, alts=alts or "none", prediction=prediction
                    ),
                }
            ],
            temperature=0.0,
            max_tokens=self.max_tokens,
        )
        label, reason = _parse(resp.text)
        return label, reason, resp.usage


def _parse(text: str) -> tuple[str, str]:
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            label = str(data.get("label", "")).lower().strip()
            if label in ("perfect", "acceptable", "incorrect"):
                return label, str(data.get("reason", ""))
        except json.JSONDecodeError:
            pass
    low = text.lower()
    for label in ("perfect", "acceptable", "incorrect"):
        if label in low:
            return label, "parsed from free text"
    return "incorrect", f"unparseable judge output: {text[:80]}"
