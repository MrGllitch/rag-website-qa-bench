"""Loading and validating candidate / evaluation configs (YAML).

A candidate config may ``extends:`` another file; values are deep-merged, so an
ablation only states what differs from its parent (usually the baseline).
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import yaml

from rwqa.steps import COMPONENT_KEYS, REQUIRED_KEYS, STEPS

STAGES = tuple(s.name for s in STEPS)  # kept for old imports; the order lives in rwqa/steps.py
TOP_LEVEL_KEYS = set(COMPONENT_KEYS) | {"id", "description", "experiment_phase"}
RENAMED_KEYS = {"rerank": "reranking", "query_rewrite": "query_transform"}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = data.pop("extends", None)
    if parent:
        base = load_yaml((path.parent / parent).resolve())
        base.pop("id", None)
        base.pop("description", None)
        data = deep_merge(base, data)
    return data


def config_hash(cfg: dict[str, Any], keys: tuple[str, ...] | None = None) -> str:
    """Stable short hash of (a subset of) a config, used for caching."""
    part = cfg if keys is None else {k: cfg.get(k) for k in keys}
    blob = json.dumps(part, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


class ConfigError(ValueError):
    pass


def validate_candidate(cfg: dict[str, Any]) -> None:
    """Reject invalid stage combinations before anything expensive runs."""
    if not cfg.get("id"):
        raise ConfigError("candidate config needs an 'id'")
    for key in cfg:
        if key in RENAMED_KEYS:
            raise ConfigError(f"'{key}' was renamed to '{RENAMED_KEYS[key]}'")
        if key not in TOP_LEVEL_KEYS:
            raise ConfigError(f"unknown key '{key}', known steps: {sorted(COMPONENT_KEYS)}")
    for key in REQUIRED_KEYS:
        if not cfg.get(key):
            raise ConfigError(f"missing required stage '{key}'")

    retrieval = cfg["retrieval"]
    rerank = cfg.get("reranking") or {}
    if rerank.get("method", "none") != "none":
        depth = rerank.get("depth", retrieval.get("top_k"))
        if depth > retrieval.get("top_k", 0):
            raise ConfigError("reranking.depth cannot exceed retrieval.top_k")
        if rerank.get("top_k", 0) > depth:
            raise ConfigError("reranking.top_k cannot exceed reranking.depth")

    transform = cfg.get("query_transform") or {}
    if transform.get("method") == "self_query" and not cfg.get("metadata"):
        raise ConfigError("self_query needs a 'metadata' step (fields beyond the URL)")

    gen = cfg["generation"]
    if gen.get("temperature", 0) != 0 and cfg.get("experiment_phase") == "retrieval":
        raise ConfigError("retrieval experiments require a deterministic generator (temperature=0)")

    _check_components(cfg)


def _method(cfg: dict[str, Any], key: str) -> str | None:
    spec = cfg.get(key) or {}
    name = spec.get("method")
    return None if name in (None, "none") else name


def _check_components(cfg: dict[str, Any]) -> None:
    """Fail at load time (not on every question) for unknown or incompatible methods."""
    import rwqa.components  # noqa: F401  (registers all components; imported here to avoid a cycle)
    from rwqa.registry import available, lookup

    for key in COMPONENT_KEYS:
        name = _method(cfg, key)
        if name is not None and lookup(key, name) is None:
            raise ConfigError(f"unknown {key} method '{name}', known: {available(key)}")

    if _method(cfg, "embedding") is not None:
        retriever = lookup("retrieval", _method(cfg, "retrieval") or "")
        if retriever is not None and "vectors" not in inspect.signature(retriever.index).parameters:
            raise ConfigError(
                f"retrieval '{_method(cfg, 'retrieval')}' does not use vectors; "
                "an 'embedding' step needs a dense or hybrid retriever"
            )


def load_candidate(path: str | Path) -> dict[str, Any]:
    cfg = load_yaml(path)
    validate_candidate(cfg)
    return cfg
