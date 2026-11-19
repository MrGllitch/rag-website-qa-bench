"""Loading and validating candidate / evaluation configs (YAML).

A candidate config may ``extends:`` another file; values are deep-merged, so an
ablation only states what differs from its parent (usually the baseline).
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

STAGES = ("extraction", "chunking", "query_rewrite", "retrieval", "rerank", "generation")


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
    for stage in ("extraction", "chunking", "retrieval", "generation"):
        if not cfg.get(stage):
            raise ConfigError(f"missing required stage '{stage}'")

    retrieval = cfg["retrieval"]
    rerank = cfg.get("rerank") or {}
    if rerank.get("method", "none") != "none":
        depth = rerank.get("depth", retrieval.get("top_k"))
        if depth > retrieval.get("top_k", 0):
            raise ConfigError("rerank.depth cannot exceed retrieval.top_k")
        if rerank.get("top_k", 0) > depth:
            raise ConfigError("rerank.top_k cannot exceed rerank.depth")

    rewrite = cfg.get("query_rewrite") or {}
    if rewrite.get("method") == "self_query" and not cfg.get("metadata", {}).get("fields"):
        raise ConfigError("self_query needs metadata fields beyond the URL")

    gen = cfg["generation"]
    if gen.get("temperature", 0) != 0 and cfg.get("experiment_phase") == "retrieval":
        raise ConfigError("retrieval experiments require a deterministic generator (temperature=0)")


def load_candidate(path: str | Path) -> dict[str, Any]:
    cfg = load_yaml(path)
    validate_candidate(cfg)
    return cfg
