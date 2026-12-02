"""Name -> class registry, so a YAML config can pick a component by name.

Adding a new variant of a stage = write a class, decorate it with
``@register("<stage>", "<name>")`` and import its module in ``rwqa.components``.
"""

from __future__ import annotations

from typing import Any, Callable

_REGISTRY: dict[str, dict[str, Callable[..., Any]]] = {}


def register(stage: str, name: str) -> Callable[[type], type]:
    def deco(cls: type) -> type:
        bucket = _REGISTRY.setdefault(stage, {})
        if name in bucket:
            raise ValueError(f"duplicate component {stage}/{name}")
        bucket[name] = cls
        return cls

    return deco


def build(stage: str, spec: dict[str, Any] | None, **extra: Any) -> Any:
    """Instantiate a component from ``{"method": name, **params}``."""
    if spec is None:
        return None
    spec = dict(spec)
    name = spec.pop("method", None)
    if name in (None, "none"):
        return None
    try:
        cls = _REGISTRY[stage][name]
    except KeyError as exc:
        known = sorted(_REGISTRY.get(stage, {}))
        raise ValueError(f"unknown {stage} method '{name}', known: {known}") from exc
    return cls(**spec, **extra)


def lookup(stage: str, name: str) -> Callable[..., Any] | None:
    """The class registered as ``stage/name``, or None."""
    return _REGISTRY.get(stage, {}).get(name)


def available(stage: str) -> list[str]:
    return sorted(_REGISTRY.get(stage, {}))
