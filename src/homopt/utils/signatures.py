"""Cached callable-signature helpers for optional problem and solver hooks."""

from __future__ import annotations

import inspect


_SIGNATURE_CACHE = {}


def callable_signature_or_none(fn):
    """Return a cached signature keyed by the callable implementation."""

    owner = getattr(fn, "__self__", None)
    cache_key = (type(owner) if owner is not None else None, getattr(fn, "__func__", fn))
    if cache_key not in _SIGNATURE_CACHE:
        try:
            _SIGNATURE_CACHE[cache_key] = inspect.signature(fn)
        except (TypeError, ValueError):
            _SIGNATURE_CACHE[cache_key] = None
    return _SIGNATURE_CACHE[cache_key]


def supports_keyword(fn, keyword):
    """Return whether ``fn`` accepts an explicit keyword or ``**kwargs``."""

    signature = callable_signature_or_none(fn)
    if signature is None:
        return False
    return keyword in signature.parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


__all__ = ["callable_signature_or_none", "supports_keyword"]
