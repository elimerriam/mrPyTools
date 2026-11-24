"""roiCache / baseCache / overlayCache viewSet/viewGet params.

MATLAB keeps LRU caches of rendered slices keyed by strings (mrCache.m). The Python renderer
manages its own caches (memoised intermediate results, registered in core/memo.py), so these
exist only so that code ported from MATLAB that calls ``viewSet(v,'baseCache','init')`` etc.
keeps working. Values are kept in a small dict.
"""

from __future__ import annotations

from .mlr import mlr
from .registry import getter, setter, arg


def _caches(v):
    n = v.view_num - 1
    while len(mlr.caches) <= n:
        mlr.caches.append(None)
    if mlr.caches[n] is None:
        mlr.caches[n] = {"roi": {}, "base": {}, "overlay": {}}
    return mlr.caches[n]


def _cache_set(kind):
    def f(v, param, val, args):
        c = _caches(v)
        if isinstance(val, str) and val in ("init", "clear"):
            c[kind] = {}
        elif val is not None:
            key = arg(args, 1)
            if key is not None:
                c[kind][key] = val
    return f


def _cache_get(kind):
    def f(v, param, args):
        key = arg(args, 1)
        return _caches(v)[kind].get(key) if key is not None else None
    return f


setter("roicache")(_cache_set("roi"))
setter("basecache")(_cache_set("base"))
setter("overlaycache")(_cache_set("overlay"))
getter("roicache")(_cache_get("roi"))
getter("basecache")(_cache_get("base"))
getter("overlaycache")(_cache_get("overlay"))
