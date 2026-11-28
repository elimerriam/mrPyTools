"""Memo caches: one registry for them, and a strict mode that checks the rule they rely on.

The display pipeline memoises a few pure intermediate results on the identity (``id()``) of the
stored arrays they are computed from (docs/differences.md, "Display performance"). An entry holds
references to its inputs, so their ids cannot be reused while it exists, and no manual
invalidation is needed -- **provided arrays stored in the view model are replaced, never modified
in place**. An in-place edit keeps the id, so the cache would go on serving the old result.

Registry
    Every module-level memo cache is a :class:`MemoCache` made by :func:`register`: a dict that
    keeps the cache's own size limit, least recently used first out (a lookup that finds an entry
    makes it the newest; :meth:`MemoCache.put` drops the least recently used entry when the cache
    is full). :func:`clear_all` empties every registered cache; ``close_session`` and
    ``delete_view`` call it, so the caches do not keep a closed session's arrays alive.
    (mrLoadRet's own per-view roiCache/baseCache/overlayCache viewSet parameters are a different
    thing: core/caches.py.)

Strict mode
    With ``MRPY_STRICT_ARRAYS=1`` in the environment (tests/conftest.py sets it for the whole test
    suite), :func:`freeze` marks every ndarray reachable from a value read-only
    (``ndarray.flags.writeable = False``). viewSet calls it on what it stores (bases, analyses,
    overlays, ROIs and their fields -- which is also how loadAnat, mrLastView and the analysis
    and ROI loads install their data), and :meth:`MemoCache.put` calls it on each new entry (the
    inputs it holds and the result). An in-place modification of a stored or cached array then
    raises ``ValueError: assignment destination is read-only`` where it happens, instead of
    silently leaving a stale cache entry. Code that needs a modified version copies first.
    Off by default, so the GUI never pays for it and never raises because of it. Freezing never
    changes a value, only whether it may be written.

Layering: imports only the standard library, numpy and io.matfile (tests/test_memo.py checks),
so any module can register a cache at import time without an import cycle.
"""

from __future__ import annotations

import os

import numpy as np

from ..io.matfile import MatStruct, MatStructArray

__all__ = ["MemoCache", "register", "registered", "clear_all", "strict", "set_strict", "freeze"]


# ----------------------------------------------------------------------------------------------
# strict mode
# ----------------------------------------------------------------------------------------------
def _strict_from_env() -> bool:
    flag = os.environ.get("MRPY_STRICT_ARRAYS", "").strip().lower()
    return flag not in ("", "0", "false", "no", "off")


_STRICT = _strict_from_env()


def strict() -> bool:
    """True when stored and cached arrays are made read-only (``MRPY_STRICT_ARRAYS``)."""
    return _STRICT


def set_strict(on: bool) -> bool:
    """Switch strict mode on or off; returns the previous setting. Arrays frozen meanwhile stay
    read-only (copy them to get writable ones)."""
    global _STRICT
    previous, _STRICT = _STRICT, bool(on)
    return previous


def freeze(value):
    """In strict mode, mark every ndarray reachable from ``value`` read-only -- through
    MatStruct fields, struct-array elements, cells (object arrays), lists, tuples and dicts.
    Returns ``value`` itself (nothing is copied). A no-op when strict mode is off."""
    if _STRICT:
        _freeze(value, set())
    return value


def _freeze(x, seen: set) -> None:
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            if id(x) in seen:
                return
            seen.add(id(x))
            for e in x.flat:
                _freeze(e, seen)
        x.flags.writeable = False
    elif isinstance(x, (MatStruct, MatStructArray, list, tuple, dict)):
        if id(x) in seen:
            return
        seen.add(id(x))
        for e in (x.values() if isinstance(x, (MatStruct, dict)) else x):
            _freeze(e, seen)


# ----------------------------------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------------------------------
class MemoCache(dict):
    """A registered memo cache: a dict holding at most ``limit`` entries (None: no limit),
    least recently used first out.

    Look up with :meth:`get` (or ``cache[key]``): an entry found becomes the newest. Insert with
    :meth:`put`, which drops the least recently used entry when the cache is full. The dict's
    order is therefore the order of use, oldest first. (Until 2026-11-28 the caches evicted in
    insertion order and a hit did not count as a use: a redraw that needs as many entries as the
    limit -- the multi-axis display's three slices and a multiDisplay surface in render/base.py's
    four -- then pushed out, at every slice step, an entry it was about to use again.)
    """

    def __init__(self, name: str, limit: int | None = None):
        super().__init__()
        self.name = name
        self.limit = limit

    def get(self, key, default=None):
        """The entry under ``key`` -- made the most recently used -- or ``default``."""
        try:
            value = dict.pop(self, key)
        except KeyError:
            return default
        dict.__setitem__(self, key, value)       # re-inserted: the newest end of the order
        return value

    def __getitem__(self, key):
        value = dict.pop(self, key)              # KeyError as a dict's
        dict.__setitem__(self, key, value)
        return value

    def put(self, key, value):
        """Store ``value`` under ``key`` (as the most recently used entry) and return it. A key
        already present is replaced; otherwise, when the cache is full, the least recently used
        entry goes first. In strict mode the arrays ``value`` refers to -- the inputs an entry
        keeps alive and the result -- are frozen, because from now on an in-place edit of either
        would make the entry wrong."""
        if key in self:
            dict.__delitem__(self, key)
        elif self.limit is not None:
            while self and len(self) >= self.limit:
                dict.__delitem__(self, next(iter(self)))
        dict.__setitem__(self, key, freeze(value))
        return value

    def __repr__(self):
        return f"<MemoCache {self.name!r}: {len(self)} entries, limit {self.limit}>"


_REGISTRY: dict[str, MemoCache] = {}


def register(name: str, limit: int | None = None) -> MemoCache:
    """Create the module-level memo cache ``name`` (with its own size ``limit``) and register
    it for :func:`clear_all`. Registering a name again (a module reloaded) replaces the entry."""
    cache = MemoCache(name, limit)
    _REGISTRY[name] = cache
    return cache


def registered() -> dict[str, MemoCache]:
    """The registered caches by name (a copy of the registry)."""
    return dict(_REGISTRY)


def clear_all() -> None:
    """Empty every registered memo cache (close_session, delete_view)."""
    for cache in _REGISTRY.values():
        cache.clear()
