"""Parameter registry for view_get / view_set and the argument helpers viewGet.m uses.

Ports register functions with decorators; names are MATLAB's lower-case aliases::

    @getter("nscans", "numberofscans", "numscans")
    def _nscans(v, param, args):
        g = get_group(v, args)
        ...

    @setter("currentscan", "curscan")
    def _set_curscan(v, param, val, args):
        ...

* ``v`` is the :class:`~mrpytools.core.view.View` (or ``None`` for session-level getters),
* ``param`` the name as called (some MATLAB cases behave differently per alias),
* ``args`` MATLAB's ``varargin`` as a tuple (``None`` entries stand for MATLAB ``[]``).

All scan/group/base/ROI/analysis/overlay *numbers* are MATLAB 1-based, exactly as in viewGet.
"""

from __future__ import annotations

GETTERS: dict = {}
SETTERS: dict = {}
GETTER_DOCS: dict = {}
SETTER_DOCS: dict = {}

__all__ = ["getter", "setter", "GETTERS", "SETTERS", "arg", "nargs", "is_empty_arg",
           "get_group", "get_scan_and_group", "get_base_num", "get_roi_num",
           "set_get_scan_and_group", "set_get_base_num"]


def _register(table, docs, names, f):
    for n in names:
        key = n.lower()
        if key in table and table[key] is not f:
            raise ValueError(f"parameter '{key}' registered twice "
                             f"({table[key].__module__}.{table[key].__name__} and {f.__module__}.{f.__name__})")
        table[key] = f
        docs[key] = (names[0], f.__doc__ or "")
    return f


def getter(*names):
    """Register a view_get handler for the given MATLAB parameter names (case-insensitive)."""
    def deco(f):
        return _register(GETTERS, GETTER_DOCS, names, f)
    return deco


def setter(*names):
    """Register a view_set handler for the given MATLAB parameter names (case-insensitive)."""
    def deco(f):
        return _register(SETTERS, SETTER_DOCS, names, f)
    return deco


# ----------------------------------------------------------------------------------------------
# varargin helpers
# ----------------------------------------------------------------------------------------------
def _is_empty(x) -> bool:
    if x is None:
        return True
    if isinstance(x, str):
        return x == ""
    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            return x.size == 0
    except ImportError:  # pragma: no cover
        pass
    if isinstance(x, (list, tuple)):
        return len(x) == 0
    return False


is_empty_arg = _is_empty


def nargs(args) -> int:
    """length(varargin)."""
    return len(args)


def arg(args, i, default=None):
    """varargin{i} (1-based) or ``default`` when absent (an explicit ``[]``/None is returned as None)."""
    if len(args) >= i:
        return args[i - 1]
    return default


def _scalar(x):
    """MATLAB numeric scalar -> Python int if integral, else float (vectors returned as is)."""
    import numpy as np
    if isinstance(x, (bool, np.bool_)):
        return int(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return int(x) if float(x).is_integer() else float(x)
    if isinstance(x, np.ndarray) and x.size == 1:
        return _scalar(x.reshape(()).item())
    return x


def get_group(v, args, argnum: int = 1):
    """viewGet's getGroup: group number from varargin{argnum} (number or name) or current group."""
    from .view import view_get
    g = arg(args, argnum)
    if _is_empty(g):
        g = view_get(v, "currentGroup")
    if isinstance(g, str):
        g = view_get(v, "groupNum", g)
    return _scalar(g)


def get_scan_and_group(v, args, param=None, argnum: int = 1):
    """viewGet's getScanAndGroup: (scan, group) from varargin{argnum}, varargin{argnum+1}."""
    from .view import view_get
    s = arg(args, argnum)
    if _is_empty(s):
        s = view_get(v, "curScan")
    g = args[argnum] if len(args) > argnum else None
    if _is_empty(g):
        g = view_get(v, "currentGroup")
    if isinstance(g, str):
        gnum = view_get(v, "groupNum", g)
        if gnum is None:
            from .mlr import mlr
            mlr.disp(f"(viewGet:getScanAndGroup) Unknown group: {g}")
        g = gnum
    return _scalar(s), _scalar(g)


def get_base_num(v, args, argnum: int = 1, want_base: bool = False):
    """viewGet's getBaseNum: base number from varargin{argnum} or the current base.

    With ``want_base=True`` returns ``(b, baseVolume)`` (baseVolume None if out of range)."""
    from .view import view_get
    b = arg(args, argnum)
    if _is_empty(b):
        b = view_get(v, "currentBase")
    b = _scalar(b)
    if want_base:
        return b, view_get(v, "baseVolume", b)
    return b


def get_roi_num(v, args, argnum: int = 1):
    """viewGet's getRoiNum: ROI number from varargin{argnum} (number or name) or current ROI."""
    from .view import view_get
    r = arg(args, argnum)
    if not _is_empty(r) and isinstance(r, str):
        name = r
        r = view_get(v, "roiNum", r)
        if r is None:
            raise AssertionError(f"no roi {name} found")
    if _is_empty(r):
        r = view_get(v, "currentROI")
    return _scalar(r)


def set_get_scan_and_group(v, args):
    """viewSet's getScanAndGroup (slightly different from viewGet's: scan defaults only when
    varargin is absent, not when empty)."""
    from .view import view_get
    s = view_get(v, "curScan") if len(args) == 0 else args[0]
    g = args[1] if len(args) > 1 else None
    if _is_empty(g):
        g = view_get(v, "currentGroup")
    if isinstance(g, str):
        g = view_get(v, "groupNum", g)
    return _scalar(s), _scalar(g)


def set_get_base_num(v, args):
    """viewSet's getBaseNum: varargin{1} or the current base."""
    from .view import view_get
    if len(args) == 0:
        return _scalar(view_get(v, "currentBase"))
    return _scalar(args[0])
