"""The mrLoadRet *view* and the viewGet / viewSet entry points.

A :class:`View` wraps the MATLAB view struct (``view.s``) and lives in ``mlr.views``. Use::

    from mrpytools.core.view import new_view, view_get, view_set
    v = new_view()                                  # newView
    view_get(v, 'nScans', 2)                        # viewGet(v,'nScans',2)
    view_set(v, 'curScan', 3)                       # v = viewSet(v,'curScan',3)
    v.get('scan2mag', 1, 'Averages'); v.set('curGroup', 'Averages')
    v.cur_scan, v.n_scans                           # snake_case aliases for argument-less params
    v.cur_scan = 2

Parameter names are MATLAB's (case-insensitive; underscores are ignored by the snake_case
aliases). Numbers (scans, groups, bases, ROIs, analyses, overlays) are 1-based as in MATLAB.
Getters return ``None`` where MATLAB returns ``[]``.

In-memory representation of view fields (converted to/from MATLAB by
:meth:`View.to_matlab` / :meth:`View.from_matlab`):

==================  ================================================  ======================
field               in memory                                         MATLAB
==================  ================================================  ======================
baseVolumes, ROIs   MatStructArray (0x0 when empty)                   struct array
analyses            list of analysis MatStructs                       1xN cell
loadedAnalyses      list (per group) of list-of-analyses or None      1xnGroups cell
roiGroup            list of str                                       cellstr
groupScanNum        numpy (1,nGroups) float array or None             double row
groupSettings       MatStructArray or None                            struct array
others              as in MATLAB                                      —
==================  ================================================  ======================
"""

from __future__ import annotations

import importlib

import numpy as np

from ..io.matfile import MatStruct, MatStructArray, as_list, is_empty
from ..mlab import cell_row
from . import memo
from .mlr import mlr, mr_globals, close_session
from .registry import GETTERS, SETTERS, GETTER_DOCS, SETTER_DOCS
from .validate import isview

__all__ = ["View", "new_view", "delete_view", "view_get", "view_set", "view_set_tf",
           "ViewParamError", "HANDLER_MODULES", "empty_struct_array", "to_cell", "from_cell"]

# modules that register view_get / view_set handlers
HANDLER_MODULES = [
    "mrpytools.core.viewget_core",
    "mrpytools.core.viewget_session",
    "mrpytools.core.viewget_base_roi",
    "mrpytools.core.viewget_analysis",
    "mrpytools.core.viewset_session",
    "mrpytools.core.viewset_analysis",
    "mrpytools.core.caches",
]
_loaded = False


def _ensure_handlers():
    global _loaded
    if not _loaded:
        _loaded = True
        for m in HANDLER_MODULES:
            importlib.import_module(m)


class ViewParamError(KeyError):
    """Unknown view_get / view_set parameter."""


# ----------------------------------------------------------------------------------------------
# cell helpers
# ----------------------------------------------------------------------------------------------
def empty_struct_array(fields=()) -> MatStructArray:
    """MATLAB ``struct([])`` (0x0 struct array)."""
    return MatStructArray([], list(fields), (0, 0))


def to_cell(lst, empty_shape=(0, 0)) -> np.ndarray:
    """Python list -> MATLAB 1xN cell (object ndarray); empty -> 0x0 cell ``{}``."""
    if not lst:
        return np.empty(empty_shape, dtype=object)
    return cell_row(lst)


def from_cell(c) -> list:
    """MATLAB cell (object ndarray) / [] -> Python list (linear order)."""
    if c is None:
        return []
    if isinstance(c, list):
        return c
    if isinstance(c, np.ndarray) and c.dtype == object:
        return list(c.ravel(order="F"))
    return [c]


# ----------------------------------------------------------------------------------------------
class View:
    """A mrLoadRet view. ``view.s`` is the MATLAB view struct (MatStruct)."""

    __slots__ = ("s",)

    def __init__(self, s: MatStruct):
        object.__setattr__(self, "s", s)

    @property
    def view_num(self) -> int:
        return int(self.s.viewNum)

    # MATLAB-style access ---------------------------------------------------------------
    def get(self, param, *args):
        return view_get(self, param, *args)

    def set(self, param, val=None, *args):
        view_set(self, param, val, *args)
        return self

    # snake_case aliases ----------------------------------------------------------------
    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        _ensure_handlers()
        key = name.replace("_", "").lower()
        if key in GETTERS:
            return view_get(self, key)
        raise AttributeError(f"View has no attribute or view_get parameter '{name}'")

    def __setattr__(self, name, value):
        if name == "s":
            object.__setattr__(self, name, value)
            return
        _ensure_handlers()
        key = name.replace("_", "").lower()
        if key in SETTERS:
            view_set(self, key, value)
        else:
            raise AttributeError(f"no view_set parameter '{name}'")

    def __repr__(self):
        try:
            return f"<View {self.view_num}: group {self.s.curGroup}, scan {self.s.curScan}, base {self.s.curBase}>"
        except Exception:
            return "<View>"

    def __dir__(self):
        _ensure_handlers()
        return list(super().__dir__())

    # conversion -------------------------------------------------------------------------
    def to_matlab(self) -> MatStruct:
        """The view struct in MATLAB form (for mrLastView.mat)."""
        s = self.s.copy(deep=False)
        s.analyses = to_cell(list(self.s.analyses or []))
        la = self.s.get("loadedAnalyses")
        if isinstance(la, list):
            s.loadedAnalyses = to_cell([to_cell(x) if isinstance(x, list) else x for x in la])
        rg = self.s.get("roiGroup")
        if isinstance(rg, list):
            s.roiGroup = to_cell(rg)
        return s

    @classmethod
    def from_matlab(cls, s: MatStruct) -> "View":
        """Wrap a MATLAB view struct (e.g. from mrLastView.mat), converting cells to lists."""
        s = s.copy(deep=False)
        s.analyses = from_cell(s.get("analyses"))
        if "loadedAnalyses" in s:
            s.loadedAnalyses = [from_cell(x) if isinstance(x, np.ndarray) and x.dtype == object else x
                                for x in from_cell(s.loadedAnalyses)]
        if "roiGroup" in s:
            s.roiGroup = [str(x) for x in from_cell(s.roiGroup)]
        for f in ("baseVolumes", "ROIs", "groupSettings"):
            x = s.get(f)
            if isinstance(x, MatStruct):
                s[f] = MatStructArray([x], x.fieldnames, (1, 1))
            elif f != "groupSettings" and x is None:
                s[f] = empty_struct_array()
        return cls(s)


# ----------------------------------------------------------------------------------------------
def new_view(view_type: str = "Volume", home_dir=None) -> View | None:
    """newView: create a view on the open session (opening ``home_dir`` / cwd if needed)."""
    _ensure_handlers()
    mr_globals(home_dir)
    if not mlr.is_open:
        mlr.disp("(newView) Could not open a view (no session)")
        return None
    view_num = len(mlr.views) + 1
    s = MatStruct()
    s.viewNum = float(view_num)
    s.viewType = view_type
    s.baseVolumes = empty_struct_array()
    s.curBase = None
    s.analyses = []
    s.curAnalysis = None
    s.ROIs = empty_struct_array()
    s.curROI = None
    s.prevROIcoords = ""  # '' marks "never set" (MATLAB trick)
    s.showROIs = "all"
    s.curGroup = 1.0
    s.curScan = 1.0
    s.figure = None
    s.curslice = MatStruct(baseCoords=None, overlayCoords=None)
    tf, s, _ = isview(s)
    s.loadedAnalyses = []
    s.roiGroup = []
    v = View(s)
    mlr.views.append(v)
    mlr.caches.append(None)
    view_set(v, "roiCache", "init")
    view_set(v, "overlayCache", "init")
    view_set(v, "baseCache", "init")
    return v


def delete_view(v, keep_session=False):
    """deleteView: remove the view; closing the last view clears the global state (MATLAB's
    deleteView of the last view clears MLR -- the session closed: core/mlr.py close_session) --
    unless ``keep_session`` (port only): then the session stays open with no view, as a script
    opened it (analysis/dispoverlay.py's temporary view: the script's next call needs its
    session, which MATLAB's mrGlobals would reload from the current folder). The memo caches
    are emptied as well (they may hold the deleted view's arrays). The panels plugins added to
    the view's window are taken out of ``mlr.panels`` first, each with a 'removed' event to the
    panel listeners (core/panels.py remove_panels)."""
    n = v if isinstance(v, (int, np.integer)) else (v.view_num if isinstance(v, View) else None)
    if n is None or n < 1 or n > len(mlr.views) or mlr.views[n - 1] is None:
        mlr.warn(f"(deleteView) View number {n} does not exist.")
        return
    if mlr.panels:
        from .panels import remove_panels
        remove_panels(int(n))
    mlr.views[n - 1] = None
    mlr.caches[n - 1] = None
    memo.clear_all()
    if not mlr.live_views() and not keep_session:
        close_session()


def _resolve(view):
    if view is None or isinstance(view, View):
        return view
    if isinstance(view, (int, np.integer, float)) and not isinstance(view, bool):
        n = int(view)
        if 1 <= n <= len(mlr.views):
            return mlr.views[n - 1]
        return None
    raise TypeError(f"not a view: {view!r}")


def view_get(view, param: str, *args):
    """viewGet(view, param, varargin...). ``view`` may be a View, a view number or None."""
    _ensure_handlers()
    key = param.lower()
    if args and isinstance(args[0], str) and args[0].lower() in ("help", "?") and len(args) == 1:
        print(GETTER_DOCS.get(key, (param, "no viewGet for " + param))[1])
        return None
    f = GETTERS.get(key)
    if f is None:
        raise ViewParamError(f"(viewGet) No viewGet for {param}")
    return f(_resolve(view), key, args)


def view_set_tf(view, param: str, val=None, *args):
    """viewSet returning (view, tf) like MATLAB's ``[view tf] = viewSet(...)``."""
    _ensure_handlers()
    v = _resolve(view)
    if v is None:
        raise ValueError("(viewSet) No view specified.")
    key = param.lower()
    f = SETTERS.get(key)
    if f is None:
        mlr.warn(f"(viewSet) Unknown parameter {param}")
        return v, False
    tf = f(v, key, val, args)
    return v, (True if tf is None else bool(tf))


def view_set(view, param: str, val=None, *args):
    """viewSet(view, param, val, varargin...). Modifies the view in place and returns it."""
    return view_set_tf(view, param, val, *args)[0]
