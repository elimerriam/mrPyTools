"""view_set parameters for analyses, overlays, ROIs and misc GUI state, plus reconcile_analyses.

Ported from mrLoadRet/View/viewSet.m, cases ``newanalysis`` (line ~1292) to the end of the main
switch (``callback``), except roicache/basecache/overlaycache (core/caches.py), and the
subfunction ``reconcileAnalyses`` (public :func:`reconcile_analyses`, used by viewSet
newScan/deleteScan in viewset_session.py).

Conventions (notes/05_phase1_design.md):

* setters mutate ``v.s`` in place and return ``None`` (``False`` for MATLAB's ``tf = 0``).
* Copy-on-write: a struct that is changed (analysis, overlay, ROI, curslice) is replaced by a
  shallow copy carrying the change, so values previously returned by view_get are not
  modified behind the caller's back (MATLAB value semantics).
* Stored indices (curAnalysis, curOverlay, curROI) are stored as MATLAB doubles: ``float`` for
  a scalar, ``(1, n)`` float array for a multiple selection, ``None`` for ``[]``.
* MATLAB ``s(k).field = x`` on a struct array grows the array when ``k > numel(s)``; this is
  reproduced (:func:`_sa_set_field`).
* mrErrorDlg -> :class:`MatlabError`; mrWarnDlg -> ``mlr.warn``; disp -> ``mlr.disp``;
  mrParamsDialog -> ``mlr.ask(title, paramsInfo, default_dict)``.
* ``mrInterrogator('updateInterrogator', ...)`` is GUI-only: when ``mlr.interrogator`` has an
  entry for the view, the optional hook ``mlr.update_interrogator(viewNum, name)`` is called.
"""

from __future__ import annotations

import numpy as np

from ..io.matfile import MatStruct, MatStructArray, as_list, is_empty
from ..analysis.reconcile import feval, isequal
from .mlr import mlr, as_struct_array
from .mlrutil import datestr_now, jet, hot, hsv, gray, color2rgb, _hsv2rgb
from .prefs import get_pref
from .registry import setter, _scalar
from .validate import isanalysis, isoverlay, isroi, isview
from .view import view_get, view_set, to_cell
from .viewget_analysis import MatlabError

__all__ = ["reconcile_analyses", "eval_colormap", "register_colormap", "COLORMAP_FUNCTIONS"]


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def _nums(x) -> list:
    """Numeric value (or None) -> list of floats in MATLAB linear order."""
    if x is None:
        return []
    if isinstance(x, str):
        return [float(ord(c)) for c in x]
    if isinstance(x, (list, tuple)):
        return [float(e) for e in x]
    a = np.asarray(x)
    if a.dtype == object:
        return [float(e) for e in a.ravel(order="F")]
    return [float(e) for e in a.astype(float).ravel(order="F")]


def _ints(x) -> list:
    return [int(round(e)) for e in _nums(x)]


def _first(x) -> int:
    """First element of an index (MATLAB cs-list / scalar use)."""
    return _ints(x)[0]


def _store_idx(x):
    """Index as MATLAB stores it: float scalar, (1,n) float row, or None."""
    if is_empty(x):
        return None
    vals = _nums(x)
    if len(vals) == 1:
        return float(vals[0])
    return np.array([vals], dtype=float)


def _mif(cond_vals) -> bool:
    """MATLAB ``if x``: true iff non-empty and all non-zero."""
    a = np.asarray(cond_vals, dtype=bool)
    return bool(a.size > 0 and np.all(a))


def _in_range(x, lo_exclusive, hi) -> bool:
    """MATLAB ``if (x > lo) & (x <= hi)`` (empty -> false; hi None -> false)."""
    if hi is None:
        return False
    a = np.asarray(_nums(x))
    return _mif((a > lo_exclusive) & (a <= float(hi)))


def _eq_true(a, b) -> bool:
    """MATLAB ``if a == b`` for numeric index values (empty -> false)."""
    x, y = np.asarray(_nums(a)), np.asarray(_nums(b))
    if x.size == 0 or y.size == 0:
        return False
    if x.size != y.size and x.size != 1 and y.size != 1:
        return False  # MATLAB: dimension mismatch error
    return bool(np.all(x == y))


def _no_varargin(args) -> bool:
    """ieNotDefined('varargin'): varargin is empty (an explicit [] counts as defined)."""
    return len(args) == 0


def _mshape(x) -> tuple:
    """MATLAB ``size`` (trailing singleton dims beyond 2 dropped)."""
    if x is None:
        return (0, 0)
    a = np.asarray(x)
    shp = list(a.shape)
    if len(shp) == 0:
        shp = [1, 1]
    elif len(shp) == 1:
        shp = [1, shp[0]]
    while len(shp) > 2 and shp[-1] == 1:
        shp.pop()
    return tuple(int(s) for s in shp)


def _clist(c) -> list:
    if c is None:
        return []
    if isinstance(c, (list, tuple)):
        return list(c)
    if isinstance(c, np.ndarray):
        if c.dtype == object:
            return list(c.ravel(order="F"))
        if c.size == 0:
            return []
    raise TypeError("Cell contents reference from a non-cell array object.")


def _cell_set(c, k: int, value) -> np.ndarray:
    """MATLAB ``c{k} = value`` returning a new 1xN cell (grows with [])."""
    lst = _clist(c)
    while len(lst) < k:
        lst.append(None)
    lst[k - 1] = value
    out = np.empty((1, len(lst)), dtype=object)
    for i, x in enumerate(lst):
        out[0, i] = x
    if isinstance(c, np.ndarray) and c.dtype == object and c.ndim == 2 and c.shape[1] == 1 and c.shape[0] > 1:
        out = out.reshape(-1, 1)
    return out


def _sa_copy(sa) -> MatStructArray:
    if sa is None:
        return MatStructArray([], [], (0, 0))
    if isinstance(sa, MatStruct):
        sa = as_struct_array(sa)
    return sa.copy(deep=False)


def _sa_grow(sa: MatStructArray, k: int):
    while len(sa) < k:
        sa.append(MatStruct({f: None for f in sa.fieldnames}))


def _sa_set_field(sa, k: int, field: str, value) -> MatStructArray:
    """MATLAB ``sa(k).field = value``: returns a new struct array (elements shallow-copied)."""
    new = _sa_copy(sa)
    _sa_grow(new, k)
    new.add_field(field)
    new[k - 1][field] = value
    return new


def _copy_fields(s1: MatStruct, s2, k: int) -> MatStructArray:
    """copyFields(struct1, struct2, k): struct2(k).(f) = struct1.(f) for every field of struct1."""
    new = _sa_copy(s2)
    _sa_grow(new, k)
    for f in s1.keys():
        new.add_field(f)
    el = new[k - 1]
    for f, x in s1.items():
        el[f] = x
    return new


def _sa_subset(sa: MatStructArray, idx: list) -> MatStructArray:
    """``sa(idx)`` for a vector struct array (keeps orientation; empty -> 1x0)."""
    lst = as_list(sa)
    elems = [lst[i - 1] for i in idx]
    shp = getattr(sa, "shape", (1, len(lst)))
    column = len(shp) == 2 and shp[1] == 1 and shp[0] > 1
    fields = sa.fieldnames if isinstance(sa, MatStructArray) else list(sa.keys())
    if column:
        return MatStructArray(elems, fields, (len(elems), 1))
    return MatStructArray(elems, fields, (1, len(elems)))


def _analysis(v, a: int) -> MatStruct:
    an = v.s.analyses
    if a < 1 or a > len(an):
        raise IndexError(f"Index exceeds the number of array elements ({len(an)}).")
    return an[a - 1]


def _set_analysis_field(v, a, field, value):
    """view.analyses{a}.(field) = value (copy-on-write)."""
    a = _first(a)
    an = _analysis(v, a).copy(deep=False)
    an[field] = value
    v.s.analyses[a - 1] = an


def _set_overlay_field(v, a, o, field, value):
    """view.analyses{a}.overlays(o).(field) = value."""
    a = _first(a)
    an = _analysis(v, a)
    _set_analysis_field(v, a, "overlays", _sa_set_field(an.overlays, int(o), field, value))


def _get_overlay_field(v, a, o, field):
    return as_list(_analysis(v, _first(a)).overlays)[int(o) - 1].get(field)


def _set_roi_field(v, r, field, value):
    """view.ROIs(r).(field) = value (grows the struct array like MATLAB)."""
    v.s.ROIs = _sa_set_field(v.s.ROIs, int(r), field, value)


def _overlays_nonempty(v, a) -> bool:
    return not is_empty(_analysis(v, _first(a)).overlays)


def _update_interrogator(v):
    """``if isfield(MLR,'interrogator') && viewNum <= length(MLR.interrogator)``
    ``mrInterrogator('updateInterrogator', viewNum, viewGet(view,'interrogator'))``"""
    vn = v.view_num
    if isinstance(mlr.interrogator, dict) and vn in mlr.interrogator:
        hook = getattr(mlr, "update_interrogator", None)
        if callable(hook):
            hook(vn, view_get(v, "interrogator"))


def _cur_analysis(v):
    return view_get(v, "currentAnalysis")


def _analysis_num_arg(v, args):
    """``if ieNotDefined('varargin') analysisNum = currentAnalysis else varargin{1}``"""
    return _cur_analysis(v) if _no_varargin(args) else args[0]


def _overlay_num_arg(v, args, cur=None):
    if _no_varargin(args):
        return view_get(v, "currentOverlay") if cur is None else cur
    return args[0]


def _overlay_target_ok(v, a, o) -> bool:
    """``~isempty(analysisNum) & ~isempty(overlayNum) & ~isempty(view.analyses{a}.overlays)``"""
    return (not is_empty(a)) and (not is_empty(o)) and _overlays_nonempty(v, a)


# ----------------------------------------------------------------------------------------------
# reconcileAnalyses (subfunction of viewSet)
# ----------------------------------------------------------------------------------------------
def reconcile_analyses(v):
    """reconcileAnalyses: re-reconcile all analyses/overlays of the view (and of the other views
    showing the same group) with the current scans; called by viewSet newScan / deleteScan."""
    curgroup = view_get(v, "currentGroup")
    cur_group_name = view_get(v, "groupName", curgroup)

    for a in range(1, (view_get(v, "numberofAnalyses") or 0) + 1):
        rf = view_get(v, "reconcilefunction", a)
        aparams = view_get(v, "analysisParams", a)
        if "d" in v.s.analyses[a - 1]:
            p, d = feval(rf, cur_group_name, aparams, v.s.analyses[a - 1].d)
            _set_analysis_field(v, a, "params", p)
            _set_analysis_field(v, a, "d", d)
        else:
            _set_analysis_field(v, a, "params", feval(rf, cur_group_name, aparams)[0])
        for ov in range(1, (view_get(v, "numberofOverlays", a) or 0) + 1):
            overlay = view_get(v, "overlay", ov, a)
            if not is_empty(overlay):
                orf = view_get(v, "overlayReconcileFunction", ov, a)
                oparams = view_get(v, "overlayParams", ov, a)
                # MATLAB quirk: viewGet overlaydata fills scans without data with NaN(scanDims)
                odata = view_get(v, "overlaydata", None, ov, a)
                params, data = feval(orf, cur_group_name, oparams, odata)
                _set_overlay_field(v, a, ov, "params", params)
                _set_overlay_field(v, a, ov, "data", to_cell(data) if isinstance(data, list) else data)

    # Do the same for all the other views
    for vn in range(1, len(mlr.views) + 1):
        if vn == v.view_num:
            continue
        ov_view = mlr.views[vn - 1]
        if ov_view is None or not isview(ov_view.s)[0]:
            continue
        group = view_get(ov_view, "currentGroup")
        if group == curgroup:
            for a in range(1, (view_get(ov_view, "numberofAnalyses") or 0) + 1):
                rf = view_get(ov_view, "reconcilefunction", a)
                aparams = view_get(ov_view, "analysisParams", a)
                # MATLAB quirk: for the other views the d field is not reconciled
                _set_analysis_field(ov_view, a, "params", feval(rf, cur_group_name, aparams)[0])
                for ov in range(1, (view_get(ov_view, "numberofOverlays", a) or 0) + 1):
                    overlay = view_get(ov_view, "overlay", ov, a)
                    if not is_empty(overlay):
                        orf = view_get(ov_view, "overlayReconcileFunction", ov, a)
                        oparams = view_get(ov_view, "overlayParams", ov, a)
                        odata = view_get(ov_view, "overlaydata", None, ov, a)
                        params, data = feval(orf, cur_group_name, oparams, odata)
                        _set_overlay_field(ov_view, a, ov, "params", params)
                        _set_overlay_field(ov_view, a, ov, "data",
                                           to_cell(data) if isinstance(data, list) else data)
    return v


# ----------------------------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------------------------
@setter("newanalysis")
def _set_newanalysis(v, param, val, args):
    """view = viewSet(view,'newanalysis',analysisStructure);"""
    check, analysis = isanalysis(val)
    if not check:
        mlr.warn("(viewSet:newAnalysis) Invalid analysis")
    cur_group_num = view_get(v, "currentGroup")
    cur_group_name = view_get(v, "groupName", cur_group_num)
    # MATLAB quirk: only a warning; the analysis is installed anyway
    if analysis.groupName != cur_group_name:
        mlr.warn("(viewSet:newAnalysis) Analysis is incompatible with group: " + str(cur_group_name))
    # Reconcile analysis params with group
    if "d" in analysis and not is_empty(analysis.d):
        analysis.params, analysis.d = feval(analysis.reconcileFunction, cur_group_name,
                                            analysis.params, analysis.d)
    else:
        analysis.params = feval(analysis.reconcileFunction, cur_group_name, analysis.params)[0]
    # replace an analysis of the same name (the last match), else append
    new_name = analysis.name
    new_num = None
    n_analyses = view_get(v, "numberofAnalyses") or 0
    for num in range(1, n_analyses + 1):
        if view_get(v, "analysisName", num) == new_name:
            new_num = num
    if new_num is None:
        new_num = n_analyses + 1
    # grab overlays to reinstall later
    overlays = analysis.overlays
    analysis.overlays = None
    if v.s.analyses is None:
        v.s.analyses = []
    if new_num == len(v.s.analyses) + 1:
        v.s.analyses.append(analysis)
    else:
        v.s.analyses[new_num - 1] = analysis
    mlr.gui_set(v, "analysisPopup", view_get(v, "analysisNames"))
    view_set(v, "curanalysis", new_num)
    # reinstall overlays
    view_set(v, "newOverlay", overlays)
    _update_interrogator(v)
    view_set(v, "overlayCache", "init")
    if isinstance(val, MatStruct) and "curOverlay" in val:
        view_set(v, "currentOverlay", val.curOverlay)


@setter("interrogator")
def _set_interrogator(v, param, val, args):
    """view = viewSet(view,'interrogator',interrogator);"""
    num_analyses = view_get(v, "numberofAnalyses")
    cur_analysis = _cur_analysis(v)
    if not is_empty(cur_analysis) and _in_range(cur_analysis, 0, num_analyses):
        cur_overlay = view_get(v, "currentOverlay")
        if not is_empty(cur_overlay) and _in_range(cur_overlay, 0, view_get(v, "numOverlays")):
            for o in _ints(cur_overlay):
                _set_overlay_field(v, cur_analysis, o, "interrogator", val)


@setter("deleteanalysis")
def _set_deleteanalysis(v, param, val, args):
    """view = viewSet(view,'deleteAnalysis',analysisNum);  (several at once allowed)"""
    analysis_num = _ints(val)
    num_analyses = view_get(v, "numberofAnalyses") or 0
    cur_analysis = _cur_analysis(v)
    if is_empty(cur_analysis):
        return
    keep = [i for i in range(1, num_analyses + 1) if i not in analysis_num]
    v.s.analyses = [v.s.analyses[i - 1] for i in keep]
    num_analyses = view_get(v, "numberofAnalyses") or 0
    if _mif(np.asarray(_nums(cur_analysis)) > num_analyses):
        view_set(v, "currentAnalysis", num_analyses)
    string_list = view_get(v, "analysisNames")
    if is_empty(string_list):
        string_list = ["none"]
    mlr.gui_set(v, "analysisPopup", string_list)


@setter("currentanalysis", "curanalysis")
def _set_curanalysis(v, param, val, args):
    """view = viewSet(view,'currentAnalysis',analysisNum);"""
    analysis_num = val
    num_analyses = view_get(v, "numberofAnalyses")
    if _in_range(analysis_num, 0, num_analyses):
        v.s.curAnalysis = _store_idx(analysis_num)
        mlr.gui_set(v, "analysis", analysis_num)
    else:
        v.s.curAnalysis = None
        mlr.gui_set(v, "analysis", 1)
    string_list = view_get(v, "overlayNames", analysis_num)
    if is_empty(string_list):
        string_list = ["none"]
    mlr.gui_set(v, "overlayPopup", string_list)
    mlr.gui_set(v, "clippingoverlays", 1)
    mlr.gui_set(v, "clipAcrossOverlays", view_get(v, "clipAcrossOverlays", val))
    cur_overlay = view_get(v, "currentOverlay", analysis_num)
    view_set(v, "currentOverlay", cur_overlay)
    _update_interrogator(v)


@setter("analysisinterrogator")
def _set_analysisinterrogator(v, param, val, args):
    """view = viewSet(view,'analysisInterrogator',interrogatorName,[analysisNum]);"""
    analysis_num = _analysis_num_arg(v, args)
    if not is_empty(analysis_num):
        # MATLAB quirk: loops over the overlays of the *current* analysis
        for i in range(1, (view_get(v, "nOverlays") or 0) + 1):
            _set_overlay_field(v, analysis_num, i, "interrogator", val)


@setter("clipacrossoverlays")
def _set_clipacrossoverlays(v, param, val, args):
    """view = viewSet(view,'clipAcrossOverlays',value,[analysisNum]);"""
    analysis_num = _analysis_num_arg(v, args)
    if not is_empty(analysis_num):
        _set_analysis_field(v, analysis_num, "clipAcrossOverlays", val)
        mlr.gui_set(v, "clipAcrossOverlays", val)


@setter("analysisname")
def _set_analysisname(v, param, val, args):
    """view = viewSet(view,'analysisname',nameString,[analysisNum]);"""
    analysis_num = _analysis_num_arg(v, args)
    if not is_empty(analysis_num):
        _set_analysis_field(v, analysis_num, "name", val)
        mlr.gui_set(v, "analysisPopup", view_get(v, "analysisNames"))


def _analysis_field_setter(field, doc):
    def f(v, param, val, args):
        analysis_num = _analysis_num_arg(v, args)
        if not is_empty(analysis_num):
            _set_analysis_field(v, analysis_num, field, val)
    f.__doc__ = doc
    f.__name__ = "_set_analysis_" + field
    return f


setter("analysisguifunction")(_analysis_field_setter(
    "guiFunction", "view = viewSet(view,'analysisGUIFunction',GUIFunctionString,[analysisNum]);"))
setter("analysismergefunction")(_analysis_field_setter(
    "mergeFunction", "view = viewSet(view,'analysisMergeFunction',mergeFunctionString,[analysisNum]);"))
setter("analysisreconcilefunction")(_analysis_field_setter(
    "reconcileFunction", "view = viewSet(view,'analysisReconcileFunction',reconcileFunctionString,[analysisNum]);"))
setter("analysistype")(_analysis_field_setter(
    "type", "view = viewSet(view,'analysisType',typeString,[analysisNum]);"))


# ----------------------------------------------------------------------------------------------
# Overlay (parameter map)
# ----------------------------------------------------------------------------------------------
@setter("newd")
def _set_newd(v, param, val, args):
    """view = viewSet(view,'newd',dStructure,scanNum,[analysisNum]);"""
    if _no_varargin(args):
        raise MatlabError("(viewSet:newd) No passed in scanNum")
    scan_num = args[0]
    anum = view_get(v, "curAnalysis") if len(args) == 1 else args[1]
    if _in_range(anum, 0, view_get(v, "numAnalyses")):
        if _in_range(scan_num, 0, view_get(v, "nScans")):
            a = _first(anum)
            d = _analysis(v, a).get("d")
            _set_analysis_field(v, a, "d", _cell_set(d, _first(scan_num), val))
        else:
            raise MatlabError("(viewSet:newd) Scan %s out of range" % scan_num)
    else:
        raise MatlabError("(viewSet:newd) Analysis %s out of range" % anum)


@setter("newoverlay")
def _set_newoverlay(v, param, val, args):
    """view = viewSet(view,'newoverlay',overlayStructure,[analysisNum]);"""
    analysis_num = _analysis_num_arg(v, args)
    analysis = view_get(v, "analysis", analysis_num)
    if analysis is None:
        # MATLAB errors on analysis.name
        raise MatlabError("(viewSet:newOverlay) No analysis to install overlays into")
    mlr.disp("(viewSet:newOverlay) Installing overlays for " + str(analysis.name))
    n_overlays = view_get(v, "numberofOverlays", analysis_num) or 0
    new_overlay_num = n_overlays
    for ov_in in as_list(val):
        check, overlay = isoverlay(ov_in)
        if not check:
            name = overlay.name if isinstance(overlay, MatStruct) and "name" in overlay else "[unknown]"
            mlr.warn("(viewSet:newOverlay) Cannot install overlay " + str(name)
                     + " because it is invalid (One or more mandatory fields are undefined)")
            continue
        group_name = overlay.groupName
        group_num = view_get(v, "groupnum", group_name)
        n_scans = view_get(v, "nScans", group_num)
        if overlay.groupName != analysis.groupName:
            mlr.warn("(viewSet:newOverlay) Cannot install overlay " + str(overlay.name)
                     + " because it is incompatible with group: " + str(group_name))
            continue
        # reconcile overlay data and params with tseries files
        params, data = feval(overlay.reconcileFunction, group_name, overlay.params, overlay.data)
        overlay.params = params
        single = get_pref("defaultPrecision") == "single"
        lst = []
        for d in _clist(data):
            # to save memory, overlays are kept as single precision if so preferred
            if single and d is not None:
                d = np.asarray(d, dtype=np.float32)
            lst.append(d)
        overlay.data = to_cell(lst) if lst else None
        if len(lst) != n_scans:
            if is_empty(data):
                mlr.warn("(viewSet:newOverlay) No data in overlay" + str(overlay.name))
            else:
                mlr.warn("(viewSet:newOverlay) Incorrect number of scans in overlay" + str(overlay.name))
            # MATLAB quirk: `return` leaves viewSet: remaining overlays, the GUI update and the
            # curOverlay setting are skipped
            return
        all_dims_match = True
        for s in range(1, n_scans + 1):
            overlay_dims = view_get(v, "dims", s, group_num)
            d = lst[s - 1]
            size = list(_mshape(d))
            if len(size) == 2:
                size.append(1)
            if not is_empty(d) and not isequal(np.array([size], dtype=float), overlay_dims):
                mlr.warn("(viewSet:newOverlay) Incorrect data array sizeoverlay in overlay" + str(overlay.name))
                all_dims_match = False
                break
        if not all_dims_match:
            continue
        # MATLAB quirk: names are looked up in the *current* analysis
        # (viewGet(view,'overlayNames',[],analysisNum) ignores analysisNum)
        names = view_get(v, "overlayNames", None, analysis_num) or []
        new_overlay_num = (names.index(overlay.name) + 1) if overlay.name in names else 0
        if new_overlay_num:
            # same name: merge data if params are identical
            old = view_get(v, "overlay", new_overlay_num, analysis_num)
            if isequal(overlay.params, old.params):
                old_data = _clist(old.data)
                for i, d in enumerate(lst):
                    if is_empty(d):
                        lst[i] = old_data[i]  # MATLAB errors if the old overlay has fewer scans
                overlay.data = to_cell(lst) if lst else None
        else:
            n_overlays += 1
            new_overlay_num = n_overlays
        a = _first(analysis_num)
        cur = _analysis(v, a).overlays
        if new_overlay_num == 1 and is_empty(cur):
            new_ovs = MatStructArray([overlay], overlay.fieldnames, (1, 1))
        else:
            new_ovs = _copy_fields(overlay, cur, new_overlay_num)
        _set_analysis_field(v, a, "overlays", new_ovs)

    overlay_names = view_get(v, "overlayNames", analysis_num)
    if is_empty(overlay_names):
        overlay_names = "none"
    mlr.gui_set(v, "overlayPopup", overlay_names)
    if new_overlay_num:
        view_set(v, "overlayCache", "clear", "_%i_%i_" % (_first(analysis_num), new_overlay_num))
        # MATLAB quirk: sets the current overlay of the *current* analysis
        view_set(v, "curOverlay", new_overlay_num)


@setter("deleteoverlay")
def _set_deleteoverlay(v, param, val, args):
    """view = viewSet(view,'deleteoverlay',overlayNum,[analysisNum]);  (several at once allowed)"""
    overlay_num = val
    analysis_num = _analysis_num_arg(v, args)
    numoverlays = view_get(v, "numberofoverlays", analysis_num) or 0
    curoverlay = view_get(v, "currentOverlay", analysis_num)
    if _overlay_target_ok(v, analysis_num, overlay_num):
        drop = _ints(overlay_num)
        keep = [i for i in range(1, numoverlays + 1) if i not in drop]
        a = _first(analysis_num)
        _set_analysis_field(v, a, "overlays", _sa_subset(_analysis(v, a).overlays, keep))
        numoverlays = view_get(v, "numberofoverlays", analysis_num) or 0
        if any(c > numoverlays for c in _nums(curoverlay)):
            # MATLAB quirk: sets the current overlay of the *current* analysis
            view_set(v, "currentOverlay", numoverlays)
        string_list = view_get(v, "overlayNames", analysis_num)
        if is_empty(string_list):
            string_list = ["none"]
        mlr.gui_set(v, "overlayPopup", string_list)


@setter("currentoverlay", "curoverlay")
def _set_curoverlay(v, param, val, args):
    """view = viewSet(view,'currentOverlay',overlayNum);  (number(s) or name(s))"""
    cur_overlay = view_get(v, "curOverlay")
    overlay_num = view_get(v, "overlayNum", val)
    analysis_num = _cur_analysis(v)
    num_analyses = view_get(v, "numberofAnalyses") or 0
    num_overlays = view_get(v, "numberofOverlays", analysis_num)
    # (MATLAB errors in the && when analysisNum is []; treated as false here)
    if num_analyses and not is_empty(analysis_num) and _in_range(analysis_num, 0, num_analyses):
        on = np.asarray(_nums(overlay_num))
        if (not is_empty(overlay_num) and num_overlays is not None
                and bool(np.any((on > 0) & (on <= num_overlays)))):
            _set_analysis_field(v, analysis_num, "curOverlay", _store_idx(overlay_num))
            mlr.gui_set(v, "overlay", overlay_num)
            gs = getattr(mlr, "gui_state", None)
            has_list = (not is_empty(view_get(v, "fignum")) and isinstance(gs, dict)
                        and "clippingOverlaysListbox" in gs)
            if not has_list:
                cur_clipping_overlay = val
            else:
                mlr.gui_set(v, "clippingOverlays", view_get(v, "clippingOverlayList"))
                cur_clipping_overlay = view_get(v, "curClippingOverlay")
            overlay_clip = view_get(v, "overlayClip", cur_clipping_overlay, analysis_num)
            overlay_range = view_get(v, "overlayRange", cur_clipping_overlay, analysis_num)
            mlr.gui_set(v, "overlayMinRange", overlay_range)
            mlr.gui_set(v, "overlayMaxRange", overlay_range)
            # FIX: MATLAB errors (overlayClip(1) of []) when val is a name and there is no GUI
            if not is_empty(overlay_clip):
                clip = _nums(overlay_clip)
                mlr.gui_set(v, "overlayMin", clip[0])
                mlr.gui_set(v, "overlayMax", clip[1])
            alpha = view_get(v, "overlayAlpha", _first(overlay_num), analysis_num)
            if is_empty(alpha):
                alpha = 1.0
            mlr.gui_set(v, "overlayAlpha", alpha)
            # (MATLAB relaunches an open 'Edit overlay parameters' dialog here: GUI only)
            if not isequal(cur_overlay, overlay_num):
                hook = getattr(mlr, "on_current_overlay_changed", None)
                if callable(hook):
                    hook(v)
        else:
            _set_analysis_field(v, analysis_num, "curOverlay", None)
            mlr.gui_set(v, "overlay", 1)
    else:
        mlr.gui_set(v, "overlay", 1)
    _update_interrogator(v)


@setter("overlaydatareplace")
def _set_overlaydatareplace(v, param, val, args):
    """v = viewSet(v,'overlayDataReplace',overlayData,[overlayName]);"""
    if _no_varargin(args):
        overlay_num = view_get(v, "currentOverlay")
    else:
        overlay_num = view_get(v, "overlayNum", args[0])
    if not is_empty(overlay_num):
        scan_dims = view_get(v, "scanDims")
        size = _mshape(val)
        if not isequal(scan_dims, np.array([size], dtype=float)):
            mlr.disp("(viewSet:overlayDataReplace) The passed in overlay has dims: %s, but should have "
                     "dimensions equal to the scan dims: %s"
                     % ("  ".join(str(s) for s in size), "  ".join(str(int(s)) for s in _nums(scan_dims))))
        else:
            analysis_num = _cur_analysis(v)
            scan_num = view_get(v, "curScan")
            if _overlay_target_ok(v, analysis_num, overlay_num):
                o = _first(overlay_num)
                data = _get_overlay_field(v, analysis_num, o, "data")
                _set_overlay_field(v, analysis_num, o, "data", _cell_set(data, int(scan_num), val))
                view_set(v, "overlayCache", "init")
    else:
        mlr.disp("(viewSet:overlayDataReplace) Unknown overlay")


@setter("overlayname")
def _set_overlayname(v, param, val, args):
    """view = viewSet(view,'overlayname',nameString,[overlayNum]);"""
    overlay_num = _overlay_num_arg(v, args)
    analysis_num = _cur_analysis(v)
    if _overlay_target_ok(v, analysis_num, overlay_num):
        _set_overlay_field(v, analysis_num, _first(overlay_num), "name", val)
        mlr.gui_set(v, "overlaypopup", view_get(v, "overlayNames", analysis_num))


@setter("overlaytype")
def _set_overlaytype(v, param, val, args):
    """view = viewSet(view,'overlaytype',typeString,[overlayNum]);"""
    overlay_num = _overlay_num_arg(v, args)
    analysis_num = _cur_analysis(v)
    if _overlay_target_ok(v, analysis_num, overlay_num):
        _set_overlay_field(v, analysis_num, _first(overlay_num), "type", val)


@setter("overlaycmap")
def _set_overlaycmap(v, param, val, args):
    """view = viewSet(view,'overlaycmap',cmapName,[overlayNum]);  (colormap = eval([cmapName '(256)']))"""
    overlay_num = _overlay_num_arg(v, args)
    analysis_num = _cur_analysis(v)
    if _overlay_target_ok(v, analysis_num, overlay_num):
        _set_overlay_field(v, analysis_num, _first(overlay_num), "colormap", eval_colormap(val, 256))


def _clip_setter(which):
    def f(v, param, val, args):
        cur_overlay = view_get(v, "currentOverlay")
        overlay_num = cur_overlay if _no_varargin(args) else args[0]
        analysis_num = _cur_analysis(v)
        if _overlay_target_ok(v, analysis_num, overlay_num):
            for o in _ints(overlay_num):  # (MATLAB errors for several overlays)
                clip = _get_overlay_field(v, analysis_num, o, "clip")
                row = np.array(_nums(clip), dtype=float).reshape(1, -1)
                if row.shape[1] < which:
                    row = np.hstack([row, np.zeros((1, which - row.shape[1]))])
                row[0, which - 1] = val
                _set_overlay_field(v, analysis_num, o, "clip", row)
            if _eq_true(overlay_num, view_get(v, "currentClippingOverlay")):
                mlr.gui_set(v, "overlayMin" if which == 1 else "overlayMax", val)
            mlr.gui_set(v, "clippingOverlays", view_get(v, "clippingOverlayList"))
    f.__name__ = "_set_overlay_clip%d" % which
    f.__doc__ = "view = viewSet(view,'%s',number,[overlayNum]);  (clip(%d))" % (
        "overlaymin" if which == 1 else "overlaymax", which)
    return f


setter("overlaymin")(_clip_setter(1))
setter("overlaymax")(_clip_setter(2))


@setter("overlayrange")
def _set_overlayrange(v, param, val, args):
    """view = viewSet(view,'overlayrange',[min max],[overlayNum]);"""
    cur_overlay = view_get(v, "currentOverlay")
    overlay_num = cur_overlay if _no_varargin(args) else args[0]
    analysis_num = _cur_analysis(v)
    if _overlay_target_ok(v, analysis_num, overlay_num):
        o = _first(overlay_num)
        _set_overlay_field(v, analysis_num, o, "range", val)
        if _eq_true(overlay_num, view_get(v, "curClippingOverlay")):
            mlr.gui_set(v, "overlayMinRange", val)
            mlr.gui_set(v, "overlayMaxRange", val)
            clip = _nums(_get_overlay_field(v, analysis_num, o, "clip"))
            mlr.gui_set(v, "overlayMin", clip[0])
            mlr.gui_set(v, "overlayMax", clip[1])


@setter("overlaycolorrange")
def _set_overlaycolorrange(v, param, val, args):
    """view = viewSet(view,'overlaycolorrange',[min max],[overlayNum]);"""
    cur_overlay = view_get(v, "currentOverlay")
    overlay_num = cur_overlay if _no_varargin(args) else args[0]
    analysis_num = _cur_analysis(v)
    if _overlay_target_ok(v, analysis_num, overlay_num):
        for o in _ints(overlay_num):
            _set_overlay_field(v, analysis_num, o, "colorRange", val)


@setter("alpha")
def _set_alpha(v, param, val, args):
    """view = viewSet(view,'alpha',number,[overlayNum]);"""
    cur_overlay = view_get(v, "currentOverlay")
    overlay_num = args[0] if len(args) > 0 else cur_overlay
    analysis_num = _cur_analysis(v)
    for o in _ints(overlay_num):
        if not is_empty(analysis_num) and _overlays_nonempty(v, analysis_num):
            _set_overlay_field(v, analysis_num, o, "alpha", val)
    if isequal(overlay_num, cur_overlay):
        mlr.gui_set(v, "alpha", val)


@setter("alphaoverlay")
def _set_alphaoverlay(v, param, val, args):
    """view = viewSet(view,'alphaoverlay',alphaOverlayNum,[overlayNum]);  (stores the overlay name)"""
    cur_overlay = view_get(v, "currentOverlay")
    overlay_num = args[0] if len(args) > 0 else cur_overlay
    analysis_num = _cur_analysis(v)
    for o in _ints(overlay_num):
        if not is_empty(analysis_num) and _overlays_nonempty(v, analysis_num):
            _set_overlay_field(v, analysis_num, o, "alphaOverlay", view_get(v, "overlayName", val))


@setter("alphaoverlayexponent")
def _set_alphaoverlayexponent(v, param, val, args):
    """view = viewSet(view,'alphaoverlayexponent',value,[overlayNum]);"""
    cur_overlay = view_get(v, "currentOverlay")
    overlay_num = args[0] if len(args) > 0 else cur_overlay
    analysis_num = _cur_analysis(v)
    for o in _ints(overlay_num):
        if not is_empty(analysis_num) and _overlays_nonempty(v, analysis_num):
            _set_overlay_field(v, analysis_num, o, "alphaOverlayExponent", val)


# ----------------------------------------------------------------------------------------------
# ROI
# ----------------------------------------------------------------------------------------------
_SHOW_ROIS = ("all", "selected", "all perimeter", "selected perimeter", "group", "group perimeter", "hide")


@setter("showrois")
def _set_showrois(v, param, val, args):
    """view = viewSet(view,'showrois',string);"""
    if isinstance(val, str) and val in _SHOW_ROIS:
        v.s.showROIs = val
    mlr.gui_set(v, "showROIs", val)


@setter("roigroup")
def _set_roigroup(v, param, val, args):
    """view = viewSet(view,'roiGroup',cellArrayOfRoiNames);"""
    if isinstance(val, np.ndarray) and val.dtype == object:
        val = [str(x) for x in val.ravel(order="F")]
    elif isinstance(val, tuple):
        val = list(val)
    v.s.roiGroup = val


@setter("labelrois")
def _set_labelrois(v, param, val, args):
    """view = viewSet(view,'labelrois',val);"""
    v.s.labelROIs = val
    mlr.gui_set(v, "labelROIs", val)


def _ask_params(title, params_info, default):
    """mrParamsDialog -> mlr.ask; returns a dict or None (cancel)."""
    ans = mlr.ask(title, params_info, default)
    if ans is None:
        return None
    if isinstance(ans, MatStruct):
        ans = dict(ans.items())
    return dict(ans)


@setter("newroi")
def _set_newroi(v, param, val, args):
    """view = viewSet(view,'newROI',roiStructure,<replaceDuplicate>);

    Duplicate names: ``mlr.ask('Non unique ROI name, please change', paramsInfo,
    {'roiName': name, 'replace': 0})`` (MATLAB's dialog defaults). Cancel (None) -> tf = 0.
    Deviation: an answer that leaves the name unchanged without ``replace`` (MATLAB re-shows
    the dialog forever) is treated as cancel, so that no-GUI use cannot loop forever."""
    check, roi = isroi(val)
    if not check:
        raise MatlabError("Invalid ROI")
    replace_duplicates = args[0] if len(args) > 0 else 0
    roi_names = view_get(v, "roiNames") or []
    name_match = [i + 1 for i, n in enumerate(roi_names) if n == roi.name]
    pos = [len(v.s.ROIs) + 1]
    while name_match:
        # MATLAB: if ~replaceDuplicates  (~[] is [] -> false)
        if _mif([x == 0 for x in _nums(replace_duplicates)]):
            params_info = [["roiName", roi.name, "Change the name to a unique ROI name"],
                           ["replace", 0, "type=checkbox", "Check to replace the loaded ROI with the same name"]]
            default = {"roiName": roi.name, "replace": 0}
            params = _ask_params("Non unique ROI name, please change", params_info, default)
            if params is None:
                return False
            if params.get("roiName") == roi.name and not params.get("replace"):
                mlr.warn("(viewSet:newROI) ROI name %s is not unique; ROI not added" % roi.name)
                return False
        else:
            params = {"replace": replace_duplicates, "roiName": roi.name}
            if not _mif(_nums(replace_duplicates)):
                # MATLAB loops forever here (replaceDuplicates = [] or a zero array)
                mlr.warn("(viewSet:newROI) ROI name %s is not unique; ROI not added" % roi.name)
                return False
        roi.name = params["roiName"]
        name_match = [i + 1 for i, n in enumerate(roi_names) if n == roi.name]
        if _mif(_nums(params["replace"])):
            if name_match:
                # replace in place (keeps the position in the list)
                pos = name_match
            name_match = []
    # Add it to view.ROIs
    if pos == [1] and len(v.s.ROIs) in (0, 1):
        v.s.ROIs = MatStructArray([roi], roi.fieldnames, (1, 1))
    else:
        new = _sa_copy(v.s.ROIs)
        for p in pos:
            _sa_grow(new, p)
            new[p - 1] = roi
        v.s.ROIs = new
    view_set(v, "ROICache", "clear", roi.name)
    roi_group_names = list(view_get(v, "roiGroupNames") or [])
    roi_group_names.append(roi.name)
    view_set(v, "roiGroup", roi_group_names)
    mlr.gui_set(v, "roiPopup", [r.name for r in as_list(v.s.ROIs)])


@setter("deleteroi")
def _set_deleteroi(v, param, val, args):
    """view = viewSet(view,'deleteroi',roiNums);"""
    if is_empty(val):
        return
    roinums = _ints(val)
    numrois = view_get(v, "numberofrois")
    curroi = view_get(v, "currentROI")
    remaining = [i for i in range(1, numrois + 1) if i not in roinums]
    cur = _ints(curroi)
    curroi = [k + 1 for k, r in enumerate(remaining) if r in cur]
    if numrois:
        v.s.ROIs = _sa_subset(v.s.ROIs, remaining)
    if remaining:
        if not curroi:
            curroi = [1]
        view_set(v, "currentROI", curroi[0] if len(curroi) == 1 else np.array([curroi], dtype=float))
    else:
        v.s.curROI = None
    string_list = [r.name for r in as_list(v.s.ROIs)]
    if not string_list:
        string_list = ["none"]
        mlr.gui_set(v, "roi", 1)
    mlr.gui_set(v, "roiPopup", string_list)


@setter("currentroi", "curroi", "selectedroi")
def _set_curroi(v, param, val, args):
    """view = viewSet(view,'currentROI',roiNum);"""
    roi_num = val
    current_roi = view_get(v, "currentRoi")
    if not isequal(roi_num, current_roi):
        num_rois = view_get(v, "numberofROIs")
        if _in_range(roi_num, 0, num_rois):
            v.s.curROI = _store_idx(roi_num)
            mlr.gui_set(v, "roi", roi_num)
        # remove previous coords for previous ROI
        view_set(v, "prevRoiCoords", "")


def _roi_num_arg(v, args):
    cur = view_get(v, "currentRoi")
    return args[0] if len(args) > 0 else cur


@setter("roicoords")
def _set_roicoords(v, param, val, args):
    """view = viewSet(view,'roiCoords',array,[roiNum]);  (also sets the date)"""
    roi_num = args[0] if len(args) > 0 else view_get(v, "currentROI")
    if not is_empty(roi_num):
        for r in _ints(roi_num):
            _set_roi_field(v, r, "coords", val)
            _set_roi_field(v, r, "date", datestr_now())


@setter("prevroicoords")
def _set_prevroicoords(v, param, val, args):
    """view = viewSet(view,'prevROICoords',array);"""
    v.s.prevROIcoords = val


def _roi_field_setter(field, doc):
    def f(v, param, val, args):
        roi_num = _roi_num_arg(v, args)
        if not is_empty(roi_num):
            for r in _ints(roi_num):  # (MATLAB errors for several ROIs)
                _set_roi_field(v, r, field, val)
    f.__doc__ = doc
    f.__name__ = "_set_roi_" + field
    return f


for _names, _field, _doc in [
    (("roicolor",), "color", "view = viewSet(view,'roiColor',color,[roiNum]);"),
    (("roinotes",), "notes", "v = viewSet(v,'roiNotes',notes,[roiNum]);"),
    (("roivol2mag",), "vol2mag", "v = viewSet(v,'roiVol2mag',xform,[roiNum]);"),
    (("roivol2tal",), "vol2tal", "v = viewSet(v,'roiVol2tal',xform,[roiNum]);"),
    (("roisformcode",), "sformCode", "v = viewSet(v,'roisformcode',sformcode,[roiNum]);"),
    (("roixform",), "xform", "v = viewSet(v,'roixform',xform,[roiNum]);"),
    (("roivoxelsize",), "voxelSize", "v = viewSet(v,'roiVoxelSize',voxelSize,[roiNum]);"),
    (("roicreatedby",), "createdBy", "v = viewSet(v,'roiCreatedBy',createdByPerson,[roiNum]);"),
    (("roibranchnum",), "branchNum", "v = viewSet(v,'roiBranchNum',branchNumInRepo,[roiNum]);"),
    (("roicreatedonbase",), "createdOnBase", "v = viewSet(v,'roiCreatedOnBase',baseName,[roiNum]);"),
    (("roicreatedfromsession",), "createdFromSession",
     "v = viewSet(v,'roiCreatedFromSession',sessionName,[roiNum]);"),
    (("roidisplayonbase",), "displayOnBase", "v = viewSet(v,'roiDisplayOnBase',baseName,[roiNum]);"),
    (("roisubjectid",), "subjectID", "v = viewSet(v,'roiSubjectID',subjectID,[roiNum]);"),
]:
    setter(*_names)(_roi_field_setter(_field, _doc))


@setter("roiname")
def _set_roiname(v, param, val, args):
    """view = viewSet(view,'roiName',nameString,[roiNum]);

    Non-unique names: ``mlr.ask('Non unique ROI name, please change', paramsInfo,
    {'roiName': val})``; cancel -> tf = 0; an unchanged answer is treated as cancel (see newROI)."""
    roi_num = _roi_num_arg(v, args)
    roi_names = view_get(v, "roiNames") or []
    name_match = [i + 1 for i, n in enumerate(roi_names) if n == val]
    rn = _ints(roi_num)
    while name_match and not (len(rn) > 0 and all(m in rn for m in name_match)):
        params_info = [["roiName", val, "Change the name to a unique ROI name"]]
        params = _ask_params("Non unique ROI name, please change", params_info, {"roiName": val})
        if params is None:
            return False
        if params.get("roiName") == val:
            mlr.warn("(viewSet:roiName) ROI name %s is not unique; name not changed" % val)
            return False
        val = params["roiName"]
        name_match = [i + 1 for i, n in enumerate(roi_names) if n == val]
    if not is_empty(roi_num):
        for r in rn:
            _set_roi_field(v, r, "name", val)
    mlr.gui_set(v, "roipopup", [r.name for r in as_list(v.s.ROIs)])


# ----------------------------------------------------------------------------------------------
# Figure and GUI / misc
# ----------------------------------------------------------------------------------------------
@setter("figure")
def _set_figure(v, param, val, args):
    """view = viewSet(view,'figure',handle);"""
    v.s.figure = val


def _set_curslice(v, field, val):
    cs = v.s.get("curslice")
    cs = cs.copy(deep=False) if isinstance(cs, MatStruct) else MatStruct()
    cs[field] = val
    v.s.curslice = cs


@setter("curslicebasecoords")
def _set_curslicebasecoords(v, param, val, args):
    """view = viewSet(view,'curslicebasecoords',array);"""
    _set_curslice(v, "baseCoords", val)


@setter("cursliceoverlaycoords")
def _set_cursliceoverlaycoords(v, param, val, args):
    """view = viewSet(view,'cursliceoverlaycoords',array);"""
    _set_curslice(v, "overlayCoords", val)


def _cell_array(val) -> list:
    """cellArray: a string (or single value) -> one-element list."""
    if val is None:
        return []
    if isinstance(val, str):
        return [val]
    if isinstance(val, np.ndarray) and val.dtype == object:
        return list(val.ravel(order="F"))
    if isinstance(val, (list, tuple)):
        return list(val)
    return [val]


@setter("defaultinterrogators")
def _set_defaultinterrogators(v, param, val, args):
    """view = viewSet(view,'defaultInterrogators',defaultInterrogators,<replaceCurrentDefaultInterrogators>)

    MATLAB keeps only names that are m-files on the path; here a name is kept unless the
    optional hook ``mlr.function_exists(name)`` says it does not exist."""
    exists = getattr(mlr, "function_exists", None)
    default_interrogators = []
    for name in _cell_array(val):
        if callable(exists) and not exists(name):
            mlr.disp("(viewSet:defaultInterrogators) %s is not an m-file on the path. Not adding to "
                     "default interrogators list." % name)
        else:
            default_interrogators.append(name)
    if (len(args) > 0 and _mif(_nums(args[0]) if not isinstance(args[0], bool) else [args[0]])) \
            or not mlr.default_interrogators:
        mlr.default_interrogators = default_interrogators
    else:
        mlr.default_interrogators = list(mlr.default_interrogators) + default_interrogators


@setter("colormaps")
def _set_colormaps(v, param, val, args):
    """view = viewSet(view,'colormaps',colormapList,<replaceCurrentColormaps>)

    MATLAB keeps only m-files on the path; here only colormaps :func:`eval_colormap` knows
    (see :data:`COLORMAP_FUNCTIONS`, :func:`register_colormap`)."""
    colormaps = []
    for name in _cell_array(val):
        if not (isinstance(name, str) and name in COLORMAP_FUNCTIONS):
            mlr.disp("(viewSet:colormaps) %s is not an m-file on the path. Not adding to colormaps." % name)
        else:
            colormaps.append(name)
    if (len(args) > 0 and _mif(_nums(args[0]) if not isinstance(args[0], bool) else [args[0]])) \
            or not mlr.colormaps:
        mlr.colormaps = colormaps
    else:
        mlr.colormaps = list(mlr.colormaps) + colormaps


_CALLBACK_NAMES = ["baseChange", "curBaseChange", "newBase"]


@setter("callback")
def _set_callback(v, param, val, args):
    """view = viewSet(view,'callback',callbackName,callbackFunction)

    Stored in ``mlr.callbacks`` as {lower-case name: [callables]}."""
    if len(args) != 1:
        mlr.disp("(viewSet:callback) Registering callback requires two arguments: callbackName and "
                 "callback function handle. callbackName can be any of: ")
        for c in _CALLBACK_NAMES:
            mlr.disp("     %s" % c)
        return
    if val not in _CALLBACK_NAMES:
        mlr.disp("(viewSet:callback) Unknown callbackName: %s Valid callbackNames are:" % val)
        for c in _CALLBACK_NAMES:
            mlr.disp("     %s" % c)
        return
    key = val.lower()
    mlr.callbacks.setdefault(key, []).append(args[0])


# ----------------------------------------------------------------------------------------------
# colormaps: eval([cmapName '(256)'])
# ----------------------------------------------------------------------------------------------
def _mround(x):
    return float(np.sign(x) * np.floor(abs(x) + 0.5))


def cool(m: int = 256) -> np.ndarray:
    """MATLAB ``cool(m)``."""
    r = np.arange(m) / max(m - 1, 1)
    return np.column_stack([r, 1 - r, np.ones(m)])


def _rgb2hsv(rgb) -> np.ndarray:
    """MATLAB rgb2hsv for an n x 3 (or 1 x 3) array."""
    c = np.atleast_2d(np.asarray(rgb, dtype=float))
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    v = np.max(c, axis=1)
    s = v - np.min(c, axis=1)
    z = s == 0
    s = s + z
    h = np.zeros_like(v)
    k = r == v
    h[k] = (g[k] - b[k]) / s[k]
    k = g == v
    h[k] = 2 + (b[k] - r[k]) / s[k]
    k = b == v
    h[k] = 4 + (r[k] - g[k]) / s[k]
    h = h / 6
    h[h < 0] += 1
    h = (~z) * h
    k = v != 0
    s[k] = (~z[k]) * s[k] / v[k]
    s[~k] = 0
    return np.column_stack([h, s, v])


def _mono(rgb):
    """The red/blue/green/... colormapFunctions: value ramp from 0.2 to 1 of one hue."""
    def f(n):
        min_value = 0.2
        hsv_c = _rgb2hsv(np.asarray(rgb, dtype=float).reshape(1, 3))
        cm = np.repeat(hsv_c, n, axis=0)
        cm[:, 2] = np.arange(1, n + 1) / n * (1 - min_value) + min_value
        return _hsv2rgb(cm[:, 0], cm[:, 1], cm[:, 2])
    return f


def _hot_cold_cmap(n):
    h = hot(int(np.floor(n / 2)))
    c = np.column_stack([h[:, 2], h[:, 1], h[:, 0]])
    # MATLAB quirk: iseven(h) on the whole matrix (true only if every entry is even)
    if np.all(np.floor(h / 2) * 2 == h):
        return np.vstack([np.flipud(c), h])
    return np.vstack([np.flipud(c), [[0.0, 0.0, 0.0]], h])


def _red_green_cmap(num_grays=128, num_colors=96):
    cm = np.zeros((num_grays + num_colors, 3))
    cm[:num_grays] = gray(num_grays)
    for i in range(num_grays + 1, num_grays + num_colors + 1):
        x = (i - num_grays) / num_colors
        cm[i - 1] = [x ** 0.5, (1 - x) ** 0.5, 0]
    return cm


def _cmap_hsv(n):
    magenta = np.array([0.1, 0.0, 1.0])
    mp = hsv(n)
    idx = int(np.argmin(np.sum(np.abs(mp - magenta), axis=1))) + 1
    shift = -_mround(idx - n / 2)
    return np.roll(mp, int(shift), axis=0)


def _gray_circ(n):
    if not (np.floor(n / 2) * 2 == n):
        n = n + 1
    a = gray(int(n / 2 + 1))
    b = np.flipud(a)
    return np.vstack([a[:n // 2], b[:n // 2]])


def _modified_hot(n):
    cm = hot(int(_mround(n * 312 / 256)))
    return cm[-n:]


def _stats_color_map(n):
    threshold = 0.05
    below = int(np.floor(n * threshold))
    hot_range = int(np.ceil(n * threshold))
    reduced = np.flipud(hot(hot_range))
    cm = np.repeat(reduced[below:below + 1], n, axis=0)
    cm[:below] = reduced[:below]
    return cm


def _cool_cmap(num_grays=128, num_colors=96):
    return np.vstack([gray(num_grays), cool(num_colors)])


def _hsv_double_cmap(num_grays=128, num_colors=96, symmetric=1):
    if symmetric:
        return np.vstack([gray(num_grays), hsv(int(np.floor(num_colors / 2))),
                          np.flipud(hsv(int(np.ceil(num_colors / 2))))])
    return np.vstack([gray(num_grays), hsv(int(np.floor(num_colors / 2))), hsv(int(np.ceil(num_colors / 2)))])


def _overlap_cmap(num_grays=128, num_colors=96):
    cm = np.vstack([gray(num_grays), np.zeros((num_colors, 3))])
    g, c = num_grays, num_colors
    # MATLAB ranges (1-based, inclusive; non-integer bounds truncate like the colon operator)
    def rng(a, b):
        return np.arange(int(np.ceil(a)), int(np.floor(b)) + 1) - 1
    cm[rng(g + 1, g + c / 3), 0] = 0.7
    cm[rng(g + c / 3 + 1, g + 2 * c / 3), 1] = 0.7
    cm[rng(g + 2 * c / 3, g + c), 2] = 0.7  # MATLAB quirk: overlaps the previous block by one row
    return cm


def _two_cond_cmap(n):
    minx, maxx = 0.0, 0.5
    step = (maxx - minx) / (n / 2)
    m = int(np.floor((maxx - minx) / step + 1e-10)) + 1
    x = minx + np.arange(m) * step
    y = np.exp(-((x - 0) ** 2) / (2 * 0.25 ** 2)) + 0
    red = np.column_stack([np.zeros(len(y)), y, y])
    y = y[::-1]
    blue = np.column_stack([y, y, np.zeros(len(y))])
    return 1 - np.vstack([red, blue])


def _two_cond_circ_cmap(n):
    if not (np.floor(n / 2) * 2 == n):
        n = n + 1
    a = _two_cond_cmap(n / 2)
    return np.vstack([a, np.flipud(a)])


COLORMAP_FUNCTIONS = {
    # MATLAB built-ins
    "jet": jet, "hot": hot, "hsv": hsv, "gray": gray, "cool": cool,
    # mrLoadRet/colormapFunctions
    "hotColdCmap": _hot_cold_cmap,
    "redGreenCmap": _red_green_cmap,
    "cmapHSV": _cmap_hsv,
    "grayCirc": _gray_circ,
    "red": _mono(color2rgb("red")),
    "blue": _mono(color2rgb("blue")),
    "green": _mono(color2rgb("green")),
    "magenta": _mono(color2rgb("magenta")),
    "orange": _mono(color2rgb("orange")),
    "purple": _mono(color2rgb("purple")),
    "crimson": _mono([1, 0, 0.3]),
    "blue2": _mono([0, 0.33, 1]),
    "modifiedHot": _modified_hot,
    "statsColorMap": _stats_color_map,
    "coolCmap": _cool_cmap,
    "hsvDoubleCmap": _hsv_double_cmap,
    "overlapCmap": _overlap_cmap,
    "twoCondCmap": _two_cond_cmap,
    "twoCondCircCmap": _two_cond_circ_cmap,
    # not ported: bicolorCmap / rygbCmap (error in MATLAB when called with one argument),
    # cmapExtendedHSV (asks for a range in a dialog)
}


def register_colormap(name: str, func):
    """Make ``func(n) -> n x 3 array`` available as colormap ``name``."""
    COLORMAP_FUNCTIONS[name] = func


def eval_colormap(name, n: int = 256) -> np.ndarray:
    """``eval([name '(' n ')'])`` for a colormap function name."""
    f = COLORMAP_FUNCTIONS.get(name) if isinstance(name, str) else None
    if f is None:
        raise NotImplementedError(f"colormap function '{name}' not ported")
    return np.asarray(f(n), dtype=float)
