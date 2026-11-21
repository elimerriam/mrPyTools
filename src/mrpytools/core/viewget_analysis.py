"""view_get parameters for analyses, overlays, corAnal shortcuts and misc GUI-state values.

Ported from mrLoadRet/View/viewGet.m, cases ``numberofanalyses`` (line ~2994) to the end of the
main switch (``colorblending``, line ~4385).

Conventions (see notes/05_phase1_design.md):

* analysis / overlay / scan numbers are MATLAB 1-based; ``None`` stands for MATLAB ``[]``.
* MATLAB range checks of the form ``if num & (num > 0) & (num <= n)`` are reproduced by
  :func:`_mtrue` / :func:`_in_range` (true only if non-empty and every element passes; a string
  is compared by its character codes, as MATLAB does).
* Where MATLAB assigns a comma-separated list to a single output
  (``val = analysis.overlays([1 2]).clip``) only the *first* element is assigned; the same is
  done here (``# MATLAB quirk: cs-list``).
* GUI branches: there is no GUI yet. ``alpha``, ``overlaymin``, ``overlaymax``, ``colorblending``,
  ``curclippingoverlay`` and ``clippingoverlaylist`` read the optional hook
  ``mlr.gui_state`` (a dict, or absent/None). Keys used (all optional):

  ``'alphaSlider'``            value of the alpha slider (only used when ``view.figure`` is set)
  ``'overlayMinSlider'``       value of the overlay-min slider (ditto)
  ``'overlayMaxSlider'``       value of the overlay-max slider (ditto)
  ``'colorBlendingPopup'``     selected string of the colour-blending popup
  ``'clippingOverlaysListbox'`` list of the listbox strings (2-char prefix + overlay name)
  ``'clippingOverlaysValue'``  1-based selected entry of that listbox (default 1)
  ``'clipAcrossOverlays'``     value of the clip-across-overlays checkbox

  Without the hook (or a key) the no-GUI branch of MATLAB is used.
"""

from __future__ import annotations

import numpy as np

from ..io.matfile import MatStruct, MatStructArray, as_list, is_empty
from .mlr import mlr
from .registry import getter, arg, _scalar
from .viewget_core import _idx

__all__: list = []


# ----------------------------------------------------------------------------------------------
# helpers reproducing MATLAB semantics
# ----------------------------------------------------------------------------------------------
class MatlabError(RuntimeError):
    """Raised where MATLAB's viewGet throws an error (mrErrorDlg or a runtime error)."""


def _vec(x) -> np.ndarray:
    """Numeric value -> 1-D float array in MATLAB linear order (empty for None/[]).
    A string becomes its character codes (MATLAB compares chars numerically)."""
    if x is None:
        return np.zeros(0)
    if isinstance(x, str):
        return np.array([float(ord(c)) for c in x])
    if isinstance(x, (list, tuple)):
        return np.array([float(e) for e in x]) if len(x) else np.zeros(0)
    a = np.asarray(x)
    if a.dtype == object:
        return np.array([float(e) for e in a.ravel(order="F")])
    return a.astype(float).ravel(order="F")


def _mtrue(cond) -> bool:
    """MATLAB ``if cond``: true iff non-empty and all elements non-zero."""
    c = np.asarray(cond)
    return bool(c.size > 0 and np.all(c))


def _in_range(num, n) -> bool:
    """``if num & (num > 0) & (num <= n)`` (n may be None = [] -> false)."""
    if n is None or (isinstance(n, np.ndarray) and n.size == 0):
        return False
    a = _vec(num)
    return _mtrue((a != 0) & (a > 0) & (a <= float(n)))


def _first(num) -> int:
    """First element of an index (MATLAB cs-list assignment keeps only the first)."""
    return int(_vec(num)[0])


def _idx_out(hits):
    """A computed list of indices -> None (empty) / int (one) / (1,n) float row array."""
    hits = [int(h) for h in hits]
    if not hits:
        return None
    if len(hits) == 1:
        return hits[0]
    return np.array([hits], dtype=float)


def _cell(c) -> list:
    """A MATLAB cell (object ndarray / list / None) -> list in linear order."""
    if c is None:
        return []
    if isinstance(c, np.ndarray) and c.dtype != object:
        return [c]  # not a cell (MATLAB would error on brace indexing)
    return as_list(c)


def _mlength(x) -> int:
    """MATLAB ``length`` (max dimension; 0 if empty)."""
    if x is None:
        return 0
    if isinstance(x, (MatStruct, MatStructArray, np.ndarray)):
        return 0 if x.size == 0 else int(max(x.shape))
    if isinstance(x, (list, tuple, str)):
        return len(x)
    return 1


def _elem(sa, k: int):
    """struct-array / cell element k (1-based); MATLAB errors when out of range."""
    lst = as_list(sa)
    if k < 1 or k > len(lst):
        raise IndexError(f"Index exceeds the number of array elements ({len(lst)}).")
    return lst[k - 1]


def _gui_state():
    gs = getattr(mlr, "gui_state", None)
    return gs if isinstance(gs, dict) else None


def _has_fig(v) -> bool:
    return not is_empty(v.s.get("figure"))


def _matlab_squeeze_trailing(a: np.ndarray) -> np.ndarray:
    """Drop trailing singleton dimensions beyond the second (MATLAB size semantics)."""
    shape = list(a.shape)
    while len(shape) > 2 and shape[-1] == 1:
        shape.pop()
    return a.reshape(shape, order="F")


def _assign_4d(A, k: int, B):
    """MATLAB ``A(:,:,:,k) = B`` where A may be [] (None); grows A with zeros as MATLAB does.
    The class of an existing A is kept (B is converted)."""
    B = np.asarray(B)
    if B.ndim > 3:
        raise MatlabError("Subscripted assignment dimension mismatch.")
    b3 = B.reshape(tuple(B.shape) + (1,) * (3 - B.ndim), order="F")
    if A is None or A.size == 0:
        A = np.zeros(b3.shape + (k,), dtype=B.dtype)
    else:
        if A.ndim < 4:
            A = A.reshape(tuple(A.shape) + (1,) * (4 - A.ndim), order="F")
        if A.shape[:3] != b3.shape:
            raise MatlabError("Subscripted assignment dimension mismatch.")
        if k > A.shape[3]:
            A = np.concatenate([A, np.zeros(A.shape[:3] + (k - A.shape[3],), dtype=A.dtype)], axis=3)
    A[:, :, :, k - 1] = b3
    return A


# ----------------------------------------------------------------------------------------------
# shared argument handling
# ----------------------------------------------------------------------------------------------
def _cur_analysis(v):
    return _idx(v.s.get("curAnalysis"))


def _analysis_num_arg(v, args):
    """``if ieNotDefined('varargin') a = cur; else a = varargin{1}; end; if isempty(a) a = cur``"""
    a = _cur_analysis(v) if len(args) == 0 else args[0]
    if is_empty(a):
        a = _cur_analysis(v)
    return a


def _overlay_analysis_args(v, args):
    """The block shared by the overlay getters: ([overlayNum],[analysisNum]) with defaults.
    (With >2 args MATLAB uses the first two only when nargin==0 initialised the variables,
    otherwise errors; we simply use the first two.)"""
    if len(args) == 0:
        a = _cur_analysis(v)
        o = _curoverlay(v, "currentoverlay", (a,))
    elif len(args) == 1:
        o = args[0]
        a = _cur_analysis(v)
    else:
        o = args[0]
        a = args[1]
    if is_empty(a):
        a = _cur_analysis(v)
    if is_empty(o):
        o = _curoverlay(v, "currentoverlay", (a,))
    return o, a


def _get_analysis(v, a, g=None):
    """viewGet(view,'analysis',a[,g])"""
    return _analysis(v, "analysis", (a,) if g is None else (a, g))


def _scan_dims(v, s):
    """viewGet(view,'scanDims',s) (current group). Uses the registered getter when available."""
    from .view import view_get, ViewParamError
    try:
        return view_get(v, "scandims", s)
    except ViewParamError:
        pass
    # local port of the 'scandims' case (viewGet.m ~1378)
    g = _scalar(v.s.curGroup)
    sp = mlr.groups[g - 1].get("scanParams")
    nscans = 0 if sp is None else len(as_list(sp))
    s = _scalar(s)
    if nscans >= s and s > 0:
        return _elem(sp, s).dataSize
    return None


def _loaded_analyses(v, g):
    """viewGet(view,'loadedAnalyses',g) (viewGet.m ~150); missing entries are empty."""
    if is_empty(g):
        g = _idx(v.s.curGroup)
    if is_empty(g):
        return None
    g = _scalar(g)
    la = v.s.get("loadedAnalyses") or []
    if 1 <= g <= len(la):
        return la[g - 1]
    return None


# ----------------------------------------------------------------------------------------------
# analyses
# ----------------------------------------------------------------------------------------------
@getter("numberofanalyses", "nanalyses", "numanalyses")
def _nanalyses(v, param, args):
    """n = viewGet(view,'numberofAnalyses',[groupNum])"""
    if len(args) == 0:
        return len(v.s.analyses or [])
    g = args[0]
    cur = _idx(v.s.curGroup)
    if _mtrue(_vec(g) == (np.nan if cur is None else float(cur))):
        return len(v.s.analyses or [])
    gv = _vec(g)
    if gv.size != 1:
        # MATLAB quirk: (varargin{1} > 0) && ... errors for [] or a vector
        raise MatlabError("Operands to the || and && operators must be convertible to logical scalar values.")
    gs = int(gv[0]) if float(gv[0]).is_integer() else gv[0]
    ngroups = len(mlr.groups) if mlr.groups is not None else 0
    if gs > 0 and gs <= ngroups:
        la = v.s.get("loadedAnalyses") or []
        # missing/short loadedAnalyses = empty (MATLAB would index past the end)
        x = la[int(gs) - 1] if int(gs) - 1 < len(la) else None
        return _mlength(x) if not isinstance(x, list) else len(x)
    return None


@getter("currentanalysis", "curanalysis")
def _curanalysis(v, param, args):
    """n = viewGet(view,'currentAnalysis')"""
    return _cur_analysis(v)


@getter("analysisnum")
def _analysisnum(v, param, args):
    """n = viewGet(view,'analysisNum',analysisName)"""
    if len(args) == 0:
        raise MatlabError("viewGet analysisNum: must specify analysisName")
    name = args[0]
    if v.s.analyses:
        names = _analysisnames(v, "analysisnames", ())
        return _idx_out([i + 1 for i, n in enumerate(names) if isinstance(name, str) and n == name])
    return None


@getter("analysis")
def _analysis(v, param, args):
    """analysis = viewGet(view,'analysis',[analysisNum],[groupNum])"""
    a = _analysis_num_arg(v, args)
    # a group number means: look in loadedAnalyses for that group
    if len(args) <= 1:
        g = _idx(v.s.curGroup)
    else:
        g = args[1]
    n = _nanalyses(v, "numberofanalyses", (g,))
    if _in_range(a, n):
        a1 = _first(a)  # MATLAB quirk: cs-list -> first
        if _mtrue(_vec(g) == float(_idx(v.s.curGroup))):
            return v.s.analyses[a1 - 1]
        return _cell(v.s.loadedAnalyses[_scalar(g) - 1])[a1 - 1]
    return None


@getter("d")
def _d(v, param, args):
    """d = viewGet(view,'d',[scanNum],[analysisNum])"""
    cur_scan = 1 if is_empty(v.s.curScan) else _scalar(v.s.curScan)  # viewGet 'currentScan'
    s = cur_scan if len(args) == 0 else args[0]
    if is_empty(s):
        s = cur_scan
    a = _cur_analysis(v) if len(args) <= 1 else args[1]
    n = len(v.s.analyses or [])
    if _in_range(a, n):
        an = v.s.analyses[_first(a) - 1]
        if "d" in an:
            d = an.d
            if not is_empty(s) and _vec(s).size == 1 and _scalar(s) > 0 and _scalar(s) <= _mlength(d):
                return _cell(d)[_scalar(s) - 1]
    return None


@getter("analysisnames")
def _analysisnames(v, param, args):
    """analysisNames = viewGet(view,'analysisNames',[groupnum])"""
    if len(args) == 0:
        analyses = v.s.analyses
        g = _idx(v.s.curGroup)
    elif len(args) == 1:
        g = args[0]
        if _mtrue(_vec(g) == float(_idx(v.s.curGroup))):
            analyses = v.s.analyses
        else:
            analyses = _loaded_analyses(v, g)
    else:
        raise MatlabError("Undefined function or variable 'analyses'.")  # MATLAB quirk
    if not is_empty(analyses):
        analyses = _cell(analyses)
        num = _nanalyses(v, "numberofanalyses", (g,))
        return [analyses[i].name for i in range(num)]
    return None


def _analysis_field_getter(field, doc, missing_ok=False):
    def f(v, param, args):
        a = _analysis_num_arg(v, args)
        n = len(v.s.analyses or [])
        if _in_range(a, n):
            an = v.s.analyses[_first(a) - 1]
            if missing_ok:
                return an.get(field)  # isfield(...) else []
            return an[field]
        return None
    f.__doc__ = doc
    f.__name__ = "_analysis_" + field
    return f


@getter("analysistypes")
def _analysistypes(v, param, args):
    """analysisTypes = viewGet(view,'analysisTypes')"""
    if v.s.analyses:
        num = len(v.s.analyses)
        return [v.s.analyses[i].type for i in range(num)]
    return None


getter("analysisname")(_analysis_field_getter("name", "analysisName = viewGet(view,'analysisName',[analysisNum])"))
getter("analysistype")(_analysis_field_getter("type", "analysisType = viewGet(view,'analysisType',[analysisNum])"))
getter("analysisgroupname")(_analysis_field_getter("groupName", "analysisGroup = viewGet(view,'analysisGroupName',[analysisNum])"))
getter("analysisfunction")(_analysis_field_getter("function", "analysisFunction = viewGet(view,'analysisFunction',[analysisNum])"))
getter("analysisreconcilefunction", "reconcilefunction")(
    _analysis_field_getter("reconcileFunction", "reconcileFunction = viewGet(view,'reconcilefunction',[analysisNum])"))
getter("analysismergefunction", "mergefunction")(
    _analysis_field_getter("mergeFunction", "mergeFunction = viewGet(view,'mergefunction',[analysisNum])"))
getter("analysisguifunction")(_analysis_field_getter("guiFunction", "analysisGui = viewGet(view,'analysisGuiFunction',[analysisNum])"))
getter("analysisparams")(_analysis_field_getter("params", "analysisParams = viewGet(view,'analysisParams',[analysisNum])"))
getter("analysisdata")(_analysis_field_getter("d", "analysisData = viewGet(view,'analysisData',[analysisNum])"))
getter("analysisdate")(_analysis_field_getter("date", "analysisdate = viewGet(view,'analysisDate',[analysisNum])"))
getter("overlayinterpfunction")(_analysis_field_getter(
    "overlayInterpFunction", "fnctn = viewGet(view,'overlayInterpFunction',[analysisNum])", missing_ok=True))


# ----------------------------------------------------------------------------------------------
# overlays
# ----------------------------------------------------------------------------------------------
@getter("overlays")
def _overlays(v, param, args):
    """overlays = viewGet(view,'overlays',[analysisNum])"""
    a = _analysis_num_arg(v, args)
    an = _get_analysis(v, a)
    if not is_empty(an):
        return an.overlays
    return None


@getter("numberofoverlays", "numoverlays", "noverlays")
def _noverlays(v, param, args):
    """n = viewGet(view,'numberofOverlays',[analysisNum])"""
    a = _analysis_num_arg(v, args)
    an = _get_analysis(v, a)
    if not is_empty(an):
        return _mlength(an.overlays)
    return None


@getter("currentoverlay", "curoverlay")
def _curoverlay(v, param, args):
    """n = viewGet(view,'currentOverlay',[analysisNum])  (may be a vector)"""
    a = _analysis_num_arg(v, args)
    an = _get_analysis(v, a)
    if not is_empty(an):
        return _idx(an.curOverlay)
    return None


@getter("curclippingoverlay", "currentclippingoverlay")
def _curclippingoverlay(v, param, args):
    """curclippingoverlay = viewGet(view,'curclippingoverlay')

    No GUI (or no ``'clippingOverlaysListbox'`` in ``mlr.gui_state``): the current overlay."""
    gs = _gui_state()
    if gs is None or "clippingOverlaysListbox" not in gs:
        return _curoverlay(v, "currentoverlay", ())
    strings = gs.get("clippingOverlaysListbox")
    if is_empty(strings):
        return None
    k = gs.get("clippingOverlaysValue")
    if is_empty(k):  # this can happen on a Mac
        k = 1
        gs["clippingOverlaysValue"] = 1
    name = list(strings)[_scalar(k) - 1]
    # ignore the first 2 characters (star prefix, see mlrGuiSet 'clippingOverlays')
    return _overlaynum(v, "overlaynum", (name[2:],))


@getter("clippingoverlaylist")
def _clippingoverlaylist(v, param, args):
    """clippingOverlayList = viewGet(view,'clippingOverlayList')  -> (1,n) row array or None

    Without GUI (``mlr.gui_state['clipAcrossOverlays']`` absent/false): the current overlay(s)
    followed by their alpha overlays, unique in first-occurrence order."""
    gs = _gui_state()
    if gs is not None and "clipAcrossOverlays" in gs and gs["clipAcrossOverlays"]:
        nov = _noverlays(v, "noverlays", ())
        lst = list(range(1, int(nov or 0) + 1))
    else:
        cur = _curoverlay(v, "curoverlay", ())
        a = _cur_analysis(v)
        lst = [int(x) for x in _vec(cur)]
        for o in list(lst):
            ao = _alphaoverlay(v, "alphaoverlay", (o, a))
            k = _overlaynum(v, "overlaynum", (ao, a))
            if not is_empty(k):
                # MATLAB quirk: clippingOverlayList(end+1) = alphaOverlayNum (first if a vector)
                lst.append(int(_vec(k)[0]))
    # unique without ordering
    out = []
    for x in lst:
        if x not in out:
            out.append(x)
    return np.array([out], dtype=float) if out else None


def _is_numeric(x) -> bool:
    if isinstance(x, (bool, int, float, np.integer, np.floating, np.bool_)):
        return True
    if isinstance(x, np.ndarray):
        return x.dtype != object and x.dtype.kind in "biuf"
    if x is None:
        return True  # [] is numeric
    if isinstance(x, (list, tuple)):
        return all(isinstance(e, (int, float, np.integer, np.floating)) for e in x)
    return False


@getter("overlaynum")
def _overlaynum(v, param, args):
    """n = viewGet(view,'overlayNum',overlayName(s),[analysisNum])"""
    if len(args) == 0:
        raise MatlabError("viewGet overlayNum: must specify overlayName.")
    name = args[0]
    a = _cur_analysis(v) if len(args) < 2 else args[1]
    if is_empty(a):
        a = _cur_analysis(v)
    an = _get_analysis(v, a)
    if _is_numeric(name):
        o = _vec(name)
        # MATLAB quirk: checked against numOverlays of the *current* analysis, and only
        # zeros are removed (out-of-range numbers are returned as well)
        nov = _noverlays(v, "numoverlays", ())
        if nov is not None and np.any((o > 0) & (o <= nov)):
            return _idx_out([x for x in o if x != 0])
        return None
    if not is_empty(an) and not is_empty(an.overlays):
        names = [ov.name for ov in as_list(an.overlays)]
        query = [name] if isinstance(name, str) else [str(x) for x in as_list(name)]
        # MATLAB quirk: find(ismember(names,query)) -> overlay order, not query order
        return _idx_out([i + 1 for i, n in enumerate(names) if n in query])
    return None


def _subset(overlays, o):
    """analysis.overlays(o): one element -> MatStruct, several -> MatStructArray."""
    idx = [int(x) for x in _vec(o)]
    elems = [_elem(overlays, k) for k in idx]
    if len(elems) == 1:
        return elems[0]
    shp = getattr(overlays, "shape", (1, 1))
    column = len(shp) == 2 and shp[1] == 1 and shp[0] > 1
    return MatStructArray([e for e in elems], None, (len(elems), 1) if column else (1, len(elems)))


@getter("overlay")
def _overlay(v, param, args):
    """overlay = viewGet(view,'overlay',[overlayNum],[analysisNum])

    A vector overlayNum returns a MatStructArray (struct-array subset) as in MATLAB."""
    o, a = _overlay_analysis_args(v, args)
    if isinstance(o, str):
        o = _overlaynum(v, "overlaynum", (o,))  # MATLAB quirk: looked up in the current analysis
    an = _get_analysis(v, a)
    val = None
    if not is_empty(an) and not is_empty(an.overlays):
        n = _noverlays(v, "numberofoverlays", (a,))
        if _in_range(o, n):
            val = _subset(an.overlays, o)
    if val is None:
        mlr.disp("(viewGet:overlay) Could not find requested overlay.")
    return val


@getter("overlaynames")
def _overlaynames(v, param, args):
    """overlayNames = viewGet(view,'overlayNames',[analysisNum])"""
    a = _analysis_num_arg(v, args)
    an = _get_analysis(v, a)
    if v.s.analyses:
        if an is None:
            # MATLAB errors here (dot-indexing into []); we return []
            return None
        if not is_empty(an.overlays):
            return [ov.name for ov in as_list(v.s.analyses[_first(a) - 1].overlays)]
    return None


def _overlay_field_getter(field, doc, str_to_num=False, default=None, fallback_field=None):
    """Generic overlay getter: ``val = analysis.overlays(overlayNum).<field>`` with the
    standard argument block. A vector overlayNum yields the first overlay's field
    (MATLAB cs-list assignment)."""
    def f(v, param, args):
        o, a = _overlay_analysis_args(v, args)
        an = _get_analysis(v, a)
        if str_to_num and isinstance(o, str):
            o = _overlaynum(v, "overlaynum", (o,))
        if not is_empty(an) and not is_empty(an.overlays):
            n = _noverlays(v, "numberofoverlays", (a,))
            if _in_range(o, n):
                ov = _elem(an.overlays, _first(o))  # MATLAB quirk: cs-list -> first
                if fallback_field is not None:
                    val = ov.get(field)
                    return val if (field in ov and not is_empty(val)) else ov[fallback_field]
                if default is not None:
                    return ov[field] if field in ov else default
                return ov[field]
        return None
    f.__doc__ = doc
    f.__name__ = "_overlay_" + field
    return f


getter("overlayname")(_overlay_field_getter(
    "name", "overlayName = viewGet(view,'overlayName',[overlayNum],[analysisNum])", str_to_num=True))
getter("overlaytype")(_overlay_field_getter(
    "type", "overlayType = viewGet(view,'overlayType',[overlayNum],[analysisNum])"))
getter("overlayclip")(_overlay_field_getter(
    "clip", "overlayclip = viewGet(view,'overlayclip',[overlayNum],[analysisNum])"))
getter("overlaycmap")(_overlay_field_getter(
    "colormap", "overlaycmap = viewGet(view,'overlaycmap',[overlayNum],[analysisNum])"))
getter("overlayctype")(_overlay_field_getter(
    "colormapType", "overlayctype = viewGet(view,'overlayctype',[overlayNum],[analysisNum])",
    default="normal"))
getter("overlayrange")(_overlay_field_getter(
    "range", "overlayrange = viewGet(view,'overlayrange',[overlayNum],[analysisNum])"))
getter("overlaycolorrange")(_overlay_field_getter(
    "colorRange", "overlaycolorrange = viewGet(view,'overlaycolorrange',[overlayNum],[analysisNum])",
    fallback_field="range"))
getter("overlayalpha")(_overlay_field_getter(
    "alpha", "overlayalpha = viewGet(view,'overlayalpha',[overlayNum],[analysisNum])"))
getter("overlaydate")(_overlay_field_getter(
    "date", "overlaydate = viewGet(view,'overlaydate',[overlayNum],[analysisNum])"))
getter("interrogator")(_overlay_field_getter(
    "interrogator", "interrogator = viewGet(view,'interrogator',[overlayNum],[analysisNum])"))
getter("overlaygroupname")(_overlay_field_getter(
    "groupName", "groupName = viewGet(view,'overlayGroupName',[overlayNum],[analysisNum])"))
getter("overlayparams")(_overlay_field_getter(
    "params", "params = viewGet(view,'overlayParams',[overlayNum],[analysisNum])"))
getter("overlayreconcilefunction")(_overlay_field_getter(
    "reconcileFunction", "reconcileFunction = viewGet(view,'overlayReconcileFunction',[overlayNum],[analysisNum])"))
getter("overlaymergefunction")(_overlay_field_getter(
    "mergeFunction", "mergeFunction = viewGet(view,'overlayMergeFunction',[overlayNum],[analysisNum])"))


@getter("overlayxform")
def _overlayxform(v, param, args):
    """xform = viewGet(view,'overlayXform',scanNum)  (= scanXform)"""
    from .view import view_get
    if len(args) == 0:
        raise MatlabError("viewGet overlayXform: must specify scan.")
    return view_get(v, "scanxform", args[0])


@getter("overlaydataval")
def _overlaydataval(v, param, args):
    """val = viewGet(view,'overlayDataVal',x,y,s): current overlay of current analysis/scan"""
    ca = _cur_analysis(v)
    if ca is not None:
        an = v.s.analyses[_first(ca) - 1]
        co = an.curOverlay
        if not is_empty(co):
            data = _cell(_elem(an.overlays, _first(co)).data)
            scan = 1 if is_empty(v.s.curScan) else _scalar(v.s.curScan)
            d = data[scan - 1]  # MATLAB errors if out of range
            if not is_empty(d):
                d = np.asarray(d)
                d = d.reshape(tuple(d.shape) + (1,) * (3 - d.ndim), order="F")
                ix = [(_vec(arg(args, i)) - 1).astype(int) for i in (1, 2, 3)]
                out = d[np.ix_(*ix)]
                if out.size == 1:
                    return out.reshape(()).item()
                return _matlab_squeeze_trailing(out)
    return None


def overlay_data_cell(v, o, a=None):
    """The stored data cell of one overlay, **without copying it** (internal fast path).

    ``viewGet overlayData`` returns a fresh copy every call (MATLAB value semantics). This
    returns the stored cell itself, whose identity is stable while the analysis is loaded and
    changes whenever the data is replaced (``viewSet overlayDataReplace`` builds a new cell via
    ``_cell_set``). Callers can therefore memoise arrays derived from the data on ``id()`` of
    the cell, as long as they keep a reference to it. Returns None if there is no such overlay.
    """
    if is_empty(a):
        a = _cur_analysis(v)
    an = _get_analysis(v, a)
    if is_empty(an) or is_empty(an.overlays):
        return None
    try:
        o = int(np.ravel(o)[0])
    except (TypeError, ValueError, IndexError):
        return None
    n = _noverlays(v, "numberofoverlays", (a,))
    if not n or o < 1 or o > n:
        return None
    return _elem(an.overlays, o).data


@getter("overlaydata")
def _overlaydata(v, param, args):
    """overlaydata = viewGet(view,'overlaydata',scanNum,[overlayNum],[analysisNum])

    * scanNum given: data{scanNum} (if scanNum is a vector only the first scan is returned —
      MATLAB quirk); a vector overlayNum gives a 4-D array (x,y,z,overlay).
    * scanNum = []: a list with one entry per scan (MATLAB cell).
    * missing data for a scan: NaN(scanDims) (scanDims of the *current group*); if the scan has
      no dims the entry becomes [] (None).
    """
    if len(args) == 0:
        raise MatlabError("viewGet overlayData: must specify scan.")
    scan = args[0]
    if len(args) == 1:
        a = _cur_analysis(v)
        o = _curoverlay(v, "currentoverlay", (a,))
    elif len(args) == 2:
        o = args[1]
        a = _cur_analysis(v)
    else:
        o = args[1]
        a = args[2]
    if is_empty(a):
        a = _cur_analysis(v)
    if is_empty(o):
        o = _curoverlay(v, "currentoverlay", (a,))
    an = _get_analysis(v, a)
    if is_empty(an) or is_empty(an.overlays):
        return None
    n = _noverlays(v, "numberofoverlays", (a,))
    ov_list = [int(x) for x in _vec(o)]
    ovec = _vec(o)
    # MATLAB: if all(o & (o > 0) & (o <= n)) -- note all([]) is true
    if n is None or not bool(np.all((ovec != 0) & (ovec > 0) & (ovec <= n))):
        return None
    if not ov_list:
        # MATLAB errors (overlayNum(end) / brace indexing into []) with an empty overlay number
        raise MatlabError("viewGet overlayData: no overlay selected.")
    if is_empty(scan):
        # we assume that the number of scans is identical for all overlays
        scan_list = list(range(1, _mlength(_elem(an.overlays, ov_list[-1]).data) + 1))
    else:
        scan_list = [int(x) for x in _vec(scan)]
    val = []
    for iscan in scan_list:
        dims = _scan_dims(v, iscan)
        cur = None
        for c, iov in enumerate(ov_list, start=1):
            data = _elem(an.overlays, iov).data
            cells = _cell(data)
            if _mlength(data) >= iscan and not is_empty(cells[iscan - 1]):
                cur = _assign_4d(cur, c, cells[iscan - 1])
            else:
                # no overlay found, filling with NaNs; if no scan dims return empty data
                if is_empty(dims):
                    cur = None
                else:
                    shp = tuple(int(x) for x in _vec(dims))
                    cur = _assign_4d(cur, c, np.full(shp, np.nan))
        val.append(None if cur is None else _matlab_squeeze_trailing(cur))
    if not is_empty(scan):
        return val[0] if val else None
    return val if val else None


def _minmax_overlaydata(v, args, use_max):
    n = len(args)
    if n == 0:
        a = _cur_analysis(v)
        o = _curoverlay(v, "currentoverlay", ())
    elif n == 1:
        o = args[0]
        a = _cur_analysis(v)
    else:
        o = args[0]
        a = args[1]
    ov = _overlay(v, "overlay", (o, a))
    if is_empty(ov):
        return None
    if isinstance(ov, MatStructArray):
        ov = ov[0]  # MATLAB would error on a cs-list here
    data = ov.data
    ln = _mlength(data)
    if n == 3:
        sl = [int(x) for x in _vec(args[2]) if x <= ln]
    else:
        sl = list(range(1, ln + 1))
    cells = _cell(data)
    val = -np.inf if use_max else np.inf
    for s in sl:
        d = cells[s - 1]
        if not is_empty(d):
            d = np.asarray(d, dtype=float)
            if np.all(np.isnan(d)):
                continue  # max/min ignore NaNs
            m = np.nanmax(d) if use_max else np.nanmin(d)
            val = max(val, m) if use_max else min(val, m)
    if val == (-np.inf if use_max else np.inf):
        return None
    return float(val)


@getter("maxoverlaydata")
def _maxoverlaydata(v, param, args):
    """maxoverlaydata = viewGet(view,'maxoverlaydata',[overlayNum],[analysisNum],[scanlist])"""
    return _minmax_overlaydata(v, args, True)


@getter("minoverlaydata")
def _minoverlaydata(v, param, args):
    """minoverlaydata = viewGet(view,'minoverlaydata',[overlayNum],[analysisNum],[scanlist])"""
    return _minmax_overlaydata(v, args, False)


@getter("overlaydims")
def _overlaydims(v, param, args):
    """overlaydims = viewGet(view,'overlaydims',scanNum,[overlayNum],[analysisNum]) -> (1,n)"""
    if len(args) == 0:
        raise MatlabError("viewGet overlayDims: must specify scan.")
    scan = args[0]
    if len(args) == 1:
        a = _cur_analysis(v)
        o = _curoverlay(v, "currentoverlay", (a,))
    elif len(args) == 2:
        o = args[1]
        a = _cur_analysis(v)
    else:
        o = args[1]
        a = args[2]
    if is_empty(a):
        a = _cur_analysis(v)
    if is_empty(o):
        o = _curoverlay(v, "currentoverlay", (a,))
    an = _get_analysis(v, a)
    if not is_empty(an) and not is_empty(an.overlays):
        n = _noverlays(v, "numberofoverlays", (a,))
        if _in_range(o, n):
            d = _cell(_elem(an.overlays, _first(o)).data)[_first(scan) - 1]
            if d is None:
                return np.array([[0.0, 0.0]])
            shp = list(np.shape(d))
            while len(shp) < 2:
                shp.append(1)
            while len(shp) > 2 and shp[-1] == 1:
                shp.pop()
            return np.array([shp], dtype=float)
    return None


@getter("alphaoverlay")
def _alphaoverlay(v, param, args):
    """alphaoverlay = viewGet(view,'alphaOverlay',[overlaynum])  ('' if none; list if vector)

    MATLAB quirk: a second (analysisNum) argument is ignored; the current analysis is used."""
    a = _cur_analysis(v)
    if len(args) == 0 or is_empty(args[0]):
        o = _curoverlay(v, "currentoverlay", (a,))
    else:
        o = args[0]
    an = _get_analysis(v, a)
    if not is_empty(an) and not is_empty(an.overlays):
        n = _noverlays(v, "numberofoverlays", (a,))
        val = []
        if _in_range(o, n):
            for k in _vec(o):
                ao = _elem(an.overlays, int(k)).alphaOverlay
                val.append("" if is_empty(ao) else str(ao))  # char([]) -> ''
        if len(val) == 1:
            return val[0]
        return val if val else None
    return None


@getter("alphaoverlayexponent")
def _alphaoverlayexponent(v, param, args):
    """alphaOverlayExponent = viewGet(view,'alphaOverlayExponent',[overlaynum])  (default 1)"""
    val = 1.0
    a = _cur_analysis(v)
    if len(args) == 0 or is_empty(args[0]):
        o = _curoverlay(v, "currentoverlay", (a,))
    else:
        o = args[0]
    an = _get_analysis(v, a)
    if not is_empty(an) and not is_empty(an.overlays):
        n = _noverlays(v, "numberofoverlays", (a,))
        if _in_range(o, n):
            vals = [_elem(an.overlays, int(k)).alphaOverlayExponent for k in _vec(o)]
            if len(vals) == 1:
                return vals[0]
            return np.hstack([np.ravel(np.asarray(x, dtype=float)) for x in vals]).reshape(1, -1)
    return val


# ----------------------------------------------------------------------------------------------
# corAnal
# ----------------------------------------------------------------------------------------------
@getter("coranal")
def _coranal(v, param, args):
    """corAnal = viewGet(view,'corAnal'): current analysis if it is a corAnal, else the first"""
    types = _analysistypes(v, "analysistypes", ()) or []
    nums = [i + 1 for i, t in enumerate(types) if isinstance(t, str) and t == "corAnal"]
    if nums:
        cur = _cur_analysis(v)
        if cur is not None and _vec(cur).size == 1 and _scalar(cur) in nums:
            n = _scalar(cur)
        else:
            n = nums[0]
        return _get_analysis(v, n)
    return None


@getter("coranalparams")
def _coranalparams(v, param, args):
    """corAnalParams = viewGet(view,'corAnalParams')"""
    ca = _coranal(v, "coranal", ())
    if not is_empty(ca):
        return ca.params
    return None


def _named_overlay_getter(name):
    def f(v, param, args):
        # MATLAB quirk: looked up in the *current* analysis (not necessarily the corAnal)
        n = _overlaynum(v, "overlaynum", (name,))
        if not is_empty(n) and _mtrue(_vec(n)):
            return _overlay(v, "overlay", (n,))
        return None
    f.__doc__ = f"{name} = viewGet(view,'{name}')"
    f.__name__ = "_overlay_named_" + name
    return f


getter("co")(_named_overlay_getter("co"))
getter("amp")(_named_overlay_getter("amp"))
getter("ph")(_named_overlay_getter("ph"))


def _mindex(x, s):
    """MATLAB numeric x(s) (linear indexing) -> scalar or (1,n) array."""
    a = np.asarray(x).ravel(order="F")
    idx = (_vec(s) - 1).astype(int)
    if np.any(idx < 0) or np.any(idx >= a.size):
        raise IndexError("Index exceeds the number of array elements.")
    out = a[idx]
    if out.size == 1:
        return out.reshape(()).item()
    return out.reshape(1, -1)


def _cindex(c, s):
    """MATLAB c{s} for a scalar s."""
    lst = _cell(c)
    k = _first(s)
    if k < 1 or k > len(lst):
        raise IndexError("Index exceeds the number of array elements.")
    return lst[k - 1]


def _need_scan(args, name):
    if len(args) == 0:
        raise MatlabError(f"viewGet {name}: must specify scan.")
    return args[0]


@getter("ncycles")
def _ncycles(v, param, args):
    """ncycles = viewGet(view,'ncycles',scanNum)"""
    s = _need_scan(args, "ncycles")
    params = _coranalparams(v, "coranalparams", ())
    if not is_empty(params):
        if "ncycles" in params:
            return _mindex(params.ncycles, s)
        return _cindex(params.scanParams, s).ncycles
    return None


@getter("detrend")
def _detrend(v, param, args):
    """detrend = viewGet(view,'detrend',scanNum)"""
    s = _need_scan(args, "detrend")
    params = _coranalparams(v, "coranalparams", ())
    if not is_empty(params):
        if "detrend" in params:
            return _cindex(params.detrend, s)
        return _cindex(params.scanParams, s).detrend
    return None


@getter("spatialnorm")
def _spatialnorm(v, param, args):
    """spatialnorm = viewGet(view,'spatialnorm',scanNum)"""
    s = _need_scan(args, "spatialnorm")
    params = _coranalparams(v, "coranalparams", ())
    if not is_empty(params):
        if "spatialnorm" in params:
            return _cindex(params.spatialnorm, s)
        return _cindex(params.scanParams, s).spatialnorm
    return None


@getter("trigonometricfunction")
def _trigonometricfunction(v, param, args):
    """trigFunction = viewGet(view,'trigonometricFunction',scanNum)  (default 'Sine')"""
    s = _need_scan(args, "trigonometricFunction")
    params = _coranalparams(v, "coranalparams", ())
    if not is_empty(params):
        if "trigonometricFunction" in params:
            return _cindex(params.trigonometricFunction, s)
        if "scanParams" in params and "trigonometricFunction" in _cindex(params.scanParams, s):
            return _cindex(params.scanParams, s).trigonometricFunction
        return "Sine"  # default because it used to not be a parameter
    return None


# ----------------------------------------------------------------------------------------------
# GUI / misc
# ----------------------------------------------------------------------------------------------
@getter("fignum", "figurenumber")
def _fignum(v, param, args):
    """figureHandle = viewGet(view,'figureNumber')"""
    return v.s.get("figure")


def _stored_overlay(v, o):
    """view.analyses{curAnalysis}.overlays(o) for the stored-value branches, or None if
    MATLAB's ``~isempty(analysisNum) & ~isempty(overlayNum) & ~isempty(overlays)`` fails."""
    a = _cur_analysis(v)
    if is_empty(a) or is_empty(o):
        return None
    an = v.s.analyses[_first(a) - 1]
    if is_empty(an.overlays):
        return None
    return _elem(an.overlays, _first(o))  # MATLAB quirk: cs-list -> first


@getter("alpha")
def _alpha(v, param, args):
    """alpha = viewGet(view,'alpha',[overlaynum])

    GUI branch (figure set, no overlaynum): ``mlr.gui_state['alphaSlider']`` if present;
    otherwise the stored overlay alpha (1 if there is no overlay)."""
    if len(args) == 0 or is_empty(args[0]):
        fig = _has_fig(v)
        o = _curoverlay(v, "currentoverlay", ())
    else:
        fig = False
        o = args[0]
    gs = _gui_state()
    if fig and gs is not None and "alphaSlider" in gs:
        return gs["alphaSlider"]
    ov = _stored_overlay(v, o)
    return ov.alpha if ov is not None else 1.0


def _overlay_minmax(v, args, which):
    gs = _gui_state()
    key = "overlayMinSlider" if which == 0 else "overlayMaxSlider"
    if _has_fig(v) and gs is not None and key in gs:
        return gs[key]
    if len(args) > 0:
        o = _overlaynum(v, "overlaynum", (args[0],))
    else:
        o = _curoverlay(v, "currentoverlay", ())
    if is_empty(o):
        mlr.disp("(viewGet:overlayMin) Unknown overlay")
    ov = _stored_overlay(v, o)
    if ov is not None:
        return _mindex(ov.clip, which + 1)
    return 0.0 if which == 0 else 1.0


@getter("overlaymin")
def _overlaymin(v, param, args):
    """overlayMin = viewGet(view,'overlayMin',[overlayName])  (clip(1) of the overlay; 0 if none)"""
    return _overlay_minmax(v, args, 0)


@getter("overlaymax")
def _overlaymax(v, param, args):
    """overlayMax = viewGet(view,'overlayMax',[overlayName])  (clip(2) of the overlay; 1 if none)"""
    return _overlay_minmax(v, args, 1)


@getter("cursliceoverlaycoords")
def _cursliceoverlaycoords(v, param, args):
    """overlayCoords = viewGet(view,'cursliceoverlaycoords')"""
    return v.s.curslice.overlayCoords


@getter("curslicebasecoords")
def _curslicebasecoords(v, param, args):
    """baseCoords = viewGet(view,'curslicebasecoords')"""
    return v.s.curslice.baseCoords


@getter("defaultinterrogators")
def _defaultinterrogators(v, param, args):
    """defaultInterrogators = viewGet(view,'defaultInterrogators')

    MLR.defaultInterrogators (set by viewSet, not persistent); [] if never set. The
    mrGetPref('defaultInterrogators') list is merged by the caller (mrInterrogator), not here."""
    di = getattr(mlr, "default_interrogators", None)
    return list(di) if di else None


@getter("colormaps")
def _colormaps(v, param, args):
    """colormaps = viewGet(view,'colormaps')  (MLR.colormaps; [] if never set)"""
    cm = getattr(mlr, "colormaps", None)
    return list(cm) if cm else None


@getter("clipacrossoverlays")
def _clipacrossoverlays(v, param, args):
    """clipacrossoverlays = viewGet(view,'clipacrossoverlays',[analysisNum])  (default true)"""
    a = args[0] if len(args) > 0 else _cur_analysis(v)
    val = True
    if not is_empty(a) and _vec(a).size == 1:
        a = _scalar(a)
        if a > 0 and a <= len(v.s.analyses or []):
            val = v.s.analyses[int(a) - 1].clipAcrossOverlays
    return val


@getter("colorblending")
def _colorblending(v, param, args):
    """colorBlending = viewGet(view,'colorBlending')

    MATLAB reads the GUI popup; without GUI the value is 'Alpha blend' (not the pref)."""
    val = "Alpha blend"
    gs = _gui_state()
    if gs is not None and not is_empty(gs.get("colorBlendingPopup")):
        val = gs["colorBlendingPopup"]
    return val
