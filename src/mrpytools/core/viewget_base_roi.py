"""viewGet base-anatomy and ROI parameters (ported from viewGet.m, ~lines 1400-2776).

Covers everything from ``displaygyrussulcusboundary`` to ``roidate``. Parameters registered
elsewhere: ``numberofbasevolumes``/``numbase``, ``curbase``, ``numberofrois``, ``currentroi``
(viewget_core) and ``roicache``/``basecache`` (caches).

Base / ROI numbers are MATLAB 1-based. The MATLAB range test ``if b & (b > 0) & (b <= n)``
is :func:`_valid` (an empty / string / out-of-range index gives ``None``, MATLAB's ``[]``).
When a (valid) *vector* of indices reaches a ``view.baseVolumes(b).field`` expression, MATLAB
assigns the first element of the comma-separated list; :func:`_first` does the same.

Transforms are computed by :mod:`mrpytools.core.xforms`; the MATLAB "current base / current
scan qform" quirks are reproduced by passing ``cur_base_qform`` (= ``viewGet(v,'baseQform')``,
the *current* base's qform, ``eye(4)`` without a base) and ``cur_scan_qform``
(= ``viewGet(v,'scanQform')``, the *current* scan's qform).
"""

from __future__ import annotations

import os
import warnings

import numpy as np

from ..io.matfile import MatOpaque, MatStruct, MatStructArray, as_list, is_empty
from ..mlab import as_row, mcolon, mround   # (mcolon re-exported: tests import it from here)
from . import memo, xforms
from .mlr import mlr
from .mlrutil import color2rgb
from .prefs import get_pref
from .registry import getter, arg, get_base_num, get_roi_num, get_scan_and_group, _scalar
from .validate import isbase
from .view import view_get


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def _codes(x):
    """MATLAB numeric view of an index argument (chars -> char codes); None if empty."""
    if is_empty(x):
        return None
    if isinstance(x, str):
        return np.array([float(ord(c)) for c in x])
    try:
        return np.asarray(x, dtype=float).ravel()
    except (TypeError, ValueError):
        return None


def _valid(i, n) -> bool:
    """MATLAB ``if i & (i > 0) & (i <= n)`` (an ``if`` on an array is true iff all elements are;
    MATLAB quirk: a char index is compared by char code)."""
    a = _codes(i)
    if a is None or a.size == 0:
        return False
    return bool(np.all((a != 0) & (a > 0) & (a <= n)))


def _first(i) -> int:
    """First element of a (valid) index as a 0-based Python int."""
    return int(np.asarray(i, dtype=float).ravel()[0]) - 1


def _nbase(v) -> int:
    return view_get(v, "numberofbasevolumes")


def _nrois(v) -> int:
    return view_get(v, "numberofROIs")


def _base(v, b):
    return v.s.baseVolumes[_first(b)]


def _roi(v, r):
    return v.s.ROIs[_first(r)]


def _base_field(v, args, field, default=None):
    """The common ``b = getBaseNum(...); if b & (b>0) & (b<=n), val = baseVolumes(b).field``."""
    b = get_base_num(v, args)
    if _valid(b, _nbase(v)):
        return _base(v, b)[field]
    return default


def _roi_field(v, args, field, default=None):
    """The common ``r = getRoiNum(...); if r & (r>0) & (r<=n), val = ROIs(r).field``."""
    r = get_roi_num(v, args)
    if _valid(r, _nrois(v)):
        return _roi(v, r)[field]
    return default


def _live_handle(h):
    """MATLAB ``if ~ishandle(val), val = []; end``: stored MATLAB graphics handles (MatOpaque or
    doubles from a .mat file) are never live here; a Python GUI object stored there is."""
    if h is None or isinstance(h, (MatOpaque, float, int, np.ndarray, np.number)):
        return None
    return h


def _first_nonsingleton(x: np.ndarray) -> int:
    for ax, s in enumerate(x.shape):
        if s != 1:
            return ax
    return 0


def _msort(x):
    """MATLAB ``sort(x)`` (along the first non-singleton dimension); [] -> None."""
    if is_empty(x):
        return None
    a = np.asarray(x)
    if a.ndim == 0:
        return a.item()
    return np.sort(a, axis=_first_nonsingleton(a))


def _mminmax(x, fn):
    """MATLAB ``min(x)`` / ``max(x)`` (NaNs ignored); [] -> None."""
    if is_empty(x):
        return None
    a = np.asarray(x, dtype=float)
    if a.ndim == 0:
        return float(a)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN -> NaN, as MATLAB
        if a.ndim <= 2 and 1 in a.shape:
            return float(fn(a))
        return fn(a, axis=_first_nonsingleton(a), keepdims=True)


def _mean(x) -> float:
    """MATLAB ``mean(x)`` of a vector ([] -> NaN, as MATLAB)."""
    if is_empty(x):
        return float("nan")
    return float(np.mean(np.asarray(x, dtype=float)))


def _msqueeze(a: np.ndarray) -> np.ndarray:
    """MATLAB ``squeeze``: 2-D arrays unchanged; else drop singleton dims, keep >= 2 dims."""
    if a.ndim <= 2:
        return a
    shp = [s for s in a.shape if s != 1]
    while len(shp) < 2:
        shp.append(1)
    return a.reshape(shp, order="F")


def _mpermute(a: np.ndarray, order) -> np.ndarray:
    """MATLAB ``permute`` (1-based order; missing trailing dims are singletons; trailing
    singleton dims of the result dropped down to 2 as MATLAB displays sizes)."""
    a = np.asarray(a)
    nd = max(len(order), a.ndim)
    a = a.reshape(a.shape + (1,) * (nd - a.ndim))
    out = np.transpose(a, [o - 1 for o in order] + list(range(len(order), nd)))
    shp = list(out.shape)
    while len(shp) > 2 and shp[-1] == 1:
        shp.pop()
    return out.reshape(shp)


def _mcols(a: np.ndarray):
    """MATLAB ``a(:,k)`` view helper: an N-D array indexed with two subscripts is treated as
    ``size(a,1) x prod(size(a,2:end))``."""
    a = np.asarray(a)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.ndim > 2:
        a = a.reshape((a.shape[0], -1), order="F")
    return a


def _cur_base_qform(v):
    """viewGet(view,'baseQform') — the *current* base's qform (eye(4) without a base).

    Returned as an empty array (MATLAB ``[]``) rather than None when the header has no qform,
    so that xforms uses it instead of the requested base's own qform."""
    q = view_get(v, "baseQform")
    return np.zeros((0, 0)) if q is None else q


def _cur_scan_qform(v):
    """viewGet(view,'scanQform') — the *current* scan's qform (MATLAB [] -> empty array)."""
    s = view_get(v, "curScan")
    g = view_get(v, "currentGroup")
    q = None
    if g is not None and mlr.groups is not None and 1 <= g <= len(mlr.groups):
        nscans = view_get(v, "nscans", g)
        if nscans >= s > 0:
            h = mlr.groups[g - 1].scanParams[s - 1].niftiHdr
            if "qform44" in h:
                q = h.qform44
    return np.zeros((0, 0)) if is_empty(q) else q


# ----------------------------------------------------------------------------------------------
# base anatomy
# ----------------------------------------------------------------------------------------------
@getter("displaygyrussulcusboundary")
def _displaygyrussulcusboundary(v, param, args):
    """val = viewGet(view,'displaygyrussulcusboundary')"""
    if "displayGyrusSulcusBoundary" in v.s:
        return v.s.displayGyrusSulcusBoundary
    return 0


@getter("basenum")
def _basenum(v, param, args):
    """baseNum = viewGet(view,'baseNum',baseName)  (a number is returned as is)"""
    base_name = args[0]  # MATLAB: varargin{1} (errors without it)
    if not isinstance(base_name, str):
        # isnumeric (MATLAB [] is numeric too -> returned as [])
        return None if is_empty(base_name) else _scalar(base_name)
    names = [b.name for b in as_list(v.s.baseVolumes)]
    hits = [i + 1 for i, n in enumerate(names) if n == base_name]
    if not hits:
        return None
    return hits[0] if len(hits) == 1 else as_row(hits)


@getter("basevolume", "baseanatomy")
def _basevolume(v, param, args):
    """basevolume = viewGet(view,'baseVolume',[baseNum])"""
    b = view_get(v, "currentBase") if len(args) == 0 else args[0]
    if is_empty(b):
        b = view_get(v, "currentBase")
    if _valid(b, _nbase(v)):
        idx = np.asarray(b, dtype=float).ravel()
        if idx.size == 1:
            return v.s.baseVolumes[int(idx[0]) - 1]
        return MatStructArray([v.s.baseVolumes[int(i) - 1] for i in idx], v.s.baseVolumes.fieldnames)
    return None


@getter("currentbasename", "curbasename")
def _currentbasename(v, param, args):
    """baseName = viewGet(view,'currentBaseName')  ('NoBase' if none)"""
    names = view_get(v, "baseNames")
    cur = view_get(v, "curBase")
    if cur is None:
        return "NoBase"
    return names[_first(cur)]


@getter("basenames")
def _basenames(v, param, args):
    """baseNames = viewGet(view,'baseNames')  (None if no bases)"""
    # (MATLAB computes an unused baseNum from varargin here)
    if not is_empty(v.s.baseVolumes):
        return [b.name for b in as_list(v.s.baseVolumes)]
    return None


@getter("basename")
def _basename(v, param, args):
    """basename = viewGet(view,'basename',[baseNum])"""
    return _base_field(v, args, "name")


@getter("basedata")
def _basedata(v, param, args):
    """basedata = viewGet(view,'basedata',[baseNum])"""
    return _base_field(v, args, "data")


@getter("basehandle")
def _basehandle(v, param, args):
    """h = viewGet(view,'baseHandle',[baseNum])  (None if the handle is stale)"""
    b = get_base_num(v, args)
    if _valid(b, _nbase(v)):
        return _live_handle(_base(v, b).get("h"))
    return None


@getter("surfaceroihandle")
def _surfaceroihandle(v, param, args):
    """h = viewGet(view,'surfaceROIHandle',[baseNum])  (None if the handle is stale)"""
    b = get_base_num(v, args)
    val = None
    if _valid(b, _nbase(v)):
        base = _base(v, b)
        if "hROI" in base:
            val = base.hROI
        val = _live_handle(val)
    return val


@getter("basehdr")
def _basehdr(v, param, args):
    """basehdr = viewGet(view,'basehdr',[baseNum])"""
    return _base_field(v, args, "hdr")


@getter("base")
def _base_get(v, param, args):
    """base = viewGet(view,'base',[baseNum])  (validated through isbase)"""
    b = get_base_num(v, args)
    if _valid(b, _nbase(v)):
        _, val = isbase(_base(v, b))
        return val
    return None


@getter("basecoordmappath")
def _basecoordmappath(v, param, args):
    """path = viewGet(view,'baseCoordMapPath',[baseNum])

    If coordMap.path does not exist, searches pref volumeDirectory for the subject directory
    (whose name the anatomy file name starts with) and its surfRelax/surfaces/... directory
    containing the inner coords file. Never creates anything."""
    b = get_base_num(v, args)
    val = None
    if not _valid(b, _nbase(v)):
        return val
    base = _base(v, b)
    if "coordMap" not in base or is_empty(base.coordMap):
        return val
    cm = base.coordMap
    val = cm.path
    if os.path.isdir(val):
        return val
    volume_directory = os.path.expanduser(get_pref("volumeDirectory") or "")    # ('~/...')
    volume_directory_list = _mdir(volume_directory)
    inner_coords_filename = cm.innerCoordsFileName
    subject_dir = ""
    mlr.disp(f"(viewGet:baseCoordMapPath) Surface directory {val} for base "
             f"{view_get(v, 'baseName', b)} does not exist, searching in volumeDirectory: "
             f"{volume_directory}")
    anat = cm.anatFileName
    for name, _isdir in volume_directory_list:
        # MATLAB: strfind(anatFileName, name) with first match at 1 (the list includes files,
        # and '.'/'..', exactly as MATLAB's dir)
        if name and anat.startswith(name):
            subject_dir = _fullfile(volume_directory, name)
            break
    if subject_dir == "":
        mlr.disp(f"(viewGet:baseCoordMapPath) Could not find a matching subjectDir in {volume_directory}")
        return val
    val = subject_dir
    for d in ("surfRelax", "surfaces", "surface", "Surface", "Surfaces"):
        if os.path.isdir(_fullfile(subject_dir, d)):
            val = _fullfile(subject_dir, d)
            if os.path.isfile(_fullfile(val, inner_coords_filename)):
                return val
    for name, isdir in _mdir(subject_dir):
        if isdir:
            if os.path.isfile(_fullfile(subject_dir, name, inner_coords_filename)):
                return _fullfile(subject_dir, name)
            surf_relax_dir = _fullfile(subject_dir, name, "surfRelax")
            if os.path.isdir(surf_relax_dir):
                val = surf_relax_dir
                if os.path.isfile(_fullfile(val, inner_coords_filename)):
                    return val
    return val


def _fullfile(*parts):
    """MATLAB fullfile (empty parts skipped; no normalisation of '.'/'..')."""
    parts = [p for p in parts if p]
    return os.path.join(*parts) if parts else ""


def _mdir(path):
    """MATLAB ``dir(path)`` as [(name, isdir)]: '.' and '..' first, then names sorted.

    ``dir('')`` lists the current directory (as MATLAB); a file lists itself; a missing path
    gives an empty list."""
    p = path if path else "."
    if os.path.isdir(p):
        try:
            names = sorted(os.listdir(p))
        except OSError:
            return []
        return [(".", True), ("..", True)] + [(n, os.path.isdir(os.path.join(p, n))) for n in names]
    if os.path.isfile(p):
        return [(os.path.basename(p), False)]
    return []


def _depth_coords(inner, outer, depths):
    """``inner + d*(outer-inner)`` for each cortical depth, memoised.

    MATLAB recomputes this on every viewGet because the result goes into a *copy* of the
    coordMap (value semantics), which on a 140k-vertex surface costs ~50 ms a call and happens
    twice per redraw. The result is a pure function of the two coordinate arrays and the depths,
    so it is cached on their identity (the cache holds references, so the ids stay valid).
    Bases are replaced wholesale when loaded, never mutated in place.
    """
    key = (id(inner), id(outer), tuple(depths))
    hit = _DEPTH_COORDS_CACHE.get(key)
    if hit is not None and hit[0] is inner and hit[1] is outer:
        return hit[2]
    coords = np.full(inner.shape + (len(depths),), np.nan)
    diff = outer - inner
    for c, d in enumerate(depths):
        # float(d): a Python scalar keeps single-precision coords single (as MATLAB)
        coords[..., c] = inner + float(d) * diff
    shp = list(coords.shape)
    while len(shp) > 2 and shp[-1] == 1:
        shp.pop()
    coords = coords.reshape(shp)
    _DEPTH_COORDS_CACHE.put(key, (inner, outer, coords))   # keep at most a few bases alive
    return coords


_DEPTH_COORDS_CACHE = memo.register("core.viewget_base_roi.depth_coords", limit=4)


@getter("basecoordmap")
def _basecoordmap(v, param, args):
    """coordMap = viewGet(view,'baseCoordMap',[baseNum],[corticalDepths])

    ``coords`` is recomputed as ``inner + d*(outer-inner)`` for each cortical depth d
    (default ``0:1/(corticalDepthBins-1):1``), shape (rows, cols, 1, 3, nDepths) (the trailing
    singleton is dropped for a single depth, as in MATLAB). Returns a modified copy."""
    b = get_base_num(v, args)
    n = _nbase(v)
    if len(args) < 2:
        bins = float(get_pref("corticalDepthBins"))
        # 0:1/(bins-1):1 (1/0 = Inf in MATLAB -> 0:Inf:1 = 0)
        cortical_depths = mcolon(0, 1 / (bins - 1) if bins != 1 else np.inf, 1)
    else:
        cortical_depths = args[1]
    val = None
    if _valid(b, n):
        val = _base(v, b).coordMap
        if not is_empty(val) and ("corticalDepths" not in val
                                  or not _isequal(val.corticalDepths, cortical_depths)):
            if "innerCoords" in val and "outerCoords" in val:
                val = val.copy(deep=False)  # MATLAB value semantics
                val.coords = _depth_coords(np.asarray(val.innerCoords), np.asarray(val.outerCoords),
                                           _mcolumns(cortical_depths))
                val.corticalDepths = cortical_depths
    return val


def _mcolumns(x):
    """``for d = x`` iterates over columns: values of a vector/scalar in order."""
    if x is None:
        return []
    a = np.asarray(x, dtype=float)
    if a.ndim == 0:
        return [float(a)]
    if a.ndim == 2 and a.shape[0] > 1 and a.shape[1] >= 1:
        # MATLAB iterates columns of a matrix; a column vector gives a single (vector) step,
        # which would fail in the assignment — only vectors are meaningful here
        return list(a.ravel(order="F"))
    return list(a.ravel())


def _isequal(a, b) -> bool:
    """MATLAB isequal for numeric arrays (same size, same values)."""
    if a is None or b is None:
        return is_empty(a) and is_empty(b)
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    x2 = x.reshape(1, 1) if x.ndim == 0 else (x.reshape(1, -1) if x.ndim == 1 else x)
    y2 = y.reshape(1, 1) if y.ndim == 0 else (y.reshape(1, -1) if y.ndim == 1 else y)
    return x2.shape == y2.shape and bool(np.array_equal(x2, y2))


def _surface_depth(v, args, b):
    if len(args) < 2:
        return view_get(v, "corticalDepth", b)
    return args[1]


def _swap_xy(vtcs):
    """val.vtcs(:,1) = vtcs(:,2); val.vtcs(:,2) = vtcs(:,1); val.vtcs(:,3) = vtcs(:,3)."""
    a = _mcols(vtcs)
    return np.column_stack([a[:, 1], a[:, 0], a[:, 2]])


_SURFACE_VTCS_CACHE = memo.register("core.viewget_base_roi.surface_vtcs", limit=4)


def _surface_vtcs(inner, outer, depth):
    """``swapXY(inner + depth*(outer-inner))``, memoised (see :func:`_depth_coords`).

    Besides saving the work, this gives the returned vertex array a stable identity, which lets
    the GUI notice that a surface's geometry has not changed and skip re-uploading it.
    """
    key = (id(inner), id(outer), float(depth))
    hit = _SURFACE_VTCS_CACHE.get(key)
    if hit is not None and hit[0] is inner and hit[1] is outer:
        return hit[2]
    vtcs = _swap_xy(inner + depth * (outer - inner))
    _SURFACE_VTCS_CACHE.put(key, (inner, outer, vtcs))
    return vtcs


@getter("basesurface")
def _basesurface(v, param, args):
    """surf = viewGet(view,'baseSurface',[baseNum],[corticalDepth])

    Display mesh: struct with ``vtcs`` (nVtx x 3, x/y swapped) interpolated between
    innerVtcs and outerVtcs at mean(corticalDepth), and ``tris``."""
    b = get_base_num(v, args)
    cortical_depth = _surface_depth(v, args, b)
    val = None
    if _valid(b, _nbase(v)):
        cm = _base(v, b).coordMap
        if not is_empty(cm):
            val = MatStruct()
            if "innerVtcs" in cm and "outerVtcs" in cm:
                val.tris = cm.tris
                val.vtcs = _surface_vtcs(np.asarray(cm.innerVtcs), np.asarray(cm.outerVtcs),
                                         _mean(cortical_depth))
            elif "innerVtcs" in cm:
                val.tris = cm.tris
                vtcs = cm.innerVtcs
                val.vtcs = _swap_xy(vtcs) if not is_empty(vtcs) else None
            else:
                val.tris = None
                val.vtcs = None
    return val


@getter("basesurfacecoords")
def _basesurfacecoords(v, param, args):
    """surf = viewGet(view,'baseSurfaceCoords',[baseNum],[corticalDepth])

    Like 'baseSurface' but from innerCoords/outerCoords (the surface in base coordinates)."""
    b = get_base_num(v, args)
    cortical_depth = _surface_depth(v, args, b)
    val = None
    if _valid(b, _nbase(v)):
        cm = _base(v, b).coordMap
        if not is_empty(cm):
            val = MatStruct()
            if "innerCoords" in cm:
                inner = _mpermute(cm.innerCoords, [2, 4, 1, 3])
                # MATLAB bug kept: tests for 'outerVtcs' (not 'outerCoords'), and falls back to
                # innerVtcs (not the permuted innerCoords). For a flat (no outerVtcs/innerVtcs/
                # tris fields) MATLAB errors on the missing field; so does this (AttributeError).
                if "outerVtcs" in cm:
                    outer = _mpermute(cm.outerCoords, [2, 4, 1, 3])
                    vtcs = inner + _mean(cortical_depth) * (outer - inner)
                else:
                    vtcs = cm.innerVtcs
                val.tris = cm.tris
            else:
                vtcs = None
                val.tris = None
            val.vtcs = _swap_xy(vtcs) if not is_empty(vtcs) else None
    return val


@getter("baseclip")
def _baseclip(v, param, args):
    """baseclip = viewGet(view,'baseclip',[baseNum])"""
    return _base_field(v, args, "clip")


@getter("baserotate")
def _baserotate(v, param, args):
    """baserotate = viewGet(view,'baserotate',[baseNum])  (.rotate for flats and single-axis
    volumes, else .surfaceRotate)"""
    b = get_base_num(v, args)
    if _valid(b, _nbase(v)):
        base_type = view_get(v, "baseType", b)
        multi_axis = view_get(v, "baseMultiAxis", b)
        if base_type == 1 or (base_type == 0 and multi_axis == 0):
            return _base(v, b).rotate
        return _base(v, b).surfaceRotate
    return None


@getter("rotate")
def _rotate(v, param, args):
    """rotate = viewGet(view,'rotate')  (current base; 0 for surfaces)"""
    base_type = view_get(v, "baseType")
    val = 0.0
    if base_type is not None and base_type <= 1:   # MATLAB: [] <= 1 is false
        cur = view_get(v, "curBase")
        if cur is not None:
            val = _base(v, cur).rotate
    return val


@getter("rotatesurface", "surfacerotate")
def _rotatesurface(v, param, args):
    """rotate = viewGet(view,'rotateSurface')  (surfaces, or volumes in multi-axis/3D view)"""
    base_type = view_get(v, "baseType")
    val = 0.0
    if base_type is not None and (base_type == 2 or (base_type == 0 and view_get(v, "baseMultiAxis") > 0)):
        cur = view_get(v, "curBase")
        if cur is not None:
            val = _base(v, cur).surfaceRotate
    return val


@getter("basetilt")
def _basetilt(v, param, args):
    """basetilt = viewGet(view,'baseTilt',[baseNum])"""
    return _base_field(v, args, "tilt")


@getter("basecurslice", "baseslice", "curslice", "currentslice")
def _basecurslice(v, param, args):
    """slice = viewGet(view,'baseSlice',[baseNum])  (1 if unset)"""
    val = 1
    b = get_base_num(v, args)
    if _valid(b, _nbase(v)):
        cc = _base(v, b).curCoords
        if not is_empty(cc) and np.size(cc) == 3:
            idx = view_get(v, "baseSliceIndex", b)
            val = _scalar(np.asarray(cc).ravel(order="F")[idx - 1])
    return val


@getter("baserawslice")
def _baserawslice(v, param, args):
    """slice = viewGet(view,'baseRawSlice',orientation,sliceNum,[baseNum])  (no rotation)"""
    if len(args) < 2:
        mlr.disp("(viewGet:baseRawSlice) Must specify orientation and sliceNum")
        return None
    orientation = _scalar(args[0])
    slice_num = _scalar(args[1])
    b = get_base_num(v, args, 3)
    if _valid(b, _nbase(v)):
        if orientation in (1, 2, 3):
            data = np.asarray(_base(v, b).data)
            base_dims = list(data.shape)
            while len(base_dims) > 2 and base_dims[-1] == 1:
                base_dims.pop()
            # MATLAB: baseDims(orientation) errors if the data has fewer dims
            if 1 <= slice_num <= base_dims[orientation - 1]:
                k = int(slice_num) - 1
                if data.ndim < 3:
                    data = data.reshape(data.shape + (1,) * (3 - data.ndim))
                if orientation == 1:
                    sl = data[k:k + 1, :, :]
                elif orientation == 2:
                    sl = data[:, k:k + 1, :]
                else:
                    sl = data[:, :, k:k + 1]
                return _msqueeze(sl)
            mlr.disp(f"(viewGet:baseRawSlice) sliceNum: {slice_num} out of range")
        else:
            mlr.disp(f"(viewGet:baseRawSlice) orientation: {orientation} out of range")
    else:
        mlr.disp(f"(viewGet:baseRawSlice) baseNum: {b} out of range")
    return None


@getter("basecorticaldepth", "corticaldepth", "curcorticaldepth")
def _basecorticaldepth(v, param, args):
    """depth = viewGet(view,'corticalDepth',[baseNum])  (sorted curCorticalDepth)"""
    b = get_base_num(v, args)
    if _valid(b, _nbase(v)):
        return _msort(_base(v, b).curCorticalDepth)
    return None


@getter("corticalmindepth", "basecorticalmindepth", "mincorticaldepth")
def _corticalmindepth(v, param, args):
    """depth = viewGet(view,'corticalMinDepth',[baseNum])"""
    b = get_base_num(v, args)
    if _valid(b, _nbase(v)):
        return _mminmax(_base(v, b).curCorticalDepth, np.nanmin)
    return None


@getter("corticalmaxdepth", "basecorticalmaxdepth", "maxcorticaldepth")
def _corticalmaxdepth(v, param, args):
    """depth = viewGet(view,'corticalMaxDepth',[baseNum])"""
    b = get_base_num(v, args)
    if _valid(b, _nbase(v)):
        return _mminmax(_base(v, b).curCorticalDepth, np.nanmax)
    return None


@getter("basesliceorientation", "sliceorientation")
def _basesliceorientation(v, param, args):
    """o = viewGet(view,'baseSliceOrientation',[baseNum])  (1 sag, 2 cor, 3 axial)"""
    return _base_field(v, args, "sliceOrientation")


@getter("baserange")
def _baserange(v, param, args):
    """baserange = viewGet(view,'baserange',[baseNum])"""
    return _base_field(v, args, "range")


@getter("basegamma")
def _basegamma(v, param, args):
    """baseGamma = viewGet(view,'baseGamma',[baseNum])"""
    return _base_field(v, args, "gamma")


@getter("baseoverlay")
def _baseoverlay(v, param, args):
    """baseOverlay = viewGet(view,'baseoverlay',[baseNum])"""
    return _base_field(v, args, "overlay")


@getter("baseoverlayalpha")
def _baseoverlayalpha(v, param, args):
    """alpha = viewGet(view,'baseoverlayAlpha',[baseNum])  (1 if no base)"""
    return _base_field(v, args, "overlayAlpha", default=1.0)


@getter("basetype")
def _basetype(v, param, args):
    """baseType = viewGet(view,'baseType',[baseNum])  (0 volume, 1 flat, 2 surface; as stored)"""
    return _base_field(v, args, "type")


@getter("basealpha")
def _basealpha(v, param, args):
    """baseAlpha = viewGet(view,'baseAlpha',[baseNum])"""
    return _base_field(v, args, "alpha")


@getter("basedisplayoverlay")
def _basedisplayoverlay(v, param, args):
    """tf = viewGet(view,'baseDisplayOverlay',[baseNum])"""
    return _base_field(v, args, "displayOverlay")


@getter("basemultidisplay")
def _basemultidisplay(v, param, args):
    """tf = viewGet(view,'baseMultiDisplay',[baseNum])"""
    return _base_field(v, args, "multiDisplay")


@getter("basemultidisplaycontours")
def _basemultidisplaycontours(v, param, args):
    """tf = viewGet(view,'baseMultiDisplayContours',[baseNum])"""
    return _base_field(v, args, "multiDisplayContours")


@getter("basemultiaxis")
def _basemultiaxis(v, param, args):
    """multiAxis = viewGet(view,'baseMultiAxis',[baseNum])  (0 single, 1 multi, 2 3D)"""
    return _base_field(v, args, "multiAxis")


#: viewGet 'baseSurfaceDims' (viewGet.m:1910-1920) swaps coordMap.dims' first two entries for
#: every type-2 base: right for a surface, whose importSurfaceOFF stores hdr.dim([3 2 4])
#: (importSurfaceOFF.m:174) -- the swap gives back the anatomy's size, the volume its coordinates
#: index --, wrong for a plane base (mlrAnatomy's Make plane), whose coordMap.dims is the canonical
#: volume's size as it is (mlrAnatomyPlugin.m:557) and indexes its coordinates (calcPlaneCoords):
#: a 4 x 5 x 3 canonical gives [5 4 3]. MATLAB's callers -- drawSurfaceROI.m:155,
#: searchForVoxel.m:372, mlrGetMouseCoords.m:106 -- assign it and never read it (they read
#: coordMap.coords at the picked vertex), as do the port's (gui/logic.py surface_mouse_coords,
#: plot/searchvoxel.py nearest_vertex, roi/surface.py): nothing shown depends on it. FIX: a plane
#: base's dims as they are; True reproduces MATLAB's swap for it (docs/differences.md, "ROI >
#: Convert and Show > Set Group", the baseSurfaceDims row).
MATLAB_PLANE_SURFACE_DIMS = False


@getter("basesurfacedims")
def _basesurfacedims(v, param, args):
    """dims = viewGet(view,'baseSurfaceDims',[baseNum])  (coordMap.dims([2 1 3]) for surfaces:
    the size of the volume whose array coordinates the coordMap holds; a plane base's coordMap.dims
    as it is -- MATLAB swaps it too, :data:`MATLAB_PLANE_SURFACE_DIMS`)"""
    b = get_base_num(v, args)
    base_type = view_get(v, "baseType", b)
    if base_type is not None and base_type == 2:
        base = _base(v, b)
        d = np.asarray(base.coordMap.dims, dtype=float).ravel(order="F")
        if not MATLAB_PLANE_SURFACE_DIMS and not is_empty(base.get("plane")):
            return as_row(d[:3])
        return as_row([d[1], d[0], d[2]])
    return None


@getter("basedims")
def _basedims(v, param, args):
    """dims = viewGet(view,'baseDims',[baseNum])  (size(data), padded to 3 dims)"""
    b, base = get_base_num(v, args, want_base=True)
    if not is_empty(base):
        shp = list(np.shape(base.data))
        while len(shp) > 2 and shp[-1] == 1:   # MATLAB size drops trailing singletons
            shp.pop()
        while len(shp) < 2:
            shp.append(1)
        if len(shp) == 2:
            shp.append(1)
        return as_row(shp)
    return None


@getter("basecurcoords", "curcoords", "currentcoordinates")
def _basecurcoords(v, param, args):
    """coords = viewGet(view,'baseCurCoords',[baseNum])  (3rd value 1 for 2-D images)"""
    b = get_base_num(v, args)
    if b is not None:
        # MATLAB quirk: no range check (out-of-range index errors)
        val = v.s.baseVolumes[_first(b)].curCoords
        if not is_empty(val) and np.size(val) == 2:
            a = np.asarray(val, dtype=float)
            col = a.ndim == 2 and a.shape[1] == 1
            val = np.append(a.ravel(), 1.0).reshape((3, 1) if col else (1, 3))
        return val
    return None


# ---- base transforms -------------------------------------------------------------------------
@getter("base2tal")
def _base2tal(v, param, args):
    """xform = viewGet(view,'base2tal',[baseNum])  (base -> talairach, incl. shiftOriginXform)"""
    b = get_base_num(v, args)
    if b is not None and _valid(b, _nbase(v)):
        return xforms.base2tal(_base(v, b))
    return None


@getter("base2mag", "basexform")
def _base2mag(v, param, args):
    """xform = viewGet(view,'base2mag',[baseNum])  (base -> magnet, incl. shiftOriginXform;
    'baseXform' is the same without the shiftOriginXform)"""
    b = get_base_num(v, args)
    # MATLAB: (b > 0) && (b <= n) errors for b = [] -> None here
    if b is None or not _valid(b, _nbase(v)):
        return None
    base = _base(v, b)
    code = view_get(v, "baseSformCode", b)
    if (not is_empty(code) and float(np.asarray(code).ravel()[0]) == 0
            and get_pref("verbose") == "Yes"):
        mlr.disp("(viewGet:baseXform) sform is not set. Using qform to align to base anatomy. "
                 "Run mrAlign then mrUpdateNiftiHdr to fix this")
    # MATLAB quirk: with sform_code 0 the *current* base's qform is used
    cq = _cur_base_qform(v)
    if param == "basexform":
        return xforms.base_xform(base, cq)
    return xforms.base2mag(base, cq)


@getter("base2base")
def _base2base(v, param, args):
    """xform = viewGet(view,'base2base',baseNum1,[baseNum2])  (baseNum2/current -> baseNum1)

    ``inv(base2magTo)*base2magFrom``. A singular base2mag of baseNum1 (a degenerate sform):
    MATLAB's inv prints "Warning: Matrix is singular to working precision." and returns Inf(4),
    so the transform is all Inf and NaN and callers place nothing; here the same warning
    (``mlr.disp``) and the same product (numpy's inv raises)."""
    if len(args) < 1:
        mlr.disp("(viewGet:base2base) Most specify baseNum1")
        return None
    base_from = view_get(v, "curBase") if len(args) == 1 else args[1]
    base_to_num = view_get(v, "baseNum", args[0])
    base_from_num = view_get(v, "baseNum", base_from)
    # MATLAB quirk: an unknown name gives [] which base2mag turns into the current base
    to = view_get(v, "base2mag", base_to_num)
    frm = view_get(v, "base2mag", base_from_num)
    if to is not None and frm is not None:
        try:
            inv_to = xforms.inv(to)
        except np.linalg.LinAlgError:
            mlr.disp("Warning: Matrix is singular to working precision.")
            inv_to = np.full((4, 4), np.inf)
            with np.errstate(invalid="ignore"):
                return inv_to @ np.asarray(frm, dtype=float)       # (Inf*0: NaN, as MATLAB's)
        return inv_to @ frm
    mlr.disp(f"(viewGet:base2base) Could not compute transform of base "
             f"{view_get(v, 'baseName', base_to_num)} to base {view_get(v, 'baseName', base_from_num)}")
    return None


@getter("base2scan")
def _base2scan(v, param, args):
    """xform = viewGet(view,'base2scan',[scanNum],[groupNum],[baseNum])  (base -> scan coords)"""
    s, g = get_scan_and_group(v, args, param)
    if g is None:
        return None
    nscans = view_get(v, "nscans", g)
    b = get_base_num(v, args, 3)
    n = _nbase(v)
    if b is not None and _valid(b, n) and nscans >= s and s > 0:
        sp = mlr.groups[g - 1].scanParams[s - 1]
        return xforms.base2scan(sp, _base(v, b), cur_scan_qform=_cur_scan_qform(v),
                                cur_base_qform=_cur_base_qform(v), warn_key=(s, g, b))
    return None


@getter("base2roi")
def _base2roi(v, param, args):
    """xform = viewGet(view,'base2roi',[roiNum],[baseNum])  (base -> ROI coords)"""
    b = get_base_num(v, args, 2)
    n = _nbase(v)
    r = get_roi_num(v, args)
    nrois = _nrois(v)
    if b is not None and r is not None and _valid(b, n) and _valid(r, nrois):
        return xforms.base2roi(_roi(v, r), _base(v, b), cur_base_qform=_cur_base_qform(v))
    return None


@getter("basevol2tal")
def _basevol2tal(v, param, args):
    """vol2tal = viewGet(view,'baseVol2tal',[baseNum])"""
    b, base = get_base_num(v, args, want_base=True)
    return base.vol2tal if not is_empty(base) else None


@getter("basevol2mag")
def _basevol2mag(v, param, args):
    """vol2mag = viewGet(view,'baseVol2mag',[baseNum])"""
    b, base = get_base_num(v, args, want_base=True)
    return base.vol2mag if not is_empty(base) else None


@getter("basesform")
def _basesform(v, param, args):
    """sform = viewGet(view,'baseSform',[baseNum])  (eye(4) if no base)"""
    b, base = get_base_num(v, args, want_base=True)
    return base.hdr.sform44 if not is_empty(base) else np.eye(4)


@getter("baseqform")
def _baseqform(v, param, args):
    """qform = viewGet(view,'baseqform',[baseNum])  (eye(4) if no base)"""
    b, base = get_base_num(v, args, want_base=True)
    return base.hdr.qform44 if not is_empty(base) else np.eye(4)


@getter("basesformcode")
def _basesformcode(v, param, args):
    """code = viewGet(view,'baseSformCode',[baseNum])  (None if no base)"""
    b, base = get_base_num(v, args, want_base=True)
    return base.hdr.sform_code if not is_empty(base) else None


@getter("basevolpermutation")
def _basevolpermutation(v, param, args):
    """P = viewGet(view,'basevolpermutation',[baseNum])  (eye(3) if no base)"""
    b, base = get_base_num(v, args, want_base=True)
    return base.permutationMatrix if not is_empty(base) else np.eye(3)


@getter("basesliceindex")
def _basesliceindex(v, param, args):
    """idx = viewGet(view,'basesliceindex',[baseNum])  (surfaces 1, flats 3, else the data
    dimension of the current slice orientation)"""
    b = get_base_num(v, args)
    base_type = view_get(v, "baseType", b)
    if base_type is not None and base_type == 2:
        return 1
    if base_type is not None and base_type == 1:
        return 3
    # MATLAB quirk: uses the *current* base's sliceOrientation, not base b's
    so = view_get(v, "sliceOrientation")
    perm = np.asarray(view_get(v, "baseVolPermutation", b), dtype=float)
    so = None if is_empty(so) else _scalar(so)
    if so not in (1, 2, 3):
        return None  # MATLAB: 'index' undefined -> error
    e = np.zeros(3)
    e[so - 1] = 1
    return int(np.argmax(perm @ e)) + 1


@getter("basevoxelsize")
def _basevoxelsize(v, param, args):
    """voxelSize = viewGet(view,'basevoxelsize',[baseNum])  (hdr.pixdim([2 3 4])')"""
    b, base = get_base_num(v, args, want_base=True)
    if not is_empty(base):
        p = np.asarray(base.hdr.pixdim, dtype=float)
        if p.ndim < 2:
            p = p.reshape(1, -1)
        # pixdim([2 3 4]) keeps the vector's orientation, then ' transposes it
        sel = p.ravel(order="F")[[1, 2, 3]]
        col = p.shape[1] == 1 and p.shape[0] > 1
        return sel.reshape(1, 3) if col else sel.reshape(3, 1)
    return None


# ----------------------------------------------------------------------------------------------
# ROIs
# ----------------------------------------------------------------------------------------------
@getter("visiblerois")
def _visiblerois(v, param, args):
    """roiList = viewGet(view,'visiblerois')  (1 x k; current ROI drawn last for 'all')"""
    selected = view_get(v, "currentroi")
    n = _nrois(v)
    option = view_get(v, "showROIs")
    if option in ("all", "all perimeter"):
        sel = None if is_empty(selected) else np.asarray(selected, dtype=float).ravel()
        if sel is not None and np.all(sel != 0):
            s0 = int(sel[0])  # MATLAB colon uses the first element of a vector
            vals = list(range(1, s0)) + list(range(s0 + 1, n + 1)) + list(sel)
            return as_row(vals)
        return as_row(range(1, n + 1))
    if option in ("selected", "selected perimeter"):
        return selected
    if option in ("group", "group perimeter"):
        return view_get(v, "roiGroup")
    return None


@getter("showrois")
def _showrois(v, param, args):
    """show = viewGet(view,'showROIs')"""
    return v.s.showROIs


@getter("labelrois")
def _labelrois(v, param, args):
    """tf = viewGet(view,'labelROIs')"""
    return v.s.labelROIs


@getter("roigroup", "currentroigroup")
def _roigroup(v, param, args):
    """roiNums = viewGet(view,'roiGroup')  (1 x k; None if none)"""
    names = v.s.roiGroup
    if isinstance(names, str):
        names = [names]
    elif isinstance(names, np.ndarray) and names.dtype == object:
        names = [str(x) for x in names.ravel(order="F")]
    elif not isinstance(names, list):
        names = []   # numeric roiGroup: strcmp with numbers is always false
    val = []
    for i in range(1, _nrois(v) + 1):
        if view_get(v, "roiName", i) in names:
            val.append(i)
    return as_row(val) if val else None


@getter("roigroupnames", "currentroigroupnames")
def _roigroupnames(v, param, args):
    """names = viewGet(view,'roiGroupNames')  (list of str)"""
    rg = v.s.roiGroup
    if rg is None or (isinstance(rg, (np.ndarray, float, int)) and not
                      (isinstance(rg, np.ndarray) and rg.dtype == object)):
        # isnumeric: legacy numeric roiGroup -> names. MATLAB "fixes it back in the view", but
        # that only modifies viewGet's local copy, so the view is NOT changed (kept here).
        val = []
        for x in ([] if rg is None else np.asarray(rg, dtype=float).ravel()):
            name = view_get(v, "roiName", x)
            if not is_empty(name):
                val.append(name)
        return val
    if isinstance(rg, np.ndarray):
        return [str(x) for x in rg.ravel(order="F")]
    return rg


@getter("roinum")
def _roinum(v, param, args):
    """roiNum = viewGet(view,'roiNum',roiName)  (a valid number is returned rounded)"""
    if len(args) == 0:
        raise ValueError("viewGet roiNum: must specify ROI name")  # mrErrorDlg
    roi_name = args[0]
    n = _nrois(v)
    if n == 0:
        return None
    # isscalar: numbers, and (MATLAB quirk) one-character strings, compared by char code
    if isinstance(roi_name, str) and len(roi_name) == 1:
        x = float(ord(roi_name))
        return int(mround(x)) if 1 <= x <= n else None
    if not isinstance(roi_name, str):
        if roi_name is not None and np.size(roi_name) == 1:
            x = float(np.asarray(roi_name).ravel()[0])
            return int(mround(x)) if 1 <= x <= n else None
        if is_empty(roi_name):
            return None  # strcmp([], names) -> no match
        return None
    names = [r.name for r in as_list(v.s.ROIs)]
    hits = [i + 1 for i, nm in enumerate(names) if nm == roi_name]
    if not hits:
        return None
    if len(hits) > 1:
        mlr.warn(f"(viewGet) you have multiple ROIs with the name {roi_name}")
    return hits[-1]


@getter("roi")
def _roi_get(v, param, args):
    """roi = viewGet(view,'roi',[roiNum])"""
    r = get_roi_num(v, args)
    if _valid(r, _nrois(v)):
        idx = np.asarray(r, dtype=float).ravel()
        if idx.size == 1:
            return v.s.ROIs[int(idx[0]) - 1]
        return MatStructArray([v.s.ROIs[int(i) - 1] for i in idx], v.s.ROIs.fieldnames)
    return None


@getter("roinames")
def _roinames(v, param, args):
    """roiNames = viewGet(view,'roiNames')  (None if no ROIs)"""
    if not is_empty(v.s.ROIs):
        return [r.name for r in as_list(v.s.ROIs)]
    return None


@getter("roiname")
def _roiname(v, param, args):
    """roiName = viewGet(view,'roiName',[roiNum])  (list for a vector/cell of ROIs)"""
    r = get_roi_num(v, args)
    if isinstance(r, (list, tuple)) or (isinstance(r, np.ndarray) and r.dtype == object):
        # cell array of ROIs. MATLAB does val(end+1) = name, which only works for
        # one-character names (errors otherwise); a list of names is returned here.
        return [view_get(v, "roiName", x) for x in as_list(r)]
    if isinstance(r, str):
        return r if view_get(v, "roiNum", r) is not None else None
    if _valid(r, _nrois(v)):
        idx = np.asarray(r, dtype=float).ravel()
        if idx.size == 1:
            return v.s.ROIs[int(idx[0]) - 1].name
        return [v.s.ROIs[int(i) - 1].name for i in idx]
    return None


@getter("roicoords")
def _roicoords(v, param, args):
    """coords = viewGet(view,'roiCoords',[roiNum])  (4 x N, ROI voxel coordinates)"""
    return _roi_field(v, args, "coords")


@getter("prevroicoords")
def _prevroicoords(v, param, args):
    """coords = viewGet(view,'prevRoiCoords')"""
    return v.s.prevROIcoords


@getter("roicolor")
def _roicolor(v, param, args):
    """color = viewGet(view,'roicolor',[roiNum])"""
    return _roi_field(v, args, "color")


def _pref_color_names():
    """mrGetPref('colorNames') validated as in color2RGB.m -> [(fixBadChars(name), rgb)]: core/
    colormaps.py ``pref_color_names`` (the public one; this name is kept for older imports)."""
    from .colormaps import pref_color_names
    return pref_color_names()


@getter("roicolorrgb")
def _roicolorrgb(v, param, args):
    """rgb = viewGet(view,'roicolorRGB',[roiNum])  (1 x 3)"""
    color = view_get(v, "roiColor") if len(args) == 0 else view_get(v, "roiColor", args[0])
    # color2RGB: a numeric colour is returned unchanged; empty/unknown names -> white
    if not isinstance(color, str) and not is_empty(color):
        return color
    return as_row(color2rgb(color, _pref_color_names()))


@getter("roivol2mag")
def _roivol2mag(v, param, args):
    """vol2mag = viewGet(view,'roiVol2mag',[roiNum])"""
    return _roi_field(v, args, "vol2mag")


@getter("roivol2tal")
def _roivol2tal(v, param, args):
    """vol2tal = viewGet(view,'roiVol2tal',[roiNum])"""
    return _roi_field(v, args, "vol2tal")


@getter("roisformcode")
def _roisformcode(v, param, args):
    """code = viewGet(view,'roiSformCode',[roiNum])"""
    return _roi_field(v, args, "sformCode")


@getter("roi2mag", "roixform")
def _roi2mag(v, param, args):
    """xform = viewGet(view,'roi2mag',[roiNum])  (ROI -> magnet, incl. shiftOriginXform;
    'roiXform' without it). MATLAB quirk: eye(4) if the ROI does not exist."""
    r = get_roi_num(v, args)
    if _valid(r, _nrois(v)):
        roi = _roi(v, r)
        return xforms.roi_xform(roi) if param == "roixform" else xforms.roi2mag(roi)
    return np.eye(4)


@getter("roi2tal")
def _roi2tal(v, param, args):
    """xform = viewGet(view,'roi2tal',[roiNum])  (ROI -> talairach, incl. shiftOriginXform).
    MATLAB quirk: eye(4) if the ROI does not exist."""
    r = get_roi_num(v, args)
    if _valid(r, _nrois(v)):
        return xforms.roi2tal(_roi(v, r))
    return np.eye(4)


@getter("roi2roi")
def _roi2roi(v, param, args):
    """xform = viewGet(view,'roi2roi',[fromROINum],[toROINum])"""
    r_from = get_roi_num(v, args)
    r_to = get_roi_num(v, args, 2)
    n = _nrois(v)
    # MATLAB: && on [] errors -> None here
    if r_from is None or r_to is None:
        return None
    if _valid(r_from, n) and _valid(r_to, n):
        return xforms.roi2roi(_roi(v, r_from), _roi(v, r_to))
    return None


def _roi_str_field(field):
    def f(v, param, args):
        return _roi_field(v, args, field, default="")
    return f


for _name, _field in (("roinotes", "notes"), ("roicreatedby", "createdBy"),
                      ("roicreatedonbase", "createdOnBase"), ("roidisplayonbase", "displayOnBase"),
                      ("roicreatedfromsession", "createdFromSession"),
                      ("roibranchnum", "branchNum"), ("roisubjectid", "subjectID")):
    _fn = _roi_str_field(_field)
    _fn.__name__ = f"_{_name}"
    _fn.__doc__ = f"val = viewGet(view,'{_name}',[roiNum])  (ROIs(r).{_field}; '' if no ROI)"
    getter(_name)(_fn)


@getter("roivoxelsize")
def _roivoxelsize(v, param, args):
    """voxelSize = viewGet(view,'roivoxelsize',[roiNum])"""
    return _roi_field(v, args, "voxelSize")


@getter("roivolume")
def _roivolume(v, param, args):
    """vol = viewGet(view,'roivolume',[roiNum])  (prod(voxelSize) * nCoords)"""
    r = get_roi_num(v, args)
    if _valid(r, _nrois(v)):
        roi = _roi(v, r)
        if not is_empty(roi.voxelSize) and not is_empty(roi.coords):
            c = np.asarray(roi.coords)
            ncoords = c.shape[1] if c.ndim >= 2 else 1
            return float(np.prod(np.asarray(roi.voxelSize, dtype=float))) * ncoords
    return None


@getter("roidate")
def _roidate(v, param, args):
    """date = viewGet(view,'roidate',[roiNum])"""
    return _roi_field(v, args, "date")
