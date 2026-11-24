"""Ports of mrTools' structure validators (the 2-output forms used on load):

``isscan``, ``isanalysis``, ``isoverlay``, ``isroi``, ``isbase`` (+ ``validateCoordMap``),
``isview``.

Each returns ``(tf, struct)`` where ``struct`` is a validated copy with MATLAB's default
fields filled in, unknown fields removed where MATLAB removes them, and fields sorted
(``orderfields``). Use these whenever MATLAB would call them so that Python code sees exactly
the structures MATLAB code sees.

The copies are shallow except isscan's: a new struct whose field values -- arrays, cells,
sub-structs -- are shared with the input. A validator never modifies a value in place (a
field it changes gets a new value), so the input is untouched, and big data (an analysis'
``d``, overlay and base data, ROI coordinates) is not copied on every install and group switch.
The viewSet code that stores the result never modifies stored arrays in place either
(core/memo.py's strict mode checks it).
"""

from __future__ import annotations

import warnings

import numpy as np

from ..io.matfile import MatStruct, is_empty
from ..mlab import mround
from .mlrutil import datestr_now, get_last_dir, jet
from .prefs import get_pref

__all__ = ["isscan", "isanalysis", "isoverlay", "isroi", "isbase", "isview", "default_clip",
           "matlab_hist"]


def _empty_cell():
    return np.empty((0, 0), dtype=object)


# ----------------------------------------------------------------------------------------------
def isscan(scan: MatStruct):
    """isscan.m (2 outputs). Returns (tf, scanParams).

    tf is False if a required field is missing **or if any unknown field is present**
    (MATLAB then reports the scan as invalid)."""
    if not isinstance(scan, MatStruct):
        return False, scan
    required = ["description", "fileName", "fileType", "niftiHdr", "voxelSize", "totalFrames",
                "junkFrames", "nFrames", "dataSize", "framePeriod"]
    optional = [("originalGroupName", None), ("originalFileName", scan.get("fileName")),
                ("totalJunkedFrames", None), ("vol2tal", None), ("vol2mag", None)]
    s = scan.copy()
    tf = True
    for f in required:
        if f not in s:
            warnings.warn(f"Invalid scanParams, missing field: {f}")
            tf = False
    for f, d in optional:
        if f not in s:
            s[f] = d
    s.orderfields()
    allowed = set(required) | {f for f, _ in optional}
    if any(f not in allowed for f in s.keys()):
        tf = False
    return tf, s


# ----------------------------------------------------------------------------------------------
def isanalysis(analysis: MatStruct):
    """isanalysis.m (2 outputs). Returns (tf, analysis).

    Only top-level fields are added, so a shallow copy is enough: ``d``, ``params`` and
    ``overlays`` are the input's own objects (the 7T erAnal's ``d`` is ~400 MB)."""
    if not isinstance(analysis, MatStruct):
        return False, analysis
    a = analysis.copy(deep=False)
    tf = all(f in a for f in ("groupName", "name"))
    if "clipAcrossOverlays" not in a:
        a.clipAcrossOverlays = 0.0 if a.get("type") in ("glmAnal", "glmAnalStats") else 1.0
    name = a.get("name", "")
    for f, d in [("function", None), ("guiFunction", None), ("params", None),
                 ("date", datestr_now()), ("type", name), ("overlays", None),
                 ("curOverlay", None), ("reconcileFunction", "defaultReconcileParams"),
                 ("mergeFunction", "defaultMergeParams"), ("d", None),
                 ("clipAcrossOverlays", 1.0)]:
        if f not in a:
            a[f] = d
    a.orderfields()
    return tf, a


# ----------------------------------------------------------------------------------------------
def _is_1x2(v):
    return v is not None and not isinstance(v, str) and np.shape(v) == (1, 2)


def isoverlay(overlay: MatStruct):
    """isoverlay.m (2 outputs). Returns (tf, overlay).

    A shallow copy: ``range``/``clip``/``colorRange`` are replaced by new arrays when they are
    changed, ``data`` and ``params`` are the input's own objects."""
    if not isinstance(overlay, MatStruct):
        return False, overlay
    o = overlay.copy(deep=False)
    if not all(f in o for f in ("groupName", "name", "params", "range")):
        return False, o
    if is_empty(o.range) or not _is_1x2(o.range):
        o.range = np.array([[-1.0, 1.0]])
    rng = np.array(o.range, dtype=float).reshape(1, 2)
    for f, d in [("function", "unknown"), ("date", datestr_now()), ("type", o.name),
                 ("alpha", 1.0), ("clip", rng.copy()), ("colorRange", rng.copy()),
                 ("colormap", jet(256)), ("interrogator", "timecoursePlot"),
                 ("reconcileFunction", "defaultReconcileParams"),
                 ("mergeFunction", "defaultMergeParams"), ("colormapType", "normal"),
                 ("data", None), ("alphaOverlay", None), ("alphaOverlayExponent", 1.0)]:
        if f not in o:
            o[f] = d
    o.orderfields()
    if is_empty(o.clip) or not _is_1x2(o.clip):
        o.clip = np.array(o.range, dtype=float).reshape(1, 2).copy()
    if is_empty(o.colorRange) or not _is_1x2(o.colorRange):
        o.colorRange = np.array(o.range, dtype=float).reshape(1, 2).copy()
    if get_pref("overlayRangeBehaviour") == "New":
        r = np.array(o.range, dtype=float).reshape(1, 2).copy()
        c = np.array(o.clip, dtype=float).reshape(1, 2)
        r[0, 0] = min(c[0, 0], r[0, 0])
        r[0, 1] = max(c[0, 1], r[0, 1])
        o.range = r
    return True, o


# ----------------------------------------------------------------------------------------------
_ROI_OPTIONAL = ["viewType", "coords", "date", "color", "notes", "sformCode", "vol2mag", "vol2tal",
                 "createdBy", "createdOnBase", "displayOnBase", "createdFromSession", "branchNum",
                 "subjectID"]


def isroi(roi: MatStruct):
    """isroi.m (2 outputs). Returns (tf, roi). Unknown fields are removed.

    A shallow copy: 3-row coords become a new 4-row array, otherwise the coordinates are the
    input's own array."""
    if not isinstance(roi, MatStruct):
        return False, roi
    r = roi.copy(deep=False)
    required = ["name", "voxelSize", "xform"]
    tf = all(f in r for f in required)
    defaults = {"viewType": None, "coords": None, "date": datestr_now(), "color": "blue",
                "notes": "", "sformCode": 1.0, "vol2mag": None, "vol2tal": None, "createdBy": "",
                "createdOnBase": "", "displayOnBase": "", "createdFromSession": "",
                "branchNum": None, "subjectID": None}
    for f in _ROI_OPTIONAL:
        if f not in r:
            r[f] = defaults[f]
    for f in list(r.keys()):
        if f not in required and f not in _ROI_OPTIONAL:
            r.rmfield(f)
    if tf and not is_empty(r.coords) and np.shape(r.coords)[0] == 3:
        c = np.asarray(r.coords, dtype=float)
        r.coords = np.vstack([c, np.ones((1, c.shape[1]))])
    if "voxelSize" in r and r.voxelSize is not None:
        r.voxelSize = np.asarray(r.voxelSize, dtype=float).reshape(1, -1) \
            if not isinstance(r.voxelSize, float) else r.voxelSize
    r.orderfields()
    return tf, r


# ----------------------------------------------------------------------------------------------
def matlab_hist(y: np.ndarray, nbins: int = 100):
    """MATLAB ``[cnt, centers] = hist(y, nbins)`` for a vector."""
    y = np.asarray(y, dtype=float).ravel()
    miny, maxy = y.min(), y.max()
    if miny == maxy:
        miny = miny - np.floor(nbins / 2) - 0.5
        maxy = maxy + np.ceil(nbins / 2) - 0.5
    binwidth = (maxy - miny) / nbins
    xx = miny + binwidth * np.arange(nbins + 1)
    xx[-1] = maxy
    centers = xx[:-1] + binwidth / 2
    edges = np.concatenate([[-np.inf], (centers[:-1] + centers[1:]) / 2, [np.inf]])
    cnt = np.histogram(y, edges)[0]
    # np.histogram puts values equal to an interior edge in the right bin (histc does too),
    # and the last bin is closed on the right in both.
    return cnt, centers


def default_clip(image) -> np.ndarray:
    """defaultClip (inside isbase.m): histogram-based display clip for a base image."""
    im = np.asarray(image, dtype=float)
    vals = im[~np.isnan(im)]
    if vals.size == 0:
        return np.array([[np.nan, np.nan]])
    hist_thresh = vals.size / 1000
    cnt, val = matlab_hist(vals, 100)
    good = np.nonzero(cnt > hist_thresh)[0]
    clip_min = val[good.min()]
    clip_max = val[good.max()]
    if clip_min == clip_max:
        s = np.sort(vals)
        clip_min = s[int(mround(0.05 * len(s))) - 1]
        clip_max = s[int(mround(0.95 * len(s))) - 1]
    return np.array([[clip_min, clip_max]])


def _validate_coord_map(cm: MatStruct, base_type: int):
    cm = cm.copy(deep=False)      # fields are renamed or added, never modified in place
    if "flatDir" in cm:
        new = MatStruct(path=cm.flatDir, dims=cm.dims, flatFileName=cm.flatFileName,
                        innerCoordsFileName=cm.innerFileName, outerCoordsFileName=cm.outerFileName,
                        curvFileName=cm.curvFileName, anatFileName=cm.anatFileName)
        if "coords" in cm:
            new.coords = cm.coords
        new.innerCoords = cm.innerCoords
        new.outerCoords = cm.outerCoords
        cm = new
    elif "innerFileName" in cm:
        new = MatStruct(path=cm.get("path", ""), dims=cm.dims,
                        innerSurfaceFileName=cm.innerFileName,
                        innerCoordsFileName=cm.innerCoordsFileName,
                        outerSurfaceFileName=cm.outerFileName,
                        outerCoordsFileName=cm.outerCoordsFileName, curvFileName=cm.curvFileName,
                        anatFileName=cm.anatFileName)
        if "coords" in cm:
            new.coords = cm.coords
        for f in ("innerCoords", "outerCoords", "innerVtcs", "outerVtcs", "tris"):
            new[f] = cm[f]
        cm = new
    elif "inner" in cm:
        new = MatStruct(path=cm.get("path", ""), innerSurfaceFileName=cm.inner,
                        innerCoordsFileName=cm.inner, outerSurfaceFileName=cm.outer,
                        outerCoordsFileName=cm.outer, curvFileName=cm.curv,
                        anatFileName=cm.anatomy)
        if "coords" in cm:
            new.coords = cm.coords
        for f in ("innerCoords", "outerCoords", "innerVtcs", "outerVtcs", "tris"):
            new[f] = cm[f]
        cm = new
    if base_type == 1:
        required = ["path", "dims", "flatFileName", "innerCoordsFileName", "outerCoordsFileName",
                    "curvFileName", "anatFileName", "innerCoords", "outerCoords"]
    else:
        required = ["path", "dims", "innerSurfaceFileName", "innerCoordsFileName",
                    "outerSurfaceFileName", "outerCoordsFileName", "curvFileName", "anatFileName",
                    "innerCoords", "outerCoords", "innerVtcs", "outerVtcs", "tris"]
    tf = True
    for f in required:
        if f not in cm:
            warnings.warn(f"(isbase) Missing coordMap field: {f}")
            tf = False
    if "coords" not in cm:
        cm.coords = None
    if base_type == 2:
        if cm.get("innerCoordsFileName") == "Same as surface":
            cm.innerCoordsFileName = cm.innerSurfaceFileName
        if cm.get("outerCoordsFileName") == "Same as surface":
            cm.outerCoordsFileName = cm.outerSurfaceFileName
    return tf, cm


_BASE_OPTIONAL = ["range", "clip", "coordMap", "rotate", "surfaceRotate", "tilt", "curCoords",
                  "sliceOrientation", "type", "gamma", "vol2tal", "vol2mag", "talInfo",
                  "originalOrient", "xformFromOriginal", "alpha", "displayOverlay", "multiDisplay",
                  "multiDisplayContours", "multiAxis", "overlay", "overlayAlpha", "overlays",
                  "curCorticalDepth", "h", "plane", "fascicles", "hROI"]


def isbase(base: MatStruct):
    """isbase.m (2 outputs). Returns (tf, base). Unknown fields are removed.

    ``base.data`` must be present (as for MATLAB); range/clip defaults are computed from it.
    """
    if not isinstance(base, MatStruct):
        return False, base
    b = base.copy(deep=False)
    if "talPoints" in b:
        if "talInfo" not in b or is_empty(b.talInfo):
            b.talInfo = b.talPoints
        b.rmfield("talPoints")
    for f in ("data", "hdr", "name", "permutationMatrix"):
        if f not in b:
            return False, b
    # legacy curSlice -> curCoords
    if ("type" in b and not is_empty(b.type) and not _truthy(b.type) and "curSlice" in b
            and "sliceOrientation" in b and not is_empty(b.curSlice)
            and not is_empty(b.sliceOrientation)):
        data_shape = np.shape(b.data)
        cc = np.ceil(np.array(data_shape, dtype=float) / 2).reshape(1, -1)
        P = np.asarray(b.permutationMatrix, dtype=float)
        so = int(b.sliceOrientation)
        e = {3: [1, 0, 0], 2: [0, 1, 0], 1: [0, 0, 1]}[so]
        index = int(np.argmax(P @ np.array(e, float)))
        if so == 3:
            b.sliceOrientation = 1.0
        elif so == 1:
            b.sliceOrientation = 3.0
        cc[0, index] = float(b.curSlice)
        b.curCoords = cc
    data = np.asarray(b.data, dtype=float) if b.data is not None else np.zeros((0,))
    defaults = {
        "range": (lambda: np.array([[np.nanmin(data), np.nanmax(data)]]) if data.size else None),
        "clip": (lambda: default_clip(data) if data.size else None),
        "coordMap": None, "rotate": 0.0, "surfaceRotate": 0.0, "tilt": 0.0, "curCoords": None,
        "sliceOrientation": None, "type": None, "gamma": 1.0, "vol2tal": None, "vol2mag": None,
        "talInfo": None, "originalOrient": None, "xformFromOriginal": None, "alpha": 1.0,
        "displayOverlay": True, "multiDisplay": False, "multiDisplayContours": False,
        "multiAxis": 0.0, "overlay": None, "overlayAlpha": 0.5, "overlays": _empty_cell,
        "curCorticalDepth": None, "h": None, "plane": None, "fascicles": None, "hROI": None,
    }
    for f in _BASE_OPTIONAL:
        if f not in b:
            d = defaults[f]
            b[f] = d() if callable(d) else d
    keep = {"data", "hdr", "name", "permutationMatrix", *_BASE_OPTIONAL}
    for f in list(b.keys()):
        if f not in keep:
            b.rmfield(f)
    b.orderfields()
    if is_empty(b.type):
        b.type = not is_empty(b.coordMap)
    tf = True
    if not is_empty(b.coordMap) and _base_type(b) in (1, 2):
        ok, b.coordMap = _validate_coord_map(b.coordMap, _base_type(b))
        if not ok:
            warnings.warn("(isbase) Invalid baseCoordMap")
    b.name = get_last_dir(b.name)
    return tf, b


def _truthy(v) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    try:
        return bool(np.all(np.asarray(v)))
    except Exception:
        return bool(v)


def _base_type(b) -> int:
    t = b.type
    if isinstance(t, (bool, np.bool_)):
        return int(t)
    return int(np.asarray(t).ravel()[0]) if not is_empty(t) else 0


# ----------------------------------------------------------------------------------------------
_VIEW_REQUIRED = ["viewNum", "viewType", "baseVolumes", "curBase", "curGroup", "analyses",
                  "curAnalysis", "ROIs", "curROI", "prevROIcoords", "showROIs", "figure",
                  "curslice", "curScan"]
_VIEW_OPTIONAL = [("loadedAnalyses", _empty_cell), ("groupScanNum", None), ("labelROIs", 0.0),
                  ("roiGroup", _empty_cell), ("groupSettings", None),
                  ("displayGyrusSulcusBoundary", 0.0)]


def isview(view: MatStruct):
    """isview.m (2 outputs, without the MLR.views registry check).

    Returns (tf, view, unknown_fields): defaults filled, unknown fields removed and reported.
    """
    if not isinstance(view, MatStruct):
        return False, view, []
    v = view.copy(deep=False)
    tf = all(f in v for f in _VIEW_REQUIRED)
    for f, d in _VIEW_OPTIONAL:
        if f not in v:
            v[f] = d() if callable(d) else d
    allowed = set(_VIEW_REQUIRED) | {f for f, _ in _VIEW_OPTIONAL}
    unknown = [f for f in v.keys() if f not in allowed]
    for f in unknown:
        v.rmfield(f)
    v.orderfields()
    return tf, v, unknown
