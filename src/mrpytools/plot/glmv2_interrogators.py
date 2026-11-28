"""GLM_v2's interrogators that read ROIs and overlays (mrTools/mrLoadRet/Plugin/GLM_v2/
interrogatorFunctions): roiHistogram, findMaxRoi, getMaxRoiHrf, computeTemporalSNR,
computeImageSNR and dummy. GLM_v2Plugin.m:274-287 adds every file of that folder to the
interrogator popup (mlrAdjustGUI 'add','interrogator'); the others are in plot/roibaseoverlay.py
(roiBaseOverlayPlot), plot/hdrsinglevalue.py (getOverlayFromGlmAnalysis) and
plot/roiconfidence.py (roisConfidenceInterval).

Each is called as an interrogator, ``fn(view, overlayNum, scanNum, x, y, z, roi)`` (mrInterrogator
mouseDownHandler; ``roi`` the visible ROIs the click falls in), and ported line by line, Qt-free:

* :func:`roi_histogram` (roiHistogram.m) returns the histogram figure (selectGraphWin);
* :func:`find_max_roi`, :func:`compute_temporal_snr`, :func:`compute_image_snr` print -- MATLAB
  writes into its command window; here the same text goes to a text window
  (``mlr.ui.text_window``) and the log -- and return nothing, so no graph window opens;
* :func:`get_max_roi_hrf` prints the same way and opens a new figure (MATLAB's ``figure``);
* :func:`dummy` is MATLAB's debugging hook: it stops in the debugger (``keyboard``), then prints the
  fraction of the overlay's values below .05.

With ``show=False`` the printing ones return what they computed (a :class:`Report`: the text and
the numbers) instead of showing it -- for scripts and tests. MATLAB's data errors are fixed by
default, each with a switch that reproduces MATLAB (``matlab=True``); its crashes are fixed where
the intent is evident (docs/differences.md, "GLM_v2 interrogators"). Shared pieces: maskOverlay
over a whole scan (:func:`mask_overlay`), selectInList (:func:`select_in_list`) and GLM_v2's
getRoisBox / loadScanRois (:func:`get_rois_box`, :func:`load_scan_rois`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .. import mlab
from ..core.mlr import mlr
from ..core.view import view_get
from ..io.matfile import MatStruct, as_list, is_empty
from .figure import FigureSpec, Panel, Trace

__all__ = ["Report", "sprintf_f", "overlay_list", "mask_overlay", "select_in_list",
           "roi_scan_coords",
           "get_rois_box", "load_scan_rois", "nanstd", "num2str_row", "dummy", "roi_histogram",
           "find_max_roi", "get_max_roi_hrf", "compute_temporal_snr", "compute_image_snr",
           "HIST_COLOR", "DUMMY_LAST"]

#: MATLAB's default bar colour (hist's bars), R2014b and later
HIST_COLOR = (0.0, 0.447, 0.741)

#: What the last :func:`dummy` call was given ("easy access to currently loaded data": MATLAB
#: stops in the debugger instead): the view, overlayNum, scanNum, x, y, z, roi and the overlay(s)
DUMMY_LAST: dict = {}


# ==============================================================================================
# small MATLAB pieces
# ==============================================================================================
def _ints(x) -> list:
    if is_empty(x):
        return []
    return [int(round(float(t))) for t in np.ravel(np.asarray(x, dtype=float), order="F")]


def overlay_list(overlay_num) -> list:
    """mrInterrogator's ``overlayNum`` (viewGet 'currentOverlay': [], a number, or GLM_v2's
    several selected overlays) as a list of 1-based numbers."""
    return _ints(overlay_num)


def nanstd(x, axis=None):
    """The Statistics Toolbox's ``nanstd(x, 0, dim)``: the standard deviation of the non-NaN
    values, normalised by n - 1 (by n when n is 1: 0, as MATLAB's std of one value); NaN where
    there is none."""
    x = np.asarray(x, dtype=float)
    ok = ~np.isnan(x)
    n = np.sum(ok, axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.sum(np.where(ok, x, 0.0), axis=axis) / np.where(n == 0, np.nan, n)
        dev = np.where(ok, x - (mean if axis is None else np.expand_dims(mean, axis)), 0.0)
        ss = np.sum(dev * dev, axis=axis)
        denom = np.where(n == 1, 1.0, n - 1.0)
        return np.sqrt(np.where(n == 0, np.nan, ss / np.where(denom == 0, np.nan, denom)))


def num2str_row(x) -> str:
    """MATLAB's ``num2str`` of a row vector. Integers: every element right-aligned in a field of
    the largest magnitude's digits, plus one for a minus sign if any element is negative, plus
    two (num2str.m's ``%<d+2>d``), the result stripped -- ``num2str([81 133 37])`` is
    '81  133   37'. Other values: num2str's significant digits for the largest magnitude, each
    element two spaces after the last (mlab.num2str). NaN/Inf as MATLAB writes them."""
    a = np.ravel(np.asarray(x, dtype=float))
    if a.size == 0:
        return ""
    finite = a[np.isfinite(a)]
    if finite.size and not np.all(finite == np.trunc(finite)):
        return mlab.num2str(a)
    xmax = float(np.max(np.abs(finite))) if finite.size else 0.0
    d = 1 if xmax == 0 else int(math.floor(math.log10(xmax))) + 1
    if np.any(a < 0):
        d += 1
    width = d + 2
    parts = [("%d" % v if np.isfinite(v) else mlab.sprintf_g(v, 5)).rjust(width) for v in a]
    return "".join(parts).strip()


def sprintf_f(x, precision) -> str:
    """MATLAB's ``sprintf('%.<precision>f', x)`` of a real number: NaN, Inf and -Inf as MATLAB
    writes them (C's 'nan', 'inf' otherwise)."""
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return "%.*f" % (int(precision), x)


@dataclass
class Report:
    """What a printing interrogator computed: ``text`` (what MATLAB writes into the command
    window) and its numbers by name (``values``), and a figure (``spec``) where MATLAB draws
    one."""
    text: str = ""
    values: dict = field(default_factory=dict)
    spec: Optional[FigureSpec] = None


class _Printer:
    """MATLAB's ``fprintf(1, ...)`` / ``disp`` into one block of text."""

    def __init__(self):
        self.parts: list = []

    def write(self, s):
        self.parts.append(str(s))

    def line(self, s=""):
        self.parts.append(str(s) + "\n")

    @property
    def text(self) -> str:
        return "".join(self.parts)


def _finish(printer, title, show, report):
    """Show the printed text (a text window: the GUI's command window) or hand back the report."""
    report.text = printer.text
    if show:
        if report.text.strip():
            mlr.ui.text_window(report.text, title=title)
        return None
    return report


# ==============================================================================================
# maskOverlay over a whole scan
# ==============================================================================================
def mask_overlay(v, overlays, scan, scan_dims=None):
    """``[maskOverlays, overlays] = maskOverlay(thisView, overlayList, scanNum)`` for one scan,
    without boxInfo (maskOverlay.m:68-114): ``(mask, data)``, each x * y * z * n for the n
    overlays of ``overlays`` -- the mask true where an overlay's value is within its clip (outside
    it for a reversed clip; every overlay's mask is the intersection of all when
    clipAcrossOverlays is on) and false where the value is NaN; the data NaN where the overlay has
    none. The dimensions are the *current* scan's, as maskOverlay.m:68 asks for viewGet
    'scandims' without a scan. (plot/render3d.py ``mask_overlay_voxels`` is the same for some
    voxels.)"""
    from .render3d import mask_overlay_voxels
    lst = overlay_list(overlays)
    if scan_dims is None:
        scan_dims = _ints(view_get(v, "scanDims"))
    dims = (list(int(d) for d in scan_dims) + [1, 1, 1])[:3]
    m, d = mask_overlay_voxels(v, lst, scan, None, dims)
    shape = dims + [len(lst)]
    return m.reshape(shape, order="F"), d.reshape(shape, order="F")


# ==============================================================================================
# selectInList
# ==============================================================================================
_UNSET = object()


def select_in_list(v, kind, title=None, preselected=_UNSET, group_num=None):
    """``numberList = selectInList(thisView, type, title, preselected, groupNum)`` (mrUtilities):
    a list of the view's scans ('<n>:<description> (<file>)'), overlays, analyses, bases, ROIs or
    groups, with 'All' added when there is more than one, in ``mlr.ui.select_from_list``.

    ``preselected``: the numbers ticked at first -- left out, the current scan / overlay / ...;
    given (even empty), as given, and only if none of them is 0 (selectInList.m:95). Returns the
    chosen numbers ('All' gives every one), [] when OK was pressed with nothing chosen, or None
    when the dialog was cancelled (MATLAB's 0x0 and closed-window answers both). None also when
    there is nothing to choose from (after MATLAB's warning)."""
    k = str(kind).lower()
    if k in ("scans", "scan"):
        label = "Scans"
        if group_num is None:
            group_num = view_get(v, "currentGroup")
        n = int(view_get(v, "nScans", group_num) or 0)
        names = ["%i:%s (%s)" % (i, view_get(v, "description", i, group_num),
                                 view_get(v, "tSeriesFile", i, group_num))
                 for i in range(1, n + 1)]
        current = "currentScan"
    elif k in ("overlays", "overlay"):
        label, names, current = "Overlays", view_get(v, "overlayNames"), "currentOverlay"
    elif k in ("analyses", "analysis"):
        label, names, current = "Analysis", view_get(v, "analysisNames"), "currentAnalysis"
    elif k in ("bases", "base"):
        label, names, current = "Bases", view_get(v, "baseNames"), "currentBase"
    elif k in ("rois", "roi"):
        label, names, current = "ROIs", view_get(v, "roiNames"), "currentROI"
    elif k in ("groups", "group"):
        label, names, current = "Groups", view_get(v, "groupNames"), "currentGroup"
    else:
        mlr.warn(f"(selectInList) Unknown type '{kind}'")
        return None
    names = [] if is_empty(names) else [str(s) for s in names]
    if not names:
        mlr.warn(f"(selectInList) No {label} found!")
        return None
    if title is None:
        title = "Choose " + label
    if preselected is _UNSET:
        preselected = view_get(v, current)
    pre = _ints(preselected)
    n = len(names)
    items = names + (["All"] if n > 1 else [])
    # selectInList.m:95: preselection only if no preselected number is 0
    ticked = pre if (pre and all(p != 0 for p in pre)) else []
    ticked = [p for p in ticked if 1 <= p <= len(items)]
    chosen = mlr.ui.select_from_list(title, items, ticked)
    if chosen is None:
        return None
    chosen = sorted({int(c) for c in chosen})
    if n > 1 and (n + 1) in chosen:              # 'All'
        return list(range(1, n + 1))
    return [c for c in chosen if 1 <= c <= n]


# ==============================================================================================
# ROI coordinates, getRoisBox, loadScanRois
# ==============================================================================================
def _roi_num(v, roi):
    """The view's number of an ROI given by number, name or struct (viewGet roiNum: the last of
    several ROIs of one name), or None."""
    if roi is None:
        return None
    if isinstance(roi, (int, np.integer, float, np.floating)):
        return int(roi)
    name = roi if isinstance(roi, str) else getattr(roi, "name", None)
    if name is None:
        return None
    names = view_get(v, "roiNames") or []
    hits = [i + 1 for i, nm in enumerate(names) if nm == name]
    return hits[-1] if hits else None


def roi_scan_coords(v, roi, scan=None, group=None):
    """``getROICoordinates(view, roi, scanNum, groupNum)`` for an ROI given by number, name or
    struct: its voxels in the scan (3 x n, unique, sorted by x then y then z, inside the scan),
    or None. A struct that is not one of the view's ROIs (roiHistogram's union of every ROI) is
    transformed with its own xform and voxel size -- what MATLAB computes after adding it to the
    view (getROICoordinates.m:56-64, which leaves the struct in the view: not done here)."""
    from ..core.roi_coords import get_roi_coordinates
    if scan is None:
        scan = view_get(v, "currentScan")
    if group is None:
        group = view_get(v, "currentGroup")
    num = _roi_num(v, roi)
    if num is not None and (not isinstance(roi, MatStruct) or _same_roi(roi, view_get(v, "roi",
                                                                                     num))):
        return get_roi_coordinates(v, num, scan, group)[0]
    if not isinstance(roi, MatStruct):
        return None
    return _struct_scan_coords(v, roi, scan, group)


def _same_roi(a, b) -> bool:
    """True when the ROI structs ``a`` and ``b`` hold the same voxels in the same frame."""
    if a is b:
        return True
    if not isinstance(b, MatStruct):
        return False
    for f in ("coords", "xform", "voxelSize"):
        x, y = a.get(f), b.get(f)
        if is_empty(x) != is_empty(y):
            return False
        if not is_empty(x) and not np.array_equal(np.asarray(x, dtype=float),
                                                  np.asarray(y, dtype=float)):
            return False
    return True


def _struct_scan_coords(v, roi, scan, group):
    """getROICoordinates' arithmetic for an ROI struct (scan2roi from its xform)."""
    from ..core import xforms
    from ..core.validate import isroi
    from ..render.rois import xform_roi_coords
    tf, r = isroi(roi)
    if not tf or is_empty(r.coords):
        return None
    coords = np.asarray(r.coords, dtype=float)
    if coords.shape[0] == 3:
        coords = np.vstack([coords, np.ones(coords.shape[1])])
    sp = mlr.groups[int(group) - 1].scanParams[int(scan) - 1]
    scan2roi = xforms.scan2roi(r, sp)
    if scan2roi is None:
        return None
    new = xform_roi_coords(coords, np.linalg.inv(np.asarray(scan2roi, dtype=float)),
                           r.voxelSize, view_get(v, "scanVoxelSize", scan, group))
    if new is None or new.size == 0:
        return None
    new = np.unique(mlab.mround(new).T, axis=0).T[:3]
    dims = np.ravel(np.asarray(view_get(v, "scanDims", scan, group), dtype=float))[:3]
    ok = np.all((new >= 1) & (new <= dims[:, None]), axis=0)
    return new[:, ok]


def get_rois_box(v, scan_list=None, margin=0, roi_nums=None):
    """``[scanBoxCoords, whichRoi, marginVoxels, roiScanCoords] = getRoisBox(thisView, scanList,
    margin, roiNums)`` (GLM_v2/newGlmAnalysis/getRoisBox.m): the smallest box of scan voxels that
    holds every voxel of the ROIs (plus ``margin`` voxels on each side, inside the scan), in the
    first scan of ``scan_list`` (all scans must have its dimensions). Returns ``(box, which_roi,
    margin_voxels, roi_scan_coords)``: ``box`` 3 x 2 (1-based first and last x, y, z),
    ``which_roi`` bx x by x bz x nRois booleans, ``margin_voxels`` the box's voxels within
    ``margin`` of an ROI voxel but in none, and each ROI's scan coordinates (3 x n, or None)."""
    from ..core.viewget_analysis import MatlabError
    margin = np.ravel(np.asarray(margin, dtype=float))
    margin = np.repeat(margin, 3) if margin.size == 1 else margin[:3]
    if scan_list is None or is_empty(scan_list):
        scan_list = [view_get(v, "curScan")]
    scan_list = _ints(scan_list)
    if roi_nums is None:
        roi_nums = list(range(1, int(view_get(v, "nROIs") or 0) + 1))
    roi_nums = _ints(roi_nums)
    scan_dims = _ints(view_get(v, "scanDims", scan_list[0]))
    for s in scan_list[1:]:
        if _ints(view_get(v, "scanDims", s)) != scan_dims:
            raise MatlabError("(getRoisBox) All scans must have the same dimensions")
    lo = [math.inf] * 3
    hi = [0] * 3
    coords_list = []
    for r in roi_nums:
        c = roi_scan_coords(v, r, scan_list[0])
        if c is not None and c.size:
            c = c[:, np.all(c[:3] > 0, axis=0)]
            c = np.unique(c.T, axis=0).T
            for k in range(3):
                lo[k] = max(min(lo[k], float(c[k].min()) - margin[k]), 1)
                hi[k] = min(max(hi[k], float(c[k].max()) + margin[k]), scan_dims[k])
        else:
            c = None
        coords_list.append(c)
    if any(math.isinf(x) for x in lo):
        raise MatlabError("(getRoisBox) None of the ROIs has a voxel in the scan")
    box = np.array([[lo[k], hi[k]] for k in range(3)], dtype=float)
    bdims = [int(hi[k] - lo[k] + 1) for k in range(3)]
    which = np.zeros(bdims + [len(roi_nums)], dtype=bool)
    for i, c in enumerate(coords_list):
        if c is not None and c.size:
            idx = (c - box[:, :1]).astype(np.int64)
            which[idx[0], idx[1], idx[2], i] = True
    anyroi = np.any(which, axis=3)
    grown = anyroi.copy()
    for k in range(3):                          # convn with ones(2*margin+1) > 0, axis by axis
        m = int(margin[k])
        if m > 0:
            acc = np.zeros_like(grown)
            pad = [(0, 0)] * 3
            pad[k] = (m, m)
            p = np.pad(grown, pad)
            n = grown.shape[k]
            for s in range(2 * m + 1):
                sl = [slice(None)] * 3
                sl[k] = slice(s, s + n)
                acc |= p[tuple(sl)]
            grown = acc
    return box, which, grown & ~anyroi, coords_list


def load_scan_rois(v, scan_list=None, roi_list=None):
    """``[d, roiVoxelIndices, roiCoords] = loadScanRois(thisView, scanList, roiList)``
    (GLM_v2/newGlmAnalysis/loadScanRois.m): the time series of the voxels of the ROIs (the box
    of :func:`get_rois_box` read with loadScan -- junk frames dropped -- for each scan, the voxels
    in at least one ROI kept, the scans concatenated in time), voxels with a NaN anywhere left out
    (MATLAB's warning, and each ROI's such voxels listed).

    Returns ``(d, roi_voxel_indices, roi_coords)``: ``d`` loadScan's struct of the first scan with
    ``data`` nVoxels x 1 x 1 x frames and ``dim``; per ROI the 1-based indices of its voxels
    among d's (int arrays, in box order) and their scan coordinates (3 x n)."""
    from ..analysis.eventrelated import load_scan
    from ..core.prefs import get_pref
    if scan_list is None or is_empty(scan_list):
        scan_list = [view_get(v, "curScan")]
    if roi_list is None or is_empty(roi_list):
        roi_list = view_get(v, "currentROI")
    scan_list, roi_list = _ints(scan_list), _ints(roi_list)
    box, which, _, _ = get_rois_box(v, scan_list, 0, roi_list)
    bdims = which.shape[:3]
    is_in_a_roi = np.flatnonzero(np.any(which, axis=3).ravel(order="F"))     # 0-based, sorted
    precision = get_pref("defaultPrecision") or "double"
    parts = []
    d = None
    b = box.astype(int)
    for s in scan_list:
        dd = load_scan(v, s, None, [b[2, 0], b[2, 1]], precision, [b[0, 0], b[0, 1]],
                       [b[1, 0], b[1, 1]])
        data = np.asarray(dd.data)
        data = data.reshape(bdims + (data.shape[3],), order="F") if data.ndim == 4 else \
            data.reshape(bdims + (-1,), order="F")
        flat = data.reshape((-1, data.shape[3]), order="F")[is_in_a_roi]   # voxels x frames
        parts.append(np.asarray(flat))
        dd.data = None
        if d is None:
            d = dd
    data = np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
    del parts
    nan_vox = np.any(np.isnan(data), axis=1)
    nan_index = np.zeros(0, dtype=np.int64)
    if np.any(nan_vox):
        mlr.warn("(loadScanRois) removing undefined time-series")
        data = data[~nan_vox]
        nan_index = is_in_a_roi[nan_vox]
        is_in_a_roi = is_in_a_roi[~nan_vox]
    d.data = data.reshape((data.shape[0], 1, 1, data.shape[1]))
    d.dim = np.array([[float(data.shape[0]), 1.0, 1.0, float(data.shape[1])]])
    indices, coords = [], []
    for i, r in enumerate(roi_list):
        in_this = np.flatnonzero(which[:, :, :, i].ravel(order="F"))
        nans = np.intersect1d(in_this, nan_index)
        if nans.size:
            sub = np.vstack(np.unravel_index(nans, bdims, order="F")) + box[:, :1].astype(int)
            mlr.disp(f"ROI {i + 1} ({view_get(v, 'roiName', r)}):\n{sub}")
            in_this = np.setdiff1d(in_this, nans)
        box_indices, _, pos = np.intersect1d(in_this, is_in_a_roi, return_indices=True)
        indices.append(pos.astype(np.int64) + 1)
        sub = np.vstack(np.unravel_index(box_indices, bdims, order="F")).astype(float)
        coords.append(sub + box[:, :1])
    return d, indices, coords


# ==============================================================================================
# dummy
# ==============================================================================================
def dummy(v, overlay_num, scan, x, y, z, roi=None, *, shift_down=False, keyboard=None,
          matlab=False, show=True):
    """dummy.m (its function line names it dummyInterrogator: MATLAB runs a file by its name):
    "easy access to currently loaded data". MATLAB stops in the debugger (``keyboard``) with the
    interrogator's arguments in its workspace, and after ``dbcont`` prints, for the overlay, the
    fraction of its values below .05 among those that are not NaN.

    Here nothing stops -- a stopped debugger would freeze the window: the arguments (and the
    overlays) are kept in :data:`DUMMY_LAST` for a console, and ``keyboard`` (a function, e.g.
    ``lambda ns: code.interact(local=ns)`` from a terminal) is called with them where MATLAB
    stops. MATLAB reads the overlay's values of scan 1 whatever the scan clicked (dummy.m:20
    ``overlay.data{1}``): here those of the scan clicked (``matlab=True``: scan 1). MATLAB errors
    for several selected overlays (a struct array has no single ``.name``): here a line each."""
    overlays = overlay_list(overlay_num)
    ns = {"thisView": v, "overlayNum": overlay_num, "scanNum": scan, "x": x, "y": y, "z": z,
          "roi": roi}
    ns["overlay"] = view_get(v, "overlay", overlays) if overlays else None
    DUMMY_LAST.clear()
    DUMMY_LAST.update(ns)
    if keyboard is not None:
        keyboard(dict(ns))
    out = _Printer()
    values = {}
    analysis_name = view_get(v, "analysisName")
    s = 1 if matlab else int(scan)
    for o in overlays:
        ov = view_get(v, "overlay", o)
        data = as_list(ov.data) if not is_empty(ov.data) else []
        vals = np.asarray(data[s - 1], dtype=float) if len(data) >= s and \
            not is_empty(data[s - 1]) else np.zeros(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.count_nonzero(vals < .05) / np.count_nonzero(~np.isnan(vals)) \
                if np.count_nonzero(~np.isnan(vals)) else np.nan
        values[ov.name] = frac
        out.line(f"{analysis_name}: {ov.name}: values less than .05: {mlab.num2str(frac)}")
    for line in out.text.splitlines():
        mlr.disp(line)
    return _finish(out, "dummy", show, Report(values=values))


# ==============================================================================================
# roiHistogram
# ==============================================================================================
def _union_roi(v, roi_nums, scan, matlab):
    """roiHistogram.m:23-34: one ROI 'All ROIs' holding every voxel of ``roi_nums``. MATLAB takes
    the union of the ROIs' coordinates as they are stored, in the first ROI's frame ("here should
    check that ROIs are compatible"): done so when every ROI has the first's xform and voxel
    size (or ``matlab``); otherwise the union of their scan voxels (coordinates of ROIs drawn on
    different bases mean different places)."""
    rois = [view_get(v, "roi", r) for r in roi_nums]
    first = rois[0].copy(deep=False)
    if len(rois) == 1:
        return first, None
    first.name = "All ROIs"

    def same_frame(a, b):
        return (np.array_equal(np.asarray(a.xform, dtype=float), np.asarray(b.xform, dtype=float))
                and np.array_equal(np.ravel(np.asarray(a.voxelSize, dtype=float)),
                                   np.ravel(np.asarray(b.voxelSize, dtype=float))))
    if matlab or all(same_frame(rois[0], r) for r in rois[1:]):
        coords = [np.asarray(r.coords, dtype=float) for r in rois if not is_empty(r.coords)]
        rows = np.concatenate([c.T for c in coords], axis=0) if coords else np.zeros((0, 4))
        first.coords = np.unique(rows, axis=0).T            # union(...,'rows'): sorted rows
        return first, None
    scan_coords = [roi_scan_coords(v, r, scan) for r in roi_nums]
    scan_coords = [c for c in scan_coords if c is not None and c.size]
    union = np.unique(np.concatenate([c.T for c in scan_coords], axis=0), axis=0).T \
        if scan_coords else None
    return first, union


def roi_histogram(v, overlay_num, scan, x, y, z, roi=None, *, shift_down=False, matlab=False):
    """roiHistogram.m: the histogram (50 bins, MATLAB's hist) of the overlay's values that pass
    its clip (maskOverlay) in each ROI clicked -- or, for a click outside every ROI, in all of
    them together ('All ROIs') -- one panel per ROI, titled '<roi> (<n>/<N> voxels)': n the ROI's
    scan voxels the mask keeps, N its scan voxels. A 'ph' overlay's x axis is 0 ... 2*pi. The
    nonzero bins' centres and counts are printed (logged here), as MATLAB disps them.

    Returns the FigureSpec 'roiHistogram' (selectGraphWin), or None where MATLAB gives up (several
    overlays, no overlay). For a click outside the ROIs MATLAB says "using all visible ROIs" but
    takes every loaded ROI: here the visible ones (``matlab=True``: all loaded); and it leaves
    the 'All ROIs' struct added to the view (getROICoordinates): not done here."""
    overlays = overlay_list(overlay_num)
    if len(overlays) > 1:
        mlr.warn("(roiHistogram) Not implemented for several overlays")
        return None
    roi = list(roi or [])
    union_coords = None
    if not roi:
        mlr.disp("Voxel outside an ROI, using all visible ROIs")
        if matlab:
            nums = list(range(1, int(view_get(v, "numberofROIs") or 0) + 1))
        else:
            nums = _ints(view_get(v, "visibleROIs"))
        if nums:
            one, union_coords = _union_roi(v, nums, scan, matlab)
            roi = [one]
        else:
            mlr.warn("(roiHistogram) No ROI currently loaded.")
    scan_coords = []
    for i, r in enumerate(roi):
        if union_coords is not None and i == 0:
            scan_coords.append(union_coords)
        else:
            scan_coords.append(roi_scan_coords(v, r, scan))
    if not overlays:
        mlr.warn("(roiHistogram) Please load an overlay")
        return None
    mask, data = mask_overlay(v, overlays, scan)
    mask, data = mask[:, :, :, 0], data[:, :, :, 0]
    names = view_get(v, "overlayNames") or []
    name = names[overlays[0] - 1] if 0 < overlays[0] <= len(names) else ""
    panels = []
    for i, r in enumerate(roi):
        sc = scan_coords[i]
        n_scan = 0 if sc is None else sc.shape[1]
        if n_scan:
            idx = (sc - 1).astype(np.int64)
            keep = mask[idx[0], idx[1], idx[2]]
            vox = idx[:, keep]          # (intersect(...,'rows') of unique, sorted rows: the order)
            values = data[vox[0], vox[1], vox[2]]
        else:
            values = np.zeros(0)
        counts, centers = _hist50(values)
        width = float(centers[1] - centers[0]) if centers.size > 1 else 1.0
        p = Panel(0, i, title=f"{r.name} ({values.size}/{n_scan} voxels)", xlabel=name,
                  ylabel="Number of voxels",
                  traces=[Trace(centers, counts.astype(float), "bars", HIST_COLOR, width=width)])
        if name == "ph":
            p.xlim = (0.0, 2 * np.pi)
            p.xticks = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi]
            _tick_labels(p, ["0", "pi/2", "pi", "3pi/2", "2pi"])
        panels.append(p)
        keep_bins = counts > 0
        mlr.disp(name)
        mlr.disp("\n".join(mlab.num2str(c) for c in centers[keep_bins]))
        mlr.disp("\n".join("%d" % c for c in counts[keep_bins]))
    return FigureSpec("roiHistogram", 1, max(1, len(roi)), panels)


def _hist50(values):
    """``[n, x] = hist(values, 50)``; an empty ``values`` gives MATLAB's centres 1:50."""
    if np.asarray(values).size == 0:
        return np.zeros(50, dtype=np.int64), np.arange(1, 51, dtype=float)
    return mlab.hist(values, 50)


def _tick_labels(panel, labels):
    """MATLAB's XTickLabel, where the figure model has them (Panel.xticklabels)."""
    if "xticklabels" in getattr(Panel, "__dataclass_fields__", {}):
        panel.xticklabels = list(labels)


# ==============================================================================================
# findMaxRoi
# ==============================================================================================
def find_max_roi(v, overlay_num, scan, x, y, z, roi=None, *, shift_down=False, matlab=False,
                 show=True):
    """findMaxRoi.m: for each overlay and each ROI clicked, the overlay's values in the ROI's scan
    voxels that pass the clip (maskOverlay; others NaN): the maximum and minimum with their scan,
    base and Talairach coordinates, the centre of mass (the voxels' coordinates weighted by their
    values), the mean, standard deviation (n - 1) and rms -- printed as MATLAB prints them.

    MATLAB maps the base coordinates to Talairach with ``scan2tal`` (findMaxRoi.m:136,145,152:
    ``scan2tal*max_base_coordinates`` where scan2tal = base2tal/base2scan takes *scan*
    coordinates), so its Talairach coordinates are off by the scan-to-base transform applied
    twice -- tens of millimetres for 3 mm scans on a 1 mm base: here ``base2tal`` times the base
    coordinates (``matlab=True`` reproduces MATLAB). Returns None (shown) or a :class:`Report`."""
    if not roi:
        mlr.warn("(findMaxRoi) Please click in an ROI")
        return None
    base_num = view_get(v, "currentBase")
    overlays = overlay_list(overlay_num)
    if not overlays:
        mlr.warn("(findMaxRoi) Please load an overlay")
        return None
    mask, data = mask_overlay(v, overlays, scan)
    data = np.where(mask, data, np.nan)                     # overlayData(~mask) = NaN
    base2scan = np.asarray(view_get(v, "base2scan", scan, None, base_num), dtype=float)
    base2tal = view_get(v, "base2tal", base_num)
    base2tal = None if is_empty(base2tal) else np.asarray(base2tal, dtype=float)
    scan2tal = None if base2tal is None else base2tal @ np.linalg.inv(base2scan)
    out = _Printer()
    values = {}
    for c, o in enumerate(overlays):
        oname = view_get(v, "overlayName", o)
        this = data[:, :, :, c]
        out.line(f"Overlay: {oname}")
        for r in roi:
            coords = roi_scan_coords(v, _roi_num(v, r))
            if coords is None or coords.size == 0:
                out.write(f"{r.name} is empty\n\n")
                continue
            idx = (coords - 1).astype(np.int64)
            vals = this[idx[0], idx[1], idx[2]]
            total = vals.size
            imax, imin = _nan_arg(vals, np.nanargmax), _nan_arg(vals, np.nanargmin)
            vmax = vals[imax] if np.any(~np.isnan(vals)) else np.nan
            vmin = vals[imin] if np.any(~np.isnan(vals)) else np.nan
            cmax, cmin = coords[:, imax], coords[:, imin]
            ok = ~np.isnan(vals)
            w = vals[ok]
            cxyz = coords[:, ok].T                           # ind2sub of the kept indices
            with np.errstate(invalid="ignore", divide="ignore"):
                com = mlab.mround(np.sum(w[:, None] / np.sum(w) * cxyz, axis=0)) if w.size \
                    else np.zeros(3)

            def to_base(sc):
                return np.linalg.solve(base2scan, np.append(np.asarray(sc, dtype=float), 1.0))

            bmax, bmin, bcom = to_base(cmax), to_base(cmin), to_base(com)

            def tal(b):
                m = scan2tal if matlab else base2tal
                return mlab.mround(m @ b)

            out.write(f"\tROI {r.name}({w.size}/{total} scan voxels)\n")
            out.write(f"\t\tmax value :{mlab.num2str(vmax)}\n")
            out.write(f"\t\tmax scan coordinates :{num2str_row(cmax[:3])}\n")
            out.write(f"\t\tmax base coordinates :{num2str_row(mlab.mround(bmax[:3]))}\n")
            if base2tal is not None:
                out.write(f"\t\tmax Talairach coordinates: {num2str_row(tal(bmax)[:3])}\n")
            out.write(f"\t\tmin value :{mlab.num2str(vmin)}\n")
            out.write(f"\t\tmin scan coordinates :{num2str_row(cmin[:3])}\n")
            out.write(f"\t\tmin base coordinates :{num2str_row(mlab.mround(bmin[:3]))}\n")
            if base2tal is not None:
                out.write(f"\t\tmin Talairach coordinates: {num2str_row(tal(bmin)[:3])}\n")
            out.write("\n")
            out.write(f"\t\tcenter-of-mass scan coordinates :{num2str_row(com[:3])}\n")
            out.write(f"\t\tcenter-of-mass base coordinates :"
                      f"{num2str_row(mlab.mround(bcom[:3]))}\n")
            if base2tal is not None:
                out.write(f"\t\tcenter-of-mass Talairach coordinates: "
                          f"{num2str_row(tal(bcom)[:3])}\n")
            out.write("\n")
            mean = float(np.mean(w)) if w.size else np.nan
            sd = float(nanstd(w)) if w.size else np.nan
            rms = float(np.sqrt(np.mean(w ** 2))) if w.size else np.nan
            out.write(f"\t\taverage across ROI :{mlab.num2str(mean)}\n")
            out.write(f"\t\tstandard deviation :{mlab.num2str(sd)}\n")
            out.write(f"\t\trms across ROI :{mlab.num2str(rms)}\n")
            out.write("\n")
            values[(oname, r.name)] = {
                "n": int(w.size), "total": int(total), "max": float(vmax), "min": float(vmin),
                "maxScan": cmax.copy(), "minScan": cmin.copy(), "comScan": np.asarray(com, float),
                "maxBase": bmax[:3], "minBase": bmin[:3], "comBase": bcom[:3],
                "maxTal": None if base2tal is None else tal(bmax)[:3],
                "minTal": None if base2tal is None else tal(bmin)[:3],
                "comTal": None if base2tal is None else tal(bcom)[:3],
                "mean": mean, "std": sd, "rms": rms}
    return _finish(out, "findMaxRoi", show, Report(values=values))


def _nan_arg(vals, fn) -> int:
    """MATLAB's ``[m, i] = max(x)`` index: NaN ignored; 1 (0 here) when everything is NaN."""
    if vals.size == 0 or np.all(np.isnan(vals)):
        return 0
    return int(fn(vals))


# ==============================================================================================
# getMaxRoiHrf
# ==============================================================================================
#: The analyses getMaxRoiHrf.m:19 accepts
GLM_ANALYSIS_TYPES = ("glmAnalStats", "glmAnal", "glmcAnal", "erAnal", "deconvAnal")


def _model_hrf(params, dt, matlab):
    """getMaxRoiHrf.m:27's ``[~, hrf] = feval(glmParams.hrfModel, glmParams.hrfParams, dt, 0,
    1)``: the analysis' HRF model (GLM_v2's: analysis/glmv2 ``feval_hrf``) at ``dt`` with its
    default dialog values -- samples x components, the first sample at time 0 (sampleDelay 0).

    A deconvolution (hrfDeconvolution: GLM_v2's deconvAnal, and an erAnal, whose params
    convertOldGlmParams turns into hrfDeconvolution without hrfParams) errors in MATLAB --
    'Unrecognized field name "hrfParams"' for an erAnal; for a deconvAnal its identity HRF at
    0.05 s does not have the betas' number of components. Here a deconvolution returns None: its
    betas are the response, at the estimation's sampling (``matlab=True`` raises MATLAB's
    error)."""
    from ..analysis.glmv2 import feval_hrf
    model = str(params.get("hrfModel", "")) if params is not None else ""
    if model == "hrfDeconvolution":
        if matlab:
            if "hrfParams" not in params:
                raise KeyError('Unrecognized field name "hrfParams".')
            raise ValueError("Incorrect dimensions for matrix multiplication.")
        return None
    if "hrfParams" not in params:
        raise KeyError('Unrecognized field name "hrfParams".')
    _, hrf = feval_hrf(model, params.hrfParams, dt, 0, True)
    hrf = np.asarray(hrf, dtype=float)
    return hrf[:, None] if hrf.ndim == 1 else hrf


def get_max_roi_hrf(v, overlay_num, scan, x, y, z, roi=None, *, shift_down=False, matlab=False,
                    show=True):
    """getMaxRoiHrf.m (its function line says findMaxRoi): for a GLM analysis, the modelled
    response -- the analysis' HRF model at 0.05 s (its default parameters) times the betas
    averaged over the voxels (NaN ignored) -- of the voxel clicked and of each ROI clicked: the
    maximum and minimum of each condition's response and their latencies, printed; then a new
    figure with the last ROI's responses.

    The HRF's first sample is at time 0 (hrfDoubleGamma: ``t = 0:dt:tmax``, kept as it is by
    mrDownsample with factor 1), so sample k is at (k-1)*dt; MATLAB reports the latency as
    ``dt*k`` and plots the curves against ``dt*(1:n)``, one sample (50 ms) late: here (k-1)*dt and
    ``dt*(0:n-1)`` (``matlab=True``: MATLAB's). The amplitudes are MATLAB's: the HRF normalised to
    a sum of 1 at 0.05 s, i.e. the response to a 50 ms event (glmPlot's curves, at the design's
    sampling, are larger by its sample duration / 0.05). A deconvolution (deconvAnal, erAnal)
    errors in MATLAB; here its betas are the response, at getEstimates' times
    ``rem(acquisitionDelay, tr) + tr*(0:n-1)`` (tr the estimation's sampling; an erAnal's
    acquisitionDelay is tr/2, gethdr's mid-frame times).

    Returns None (shown: a text window and the figure) or a :class:`Report` with ``spec``."""
    if not roi:
        mlr.warn("(findMaxRoi) Please click in an ROI")
        return None
    analysis_type = view_get(v, "analysisType")
    from ..analysis.glmv2 import convert_old_glm_params
    params = convert_old_glm_params(view_get(v, "analysisParams"))
    params = MatStruct() if params is None else params
    if analysis_type not in GLM_ANALYSIS_TYPES:
        mlr.disp(f"(glmPlot) Wrong type of analysis ({analysis_type})")
        return None
    dt = .05
    d = view_get(v, "d")
    if is_empty(d):
        raise RuntimeError(f"(getMaxRoiHrf) the analysis has no estimates for scan {scan}")
    hrf = _model_hrf(params, dt, matlab)
    t0 = 0.0
    if hrf is None:                                   # a deconvolution: the betas themselves
        tr = _field_num(d, "tr", None)
        if tr is None:
            tr = float(view_get(v, "framePeriod", scan))
        dt = tr / max(_field_num(d, "estimationSupersampling", 1.0),
                      _field_num(d, "designSupersampling", 1.0))
        t0 = math.fmod(_field_num(d, "acquisitionDelay", tr / 2), dt)
    ehdr = np.asarray(d.ehdr)
    ehdr = ehdr.reshape(ehdr.shape + (1,) * (5 - ehdr.ndim))
    out = _Printer()
    values = {}
    resp = None
    targets = [("voxel", np.array([[x], [y], [z]], dtype=float))]
    targets += [(r.name, roi_scan_coords(v, r, scan)) for r in roi]
    for k, (label, coords) in enumerate(targets):
        out.write("\nVoxel %i %i %i:\n" % (x, y, z) if k == 0 else "\nRoi %s:\n" % label)
        if coords is None or coords.size == 0:
            raise ValueError(f"(getMaxRoiHrf) ROI {label} has no voxel in scan {scan}")
        idx = (coords[:3] - 1).astype(np.int64)
        betas = ehdr[idx[0], idx[1], idx[2]].astype(float)    # voxels x conditions x components
        mean_betas = mlab.nanmean(betas, axis=0)              # conditions x components
        resp = mean_betas.T if hrf is None else hrf @ mean_betas.T     # samples x conditions
        smax = np.array([_nan_arg(resp[:, j], np.nanargmax) for j in range(resp.shape[1])])
        smin = np.array([_nan_arg(resp[:, j], np.nanargmin) for j in range(resp.shape[1])])
        vmax = resp[smax, np.arange(resp.shape[1])]
        vmin = resp[smin, np.arange(resp.shape[1])]
        if matlab:
            lat_max, lat_min = dt * (smax + 1), dt * (smin + 1)
        else:
            lat_max, lat_min = t0 + dt * smax, t0 + dt * smin
        out.write("\t\t\tMax Hrf:" + "".join(sprintf_f(a, 4) + " " for a in vmax))
        out.write("\n\tLatency Max Hrf:" + "".join(sprintf_f(a, 2) + "   " for a in lat_max))
        out.write("\n")
        out.write("\t\t\tMin Hrf:" + "".join(sprintf_f(a, 4) + " " for a in vmin))
        out.write("\n\tLatency Min Hrf:" + "".join(sprintf_f(a, 2) + "   " for a in lat_min))
        out.write("\n")
        values[label] = {"max": vmax, "min": vmin, "latencyMax": lat_max,
                         "latencyMin": lat_min, "response": resp}
    n = resp.shape[0]
    t = dt * np.arange(1, n + 1, dtype=float) if matlab else t0 + dt * np.arange(n, dtype=float)
    traces = [Trace(t, resp[:, j], "line", _ORDER[j % len(_ORDER)]) for j in range(resp.shape[1])]
    spec = FigureSpec("getMaxRoiHrf", 1, 1, [Panel(0, 0, traces=traces)])
    report = Report(values=values, spec=spec)
    if show:
        mlr.ui.show_figure(spec, new=True)           # MATLAB's figure: a new window
    return _finish(out, "getMaxRoiHrf", show, report)


def _field_num(s, name, default):
    """A struct's numeric field as a float, ``default`` when it is missing or empty."""
    if name not in s or is_empty(s[name]):
        return default
    return float(np.ravel(np.asarray(s[name], dtype=float))[0])


#: MATLAB's default line colours (ColorOrder, R2014b and later)
_ORDER = ((0.0, 0.447, 0.741), (0.85, 0.325, 0.098), (0.929, 0.694, 0.125),
          (0.494, 0.184, 0.556), (0.466, 0.674, 0.188), (0.301, 0.745, 0.933),
          (0.635, 0.078, 0.184))


# ==============================================================================================
# computeTemporalSNR / computeImageSNR
# ==============================================================================================
def _frame_runs(v, scan_list):
    """The scans' frames in loadScanRois' concatenation: nFrames per scan and each scan's first
    and last frame (1-based)."""
    n_frames, runs, end = [], [], 0
    for s in scan_list:
        n = int(view_get(v, "nframes", s))
        n_frames.append(n)
        runs.append((end + 1, end + n))
        end += n
    return np.array(n_frames, dtype=float), runs


def _scan_mask(v, overlays, scan):
    """computeTemporalSNR.m:60-67: the current mask (the first overlay's; all of it true when
    everything is masked), or None without an overlay."""
    if not overlays:
        return None
    mask = mask_overlay(v, overlays, scan)[0]
    if not np.any(mask):
        mask = np.ones_like(mask)
    return mask[:, :, :, 0]


def _ask_rois_and_scans(v, title="Select ROI(s)"):
    """computeTemporalSNR.m:31-47: the ROIs, then (in a group of several scans) the scans, the
    ROI list again when the scan list is cancelled. Returns ``(roi_list, scan_list)`` or None.
    MATLAB then goes on with an empty scan list and crashes (``runs`` undefined): here the scan
    list asked next time is the full one again."""
    all_scans = list(range(1, int(view_get(v, "numScans") or 0) + 1))
    roi_list = []
    while True:
        roi_list = select_in_list(v, "rois", title, roi_list)
        if not roi_list:
            return None
        scan_list = all_scans
        if len(scan_list) > 1:
            chosen = select_in_list(v, "scans", None, scan_list)
            if not chosen:
                continue                  # back to the ROIs
            scan_list = chosen
        return roi_list, scan_list


def compute_temporal_snr(v, overlay_num, scan, x, y, z, roi=None, *, shift_down=False,
                         roi_list=None, scan_list=None, show=True):
    """computeTemporalSNR.m: the temporal SNR -- each voxel's mean over time divided by its
    standard deviation over time (n - 1) -- averaged over the voxels of each ROI chosen (an ROI
    list, then a scan list), per scan, with the mean signal (over voxels and frames), the
    voxels' mean temporal standard deviation and the standard deviation of the tSNR across
    voxels; with several scans also their average weighted by the scans' numbers of frames.
    With an overlay the voxels its clip masks out (the first overlay's mask; none if it masks
    everything) are left out. The click itself does not matter.

    ``roi_list`` / ``scan_list`` replace the two dialogs (scripts). Returns None (shown) or a
    :class:`Report`; None when the ROI list is cancelled."""
    if roi_list is None:
        asked = _ask_rois_and_scans(v)
        if asked is None:
            return None
        roi_list, scan_list = asked
    elif scan_list is None:
        scan_list = list(range(1, int(view_get(v, "numScans") or 0) + 1))
    roi_list, scan_list = _ints(roi_list), _ints(scan_list)
    with mlr.ui.wait_cursor():
        d, which, coords = load_scan_rois(v, scan_list, roi_list)
    n_frames, runs = _frame_runs(v, scan_list)
    overlays = overlay_list(overlay_num)
    mask = _scan_mask(v, overlays, scan)
    data_all = np.asarray(d.data).reshape(d.data.shape[0], -1)          # voxels x frames
    out = _Printer()
    values = {}
    for i, r in enumerate(roi_list):
        idx = which[i] - 1
        n_vox = int(np.count_nonzero(which[i]))
        if mask is not None:
            c = (coords[i] - 1).astype(np.int64)
            idx = idx[mask[c[0], c[1], c[2]]]
        data = data_all[idx]
        n_values = int(np.count_nonzero(np.all(~np.isnan(data), axis=1)))
        out.write(f"\nROI {view_get(v, 'roiName', r)}({n_values}/{n_vox} scan voxels)\n")
        out.write("\tTemporal average (+/- stddev), averaged across voxels \t Temporal SNR "
                  "(average +/- stddev across voxels)\n")
        per_scan = []
        for k, s in enumerate(scan_list):
            this = data[:, runs[k][0] - 1:runs[k][1]]
            with np.errstate(invalid="ignore", divide="ignore"):
                mean_signal = float(mlab.nanmean(this.ravel(order="F"))) if this.size else np.nan
                sd_t = nanstd(this, axis=1)
                std_signal = float(np.mean(sd_t)) if sd_t.size else np.nan
                tsnr_vox = mlab.nanmean(this, axis=1) / sd_t
                tsnr = float(np.mean(tsnr_vox)) if tsnr_vox.size else np.nan
                tsnr_sd = _std(tsnr_vox)
            per_scan.append((mean_signal, std_signal, tsnr, tsnr_sd))
            out.write(f"\t  Scan {mlab.num2str(s)}:\t"
                      f"{_display_temporal(mean_signal, std_signal, tsnr, tsnr_sd)}\n")
        avg = None
        if len(scan_list) > 1:
            w = n_frames / runs[-1][1]
            avg = tuple(float(np.sum(w * np.array([p[j] for p in per_scan]))) for j in range(4))
            out.write("\tAverage across scans (weighted by scan length)\n")
            out.write(f"\t\t\t{_display_temporal(*avg)}\n\n")
        values[view_get(v, "roiName", r)] = {"nValues": n_values, "nVoxels": n_vox,
                                             "scans": per_scan, "average": avg}
    return _finish(out, "computeTemporalSNR", show, Report(values=values))


def _std(x) -> float:
    """MATLAB's ``std`` of a vector (n - 1; 0 for one value; NaN for none or a NaN in it)."""
    x = np.asarray(x, dtype=float).ravel()
    if x.size == 0:
        return float("nan")
    if x.size == 1:
        return 0.0 if np.isfinite(x[0]) else float("nan")
    with np.errstate(invalid="ignore"):
        return float(np.std(x, ddof=1))


def _display_temporal(average, stddev, tsnr, tsnr_std) -> str:
    """computeTemporalSNR.m's displayValues."""
    return "%s (+/- %s)\t\t\t%s (+/- %s)" % (sprintf_f(average, 0), sprintf_f(stddev, 0),
                                          sprintf_f(tsnr, 1), sprintf_f(tsnr_std, 1))


def _display_image(a1, s1, a2, s2, snr, snr_std) -> str:
    """computeImageSNR.m's displayValues."""
    return "%s (+/- %s)\t%s (+/- %s)\t %s (+/- %s)" % (
        sprintf_f(a1, 0), sprintf_f(s1, 0), sprintf_f(a2, 0), sprintf_f(s2, 0),
        sprintf_f(snr, 1), sprintf_f(snr_std, 2))


def _ask_white_grey_scans(v):
    """computeImageSNR.m:131-165: one white matter ROI, one grey matter ROI, then (several scans)
    the scans; 'Please select only one ROI' while more than one is chosen; cancelling the grey
    matter list goes back to the white matter one, cancelling the scans back to the grey matter
    one. Returns ``(white, grey, scan_list)`` or None (the white matter list cancelled)."""
    all_scans = list(range(1, int(view_get(v, "numscans") or 0) + 1))
    white, grey = [], []
    while True:
        white = select_in_list(v, "rois", "Select White Matter ROI", white)
        while white is not None and len(white) > 1:
            mlr.warn("(computeImageSNR) Please select only one ROI")
            white = select_in_list(v, "rois", "Select White Matter ROI", white)
        if not white:
            return None
        while True:
            grey = select_in_list(v, "rois", "Select Grey Matter ROI", grey)
            while grey is not None and len(grey) > 1:
                mlr.warn("(computeImageSNR) Please select only one ROI")
                grey = select_in_list(v, "rois", "Select Grey Matter ROI", grey)
            if not grey:
                grey = []
                break                                  # back to the white matter ROI
            scan_list = all_scans
            if len(scan_list) > 1:
                chosen = select_in_list(v, "scans", None, scan_list)
                if not chosen:
                    continue                           # back to the grey matter ROI
                scan_list = chosen
            return white[0], grey[0], scan_list


def compute_image_snr(v, overlay_num, scan, x, y, z, roi=None, *, shift_down=False,
                      white=None, grey=None, scan_list=None, show=True):
    """computeImageSNR.m: the image SNR -- at each frame the mean signal over the voxels of a
    grey matter ROI divided by the standard deviation (n - 1) across the voxels of a white matter
    ROI -- averaged over the frames of each scan chosen, with each ROI's mean signal and its mean
    spatial standard deviation; with several scans also their average weighted by the scans'
    numbers of frames. With an overlay, the voxels its clip masks out are left out (as
    computeTemporalSNR). The click itself does not matter.

    ``white`` / ``grey`` (ROI numbers) and ``scan_list`` replace the dialogs. Returns None
    (shown) or a :class:`Report`. MATLAB takes ``nanstd(x, 0)`` along the first non-singleton
    dimension, so for a one-voxel ROI its 'spatial' standard deviation is the one over time:
    here always the one across voxels (0 for one voxel, as MATLAB's std of one value)."""
    if white is None or grey is None:
        asked = _ask_white_grey_scans(v)
        if asked is None:
            return None
        white, grey, scan_list = asked
    elif scan_list is None:
        scan_list = list(range(1, int(view_get(v, "numscans") or 0) + 1))
    white, grey = int(white), int(grey)
    scan_list = _ints(scan_list)
    with mlr.ui.wait_cursor():
        d, which, coords = load_scan_rois(v, scan_list, [white, grey])
    n_frames, runs = _frame_runs(v, scan_list)
    overlays = overlay_list(overlay_num)
    mask = _scan_mask(v, overlays, scan)
    data_all = np.asarray(d.data).reshape(d.data.shape[0], -1)
    sel = []
    for i in range(2):
        idx = which[i] - 1
        if mask is not None:
            c = (coords[i] - 1).astype(np.int64)
            idx = idx[mask[c[0], c[1], c[2]]]
        sel.append(data_all[idx])
    white_data, grey_data = sel
    nv_white = int(np.count_nonzero(np.all(~np.isnan(white_data), axis=1)))
    nvox_white = int(np.count_nonzero(which[0]))
    nv_grey = int(np.count_nonzero(np.all(~np.isnan(grey_data), axis=1)))
    nvox_grey = int(np.count_nonzero(which[1]))
    out = _Printer()
    out.write(f"\nROI White Matter: {view_get(v, 'roiName', white)}({nv_white}/{nvox_white} "
              "scan voxels)\n")
    out.write(f"ROI Grey Matter: {view_get(v, 'roiName', grey)}({nv_grey}/{nvox_grey} "
              "scan voxels)\n")
    out.write("\tROI average (+/- stddev), averaged across frames \t image SNR (average +/- "
              "stddev across frames)\n")
    out.write("\t\t\tWhite matter\t\tGrey matter\n")
    per_scan = []
    for k, s in enumerate(scan_list):
        tw = white_data[:, runs[k][0] - 1:runs[k][1]]
        tg = grey_data[:, runs[k][0] - 1:runs[k][1]]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_white = float(mlab.nanmean(tw.ravel(order="F"))) if tw.size else np.nan
            sd_white_t = nanstd(tw, axis=0)                 # across voxels, per frame
            std_white = float(np.mean(sd_white_t)) if sd_white_t.size else np.nan
            mean_grey = float(np.mean(tg)) if tg.size else np.nan
            sd_grey_t = nanstd(tg, axis=0)
            std_grey = float(np.mean(sd_grey_t)) if sd_grey_t.size else np.nan
            snr_t = mlab.nanmean(tg, axis=0) / sd_white_t
            snr = float(np.mean(snr_t)) if snr_t.size else np.nan
            snr_sd = _std(snr_t)
        row = (mean_white, std_white, mean_grey, std_grey, snr, snr_sd)
        per_scan.append(row)
        out.write(f"\t  Scan {mlab.num2str(s)}:\t{_display_image(*row)}\n")
    avg = None
    if len(scan_list) > 1:
        w = n_frames / runs[-1][1]
        avg = tuple(float(np.sum(w * np.array([p[j] for p in per_scan]))) for j in range(6))
        out.write("\tAverage across scans (weighted by scan length):\n")
        out.write(f"\t\t\t{_display_image(*avg)}\n\n")
    values = {"white": {"name": view_get(v, "roiName", white), "nValues": nv_white,
                        "nVoxels": nvox_white},
              "grey": {"name": view_get(v, "roiName", grey), "nValues": nv_grey,
                       "nVoxels": nvox_grey},
              "scans": per_scan, "average": avg}
    return _finish(out, "computeImageSNR", show, Report(values=values))
