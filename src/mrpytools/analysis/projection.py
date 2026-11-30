"""projectOutMeanVector (mrLoadRet/Analysis/projectOutMeanVector.m) and its dialog
(projectOutMeanVectorParams.m): a global component, the mean time series of a source ROI,
projected out of the time series of a target ROI.

    roi, tseries = project_out_mean_vector(v, source, target, tseries, remove_junk=False)
    p = project_out_mean_vector([], noise, signal)          # MATLAB's matrix mode: v None
    params = project_out_mean_vector_params(v)              # the two lists ('Whole scan' first)

The arithmetic (projectOutMeanVector.m:136-201), segment by segment -- all the frames once, or
for a concatenation each run (concatInfo.runTransition) --: the source's mean over its voxels
(nanmean; one voxel: its own series) is detrended and demeaned (eventRelatedDetrend(x,1)) and made
a unit vector u; every target voxel's series y is detrended with its mean kept (eventRelatedDetrend
without its second argument: only the slope removed), then ``y <- y - (y.u) u``. The target ROI
(a MatStruct, returned) gets MATLAB's fields ``projectionMagnitude`` (y.u, one column per
segment), ``r`` (y.u over the norm of y detrended and demeaned: the correlation of y with the
source's mean), ``reconProjectionMagnitude`` (y.u over the norm of what is left, detrended and
demeaned), ``sourceMeanVector`` (u, a row per segment), ``sourceName`` and, with a view,
``linearCoords`` (the target voxels' 1-based linear indices in the scan, a column).

The source and target are given as MATLAB's arguments: None or empty -- 'Whole scan': every voxel
of the scan (``allVoxels_source`` / ``allVoxels_target``) --, a numeric array (a time series
matrix, voxels x frames), an ROI name, an ROI number, or a list (or cell) of names and numbers,
combined into one ROI as MATLAB's loadROIList does (combineROIs' union in the frame of the
lowest-numbered ROI, named fixBadChars('Combination of <names>')) -- without installing it in the
view, where MATLAB installs it for a moment; a name not loaded is loaded from the ROI directory
into the view (loadROI), as MATLAB's. ``source`` may instead be a params struct with the fields
sourceROI and targetROI (projectOutMeanVectorParams'). A Python list is a cell: MATLAB's numeric
vector of ROI numbers ([1 2]) is a time series matrix there, and an np.ndarray here.

Not in MATLAB (keywords): ``scan`` / ``group`` -- whose ROI coordinates, dimensions, concatInfo
and number of frames are used (default: the view's current scan and group, MATLAB's only
choice) --, ``concat_info`` (given: instead of the scan's own; None: one segment), ``n_frames``
(given: instead of viewGet nFrames) and ``data_name`` (how an error names the data: default
'scan <group>:<scan>'). concatTSeries passes them (analysis/concat.py).

MATLAB errors fixed (``matlab=True`` reproduces MATLAB; docs/differences.md "Concatenate:
projectOutMeanVector"):

* The write-back of an ROI target into the passed tSeries (projectOutMeanVector.m:193-196) copies
  ``targetROI.tSeries(:,frameNum)`` -- the column of the frame's place in its segment -- into the
  segment's frame ``frameNums{i}(frameNum)``: for the second and later runs of a concatenation
  the target voxels get the first run's projected frames. Fixed: each frame's own column.
* Runs of different lengths: ``sourceMeanVector(i,:) = meanVector`` fails for the second run
  (:199). Fixed: with unequal runs ``sourceMeanVector`` is a cell of rows, one per run.
* A target given as a time series matrix with a view: ``targetROI.scanCoords(1,:)`` of [] fails
  (:225); its write-back fails too (:194). Fixed: no linearCoords; the write-back raises a clear
  error (the matrix has no voxels to write into).
* A source or target ROI without a voxel in the scan fails later (thisLoadROITSeries, or the
  arithmetic); here a clear error names the ROI.
* A source whose mean time series has a NaN in a segment -- every voxel of the source NaN in
  some frame (nanmean of NaNs: e.g. a source in the margin that a scan warped onto another day's
  grid does not cover) -- or nothing left once detrended and demeaned (a constant or
  straight-line mean: a zero norm) gives a NaN unit vector (0/0), and every target voxel of the
  segment becomes NaN, silently. Here a clear error names the source and the segment
  (:class:`SourceMeanError`), raised before anything is projected; concatTSeries then takes its
  unfinished scan out again.
"""

from __future__ import annotations

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import fix_bad_chars
from ..core.mrinit import put_on_top_of_list
from ..core.roi_coords import get_roi_coordinates
from ..core.validate import isroi
from ..core.view import view_get
from ..io.matfile import MatStruct, is_empty
from ..io.tseries import load_roi_tseries, load_tseries
from ..mlab import cell_row, mround, nanmean
from ..render.rois import xform_roi_coords
from .signalproc import event_related_detrend

__all__ = ["project_out_mean_vector", "project_out_mean_vector_params", "project_out",
           "check_rois", "SourceMeanError", "WHOLE_SCAN", "SOURCE_TITLE", "TARGET_TITLE",
           "ALL_VOXELS_SOURCE", "ALL_VOXELS_TARGET", "UNSET"]

#: the first entry of projectOutMeanVectorParams' lists (putOnTopOfList('Whole scan', roiNames))
WHOLE_SCAN = "Whole scan"
SOURCE_TITLE = "Select source roi(s) from which mean vector will be computed"
TARGET_TITLE = "Select target roi(s) from which mean vector will be projected out"
#: makeROIofAllVoxels' names
ALL_VOXELS_SOURCE = "allVoxels_source"
ALL_VOXELS_TARGET = "allVoxels_target"

#: voxels done at a time by the arithmetic (each voxel's numbers do not depend on it)
_CHUNK = 1 << 16

#: a segment's source mean has nothing left once detrended and demeaned when that norm is below
#: this fraction of the mean's own norm (what rounding leaves of a constant or straight line:
#: ~1e-15; real data, float32 quantisation included, are many orders of magnitude above it)
_ZERO_NORM = 1e-10


class SourceMeanError(ValueError):
    """Not in MATLAB: the source's mean time series cannot be projected out of a segment -- it has
    a NaN there (no voxel of the source with data in some frame) or nothing left once detrended
    and demeaned (a zero norm). MATLAB divides by the norm anyway: every target voxel of the
    segment NaN."""


class _Unset:
    def __repr__(self):
        return "UNSET"


#: ``concat_info`` left out: the scan's own (viewGet concatInfo), as MATLAB
UNSET = _Unset()


# ----------------------------------------------------------------------------------------------
# projectOutMeanVectorParams.m
# ----------------------------------------------------------------------------------------------
def _buttondlg(title, names) -> list:
    """buttondlg(title, names): the 1-based numbers ticked (nothing preselected); [] for Cancel,
    the window's close button or OK with nothing ticked (MATLAB's ``sum(reply)==0`` for all)."""
    chosen = mlr.ui.select_from_list(title, list(names), [])
    if chosen is None:
        return []
    return sorted({int(c) for c in np.ravel(np.asarray(chosen, dtype=float))}
                  & set(range(1, len(names) + 1)))


def project_out_mean_vector_params(v, default_params=False):
    """``params = projectOutMeanVectorParams(v, defaultParams)``: the source and target ROIs, each
    from a list of the view's ROIs with 'Whole scan' first (buttondlg: MATLAB's titles, nothing
    ticked at first). Returns a MatStruct with ``sourceROI`` and ``targetROI`` -- None for 'Whole
    scan' (which wins over ROIs ticked with it), else a cell (1 x n) of the ROI names ticked --
    or None when either list is cancelled or left empty. ``default_params``: both None, no
    dialog."""
    params = MatStruct()
    if default_params:
        params.sourceROI = None
        params.targetROI = None
        return params
    names = view_get(v, "roiNames")
    names = [] if is_empty(names) else [str(n) for n in names]
    names = put_on_top_of_list(WHOLE_SCAN, names)
    source = _buttondlg(SOURCE_TITLE, names)
    if not source:
        return None
    target = _buttondlg(TARGET_TITLE, names)
    if not target:
        return None
    params.sourceROI = None if source[0] == 1 else cell_row([names[i - 1] for i in source])
    params.targetROI = None if target[0] == 1 else cell_row([names[i - 1] for i in target])
    return params


# ----------------------------------------------------------------------------------------------
# the arithmetic (projectOutMeanVector.m:150-201)
# ----------------------------------------------------------------------------------------------
def _segment_name(i, n_seg, a, b, where) -> str:
    """How an error names a segment: 'run i of n (frames a-b) of <where>', or for a single
    segment ``where`` (else its frames)."""
    frames = f"frames {a + 1}-{b + 1}"
    if n_seg > 1:
        return f"run {i + 1} of {n_seg} ({frames})" + ("" if where is None else f" of {where}")
    return frames if where is None else where


def _check_mean(seg, norm, place, source_name):
    """Not in MATLAB: a segment's source mean ``seg`` with a NaN (or an Inf), or whose detrended,
    demeaned ``norm`` is zero to rounding, raises :class:`SourceMeanError`."""
    name = "the source" if source_name is None else f"the source, {source_name},"
    bad = int(np.count_nonzero(~np.isfinite(seg)))
    if bad:
        raise SourceMeanError(
            f"(projectOutMeanVector) The mean time series of {name} is NaN in {bad} of the "
            f"{seg.size} frames of {place}: no voxel of the source has data there (each one is "
            "NaN, e.g. outside the field of view of a scan warped onto another), so every target "
            "voxel would become NaN. Nothing was projected")
    if not norm > _ZERO_NORM * np.linalg.norm(seg):
        raise SourceMeanError(
            f"(projectOutMeanVector) The mean time series of {name} is constant, or a straight "
            f"line, over the {seg.size} frames of {place}: nothing of it is left once detrended "
            "and demeaned, so there is no component to project out (its norm is zero). Nothing "
            "was projected")


def _unit_vectors(mean_all, segments, check, source_name=None, where=None) -> list:
    """projectOutMeanVector.m:153-159 for every segment, before anything is projected: the
    source's mean over the segment's frames, detrended and demeaned (eventRelatedDetrend(x,1)),
    over its norm. ``check``: a segment whose mean has a NaN, or a zero norm, raises
    :class:`SourceMeanError` naming ``source_name`` and the segment (of ``where``)."""
    vectors = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, (a, b) in enumerate(segments):
            seg = mean_all[int(a):int(b) + 1]
            mv = event_related_detrend(seg, demean=True)                # :156
            norm = np.linalg.norm(mv)
            if check:
                _check_mean(seg, norm, _segment_name(i, len(segments), int(a), int(b), where),
                            source_name)
            vectors.append(mv / norm)                                   # :159
    return vectors


def project_out(mean_vector_all_frames, target_tseries, segments, *, matlab=False,
                source_name=None, where=None):
    """projectOutMeanVector.m's loop on arrays: ``mean_vector_all_frames`` (the source's mean,
    one value per frame), ``target_tseries`` (voxels x frames; projected in place -- pass a
    copy), ``segments``: (first, last) 0-based, inclusive frame numbers. Returns a dict:
    ``projectionMagnitude``, ``r``, ``reconProjectionMagnitude`` (voxels x segments) and
    ``sourceMeanVector`` (segments x frames of a segment; a cell of rows when the segments differ
    in length -- ``matlab=True``: MATLAB's error there). A segment whose source mean has a NaN or
    a zero norm raises :class:`SourceMeanError` (``source_name`` and ``where`` name the source
    and the data in its message) before anything is projected -- ``matlab=True``: MATLAB's NaN
    in every target voxel of that segment."""
    mean_all = np.ravel(np.asarray(mean_vector_all_frames, dtype=float))
    vectors = _unit_vectors(mean_all, segments, not matlab, source_name, where)
    ts = target_tseries
    n = ts.shape[0]
    n_seg = len(segments)
    pm = np.zeros((n, n_seg))
    r = np.zeros((n, n_seg))
    recon = np.zeros((n, n_seg))
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, ((a, b), mv) in enumerate(zip(segments, vectors)):
            fr = slice(int(a), int(b) + 1)
            for c0 in range(0, n, _CHUNK):
                c1 = min(n, c0 + _CHUNK)
                seg = event_related_detrend(np.array(ts[c0:c1, fr], dtype=float).T).T   # :164
                p = seg @ mv                                                            # :165
                left = event_related_detrend(seg.T, demean=True)
                r[c0:c1, i] = p / np.sqrt(np.sum(left * left, axis=0))                 # :177
                seg -= np.outer(p, mv)                                                  # :180
                left = event_related_detrend(seg.T, demean=True)
                recon[c0:c1, i] = p / np.sqrt(np.sum(left * left, axis=0))             # :184
                ts[c0:c1, fr] = seg
                pm[c0:c1, i] = p
            if i and vectors[0].size != mv.size and matlab:
                raise ValueError(
                    "(projectOutMeanVector) Unable to perform assignment because the size of the "
                    f"left side is 1-by-{vectors[0].size} and the size of the right side is "
                    f"1-by-{mv.size}.")
    if not vectors:
        smv = np.zeros((0, 0))
    elif all(x.size == vectors[0].size for x in vectors):
        smv = np.vstack(vectors)                                      # :199
    else:
        smv = cell_row([x.reshape(1, -1) for x in vectors])           # FIX: a row per run
    return {"projectionMagnitude": pm, "r": r, "reconProjectionMagnitude": recon,
            "sourceMeanVector": smv}


# ----------------------------------------------------------------------------------------------
# the ROIs (makeROIfromTSeries, makeROIofAllVoxels, loadROIList, thisLoadROITSeries)
# ----------------------------------------------------------------------------------------------
def _is_struct(x) -> bool:
    return isinstance(x, (MatStruct, dict))


def _empty_spec(spec) -> bool:
    """MATLAB's ``isempty(params.sourceROI)``: [] (None), '', {} and empty arrays."""
    if spec is None:
        return True
    if isinstance(spec, str):
        return spec == ""
    if isinstance(spec, (list, tuple)):
        return len(spec) == 0
    return is_empty(spec)


def _is_tseries_matrix(spec) -> bool:
    """``isnumeric(x) && ~isscalar(x)``: a numeric array of more than one value."""
    return (isinstance(spec, np.ndarray) and spec.dtype != object and spec.dtype.kind in "iufc"
            and spec.size > 1)


def _roi_list(spec) -> list:
    """cellArray(roilist): the entries of a cell (a list, a tuple or an object array), or the
    value alone."""
    if isinstance(spec, (list, tuple)):
        return list(spec)
    if isinstance(spec, np.ndarray) and spec.dtype == object:
        return list(spec.ravel(order="F"))
    return [spec]


def _scalar_number(x):
    """A numeric scalar as a float (MATLAB's ``isscalar`` of a number), else None."""
    if isinstance(x, (bool, np.bool_)) or isinstance(x, str):
        return None
    try:
        a = np.asarray(x)
    except Exception:  # noqa: BLE001
        return None
    if a.dtype.kind not in "iuf" or a.size != 1:
        return None
    return float(a.ravel()[0])


def _make_roi_from_tseries(spec, name):
    """makeROIfromTSeries: a time series matrix (voxels x frames) as an ROI without coordinates."""
    roi = MatStruct()
    roi.name = name
    roi.voxelSize = np.full((1, 3), np.nan)
    roi.xform = np.eye(4)
    roi.notes = f"{name} data passed into function projectOutMeanVector"
    _, roi = isroi(roi)
    ts = np.asarray(spec, dtype=float)
    if ts.ndim == 1:
        ts = ts.reshape(1, -1)
    roi.n = float(ts.shape[0])
    roi.tSeries = np.array(ts, dtype=float)
    roi.coords = None
    roi.scanCoords = None
    return roi


def _make_roi_of_all_voxels(v, name, tseries, scan, group):
    """makeROIofAllVoxels: every voxel of the scan, in MATLAB's linear order (x fastest), with
    the scan's xform (its sform, or its qform when the sform code is 0) and the time series --
    the passed one, or the scan's (loadTSeries: every frame, junk frames too) -- as voxels x
    frames."""
    if v is None:
        raise ValueError("(projectOutMeanVector) 'Whole scan' needs a view (its scan's voxels)")
    roi = MatStruct()
    roi.name = f"allVoxels_{name}"
    roi.voxelSize = view_get(v, "scanVoxelSize", scan, group)
    gname = view_get(v, "groupName", group)
    roi.notes = f"All voxels in scan {gname}:{int(scan)}"
    code = view_get(v, "scanSformCode", scan, group)
    if not is_empty(code) and float(np.ravel(np.asarray(code, dtype=float))[0]):
        roi.xform = view_get(v, "scanXform", scan, group)
        roi.sformCode = code
    else:
        roi.xform = view_get(v, "scanQform", scan, group)
        roi.sformCode = view_get(v, "scanQformCode", scan, group)
    dims = [int(x) for x in np.ravel(view_get(v, "scanDims", scan, group))[:3]]
    nvox = int(np.prod(dims))
    # [y x s] = meshgrid(1:dims(2),1:dims(1),1:dims(3)): x runs fastest, the linear order
    x, y, z = np.unravel_index(np.arange(nvox), dims, order="F")
    roi.coords = np.vstack([x + 1.0, y + 1.0, z + 1.0, np.ones(nvox)])
    _, roi = isroi(roi)
    roi.scanCoords = roi.coords
    roi.n = float(nvox)
    if tseries is None:
        mlr.disp(f"(projectOutMeanVector) Loading tSeries for scan {gname}:{int(scan)}")
        tseries = load_tseries(v, scan, group=group)
    else:
        mlr.disp(f"(projectOutMeanVector) Using passed in tSeries for scan {gname}:{int(scan)}")
    ts = np.asarray(tseries)
    n_frames = ts.shape[3] if ts.ndim > 3 else 1
    # reshape(roi.tSeries, prod(dims(1:3)), size(roi.tSeries,4)): fails when the sizes differ
    roi.tSeries = np.reshape(ts, (nvox, n_frames), order="F")
    return roi


def _scan_coords(v, roi_num, roi_coords, scan, group):
    """getROICoordinates(view, roi, scanNum, groupNum) for coordinates in the frame of the view's
    ROI ``roi_num`` (an ROI that is not installed but has that ROI's xform, voxel size and
    sform code: loadROIList's combined ROI, a copy of its lowest-numbered ROI). As
    core/roi_coords.py ``get_roi_coordinates``: 3 x N, unique, sorted, inside the scan; None
    without voxels."""
    if is_empty(roi_coords):
        return None, None
    c = np.asarray(roi_coords, dtype=float)
    if c.shape[0] == 3:
        c = np.vstack([c, np.ones(c.shape[1])])
    scan2roi = view_get(v, "scan2roi", roi_num, scan, group)
    if is_empty(scan2roi):
        return None, None
    scan2roi = np.asarray(scan2roi, dtype=float)
    out = xform_roi_coords(c, np.linalg.inv(scan2roi), view_get(v, "roiVoxelSize", roi_num),
                           view_get(v, "scanVoxelSize", scan, group))
    if out is None or not out.size:
        return None, scan2roi
    out = mround(out)
    out = np.unique(out.T, axis=0).T[:3]
    dims = np.ravel(view_get(v, "scanDims", scan, group)).astype(float)
    ok = np.all((out >= 1) & (out <= dims[:3, None]), axis=0)
    out = out[:, ok]
    return (out if out.size else None), scan2roi


def _read_voxels(v, coords, scan, group, name):
    """loadROITSeries' 'block' load of the voxels ``coords`` (3 x n): the box around them read
    from the scan's file, each voxel's series picked out (double); voxels with a NaN anywhere
    are dropped (keepNAN false), with MATLAB's message. Returns (coords, tseries)."""
    x, y, s = coords[0], coords[1], coords[2]
    blk = load_tseries(v, scan, [s.min(), s.max()], None, [x.min(), x.max()], [y.min(), y.max()],
                       group=group)
    blk = np.asarray(blk).reshape(int(x.max() - x.min() + 1), int(y.max() - y.min() + 1),
                                  int(s.max() - s.min() + 1), -1)
    ts = np.asarray(blk[(x - x.min()).astype(int), (y - y.min()).astype(int),
                        (s - s.min()).astype(int), :], dtype=np.float64)
    nan_vox = np.isnan(ts).any(axis=1)
    if nan_vox.any():
        mlr.disp(f"(loadROITSeries) Deleted {int(nan_vox.sum())}/{ts.shape[0]} voxels with NaNs in "
                 f"timeseries in ROI {name}")
        ts = ts[~nan_vox]
        coords = coords[:, ~nan_vox]
    return coords, ts


def _extract(tseries, coords):
    """thisLoadROITSeries with a passed tSeries: each voxel's series at its scan coordinates
    (MATLAB's sub2ind fails for a coordinate outside the array; here an IndexError)."""
    ts = np.asarray(tseries)
    if ts.ndim == 3:
        ts = ts[..., None]
    x, y, s = (np.asarray(coords[k], dtype=float).astype(np.int64) - 1 for k in range(3))
    for k, (c, size) in enumerate(zip((x, y, s), ts.shape[:3])):
        if c.size and (c.min() < 0 or c.max() >= size):
            raise IndexError("(projectOutMeanVector) the ROI's scan coordinates are outside the "
                             f"passed tSeries (dimension {k + 1}: {int(c.max()) + 1} > {size}): "
                             "Out of range subscript")
    return np.asarray(ts[x, y, s, :], dtype=np.float64)


def _resolve_roi_nums(v, spec) -> list:
    """loadROIList.m:339-378: the view's numbers of the ROIs named or numbered -- a name not in
    the view loaded from the ROI directory (loadROI), a number checked against the ROIs there
    were before --, unique and sorted; mrErrorDlg's 'No valid ROIs found' raised."""
    if v is None:
        raise ValueError("(projectOutMeanVector) ROIs given by name or number need a view")
    from ..roi.ops import load_roi
    n_rois = int(view_get(v, "nROIs") or 0)
    nums = []
    for item in _roi_list(spec):
        if isinstance(item, str):
            num = view_get(v, "roinum", item)
            if is_empty(num):
                load_roi(v, item)                                        # loadROI(v, name)
                num = view_get(v, "roinum", item)
            if not is_empty(num):
                nums.append(int(np.ravel(num)[0]))
            else:
                mlr.disp(f"(projectOutMeanVector) Could not find ROI {item}. Ignoring.")
        else:
            k = _scalar_number(item)
            if k is None:
                continue                                                  # (MATLAB: skipped)
            if 1 <= k <= n_rois and k == int(k):
                nums.append(int(k))
            else:
                mlr.disp("(projectOutMeanVector) Could not find ROI %i. Ignoring." % int(k))
    if not nums:
        raise RuntimeError("(projectOutMeanVector) No valid ROIs found")
    return sorted(set(nums))                                              # unique(roinumlist)


def _load_roi_list(v, spec, tseries, scan, group):
    """loadROIList: the ROIs named or numbered, loaded (a name not in the view from the ROI
    directory), combined into one ROI when there are several, with their time series."""
    nums = _resolve_roi_nums(v, spec)
    if len(nums) == 1:
        return _this_load_roi_tseries(v, nums[0], tseries, scan, group)
    return _combined_roi_tseries(v, nums, tseries, scan, group)


def check_rois(v, params, scan, group):
    """Not in MATLAB: whether the source and target of a params struct (sourceROI, targetROI)
    have voxels in the scan -- their coordinates only, no time series; a name not loaded is
    loaded, as the projection would. Raises (ValueError naming the ROI and the scan, or 'No
    valid ROIs found') where :func:`project_out_mean_vector` with a passed tSeries would fail
    for lack of voxels; concatTSeries checks every scan before it writes anything."""
    for what in ("source", "target"):
        spec = params.get(f"{what}ROI") if _is_struct(params) else None
        if _empty_spec(spec) or _is_tseries_matrix(spec):
            continue
        nums = _resolve_roi_nums(v, spec)
        if len(nums) == 1:
            coords, _ = get_roi_coordinates(v, nums[0], scan, group)
            name = view_get(v, "roiName", nums[0])
        else:
            coords, _ = _scan_coords(v, nums[0], _combined_coords(v, nums), scan, group)
            name = _combined_name(v, nums)
        if coords is None or not np.size(coords):
            raise ValueError(f"(projectOutMeanVector) The {what} ROI {name} has no voxels in scan "
                             f"{view_get(v, 'groupName', group)}:{int(scan)}")


def _this_load_roi_tseries(v, roi_num, tseries, scan, group):
    """thisLoadROITSeries for an ROI of the view: loadROITSeries -- with the time series read
    from the scan (NaN voxels dropped), or only the coordinates and the voxels' series picked
    out of the passed tSeries ('loadType=none')."""
    if tseries is None:
        roi = load_roi_tseries(v, roi_num, scan, group)
    else:
        roi = load_roi_tseries(v, roi_num, scan, group, load_type="none")
        mlr.disp(f"(projectOutMeanVector) Extracting data for roi {roi.name} from passed in data")
        if not is_empty(roi.scanCoords):
            roi.tSeries = _extract(tseries, roi.scanCoords)
    return roi


def _union(c1, c2):
    """union(coords1', coords2', 'rows')' as combineROIs takes it: the other one when either is
    empty (unsorted), else the unique rows, sorted."""
    if is_empty(c1):
        return c2
    if is_empty(c2):
        return c1
    return np.unique(np.hstack([np.asarray(c1, float), np.asarray(c2, float)]).T, axis=0).T


def _home(c):
    if is_empty(c):
        return None
    c = np.asarray(c, dtype=float)
    return np.vstack([c, np.ones(c.shape[1])]) if c.shape[0] == 3 else c


def _combined_name(v, nums) -> str:
    """loadROIList's temporary name: fixBadChars('Combination of <names>'), the names in the
    order of their (ascending) numbers."""
    return fix_bad_chars("Combination of" + "".join(" " + str(view_get(v, "roiName", n))
                                                    for n in nums))


def _combined_coords(v, nums):
    """combineROIs(v, r1, r1, 'Union', name), then combineROIs(v, name, rk, 'Union') for each
    other ROI: the union in the frame of r1 (the lowest number) -- each ROI's coordinates
    through roi2roi and xformROIcoords, rounded."""
    first = nums[0]
    vox1 = view_get(v, "roiVoxelSize", first)
    coords = None
    for k, other in enumerate([first] + list(nums[1:])):
        base = _home(view_get(v, "roiCoords", first)) if k == 0 else coords
        c2 = _home(view_get(v, "roiCoords", other))
        if not is_empty(c2):
            # (the combined ROI is a copy of r1: its roi2roi is r1's)
            x = xform_roi_coords(c2, view_get(v, "roi2roi", other, first),
                                 view_get(v, "roiVoxelSize", other), vox1)
            c2 = np.zeros((4, 0)) if x is None else mround(x)
        coords = _union(base, c2)
    return coords


def _combined_roi_tseries(v, nums, tseries, scan, group):
    """loadROIList for several ROIs: the combined ROI (a copy of r1, the lowest number, named
    and with the coordinates of :func:`_combined_name` / :func:`_combined_coords`), its scan
    coordinates and time series as loadROITSeries gives them. MATLAB installs the combined ROI in
    the view and deletes it afterwards; here it is never installed."""
    first = nums[0]
    name = _combined_name(v, nums)
    coords = _combined_coords(v, nums)
    src = view_get(v, "roi", first)
    roi = MatStruct()
    for f in src.fieldnames:
        roi[f] = src[f]
    roi.name = name
    roi.coords = coords
    roi.scanNum = float(scan)
    roi.groupNum = float(group)
    scan_coords, s2r = _scan_coords(v, first, coords, scan, group)
    roi.scanCoords = scan_coords
    roi.scan2roi = s2r
    if scan_coords is None:
        roi.n = 0.0
        roi.tSeries = None
    elif tseries is None:
        roi.scanCoords, roi.tSeries = _read_voxels(v, scan_coords, scan, group, name)
        roi.n = float(roi.scanCoords.shape[1])
    else:
        mlr.disp(f"(projectOutMeanVector) Extracting data for roi {name} from passed in data")
        roi.n = float(scan_coords.shape[1])
        roi.tSeries = _extract(tseries, scan_coords)
    roi.concatInfo = view_get(v, "concatInfo", scan, group)
    roi.framePeriod = view_get(v, "framePeriod", scan, group)
    roi.nFrames = view_get(v, "nFrames", scan, group)
    return roi


def _get_roi(v, spec, name, tseries, scan, group):
    """projectOutMeanVector.m:79-99: whole scan, a time series matrix, or ROIs."""
    if _empty_spec(spec):
        return _make_roi_of_all_voxels(v, name, tseries, scan, group)
    if _is_tseries_matrix(spec):
        return _make_roi_from_tseries(spec, name)
    return _load_roi_list(v, spec, tseries, scan, group)


def _check_voxels(roi, what, scan, group, v):
    n = 0 if is_empty(roi.get("n")) else int(np.ravel(roi.n)[0])
    if n == 0 or is_empty(roi.get("tSeries")):
        where = "" if v is None else \
            f" in scan {view_get(v, 'groupName', group)}:{int(scan)}"
        raise ValueError(f"(projectOutMeanVector) The {what} ROI {roi.name} has no voxels{where}")


# ----------------------------------------------------------------------------------------------
# projectOutMeanVector.m
# ----------------------------------------------------------------------------------------------
def project_out_mean_vector(v, source_roi=None, target_roi=None, tseries=None, *,
                            remove_junk=False, nargout=2, scan=None, group=None,
                            concat_info=UNSET, n_frames=None, data_name=None, matlab=False):
    """``[targetROI tSeries] = projectOutMeanVector(v, sourceROI, targetROI, tSeries,
    'removeJunk', removeJunk)``; returns ``(target_roi, tseries)`` (module docstring).

    ``tseries`` (x, y, z, frames; None: read from the scan) is not changed: with ``nargout=2``
    (MATLAB's two outputs) the projected copy is returned -- for 'Whole scan' every voxel, for
    ROIs their voxels, the others as given -- and ``target_roi.tSeries`` is None; with
    ``nargout=1`` the second value is None and ``target_roi.tSeries`` holds the target's
    projected series. ``remove_junk`` (a scan that is not a concatenation): the frames after the
    scan's junk frames are projected and returned (MATLAB's removeJunk); otherwise frames 1 to
    nFrames of the data. ``v`` None: the matrix mode (no view; ``source_roi`` / ``target_roi``
    time series matrices, voxels x frames). ``scan``, ``group``, ``concat_info``, ``n_frames``,
    ``data_name``: module docstring. A source whose mean has a NaN or a zero norm in a segment
    raises :class:`SourceMeanError`. ``matlab=True``: MATLAB's write-back of an ROI target (the
    first run's frames into every later run), its error for runs of unequal lengths and its NaN
    projection of such a source."""
    params = source_roi
    if _is_struct(params):
        if "sourceROI" in params and "targetROI" in params:
            source_roi, target_roi = params["sourceROI"], params["targetROI"]
        else:
            mlr.disp("(projectOutMeanVector) Passed in params structure is not valid")
            return target_roi, None
    has_view = v is not None
    if has_view:
        if group is None:
            group = int(view_get(v, "currentGroup"))
        if scan is None:
            scan = int(view_get(v, "currentScan"))
    ts_in = None if tseries is None or is_empty(tseries) else np.asarray(tseries)

    source = _get_roi(v, source_roi, "source", ts_in, scan, group)
    _check_voxels(source, "source", scan, group, v)
    target = _get_roi(v, target_roi, "target", ts_in, scan, group)
    _check_voxels(target, "target", scan, group, v)

    # the frames: every frame once, or each run of a concatenation (:101-134)
    if has_view:
        ci = view_get(v, "concatInfo", scan, group) if concat_info is UNSET else concat_info
        nf = int(np.ravel(view_get(v, "nFrames", scan, group))[0]) if n_frames is None \
            else int(n_frames)
    else:
        ci = None
        nf = int(np.asarray(source.tSeries).shape[1])
    if is_empty(ci):
        junk = 0
        if remove_junk and has_view:
            junk = int(np.ravel(view_get(v, "junkFrames", scan, group))[0])
        segments = [(junk, junk + nf - 1)]
    else:
        rt = np.atleast_2d(np.asarray(ci.runTransition, dtype=float))
        n_runs = int(np.ravel(ci.n)[0]) if "n" in ci and not is_empty(ci.n) else rt.shape[0]
        segments = [(int(rt[i, 0]) - 1, int(rt[i, 1]) - 1) for i in range(n_runs)]
        mlr.disp("(projectOutMeanVector) Scan is a concatenation. Projecting out separately for "
                 f"each of the {n_runs} concatenated scans")

    # the source's mean (:136-141), then the source is let go
    src_ts = np.asarray(source.tSeries)
    if src_ts.ndim == 1:
        src_ts = src_ts.reshape(1, -1)
    if src_ts.shape[0] > 1:
        mean_all = _nanmean_rows(src_ts)
    else:
        mean_all = np.asarray(src_ts[0], dtype=float)
    source_name = source.name
    del source, src_ts

    # the target's series: a double copy, projected in place (MATLAB's targetROI.tSeries)
    tgt = np.array(target.tSeries, dtype=np.float64)
    if tgt.ndim == 1:
        tgt = tgt.reshape(1, -1)
    target.sourceName = source_name                                       # :143
    mlr.disp("(projectOutMeanVector) Projecting out vector.")
    if data_name is None and has_view:
        data_name = f"scan {view_get(v, 'groupName', group)}:{int(scan)}"
    out = project_out(mean_all, tgt, segments, matlab=matlab, source_name=source_name,
                      where=data_name)

    # the data passed in, with the projected series written back (:186-198)
    tseries_out = None
    if ts_in is not None and nargout == 2:
        tseries_out = _write_back(ts_in, target, tgt, segments, matlab=matlab)
        target.tSeries = None                                             # :206-208
    else:
        target.tSeries = tgt
    target.projectionMagnitude = out["projectionMagnitude"]
    target.r = out["r"]
    target.reconProjectionMagnitude = out["reconProjectionMagnitude"]
    target.sourceMeanVector = out["sourceMeanVector"]

    # removeJunk: only the frames projected are returned (:211-221)
    if remove_junk and has_view and is_empty(ci):
        a, b = segments[0]
        if tseries_out is not None:
            tseries_out = tseries_out[:, :, :, a:b + 1]
        elif target.tSeries is not None:
            target.tSeries = target.tSeries[:, a:b + 1]

    # linear coordinates (:224-226)
    if has_view:
        if is_empty(target.get("scanCoords")):
            target.linearCoords = None                                    # FIX: MATLAB fails
        else:
            dims = [int(x) for x in np.ravel(view_get(v, "scanDims", scan, group))[:3]]
            sc = np.asarray(target.scanCoords, dtype=float)
            lin = np.ravel_multi_index(tuple(sc[k].astype(np.int64) - 1 for k in range(3)),
                                       dims, order="F") + 1
            target.linearCoords = lin.astype(float).reshape(-1, 1)
    return target, tseries_out


def _nanmean_rows(x):
    """nanmean(x) over the rows (voxels) of a voxels x frames matrix, voxels in blocks (a whole
    scan as doubles would double the memory)."""
    n, t = x.shape
    total = np.zeros(t)
    count = np.zeros(t)
    for c0 in range(0, n, _CHUNK):
        blk = np.asarray(x[c0:c0 + _CHUNK], dtype=float)
        ok = ~np.isnan(blk)
        total += np.where(ok, blk, 0.0).sum(axis=0)
        count += ok.sum(axis=0)
    if n <= _CHUNK:                                  # (one block: exactly mlab.nanmean)
        return nanmean(np.asarray(x, dtype=float), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / np.where(count == 0, np.nan, count)


def _write_back(ts_in, target, tgt, segments, *, matlab=False):
    """projectOutMeanVector.m:186-198: the projected series put back into a copy of the passed
    data -- 'allVoxels_target' every voxel (reshaped), an ROI its voxels frame by frame (MATLAB
    reads frame k of a run from column k: ``matlab=True``)."""
    if target.name == ALL_VOXELS_TARGET:
        # tSeries(:,:,:,frameNums{i}) = reshape(targetROI.tSeries(:,frameNums{i}),...): the
        # target's series are the data's, projected in the segments' frames and as given in the
        # others, so the whole of it reshaped is the data written back
        shape = ts_in.shape if ts_in.ndim > 3 else ts_in.shape + (1,)
        return tgt.reshape(shape, order="F")
    if is_empty(target.get("scanCoords")):
        raise ValueError("(projectOutMeanVector) a target given as a time series matrix has no "
                         "voxels to write back into the passed tSeries")
    out = np.array(ts_in, dtype=np.float64, copy=True)
    if out.ndim == 3:
        out = out[..., None]
    sc = np.asarray(target.scanCoords, dtype=float)
    x, y, s = (sc[k].astype(np.int64) - 1 for k in range(3))
    for a, b in segments:
        frames = np.arange(a, b + 1)
        if matlab:
            # tSeries(coords, frameNums{i}(frameNum)) = targetROI.tSeries(:, frameNum)
            out[x[:, None], y[:, None], s[:, None], frames[None, :]] = \
                tgt[:, np.arange(frames.size)]
        else:
            out[x[:, None], y[:, None], s[:, None], frames[None, :]] = tgt[:, frames]
    return out
