"""GLM_v2's getRoisBox and loadScanRois (mrTools/mrLoadRet/Plugin/GLM_v2/newGlmAnalysis/
getRoisBox.m, loadScanRois.m): the smallest box of scan voxels holding some ROIs, and the time
series of the ROIs' voxels.

MATLAB's loadScanRois reads the whole box with loadScan -- every frame, in the defaultPrecision
preference's class -- and then keeps the voxels in an ROI. The box of ROIs far apart is most of
the volume (two ROIs in opposite hemispheres of the 7T session span its width: 113 MB as double
for 304 voxels of the 1680-frame concatenation; ROIs in both hemispheres and several slices
approach the whole 10 GB file). Here the box is read a part of a slice at a time (at most
:data:`READ_BUDGET` bytes of the file's values per read, through read_nifti's memory map), only
the frames loadScan keeps (the junk frames left out at the source), and only the ROIs' voxels
are kept -- the same values, in the same order and class as MATLAB's.

:func:`get_rois_box` and :func:`load_scan_rois` read the view (prepare stage or the GUI thread);
:func:`read_box_voxels` reads a file without it (an analysis' compute stage, notes/05).
"""

from __future__ import annotations

import math

import numpy as np

from ...core.mlr import mlr
from ...core.view import view_get
from ...io.matfile import is_empty

__all__ = ["get_rois_box", "load_scan_rois", "read_box_voxels", "READ_BUDGET"]

#: the largest part of a slice read at once, in bytes of double values (a few copies are made)
READ_BUDGET = 32 * 2 ** 20


def _ints(x) -> list:
    if x is None or is_empty(x):
        return []
    return [int(round(float(t))) for t in np.ravel(np.asarray(x, dtype=float), order="F")]


def get_rois_box(v, scan_list=None, margin=0, roi_nums=None, group=None):
    """``[scanBoxCoords, whichRoi, marginVoxels, roiScanCoords] = getRoisBox(thisView, scanList,
    margin, roiNums)`` (getRoisBox.m): the smallest box of scan voxels that holds every voxel of
    the ROIs (plus ``margin`` voxels on each side, inside the scan), in the first scan of
    ``scan_list`` (all scans must have its dimensions) of the current group. Returns ``(box,
    which_roi, margin_voxels, roi_scan_coords)``: ``box`` 3 x 2 (1-based first and last x, y, z),
    ``which_roi`` bx x by x bz x nRois booleans, ``margin_voxels`` the box's voxels within
    ``margin`` of an ROI voxel but in none, and each ROI's scan coordinates (3 x n, or None).
    ``scan_list`` empty: the current scan; ``roi_nums`` None: every ROI (getRoisBox.m:21-27).
    ``group``: the scans' group (default the current one, as MATLAB; a prepare stage passes the
    analysis' group instead of switching the view to it)."""
    from ...core.roi_coords import get_roi_coordinates
    from ...core.viewget_analysis import MatlabError
    margin = np.ravel(np.asarray(margin, dtype=float))
    margin = np.repeat(margin, 3) if margin.size == 1 else margin[:3]
    if scan_list is None or is_empty(scan_list):
        scan_list = [view_get(v, "curScan")]
    scan_list = _ints(scan_list)
    if roi_nums is None:
        roi_nums = list(range(1, int(view_get(v, "nROIs") or 0) + 1))
    roi_nums = _ints(roi_nums)
    scan_dims = _ints(view_get(v, "scanDims", scan_list[0], group))
    for s in scan_list[1:]:
        if _ints(view_get(v, "scanDims", s, group)) != scan_dims:
            raise MatlabError("(getRoisBox) All scans must have the same dimensions")
    lo = [math.inf] * 3
    hi = [0] * 3
    coords_list = []
    for r in roi_nums:
        c = get_roi_coordinates(v, r, scan_list[0], group)[0]
        if c is not None and c.size:
            c = np.asarray(c, dtype=float)
            c = c[:, np.all(c[:3] > 0, axis=0)]
            c = np.unique(c.T, axis=0).T                     # unique(...,'rows')
            for k in range(3):
                lo[k] = max(min(lo[k], float(c[k].min()) - margin[k]), 1)
                hi[k] = min(max(hi[k], float(c[k].max()) + margin[k]), scan_dims[k])
        else:
            c = None
        coords_list.append(c)
    if any(math.isinf(x) for x in lo):
        # MATLAB goes on with an Inf box and errors in zeros(); say why instead
        raise MatlabError("(getRoisBox) None of the ROIs has a voxel in the scan")
    box = np.array([[lo[k], hi[k]] for k in range(3)], dtype=float)
    bdims = [int(hi[k] - lo[k] + 1) for k in range(3)]
    which = np.zeros(bdims + [len(roi_nums)], dtype=bool)
    for i, c in enumerate(coords_list):
        if c is not None and c.size:
            idx = (c[:3] - box[:, :1]).astype(np.int64)
            which[idx[0], idx[1], idx[2], i] = True
    anyroi = np.any(which, axis=3)
    grown = anyroi.copy()
    for k in range(3):                     # convn with ones(2*margin+1) > 0, axis by axis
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


def read_box_voxels(path, box, mask, junk, n_frames, precision="double", nslices=None, *,
                    budget=None):
    """The time series of the voxels ``mask`` (bx x by x bz booleans) of the box ``box`` (3 x 2,
    1-based) of a scan's file: frames ``junk + 1 .. junk + n_frames`` (loadScan's, the junk
    frames dropped), nVoxels x n_frames in ``precision`` ('double' or 'single', loadTSeries'
    class), the voxels in the box's column-major order (MATLAB's ``find`` order). Read a slice at
    a time, a block of rows of the slice's part of the box when a whole one would pass ``budget``
    bytes as double (default :data:`READ_BUDGET`) -- so the memory is the ROIs' voxels and one
    block. No view: usable in a compute stage (nslices: the scan's number of slices, loadTSeries'
    check)."""
    from ...io.tseries import read_tseries
    mask = np.asarray(mask, dtype=bool)
    b = np.asarray(box, dtype=float).astype(np.int64)
    dtype = np.float32 if str(precision) == "single" else np.float64
    n_frames = int(n_frames)
    out = np.empty((int(mask.sum()), n_frames), dtype=dtype)
    frames = [int(junk) + 1, int(junk) + n_frames] if n_frames > 0 else None
    bx = mask.shape[0]
    budget = READ_BUDGET if budget is None else budget
    rows_per_read = max(1, int(budget // max(1, bx * max(n_frames, 1) * 8)))
    pos = 0
    for kz in range(mask.shape[2]):
        plane = mask[:, :, kz]
        ys = np.flatnonzero(plane.any(axis=0))
        if ys.size == 0 or n_frames <= 0:
            continue
        xs = np.flatnonzero(plane.any(axis=1))
        x0, x1 = int(xs[0]), int(xs[-1])
        y = int(ys[0])
        while y <= ys[-1]:
            y1 = min(int(ys[-1]), y + rows_per_read - 1)
            part = plane[x0:x1 + 1, y:y1 + 1]
            if part.any():
                z = int(b[2, 0]) + kz
                data = read_tseries(path, z, frames,
                                    [int(b[0, 0]) + x0, int(b[0, 0]) + x1],
                                    [int(b[1, 0]) + y, int(b[1, 0]) + y1], precision,
                                    nslices=nslices, nframes=None if frames is None
                                    else int(junk) + n_frames)
                data = np.asarray(data).reshape(part.shape + (-1,), order="F")
                vals = data.reshape(-1, data.shape[-1], order="F")[part.ravel(order="F")]
                out[pos:pos + vals.shape[0]] = vals
                pos += vals.shape[0]
                del data, vals
            y = y1 + 1
    return out


def load_scan_rois(v, scan_list=None, roi_list=None, group=None):
    """``[d, roiVoxelIndices, roiCoords] = loadScanRois(thisView, scanList, roiList)``
    (loadScanRois.m): the time series of the voxels of the ROIs -- those of the box of
    :func:`get_rois_box` that are in at least one ROI, junk frames dropped, the scans
    concatenated in time -- with the voxels that have a NaN anywhere left out (MATLAB's warning,
    and each ROI's such voxels listed). ``scan_list`` empty: the current scan; ``roi_list``
    empty: the current ROI(s) (loadScanRois.m:20-21).

    Returns ``(d, roi_voxel_indices, roi_coords)``: ``d`` loadScan's struct of the first scan
    with ``data`` nVoxels x 1 x 1 x frames (the defaultPrecision preference's class, as
    loadScan) and ``dim``; per ROI the 1-based indices of its voxels among d's (int arrays, in
    box order) and their scan coordinates (3 x n). The box is read a part of a slice at a time
    and only the ROIs' voxels are kept (:func:`read_box_voxels`). ``group``: the scans' group
    (default the current one, as MATLAB)."""
    from ...core.prefs import get_pref
    from ..eventrelated import load_scan
    if scan_list is None or is_empty(scan_list):
        scan_list = [view_get(v, "curScan")]
    if roi_list is None or is_empty(roi_list):
        roi_list = view_get(v, "currentROI")
    scan_list, roi_list = _ints(scan_list), _ints(roi_list)
    box, which, _, _ = get_rois_box(v, scan_list, 0, roi_list, group)
    bdims = which.shape[:3]
    in_a_roi = np.any(which, axis=3)
    is_in_a_roi = np.flatnonzero(in_a_roi.ravel(order="F"))        # 0-based, sorted
    precision = str(get_pref("defaultPrecision") or "double")
    parts = []
    d = None
    for s in scan_list:
        template = load_scan(v, s, group, 0)                         # every field but the data
        parts.append(read_box_voxels(view_get(v, "tseriesPathStr", s, group), box, in_a_roi,
                                     int(view_get(v, "junkFrames", s, group)),
                                     int(view_get(v, "nFrames", s, group)), precision,
                                     int(view_get(v, "nSlices", s, group))))
        if d is None:
            d = template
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
