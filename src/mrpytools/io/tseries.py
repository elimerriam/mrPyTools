"""``File/loadTSeries.m`` and ``File/loadROITSeries.m`` (single-ROI, single-scan form)."""

from __future__ import annotations

import os

import numpy as np

from ..core.mlr import mlr
from ..core.prefs import get_pref
from ..core.roi_coords import get_roi_coordinates
from ..core.view import view_get
from ..io.matfile import MatStruct, is_empty
from ..io.nifti import read_nifti

__all__ = ["load_tseries", "load_roi_tseries"]


def load_tseries(v, scan=None, slice_="all", frame=None, x=None, y=None, precision=None,
                 group=None):
    """``tseries = loadTSeries(view,[scan],[slice],[frame],[x],[y],[precision],[groupNum])``.

    ``slice_``/``frame``/``x``/``y``: None (all), a 1-based scalar or a 1-based ``[first, last]``
    pair. Returns the 4-D array ``[x y z t]`` read by ``read_nifti`` (junk frames are *not*
    removed -- callers do that). Raises ``FileNotFoundError`` / ``ValueError`` where MATLAB
    calls mrErrorDlg."""
    if scan is None:
        scan = view_get(v, "curScan")
    if isinstance(slice_, str) and slice_ == "all":
        slice_ = None
    if precision is None:
        precision = get_pref("defaultPrecision")
    if group is None:
        group = view_get(v, "curGroup")

    path = view_get(v, "tseriesPathStr", scan, group)
    if is_empty(path) or not os.path.isfile(path):
        raise FileNotFoundError(f"File {path} not found")

    if not is_empty(slice_):
        sl = np.ravel(np.asarray(slice_, dtype=float))
        if sl.min() < 1 or sl.max() > view_get(v, "nslices", scan, group):
            raise ValueError(f"Invalid slice number: {slice_}")
    if not is_empty(frame):
        fr = np.ravel(np.asarray(frame, dtype=float))
        if np.any(fr < 1) or np.any(fr > view_get(v, "nframes", scan, group)):
            raise ValueError(f"Invalid frame number: {frame}")
    data, _ = read_nifti(path, [x, y, slice_, frame], precision)
    return data


def load_roi_tseries(v, roi_num, scan=None, group=None, keep_nan=False, load_type="block",
                     straight_xform=False):
    """``roi = loadROITSeries(view,roiNum,scan,group,...)`` for one ROI of the view and one scan.

    Returns a MatStruct: the ROI's fields plus ``scanNum``, ``groupNum``, ``scanCoords`` (3 x n),
    ``scan2roi``, ``n``, ``tSeries`` (n x totalFrames; voxels with NaNs are dropped unless
    ``keep_nan``), ``concatInfo``, ``framePeriod``, ``nFrames``. ``load_type='none'`` skips the
    time series."""
    if group is None:
        group = view_get(v, "currentGroup")
    if scan is None:
        scan = view_get(v, "currentScan")
    src = view_get(v, "roi", roi_num)
    roi = MatStruct()
    for f in src.fieldnames:
        roi[f] = src[f]
    roi.scanNum = float(scan)
    roi.groupNum = float(group)
    coords, s2r = get_roi_coordinates(v, roi_num, scan, group, straight_xform=straight_xform)
    roi.scanCoords = coords
    roi.scan2roi = s2r
    if coords is None or coords.size == 0:
        roi.scanCoords = None
        roi.n = 0.0
        roi.tSeries = None
    else:
        x, y, s = coords[0], coords[1], coords[2]
        roi.n = float(len(x))
        if load_type == "none":
            pass
        else:
            if load_type == "vox":
                ts = np.stack([np.ravel(load_tseries(v, scan, s[i], None, x[i], y[i], group=group))
                               for i in range(len(x))])
            else:   # 'block': the block containing the min/max voxels, then pick the voxels
                blk = load_tseries(v, scan, [s.min(), s.max()], None, [x.min(), x.max()],
                                   [y.min(), y.max()], group=group)
                blk = np.asarray(blk).reshape(int(x.max() - x.min() + 1), int(y.max() - y.min() + 1),
                                              int(s.max() - s.min() + 1), -1)
                ts = blk[(x - x.min()).astype(int), (y - y.min()).astype(int),
                         (s - s.min()).astype(int), :]
            roi.tSeries = ts
            nan_vox = np.isnan(ts).any(axis=1)
            if nan_vox.any():
                if keep_nan:
                    mlr.disp(f"(loadROITSeries) {roi.name} has {int(nan_vox.sum())}/{int(roi.n)} voxels "
                             "with NaNs in timeseries")
                else:
                    roi.tSeries = ts[~nan_vox]
                    roi.scanCoords = coords[:, ~nan_vox]
                    mlr.disp(f"(loadROITSeries) Deleted {int(nan_vox.sum())}/{int(roi.n)} voxels with "
                             f"NaNs in timeseries in ROI {roi.name}")
                    roi.n = float((~nan_vox).sum())
    roi.concatInfo = view_get(v, "concatInfo", scan, group)
    roi.framePeriod = view_get(v, "framePeriod", scan, group)
    roi.nFrames = view_get(v, "nFrames", scan, group)
    return roi
