"""``File/loadTSeries.m`` and ``File/loadROITSeries.m`` (single-ROI, single-scan form)."""

from __future__ import annotations

import os

import numpy as np

from ..core.mlr import mlr
from ..core.prefs import get_pref
from ..core.roi_coords import get_roi_coordinates
from ..core.view import view_get, view_set
from ..io.matfile import MatStruct, is_empty
from ..io.nifti import read_nifti

__all__ = ["load_tseries", "read_tseries", "load_roi_tseries", "save_new_tseries",
           "append_tseries"]


def load_tseries(v, scan=None, slice_="all", frame=None, x=None, y=None, precision=None,
                 group=None):
    """``tseries = loadTSeries(view,[scan],[slice],[frame],[x],[y],[precision],[groupNum])``.

    ``slice_``/``frame``/``x``/``y``: None (all), a 1-based scalar or a 1-based ``[first, last]``
    pair. Returns the 4-D array ``[x y z t]`` read by ``read_nifti`` (junk frames are *not*
    removed -- callers do that). Raises ``FileNotFoundError`` / ``ValueError`` where MATLAB
    calls mrErrorDlg. The reading itself is :func:`read_tseries`."""
    if scan is None:
        scan = view_get(v, "curScan")
    if isinstance(slice_, str) and slice_ == "all":
        slice_ = None
    if precision is None:
        precision = get_pref("defaultPrecision")
    if group is None:
        group = view_get(v, "curGroup")

    path = view_get(v, "tseriesPathStr", scan, group)
    _check_file(path)
    nslices = None if is_empty(slice_) else view_get(v, "nslices", scan, group)
    nframes = None if is_empty(frame) else view_get(v, "nframes", scan, group)
    return read_tseries(path, slice_, frame, x, y, precision, nslices=nslices, nframes=nframes)


def _check_file(path):
    if is_empty(path) or not os.path.isfile(path):
        raise FileNotFoundError(f"File {path} not found")


def read_tseries(path, slice_=None, frame=None, x=None, y=None, precision="double", *,
                 nslices=None, nframes=None):
    """loadTSeries' checks and reading without the view: ``path``, ``nslices`` and ``nframes``
    are what loadTSeries looks up with viewGet (tseriesPathStr, nSlices, nFrames). The analyses'
    compute stages read their time series with this (they may run off the GUI thread and must
    not touch the view, core/jobs.py); :func:`load_tseries` reads through it too."""
    _check_file(path)
    if not is_empty(slice_):
        sl = np.ravel(np.asarray(slice_, dtype=float))
        if sl.min() < 1 or sl.max() > nslices:
            raise ValueError(f"Invalid slice number: {slice_}")
    if not is_empty(frame):
        fr = np.ravel(np.asarray(frame, dtype=float))
        if np.any(fr < 1) or np.any(fr > nframes):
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


def save_new_tseries(v, tseries, scan_params=None, hdr=None, make_link=False):
    """``[view, filename] = saveNewTSeries(view, tseries, scanParams, hdr)``: write a new 4-D time series
    (single precision NIfTI named ``tseries-yymmdd-HHMMSS<ext>``) into the view's current group and add
    it as a scan (``viewSet newScan``, which also saves mrSession.mat). ``tseries`` may also be the
    path of an existing NIfTI file, which is copied. Returns ``(view, filename)``."""
    import shutil
    from datetime import datetime
    from ..core.mlr import mlr  # noqa: F401
    from . import nifti
    from .mlrimage import read_nifti_header
    sp = scan_params.copy() if scan_params is not None else MatStruct(fileName=None, junkFrames=0.0, description="")
    if is_empty(sp.get("fileName")):
        if isinstance(tseries, str):
            ext = os.path.splitext(tseries)[1]
        else:
            ext = get_pref("niftiFileExtension") or ".img"
        from datetime import timedelta
        now = datetime.now()
        d0 = view_get(v, "tseriesdir")
        while os.path.exists(os.path.join(d0, f"tseries-{now:%y%m%d}-{now:%H%M%S}{ext}")):
            now += timedelta(seconds=1)                       # two scans saved within one second must not collide
        sp.fileName = f"tseries-{now:%y%m%d}-{now:%H%M%S}{ext}"
    name = sp.fileName
    directory = view_get(v, "tseriesdir")
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name)
    if isinstance(tseries, str):
        for src in nifti.nifti_paths(tseries)[1:]:
            if os.path.isfile(src):
                dst = os.path.join(directory, os.path.basename(src))
                (os.symlink if make_link else shutil.copy2)(src, dst)
        n_frames = float(np.ravel(read_nifti_header(tseries).dim)[4])
    else:
        arr = np.asarray(tseries, dtype=np.float32)
        nifti.write_nifti(path, arr, hdr, "float32")
        n_frames = float(arr.shape[3]) if arr.ndim > 3 else 1.0
    if "nFrames" not in sp:
        sp.nFrames = n_frames
    view_set(v, "newScan", sp)
    return v, name


def append_tseries(v, tseries, scan_num, scan_params, hdr=None):
    """``saveTSeries(view, tseries, scanNum, scanParams, hdr, append=1)``: append the frames of ``tseries``
    (x, y, z, t) to the end of scan ``scan_num``'s file, update the header and the scan's params
    (``viewSet updateScan``)."""
    from . import nifti
    sp = scan_params.copy()
    path = os.path.join(view_get(v, "tseriesdir"), sp.fileName)
    arr = np.asarray(tseries)
    old_n = float(view_get(v, "nFrames", scan_num))
    new_n = old_n + (arr.shape[3] if arr.ndim > 3 else 1)
    h = (hdr if hdr is not None else view_get(v, "niftiHdr", scan_num)).copy()
    d = np.asarray(h.dim, dtype=float).copy().reshape(-1, 1)
    d[4, 0] = new_n
    h.dim = d
    sp.totalFrames = new_n
    sp.nFrames = new_n
    h = nifti.write_header(h, path)
    e = nifti._endian_code(h)
    dt = np.dtype(nifti._NUMPY_OF[h.matlab_datatype]).newbyteorder(e)
    out = arr.astype(np.float64)
    if dt.kind == "f":
        out[np.isnan(out)] = nifti._MATLAB_NAN
    with open(h.img_name, "ab") as f:
        f.write(np.asarray(out, order="F").astype(dt).tobytes(order="F"))
    sp.niftiHdr = h
    view_set(v, "updateScan", sp, scan_num)
    return v
