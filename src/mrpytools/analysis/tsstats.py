"""Time Series Statistics (``Analysis/timeSeriesStats.m``): per-voxel mean, median, std, maximum frame-to-frame
difference, maximum deviation from the median and mean/std of the time series of the chosen scans, as the
overlays of a 'timeSeriesStats' analysis. (Interrogator: ``plot.interrogators.time_series_stats_plot``.)"""

from __future__ import annotations

import warnings

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import jet
from ..core.view import to_cell, view_get, view_set
from ..io.matfile import MatStruct, is_empty
from ..io.tseries import load_tseries
from ..roi.commands import select_in_list
from .reconcile import default_reconcile_params

__all__ = ["time_series_stats", "compute_series_stats", "OVERLAY_NAMES"]

OVERLAY_NAMES = ["mean", "median", "std", "maxFrameDiff", "maxMedianDiff", "meanDividedByStd"]


def compute_series_stats(ts):
    """The statistics of ``computeTimeSeriesStatsSeries`` for ``ts`` (frames x voxels, junk removed):
    (mean, median, std (N-1), max |frame difference|, max |ts - median|), ignoring NaNs."""
    ts = np.asarray(ts, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(ts, axis=0)
        median = np.nanmedian(ts, axis=0)
        std = np.nanstd(ts, axis=0, ddof=1) if ts.shape[0] > 1 else np.zeros(ts.shape[1])
        maxdiff = np.nanmax(np.abs(ts[1:] - ts[:-1]), axis=0)
        maxmed = np.nanmax(np.abs(ts - median[None, :]), axis=0)
    return mean, median, std, maxdiff, maxmed


def _find_range(datas):
    lo, hi = np.finfo(float).max, 0.0
    for d in datas:
        if d is not None and np.size(d):
            x = np.asarray(d, dtype=float).ravel()
            x = x[~np.isinf(x)]
            if x.size and not np.all(np.isnan(x)):
                lo, hi = min(lo, float(np.nanmin(x))), max(hi, float(np.nanmax(x)))
    return np.array([[lo, hi]]) if lo <= hi else np.array([[0.0, 1.0]])


def _overlay(name, group_name, params, n_scans):
    o = MatStruct()
    o.name = name
    o.function = "timeSeriesStats"
    o.data = to_cell([None] * n_scans)
    o.params = params
    o.colormap = jet(256)
    o.groupName = group_name
    o.interrogator = "timeSeriesStatsPlot"
    return o


def time_series_stats(v, params=None, *, scan_list=None, default_params=False, save=True, progress=None):
    """``view = timeSeriesStats(view, params)``. Without ``params`` the scans (with more than 2 volumes) are
    chosen in a list dialog (``scan_list`` / ``default_params``: all of them). Returns the params or None."""
    progress = progress or mlr.progress
    group_name = view_get(v, "groupName")
    if params is None:
        params = MatStruct()
        params.groupName = group_name
        gnum = view_get(v, "groupNum", group_name)
        n = int(view_get(v, "nScans", gnum))
        nvols = [int(view_get(v, "nVolumes", i)) for i in range(1, n + 1)]
        for i, k in enumerate(nvols, 1):
            if k <= 2:
                mlr.disp(f"(timeSeriesStats) Scan {group_name}:{i} has {k} volumes - need at least 2 volumes to run tSeriesStats")
        valid = [i for i, k in enumerate(nvols, 1) if k > 2]
        if not valid:
            mlr.disp("(timeSeriesStats) Could not find any scans to process")
            return None
        if scan_list is not None:
            chosen = list(scan_list)
        elif default_params:
            chosen = valid
        else:
            names = [f"{i}:{view_get(v, 'description', i, gnum)} ({view_get(v, 'tSeriesFile', i, gnum)})" for i in range(1, n + 1)]
            chosen = select_in_list("Select scans for timeSeriesStats", names, valid)
            if not chosen:
                return None
        params.scanList = np.asarray(chosen, dtype=float).reshape(1, -1)
    params = default_reconcile_params(params.groupName, params)[0]
    group_name = params.groupName
    group_num = view_get(v, "groupNum", group_name)
    if group_num != view_get(v, "currentGroup"):
        mlr.warn(f"Changing view to group: {group_name}")
        view_set(v, "currentGroup", group_num)
    n_scans = int(view_get(v, "nScans"))
    ovs = {nm: _overlay(nm, group_name, params, n_scans) for nm in OVERLAY_NAMES}
    for scan in [int(s) for s in np.ravel(params.scanList)]:
        dims = [int(x) for x in np.ravel(view_get(v, "dims", scan))[:3]]
        nx, ny, nz = dims
        out = {nm: np.full(dims, np.nan) for nm in OVERLAY_NAMES}
        junk, nfr = int(view_get(v, "junkframes", scan)), int(view_get(v, "nframes", scan))
        for z in range(1, nz + 1):
            ts = np.asarray(load_tseries(v, scan, z)).reshape(nx, ny, -1)
            mat = ts.reshape(nx * ny, -1, order="F").T[junk:junk + nfr]
            stats = compute_series_stats(mat)
            for nm, s in zip(OVERLAY_NAMES[:5], stats):
                out[nm][:, :, z - 1] = s.reshape(nx, ny, order="F")
            with np.errstate(divide="ignore", invalid="ignore"):
                out["meanDividedByStd"][:, :, z - 1] = (stats[0] / stats[2]).reshape(nx, ny, order="F")
            progress(f"Computing time-series statistics for Scan {scan}", z / nz)
        for nm in OVERLAY_NAMES:
            d = ovs[nm].data.copy()
            d[0, scan - 1] = out[nm]
            ovs[nm].data = d
    for nm in OVERLAY_NAMES:
        ovs[nm].range = _find_range(list(ovs[nm].data.ravel(order="F")))
    a = MatStruct()
    a.name = "timeSeriesStats"
    a.type = "timeSeriesStats"
    a.groupName = group_name
    a.function = "timeSeriesStats"
    a.guiFunction = "timeSeriesStatsGUI"
    a.params = params
    view_set(v, "newAnalysis", a)
    for nm in OVERLAY_NAMES:
        view_set(v, "newOverlay", ovs[nm])
    mlr.refresh_display(view_get(v, "viewNum"))
    if save:
        from ..edit.filesave import save_analysis
        save_analysis(v, a.name, confirm=False)
    return params
