"""Time Series Statistics (``Analysis/timeSeriesStats.m``): per-voxel mean, median, std, maximum frame-to-frame
difference, maximum deviation from the median and mean/std of the time series of the chosen scans, as the
overlays of a 'timeSeriesStats' analysis. (Interrogator: ``plot.interrogators.time_series_stats_plot``.)

After its scan dialog the driver runs in three stages (core/jobs.py, notes/05 "An analysis runs in
three stages"): :func:`prepare_time_series_stats`, :func:`compute_time_series_stats` (in a worker
thread when the GUI runs it) and :func:`install_time_series_stats`."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.jobs import Job, Task, check_cancelled, job_group_num, old_style_progress, run_task
from ..core.mlr import mlr
from ..core.mlrutil import jet
from ..core.prefs import get_pref
from ..core.selectinlist import select_in_list
from ..core.view import to_cell, view_get, view_set
from ..io.matfile import MatStruct, is_empty
from ..io.tseries import read_tseries
from .reconcile import default_reconcile_params

__all__ = ["time_series_stats", "prepare_time_series_stats", "compute_time_series_stats",
           "install_time_series_stats", "TSStatsJob", "TSStatsScan", "TSStatsResult",
           "compute_series_stats", "OVERLAY_NAMES"]

OVERLAY_NAMES = ["mean", "median", "std", "maxFrameDiff", "maxMedianDiff", "meanDividedByStd"]


def compute_series_stats(ts):
    """The statistics of ``computeTimeSeriesStatsSeries`` for ``ts`` (frames x voxels, junk removed):
    (mean, median, std (N-1), max |frame difference|, max |ts - median|), ignoring NaNs.

    (``warnings.catch_warnings`` changes process-wide state; run in a job's worker thread while the GUI thread
    runs a catch_warnings block of its own, the two can interleave and leave RuntimeWarnings shown or ignored
    -- messages only, never a number.)"""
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


# ----------------------------------------------------------------------------- the three stages
@dataclass(eq=False)
class TSStatsScan:
    """One scan: what timeSeriesStats' loop reads with viewGet."""
    scan: int
    dims: tuple                 # (nx, ny, nz): viewGet dims
    path: Any                   # the time series (viewGet tseriesPathStr)
    nslices: Any                # viewGet nSlices (loadTSeries checks the slice against it)
    junk: int
    nframes: int
    blocks: list = field(default_factory=list)   # [(z, z)]: one slice at a time, as MATLAB


@dataclass(eq=False, kw_only=True)
class TSStatsJob(Job):
    """timeSeriesStats' job (core/jobs.py Job): the reconciled ``params``, the group's ``n_scans``,
    a :class:`TSStatsScan` per chosen scan and the defaultPrecision preference."""
    params: Any
    n_scans: int
    scans: list
    precision: str = "double"
    save: bool = True


@dataclass(eq=False)
class TSStatsResult:
    """What :func:`compute_time_series_stats` returns: ``stats[scan][name]`` for each overlay name, in
    scan order."""
    job: TSStatsJob
    stats: dict


def prepare_time_series_stats(v, params, *, save=True):
    """timeSeriesStats' prepare stage (GUI thread; ``params`` reconciled): each chosen scan's dimensions,
    time-series file, junk frames and frames. Changes nothing in the view. Returns a :class:`TSStatsJob`."""
    group_name = params.groupName
    group_num = job_group_num(v, group_name)
    scans = []
    for scan in [int(s) for s in np.ravel(params.scanList)]:
        dims = tuple(int(x) for x in np.ravel(view_get(v, "dims", scan, group_num))[:3])
        scans.append(TSStatsScan(
            scan=scan, dims=dims, path=view_get(v, "tseriesPathStr", scan, group_num),
            nslices=view_get(v, "nslices", scan, group_num),
            junk=int(view_get(v, "junkframes", scan, group_num)),
            nframes=int(view_get(v, "nframes", scan, group_num)),
            blocks=[(z, z) for z in range(1, dims[2] + 1)]))
    return TSStatsJob(group_name=group_name, params=params,
                      n_scans=int(view_get(v, "nScans", group_num)), scans=scans,
                      precision=get_pref("defaultPrecision"), save=save)


def compute_time_series_stats(job, progress, cancelled):
    """timeSeriesStats' compute stage: computeTimeSeriesStatsSeries for each scan and slice on the job's
    plain data -- it reads the time series itself and touches neither the view nor ``mlr`` (core/jobs.py).
    Polls ``cancelled()`` before each slice. Returns a :class:`TSStatsResult`."""
    stats = {}
    for s in job.scans:
        nx, ny, nz = s.dims
        out = {nm: np.full(s.dims, np.nan) for nm in OVERLAY_NAMES}
        for z, _ in s.blocks:
            check_cancelled(cancelled)
            ts = np.asarray(read_tseries(s.path, z, precision=job.precision,
                                         nslices=s.nslices)).reshape(nx, ny, -1)
            mat = ts.reshape(nx * ny, -1, order="F").T[s.junk:s.junk + s.nframes]
            st = compute_series_stats(mat)
            for nm, x in zip(OVERLAY_NAMES[:5], st):
                out[nm][:, :, z - 1] = x.reshape(nx, ny, order="F")
            with np.errstate(divide="ignore", invalid="ignore"):
                out["meanDividedByStd"][:, :, z - 1] = (st[0] / st[2]).reshape(nx, ny, order="F")
            progress(z / nz, f"Computing time-series statistics for Scan {s.scan}")
        stats[s.scan] = out
    return TSStatsResult(job, stats)


def install_time_series_stats(v, result):
    """timeSeriesStats' install stage (GUI thread): puts the view on the job's group (with the 'Changing view
    to group' warning if it is on another one), builds the six overlays and their ranges, installs the
    analysis, redraws and saves ``<group>/timeSeriesStats/timeSeriesStats.mat``. Returns the params."""
    job = result.job
    params, group_name = job.params, job.group_name
    group_num = view_get(v, "groupNum", group_name)
    if group_num != view_get(v, "currentGroup"):
        mlr.warn(f"Changing view to group: {group_name}")
        view_set(v, "currentGroup", group_num)
    ovs = {nm: _overlay(nm, group_name, params, job.n_scans) for nm in OVERLAY_NAMES}
    for scan, out in result.stats.items():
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
    if job.save:
        from ..edit.filesave import save_analysis
        save_analysis(v, a.name, confirm=False)
    return params


def time_series_stats(v, params=None, *, scan_list=None, default_params=False, save=True, progress=None,
                      runner=None):
    """``view = timeSeriesStats(view, params)``. Without ``params`` the scans (with more than 2 volumes) are
    chosen in a list dialog (``scan_list`` / ``default_params``: all of them). Returns the params or None.
    Then prepare -> compute -> install in this thread (``progress(text, fraction)`` per slice, mlr.progress
    by default) -- or, given a job ``runner`` (core/jobs.py; the GUI passes its own), compute in the
    background: the started job is returned at once and the runner installs the result when it ends."""
    progress = old_style_progress(progress)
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
            # timeSeriesStats.m:55: selectInList(view,'scans','Select scans for timeSeriesStats',
            # scanList) -- the group's scans and 'All', those with more than 2 volumes ticked;
            # Cancel, the close button and OK with nothing chosen are all empty (return)
            chosen = select_in_list(v, "scans", "Select scans for timeSeriesStats", valid)
            if not chosen:
                return None
        params.scanList = np.asarray(chosen, dtype=float).reshape(1, -1)
    params = default_reconcile_params(params.groupName, params)[0]
    job = prepare_time_series_stats(v, params, save=save)
    return run_task(Task("timeSeriesStats", v, job, compute_time_series_stats, install_time_series_stats),
                    runner, progress)
