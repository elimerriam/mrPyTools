"""The correlation analysis driver (``Analysis/CorAnal/corAnal.m``).

``cor_anal(view, params)`` computes co/amp/ph for the scans whose ``recompute`` flag is set, merges
with the existing corAnal analysis (scans that are not recomputed keep their data), installs the
analysis and its three overlays (co, amp, ph) and saves ``<group>/corAnal/corAnal.mat``.
Voxel-wise maths is in :func:`mrpytools.analysis.signalproc.compute_coranal`.

After its dialog it runs in three stages (core/jobs.py, notes/05 "An analysis runs in three
stages"): :func:`prepare_cor_anal` reads the scans' files and dimensions from the view,
:func:`compute_cor_anal` is computeCorrelationAnalysis on that plain data (in a worker thread
when the GUI runs it), :func:`install_cor_anal` merges, installs, redraws and saves.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.jobs import (Job, Task, check_cancelled, job_group_num, never_cancelled,
                         old_style_progress, run_task)
from ..core.mlr import mlr
from ..core.mlrutil import datestr_now, hot, hsv, jet
from ..core.prefs import get_pref
from ..core.view import to_cell, view_get, view_set
from ..io.matfile import MatStruct, is_empty
from ..io.tseries import read_tseries
from .reconcile import coranal_merge_params, coranal_reconcile_params
from .signalproc import compute_coranal

__all__ = ["cor_anal", "prepare_cor_anal", "compute_cor_anal", "install_cor_anal",
           "CorAnalJob", "CorAnalScan", "CorAnalResult", "compute_correlation_analysis",
           "default_coranal_params", "PARAM_CHOICES"]

PARAM_CHOICES = {"detrend": ["None", "Highpass", "Linear", "Quadratic"],
                 "spatialnorm": ["None", "Divide by mean"],
                 "trigonometricFunction": ["Sine", "Cosine"]}


def default_coranal_params(group_name):
    """corAnalReconcileParams(groupName, []): all scans, recompute = 0, ncycles = 0 (as in MATLAB)."""
    return coranal_reconcile_params(group_name, None)[0]


def _item(c, i):
    """``c{i}`` (1-based) of a cell / list / scalar."""
    if isinstance(c, (list, tuple)):
        return c[i - 1]
    if isinstance(c, np.ndarray):
        return c.ravel(order="F")[i - 1]
    return c


def _skeleton(name, n_scans):
    o = MatStruct()
    o.name = name
    o.function = "corAnal"
    o.reconcileFunction = "corAnalReconcileParams"
    o.mergeFunction = "corAnalMergeParams"
    o.data = to_cell([None] * n_scans)
    return o


def _set_data(overlay, scan, value):
    d = overlay.data
    if not isinstance(d, np.ndarray) or d.dtype != object:
        d = to_cell(list(d) if isinstance(d, (list, tuple)) else [d])
    d = d.copy()
    d[0, scan - 1] = value
    overlay.data = d


# ----------------------------------------------------------------------------- the three stages
@dataclass(eq=False)
class CorAnalScan:
    """One scan to recompute: what computeCorrelationAnalysis reads with viewGet. A scan with
    ncycles 0 is skipped (its maps stay NaN), so nothing else is read for it."""
    scan: int
    dims: tuple                     # (nx, ny, nz): viewGet dims
    ncycles: float
    path: Any = None                # the time series (viewGet tseriesPathStr)
    nslices: Any = None             # viewGet nSlices (loadTSeries checks the slice against it)
    junk: int = 0
    nframes: int = 0
    detrend: Any = None
    norm: Any = None                # spatialnorm
    trig: Any = None                # trigonometricFunction
    blocks: list = field(default_factory=list)   # [(z, z)]: one slice at a time, as MATLAB


@dataclass(eq=False, kw_only=True)
class CorAnalJob(Job):
    """corAnal's job (core/jobs.py Job): the reconciled ``params``; ``oldparams`` and ``old``,
    the current corAnal's params and struct (merged with the new ones by install; None if there
    is none); ``overlays``, copies of the current co/amp/ph (or skeletons) that install fills;
    ``scans``, a :class:`CorAnalScan` for each scan to recompute; ``precision``, the
    defaultPrecision preference loadTSeries reads with."""
    params: Any
    oldparams: Any = None
    old: Any = None
    overlays: tuple = ()
    scans: list = field(default_factory=list)
    precision: str = "double"
    save: bool = True


@dataclass(eq=False)
class CorAnalResult:
    """What :func:`compute_cor_anal` returns: ``maps[scan]`` = {'co', 'amp', 'ph'} arrays, in
    scan order."""
    job: CorAnalJob
    maps: dict


def _coranal_scans(v, params, group_num):
    """computeCorrelationAnalysis's viewGets for each scan whose ``recompute`` is set, and its
    warning for a scan with ncycles 0 (said here, in the GUI thread, before computing)."""
    scans = []
    recompute = np.ravel(np.asarray(params.recompute, dtype=float), order="F")
    for scan in [i + 1 for i, r in enumerate(recompute) if r]:
        dims = tuple(int(x) for x in np.ravel(view_get(v, "dims", scan, group_num))[:3])
        s = CorAnalScan(scan=scan, dims=dims, ncycles=float(np.ravel(params.ncycles)[scan - 1]))
        if s.ncycles == 0:
            mlr.warn(f"(corAnal:computeCorrelationAnalysis) !!! Scan {scan} has ncycles set to 0 - this needs to be "
                     "set to how many cycles of the stimulus you had per scan. Skipping this scan !!!")
        else:
            s.junk = int(view_get(v, "junkframes", scan, group_num))
            s.nframes = int(view_get(v, "nframes", scan, group_num))
            s.detrend = _item(params.detrend, scan)
            s.norm = _item(params.spatialnorm, scan)
            s.trig = _item(params.trigonometricFunction, scan)
            s.path = view_get(v, "tseriesPathStr", scan, group_num)
            s.nslices = view_get(v, "nslices", scan, group_num)
            s.blocks = [(z, z) for z in range(1, dims[2] + 1)]
        scans.append(s)
    return scans


def prepare_cor_anal(v, params, *, save=True):
    """corAnal's prepare stage (GUI thread; ``params`` reconciled): the current corAnal and
    copies of its co/amp/ph overlays (skeletons if there are none), and for each scan to
    recompute its dimensions, time-series file, junk frames and frames. Changes nothing in the
    view. Returns a :class:`CorAnalJob`."""
    old = view_get(v, "corAnal")
    co, amp, ph = (view_get(v, n) for n in ("co", "amp", "ph"))
    oldparams = old.params if not is_empty(old) and not is_empty(old.get("params")) else None
    group_name = params.groupName
    group_num = job_group_num(v, group_name)
    n_scans = int(view_get(v, "nScans", group_num))
    co = copy.deepcopy(co) if not is_empty(co) else _skeleton("co", n_scans)
    amp = copy.deepcopy(amp) if not is_empty(amp) else _skeleton("amp", n_scans)
    ph = copy.deepcopy(ph) if not is_empty(ph) else _skeleton("ph", n_scans)
    return CorAnalJob(group_name=group_name, params=params, oldparams=oldparams, old=old,
                      overlays=(co, amp, ph), scans=_coranal_scans(v, params, group_num),
                      precision=get_pref("defaultPrecision"), save=save)


def compute_cor_anal(job, progress, cancelled):
    """corAnal's compute stage: computeCorrelationAnalysis's loop over the scans and slices
    (corAnal.m) on the job's plain data -- it reads the time series itself and touches neither the
    view nor ``mlr`` (core/jobs.py). Polls ``cancelled()`` before each slice. Returns a
    :class:`CorAnalResult`; a scan skipped for ncycles 0 gets NaN maps, as in MATLAB."""
    maps = {}
    for s in job.scans:
        nx, ny, nz = s.dims
        out = {k: np.full(s.dims, np.nan) for k in ("co", "amp", "ph")}
        for z, _ in s.blocks:
            check_cancelled(cancelled)
            ts = np.asarray(read_tseries(s.path, z, precision=job.precision,
                                         nslices=s.nslices)).reshape(nx, ny, -1)
            if ts.shape[2] < s.junk + s.nframes:
                raise RuntimeError(f"(corAnal) Number of junkframes ({s.junk}) plus nframes ({s.nframes}) should not "
                                   f"be larger than number of volumes in scan {s.scan} ({ts.shape[2]})")
            mat = ts.reshape(nx * ny, -1, order="F").T[s.junk:s.junk + s.nframes]   # time x voxels, x fastest
            c, a, p, _ = compute_coranal(mat, s.ncycles, s.detrend, s.norm, s.trig,
                                         warn=job.messages.warn)
            out["co"][:, :, z - 1] = np.asarray(c, dtype=float).reshape(nx, ny, order="F")
            out["amp"][:, :, z - 1] = a.reshape(nx, ny, order="F")
            out["ph"][:, :, z - 1] = p.reshape(nx, ny, order="F")
            progress(z / nz, f"Computing Correlation Analysis for scan {s.scan}")
        maps[s.scan] = out
    return CorAnalResult(job, maps)


def install_cor_anal(v, result):
    """corAnal's install stage (GUI thread): puts the view on the job's group (with corAnal's
    'Changing view to group' warning if it is on another one), fills the overlays with the new
    maps, merges the params with the old analysis', installs the analysis and co/amp/ph, redraws
    and saves ``<group>/corAnal/corAnal.mat``. Returns the (merged) params."""
    job = result.job
    params, group_name, old = job.params, job.group_name, job.old
    group_num = view_get(v, "groupNum", group_name)
    if group_num != view_get(v, "currentGroup"):
        mlr.warn(f"Changing view to group: {group_name}")
        view_set(v, "currentGroup", group_num)
    co, amp, ph = job.overlays
    for scan, out in result.maps.items():
        for o, k in ((co, "co"), (amp, "amp"), (ph, "ph")):
            _set_data(o, scan, out[k])

    if job.oldparams is not None:
        params = coranal_merge_params(group_name, job.oldparams, params)[0]
    for o in (co, amp, ph):
        o.params = params
    co.range = np.array([[0.0, 1.0]])
    ph.range = np.array([[0.0, 2 * np.pi]])
    lo, hi = np.inf, 0.0
    for d in (amp.data.ravel(order="F") if isinstance(amp.data, np.ndarray) else []):
        if d is not None and np.size(d) and not np.all(np.isnan(d)):
            lo, hi = min(lo, float(np.nanmin(d))), max(hi, float(np.nanmax(d)))
    amp.range = np.array([[lo, hi]]) if lo <= hi else np.array([[0.0, 1.0]])
    if "colormap" not in co or is_empty(co.get("colormap")):
        co.colormap = jet(256)
    if "colormap" not in amp or is_empty(amp.get("colormap")):
        amp.colormap = hot(256)
    if "colormap" not in ph or is_empty(ph.get("colormap")):
        ph.colormap = hsv(256)
    date = datestr_now()
    for o in (co, amp, ph):
        o.date = date
        o.interrogator = "corAnalPlot"
        o.groupName = group_name

    analysis = copy.deepcopy(old) if not is_empty(old) else MatStruct()
    analysis.name = "corAnal"
    analysis.type = "corAnal"
    analysis.groupName = group_name
    analysis.function = "corAnal"
    analysis.reconcileFunction = "corAnalReconcileParams"
    analysis.mergeFunction = "corAnalMergeParams"
    analysis.guiFunction = "corAnalGUI"
    analysis.overlayInterpFunction = "corAnalInterp"
    analysis.params = params
    analysis.date = date
    view_set(v, "newAnalysis", analysis)
    for o in (co, amp, ph):                        # the order matters: corAnalInterp assumes ph follows amp
        view_set(v, "newOverlay", o)
    mlr.refresh_display(view_get(v, "viewNum"))
    if job.save:
        from ..edit.filesave import save_analysis
        save_analysis(v, analysis.name, confirm=False)
    return params


# --------------------------------------------------------------------------------- the driver
def compute_correlation_analysis(v, params, co, amp, ph, progress=None):
    """computeCorrelationAnalysis: fills ``data`` of co/amp/ph for every scan with ``recompute``,
    reading the view's current group -- :func:`compute_cor_anal` on what the view says, in this
    thread (``progress(text, fraction)``, mlr.progress by default)."""
    progress = old_style_progress(progress)
    group = view_get(v, "curGroup")
    job = CorAnalJob(group_name=view_get(v, "groupName", group), params=params,
                     scans=_coranal_scans(v, params, group),
                     precision=get_pref("defaultPrecision"))
    try:
        result = compute_cor_anal(job, progress, never_cancelled)
    finally:
        job.messages.replay()
    for scan, out in result.maps.items():
        for o, k in ((co, "co"), (amp, "amp"), (ph, "ph")):
            _set_data(o, scan, out[k])
    return co, amp, ph


def cor_anal(v, params=None, *, just_get_params=False, default_params=False, save=True,
             progress=None, runner=None):
    """``[view params] = corAnal(view, params, 'justGetParams', 'defaultParams')``.

    Without ``params`` the corAnal dialog (``mlr.coranal_dialog``, seeded with the existing analysis'
    params) asks for them; if no dialog is installed the reconciled old/default params are used.
    Returns the params, or None if cancelled. Then prepare -> compute -> install in this thread
    (``progress(text, fraction)`` follows compute; mlr.progress by default) -- or, given a job
    ``runner`` (core/jobs.py; the GUI passes its own), compute in the background: the started job
    is returned at once and the runner installs the result when it ends."""
    group_name = view_get(v, "groupName")
    old = view_get(v, "corAnal")
    oldparams = old.params if not is_empty(old) and not is_empty(old.get("params")) else None
    if default_params:
        params = coranal_reconcile_params(group_name, None)[0]
    if params is None:
        seed = coranal_reconcile_params(group_name, oldparams)[0] if oldparams is not None else \
            coranal_reconcile_params(group_name, None)[0]
        params = mlr.coranal_dialog(group_name, seed) if mlr.coranal_dialog else seed
        if params is None:
            mlr.disp("corAnal cancelled")
            return None
    else:
        params = coranal_reconcile_params(params.groupName, params)[0]
    if just_get_params:
        return params
    progress = old_style_progress(progress)
    job = prepare_cor_anal(v, params, save=save)
    return run_task(Task("corAnal", v, job, compute_cor_anal, install_cor_anal), runner, progress)
