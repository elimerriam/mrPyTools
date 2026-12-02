"""The pRF analysis (pRFv2's ``pRF.m``): population receptive field fits of every voxel of a
restriction, as the analysis 'pRFAnal' with the overlays r2, polarAngle, eccentricity and
rfHalfWidth, Analysis > "pRF Analysis (v2)" (plugins/pRFv2.py).

``pRF(v, params=None, justGetParams=0, defaultParams=0, scanList=None, groupNum=None)`` is the
MATLAB function: without params pRFGUI's dialog (analysis/prf/gui.py) asks; the params are
reconciled (defaultReconcileParams) and checked (checkPRFparams: stimImageDiffTolerance); then
it runs in the three stages of notes/05 (core/jobs.py):

* :func:`prepare_prf` (GUI thread, changes nothing): for each scan the voxels of the restriction
  (getVoxelRestriction: 'Base: <name>' -- the voxels a flat or surface base covers at cortical
  depths 0:0.1:1 --, 'Base: ALL', 'ROI: <name>', 'None'; minus the voxels a continued analysis
  computed already), the stimulus (analysis/prf/stimulus.py get_stim), pRFFit's concatInfo, the
  model's parameters and constraints -- analysis/prf/fit.py prepare_fit_constraints: the
  'Set parameter constraints' dialog when defaultConstraints is off (MATLAB asks it in pRFFit's
  first call; here before anything is computed, so that compute never asks) --, the frame period
  and junk frames, the time-series file.
* :func:`compute_prf` (worker thread; never ``mlr``, a view or Qt -- no dialog, no figure:
  dispFit is forced off): per scan pRFFit's first call (``returnPrefit``: the stimulus' extents,
  the prefit's model responses; Cancel is polled while the prefit computes), then the voxels in
  blocks of 240 -- each block's coordinates in loadROITSeries' order (sorted by x, y, z) and its
  time series read from the file (only those voxels: memory) -- fitted by analysis/prf/fit.py
  pRFFit, MATLAB's parfor, in a process pool (:class:`FitPool`: 'spawn' processes of a
  concurrent.futures ProcessPoolExecutor, used for every block of the scan, which share the
  stimulus -- models.prepare_stim's operator, made once per scan, in double for
  'levenberg-marquardt' -- and the prefit through memory-mapped files and never touch mlr, a
  view or Qt; Cancel terminates the processes and installs nothing; a worker that dies (killed,
  out of memory) ends the run with an error, nothing installed; any number of workers gives the
  same numbers -- each voxel is fitted alone, in the same way), and after each block the
  canonical HRF model (MATLAB's ``global canonIdx``).
* :func:`install_prf` (GUI thread): the analysis struct, its four overlays, saveAnalysis -- with
  the overwritePolicy 'Merge' for a continued analysis (``params.mergeAnalysis``) --, the redraw;
  returns MATLAB's ``d``.

Not MATLAB's (docs/differences.md, "pRF analysis (v2)", "pRF driver"):

* A window opened read-only (``--read-only``) refuses the analysis -- before any dialog, with a
  message in its status bar --, because it saves its analysis file into the session; MATLAB has
  no read-only mode. (Correlation analysis and the GLM still compute and save there.)
* ``crossval`` (pRFGUI's last row) is read only by pRFv2's cluster split runner (pRFSplit /
  pRFRunSplits, not ported), so MATLAB's pRF ignores it, and so does this one -- with a warning
  that says why.
* The worker count: the preference ``pRFNumWorkers`` (mrPyTools' own), else the number of CPUs
  (at most :data:`MAX_WORKERS`); 1 fits in the computing thread itself. MATLAB's parfor uses
  the open parallel pool.
* MATLAB's loadROITSeries reads the whole bounding box of each block of 240 voxels (up to the
  whole time series -- 3.7 GB of the 7T concatenation as single, twice that as double); here
  only the block's voxels are read, with the same values (double, the file's scaling).
* pRFFit's scan-length warning, which every voxel's call gives, is said once per scan; the
  workers' NaN message names the group (a worker's pRFFit has no view to ask).
* Fixed by default, ``matlab=True`` reproduces MATLAB: the frame period and the junk frames of
  pRFFit's concatInfo of the scan analysed (MATLAB: the view's current scan's); the canonical
  model of the voxel found valid, with its own parameters (MATLAB uses the first voxel's -- NaN
  when that fit failed -- and stops when no voxel is valid or ``canonIdx`` runs past the voxels
  of a later scan); the returned ``d`` with its ``r2`` (MATLAB's loop over ``length(d)`` of the
  still-empty ``d`` never adds it).
"""

from __future__ import annotations

import concurrent.futures as _cf
import contextlib
import math
import multiprocessing
import os
import pickle
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ... import mlab
from ...core.jobs import Cancelled, Job, Task, check_cancelled, job_group_num, run_task
from ...core.mlr import mlr
from ...core.mlrutil import datestr_now
from ...core.prefs import get_pref
from ...core.view import to_cell, view_get, view_set
from ...io.matfile import MatStruct, is_empty

__all__ = ["pRF", "prf", "prepare_prf", "compute_prf", "install_prf", "check_prf_params",
           "get_voxel_restriction", "prf_overlays", "first_fit_concat_info", "fit_pool", "FitPool",
           "read_voxels", "loadroitseries_order", "PRFJob", "PRFScanJob", "PRFResult",
           "PRF_VERSION", "BLOCK_SIZE", "MAX_WORKERS", "CHUNK_VOXELS", "default_workers",
           "OVERLAY_NAMES", "elapsed_text", "READ_ONLY_MESSAGE", "BROKEN_POOL_MESSAGE"]

#: pRF.m's pRFVersion
PRF_VERSION = 1
#: pRF.m's blockSize (voxels read and fitted at a time)
BLOCK_SIZE = 240
#: the most worker processes taken by default
MAX_WORKERS = 8
#: voxels a worker fits per task
CHUNK_VOXELS = 4
#: the overlays, in pRF.m's order
OVERLAY_NAMES = ("r2", "polarAngle", "eccentricity", "rfHalfWidth")
#: what a read-only window (the GUI's --read-only) says instead of running the analysis
READ_ONLY_MESSAGE = ("(pRF) The session is open read-only (--read-only): pRF Analysis (v2) saves "
                     "its analysis into the session, so it does not run here. Open the session "
                     "without --read-only to run it.")
#: the error a worker process that died ends the run with
BROKEN_POOL_MESSAGE = ("(pRF) A worker process of the pRF fits ended unexpectedly (killed, or out "
                       "of memory?): the fits were stopped and nothing was installed")


def _num(x, default=None):
    if x is None or is_empty(x):
        return default
    a = np.ravel(np.asarray(x, dtype=float))
    return float(a[0]) if a.size else default


def _vec(x) -> np.ndarray:
    if x is None or is_empty(x):
        return np.zeros(0)
    return np.ravel(np.asarray(x, dtype=float), order="F")


def _get(s, name, default=None):
    if s is None:
        return default
    try:
        return s[name] if name in s else default
    except TypeError:
        return getattr(s, name, default)


def elapsed_text(seconds) -> str:
    """mlrDispElapsedTime(t)'s text: the hours, minutes and seconds that are not 0, then the
    milliseconds -- '1 hours 2 min 5 sec 230 ms', '1 min 5 sec 230 ms', '500 ms' -- each part
    floored, in MATLAB's order of operations."""
    t = float(seconds)
    hours = math.floor(t / (60 * 60))
    minutes = math.floor((t - hours * 60 * 60) / 60)
    secs = math.floor(t - hours * 60 * 60 - minutes * 60)
    ms = math.floor((t - hours * 60 * 60 - minutes * 60 - secs) * 1000)
    text = ""
    if hours > 0:
        text = "%i hours " % hours
    if minutes > 0:
        text = "%s%i min " % (text, minutes)
    if secs > 0:
        text = "%s%i sec " % (text, secs)
    return "%s%i ms" % (text, ms)


def _header(text="") -> str:
    """dispHeader(text)'s line."""
    from ...io.mlrimage import disp_header
    return disp_header(text)


def _refuse_read_only(v) -> bool:
    """True -- after :data:`READ_ONLY_MESSAGE` in the status bar -- when the window of ``v`` (or
    the asking window) was opened read-only: the analysis would save into the session."""
    from .stimulus import window_read_only
    if not window_read_only(v):
        return False
    mlr.warn(READ_ONLY_MESSAGE)
    return True


def _matlab_current_scan(v, group_num) -> int:
    """The view's current scan as MATLAB's pRF.m has it once its viewSet(v,'curGroup',group)
    ran: the current scan when the group is the view's current one, else the scan the group was
    left on (groupScanNum), within its scans (1 at least when it has any)."""
    if int(_num(view_get(v, "curGroup"), 0)) == int(group_num):
        return int(_num(view_get(v, "curScan"), 1))
    n = int(_num(view_get(v, "nScans", group_num), 0))
    s = min(int(_num(view_get(v, "groupScanNum", group_num), 0)), n)
    return 1 if (not s and n) else s


def default_workers() -> int:
    """The number of worker processes: the preference ``pRFNumWorkers`` if set, else the
    number of CPUs, at most :data:`MAX_WORKERS`."""
    pref = get_pref("pRFNumWorkers")
    if pref is not None and not is_empty(pref):
        try:
            n = int(_num(pref, 1))
            if n >= 1:
                return n
        except (TypeError, ValueError):
            pass
    return max(1, min(os.cpu_count() or 1, MAX_WORKERS))


# ==============================================================================================
# params
# ==============================================================================================
def check_prf_params(params):
    """checkPRFparams: every element of ``params.pRFFit`` gets stimImageDiffTolerance 5 when it
    has none. Returns the params (a copy when changed)."""
    fit = _get(params, "pRFFit")
    if fit is None:
        return params
    items = list(fit) if not isinstance(fit, MatStruct) else [fit]
    changed = False
    out = []
    for f in items:
        if "stimImageDiffTolerance" not in f:
            f = f.copy(deep=False)
            f.stimImageDiffTolerance = 5.0
            changed = True
        out.append(f)
    if not changed:
        return params
    params = params.copy(deep=False)
    params.pRFFit = out[0] if isinstance(fit, MatStruct) else type(fit)(out, fit.fieldnames)
    return params


def _fit_params(params):
    """``params.pRFFit`` (the first element of a struct array)."""
    fit = _get(params, "pRFFit")
    if fit is None:
        return MatStruct()
    return fit if isinstance(fit, MatStruct) else list(fit)[0]


# ==============================================================================================
# getVoxelRestriction
# ==============================================================================================
def _mr_sub2ind(dims, x, y, z):
    """mrSub2ind: linear indices (1-based, float), NaN for subscripts outside ``dims``."""
    x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
    out = np.full(x.shape, np.nan)
    ok = ((x >= 1) & (x <= dims[0]) & (y >= 1) & (y <= dims[1]) & (z >= 1) & (z <= dims[2])
          & np.isfinite(x) & np.isfinite(y) & np.isfinite(z))
    out[ok] = (x[ok] - 1) + dims[0] * (y[ok] - 1) + dims[0] * dims[1] * (z[ok] - 1) + 1
    return out


def _ind2sub(dims, ind):
    ind = np.asarray(ind, dtype=np.int64) - 1
    x = ind % dims[0]
    y = (ind // dims[0]) % dims[1]
    z = ind // (dims[0] * dims[1])
    return (x + 1).astype(float), (y + 1).astype(float), (z + 1).astype(float)


def get_voxel_restriction(v, params, scanNum, *, disp=None):
    """getVoxelRestriction(v, params, scanNum): the voxels to fit, ``(x, y, z)`` (1-based float
    rows, MATLAB's order), all empty when there are none. ``params.restrict``: 'Base: <name>' (a
    flat or surface base: its voxels at the cortical depths 0:0.1:1, unique, in linear order),
    'Base: ALL' (every flat and surface base), 'ROI: <name>' (getROICoordinates with
    straightXform), 'None' (every voxel of the scan); voxels a continued analysis computed
    (``params.computedVoxels{scanNum}``) are dropped (then in linear order)."""
    from ...core.roi_coords import get_roi_coordinates
    disp = disp or mlr.disp
    group = params.groupName
    group_num = int(view_get(v, "groupNum", group))
    restrict = str(params.restrict)
    empty = (np.zeros(0), np.zeros(0), np.zeros(0))
    dims = [int(d) for d in _vec(view_get(v, "scanDims", scanNum, group_num))[:3]]
    if restrict.startswith("Base: "):
        base_name = restrict[6:]
        if base_name == "ALL":
            base_nums = [b for b in range(1, int(view_get(v, "numBase") or 0) + 1)
                         if int(_num(view_get(v, "baseType", b), -1)) in (1, 2)]
        else:
            bn = view_get(v, "baseNum", base_name)
            base_nums = [None if is_empty(bn) else int(_num(bn))]
        scan_coords = []
        for base_num in base_nums:
            if base_num is None:
                disp(f"(pRF) Could not find base to restrict to: {restrict}")
                continue
            base = view_get(v, "base", base_num)
            if base is None or is_empty(base):
                disp(f"(pRF) Could not find base to restrict to: {restrict}")
                return empty
            if int(_num(base.type, -1)) not in (1, 2):
                continue
            base2scan = np.asarray(view_get(v, "base2scan", scanNum, group_num, base_num),
                                   dtype=float)
            cm = base.coordMap
            for depth in mlab.mcolon(0, 0.1, 1).ravel():
                if int(_num(base.type)) == 1:
                    inner = np.asarray(cm.innerCoords, dtype=float)
                    outer = np.asarray(cm.outerCoords, dtype=float)
                    bc = inner + depth * (outer - inner)
                    n = int(np.prod(np.shape(base.data)))
                    bc = bc.reshape(n, 3, order="F").T
                else:
                    inner = np.asarray(cm.innerVtcs, dtype=float)
                    outer = np.asarray(cm.outerVtcs, dtype=float)
                    bc = (inner + depth * (outer - inner)).T
                bc = np.vstack([bc, np.ones((1, bc.shape[1]))])
                scan_coords.append(mlab.mround(base2scan @ bc))
        if not scan_coords:
            return empty
        sc = np.hstack(scan_coords)
        lin = _mr_sub2ind(dims, sc[0], sc[1], sc[2])
        lin = np.unique(lin[~np.isnan(lin)])
        x, y, z = _ind2sub(dims, lin)
    elif restrict.startswith("ROI: "):
        roi_name = restrict[5:]
        coords, _ = get_roi_coordinates(v, roi_name, scanNum, group_num, straight_xform=True)
        if coords is None or np.size(coords) == 0:
            return empty
        x, y, z = (np.asarray(coords[k], dtype=float) for k in range(3))
    elif restrict.startswith("None"):
        g = np.meshgrid(np.arange(1, dims[0] + 1), np.arange(1, dims[1] + 1),
                        np.arange(1, dims[2] + 1), indexing="ij")
        x, y, z = (a.ravel(order="F").astype(float) for a in g)
    else:
        raise ValueError(f"(pRF) Unknown restriction {restrict!r} (MATLAB stops in the debugger: "
                         "keyboard)")
    computed = _get(params, "computedVoxels")
    if computed is not None and not is_empty(computed):
        cells = mlab.as_cell_items(computed)
        if len(cells) >= scanNum and cells[scanNum - 1] is not None and \
                not is_empty(cells[scanNum - 1]):
            lin = _mr_sub2ind(dims, x, y, z)
            new = np.setdiff1d(lin, _vec(cells[scanNum - 1]))
            if new.size != lin.size:
                disp("(pRF) Dropping %i voxels that have been already computed"
                     % (lin.size - new.size))
                x, y, z = _ind2sub(dims, new)
    return x, y, z


# ==============================================================================================
# the time series of a block
# ==============================================================================================
def loadroitseries_order(x, y, z):
    """The order loadROITSeries returns a block's voxels in (getROICoordinates' unique rows:
    sorted by x, then y, then z): the permutation of the block's voxels."""
    return np.lexsort((np.asarray(z), np.asarray(y), np.asarray(x)))


def read_voxels(path, x, y, z):
    """The time series of the voxels (x, y, z) (1-based) of a NIfTI file, ``n x frames`` double
    with the file's scaling -- the values loadTSeries reads (io/nifti.py read_nifti's conversion)
    -- reading only those voxels (a memory map)."""
    from ...io.nifti import _numpy_dtype, read_header
    hdr = read_header(path)
    dim = np.asarray(hdr.dim, dtype=float).ravel().astype(np.int64)
    shape = dim[1:5].copy()
    shape[shape == 0] = 1
    if dim[5] > 1:
        shape[3] = dim[5]
    dt = _numpy_dtype(hdr)
    offset = int(hdr.vox_offset) if hdr.single_file else 0
    mm = np.memmap(hdr.img_name, dtype=dt, mode="r", offset=offset, shape=tuple(shape),
                   order="F")
    xi = np.asarray(x, dtype=np.int64) - 1
    yi = np.asarray(y, dtype=np.int64) - 1
    zi = np.asarray(z, dtype=np.int64) - 1
    raw = np.array(mm[xi, yi, zi, :])
    del mm
    data = raw.astype(np.float64)
    if hdr.scl_slope != 0:
        if int(hdr.datatype) == 4:
            data[raw == -32768] = np.nan
        data = data * hdr.scl_slope + hdr.scl_inter
    return data.reshape(len(xi), -1)


# ==============================================================================================
# pRFFit's concatInfo of the first call
# ==============================================================================================
def first_fit_concat_info(v, scanNum, group_num, *, matlab=False):
    """The concatInfo pRFFit makes when none is passed (pRFFit.m:17-44), for scan ``scanNum``
    of group ``group_num``: the scan's own (a concatenation's, with ``isConcat`` true and its
    totalJunkedFrames), or a one-run struct with ``isConcat`` false -- whose junkFrames are the
    scan's (MATLAB's ``viewGet(v,'junkFrames')`` reads the view's current scan's: ``matlab``)."""
    ci = view_get(v, "concatInfo", scanNum, group_num)
    if ci is None or is_empty(ci):
        n_frames = int(_num(view_get(v, "nFrames", scanNum, group_num)))
        ci = MatStruct()
        ci.isConcat = False
        ci.n = 1.0
        ci.whichScan = np.ones((1, n_frames))
        ci.whichVolume = mlab.mcolon(1, 1, n_frames)
        ci.runTransition = np.array([[1.0, float(n_frames)]])
        junk_scan = _matlab_current_scan(v, group_num) if matlab else scanNum
        ci.junkFrames = view_get(v, "junkFrames", junk_scan, group_num)
        tjf = view_get(v, "totalJunkedFrames", scanNum, group_num)
        ci.totalJunkedFrames = tjf
        if tjf is not None and not is_empty(tjf):
            vals = _vec(tjf)
            if np.unique(vals).size > 1:
                mlr.disp("(pRFFit) totalJunkedFrames are different for different members of "
                         "component scans - could be an average in which different scans with "
                         "different number of junked frames were removed. This could cause a "
                         "problem in computing what the stimulus was for the average. The total "
                         "junked frames count was: %s, but we will use %i as the actual value for "
                         "computing the stimulus" % (mlab.num2str(vals),
                                                     int(np.floor(np.median(vals)))))
            ci.totalJunkedFrames = float(np.floor(np.median(vals)))
        return ci
    ci = ci.copy(deep=False)
    ci.isConcat = True
    if "totalJunkedFrames" not in ci:
        ci.totalJunkedFrames = view_get(v, "totalJunkedFrames", scanNum, group_num)
    return ci


# ==============================================================================================
# the three stages
# ==============================================================================================
@dataclass(eq=False)
class PRFScanJob:
    """One scan of a pRF job: what pRF.m's loop reads with viewGet, and the model's parameters
    and constraints (pRFFit's paramsInfo: prepare asks the constraint dialog)."""
    scan: int
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    scan_dims: tuple
    stim: list
    concat_info: Any
    frame_period: float
    junk_frames: Any
    tseries_path: str
    params_info: Any = None


@dataclass(eq=False, kw_only=True)
class PRFJob(Job):
    """pRF's job (core/jobs.py Job)."""
    params: Any
    n_scans: int
    scans: list
    save: bool = True
    n_workers: int = 1
    matlab: bool = False
    date: str = ""
    stop: str = ""                    # a message: MATLAB's pRF returns before installing


@dataclass(eq=False)
class PRFResult:
    """What :func:`compute_prf` returns: per scan the overlay values at the voxels, the d
    struct and the overlays' params; ``aborted``: MATLAB's pRF returned before installing."""
    job: PRFJob
    scans: dict = field(default_factory=dict)
    aborted: bool = False


def _compute_fit_params(params):
    """pRFFit's fitTypeParams for the job's calls: ``params.pRFFit`` with dispFit off -- compute
    runs off the GUI thread and in worker processes, which must not draw (MATLAB's per-voxel
    fits would draw dispModelFit for params that ask for it)."""
    fp = _fit_params(params).copy(deep=False)
    fp.dispFit = 0.0
    return fp


def prepare_prf(v, params, *, save=True, n_workers=None, matlab=False, disp=None):
    """pRF's prepare stage (GUI thread; ``params`` reconciled and checked): per scan the voxel
    restriction, the stimulus, pRFFit's concatInfo, the model's parameters and constraints
    (fit.py prepare_fit_constraints: the constraint dialog when defaultConstraints is off with an
    algorithm that has constraints), the frame period, junk frames and time-series file. Changes
    nothing in the view. Returns a :class:`PRFJob`, or None: a scan has no voxels (MATLAB's 'No
    voxels to analyze with current restriction' and return: nothing installed), the constraint
    dialog was cancelled, or -- with ``save`` -- the window is read-only."""
    from .fit import prepare_fit_constraints
    from .stimulus import get_stim
    if save and _refuse_read_only(v):
        return None
    disp = disp or mlr.disp
    group = params.groupName
    group_num = job_group_num(v, group)
    fit = _fit_params(params)
    fit_type_params = _compute_fit_params(params)
    if bool(_num(_get(fit, "crossval"), 0)):
        mlr.warn("(pRF) crossval is ignored: leave-one-run-out cross-validation is done only by "
                 "pRFv2's cluster split runner (pRFSplit / pRFRunSplits), which mrPyTools does "
                 "not port; MATLAB's pRF ignores the box too and fits all runs together")
    disp(_header())
    # (num2str(params.scanNum,'%i '): the format's trailing blank is trimmed)
    disp("(pRF) Running on scans %s:%s (restrict %s)" % (
        group, " ".join(mlab.sprintf_i(s) for s in _vec(params.scanNum)), params.restrict))
    scans = []
    for scan in [int(s) for s in _vec(params.scanNum)]:
        x, y, z = get_voxel_restriction(v, params, scan, disp=disp)
        if x.size == 0:
            disp("(pRF) No voxels to analyze with current restriction")
            return None
        dims = tuple(int(d) for d in _vec(view_get(v, "scanDims", scan, group_num))[:3])
        ci = first_fit_concat_info(v, scan, group_num, matlab=matlab)
        fp = fit.copy(deep=False)
        fp.concatInfo = ci
        stim = get_stim(v, scan, fp, matlab=matlab, group_num=group_num)
        if stim is None:
            return None
        params_info = prepare_fit_constraints(v, scan, fit_type_params, stim, concatInfo=ci,
                                              matlab=matlab, disp=disp)
        if params_info is None:                  # (no stimulus: MATLAB's pRFFit returns [])
            return None
        if matlab:
            # MATLAB's viewGet(v,'framePeriod'): the current scan's (of the group pRF set)
            frame_period = view_get(v, "framePeriod", _matlab_current_scan(v, group_num),
                                    group_num)
        else:
            frame_period = view_get(v, "framePeriod", scan, group_num)
        scans.append(PRFScanJob(
            scan=scan, x=x, y=y, z=z, scan_dims=dims, stim=stim, concat_info=ci,
            frame_period=_num(frame_period), junk_frames=view_get(v, "junkFrames", scan, group_num),
            tseries_path=view_get(v, "tseriesPathStr", scan, group_num), params_info=params_info))
    return PRFJob(group_name=group, params=params, n_scans=int(view_get(v, "nScans", group_num)),
                  scans=scans, save=save,
                  n_workers=default_workers() if n_workers is None else max(1, int(n_workers)),
                  matlab=matlab, date=datestr_now())


# ---------------------------------------------------------------------------------- the fits
_NAN_MESSAGE = "(pRFFit) Nan found in tSeries for voxel "


def _name_group(msg, group):
    """pRFFit's NaN message names the scan's group -- ``viewGet(v,'groupName')``, which a
    worker's call, without a view, leaves out: put in here."""
    if group and msg.startswith(_NAN_MESSAGE) and " in scan :" in msg:
        return msg.replace(" in scan :", " in scan %s:" % group, 1)
    return msg


def _fit_voxels(static, task):
    """The per-voxel fits of one task (in a worker process or the computing thread): pRF.m's
    parfor body for the voxels ``task`` = (indices (0-based, of the scan's voxels), x, y, z,
    time series rows). Returns (results, messages): per voxel None or (r2, polarAngle,
    eccentricity, std, params, r) -- only these go back from a worker (a prefit-only fit's
    modelResponse, the whole prefit, stays there)."""
    from .fit import pRFFit
    idx, xs, ys, zs, ts = task
    group = static.get("groupName", "")
    msgs = []
    out = []
    for k in range(len(idx)):
        fit = pRFFit(None, static["scan"], float(xs[k]), float(ys[k]), float(zs[k]),
                     stim=static["stim"], concatInfo=static["concatInfo"],
                     prefit=static["prefit"], fitTypeParams=static["fitTypeParams"],
                     dispIndex=float(idx[k] + 1), dispN=float(static["n"]),
                     tSeries=np.asarray(ts[k], dtype=float).reshape(-1, 1),
                     framePeriod=static["framePeriod"], junkFrames=static["junkFrames"],
                     paramsInfo=static["paramsInfo"], matlab=static["matlab"],
                     disp=lambda m: msgs.append(("disp", _name_group(m, group))),
                     warn=lambda m: msgs.append(("warn", m)))
        if fit is None:
            out.append(None)
            continue
        out.append((float(fit.r2), float(np.ravel(fit.polarAngle)[0]),
                    float(np.ravel(fit.eccentricity)[0]), float(np.ravel(fit.std)[0]),
                    np.asarray(fit.params, dtype=float).ravel(),
                    np.asarray(fit.r, dtype=float).ravel()))
    return out, msgs


_WORKER: dict = {}


def _worker_init(static_file):
    """A worker process' start: the scan's static data -- the stimulus operator's arrays and the
    prefit's model responses memory-mapped from the job's files."""
    with open(static_file, "rb") as f:
        static = pickle.load(f)
    _restore_arrays(static)
    _WORKER.clear()
    _WORKER.update(static)


def _worker_fit(task):
    return _fit_voxels(_WORKER, task)


class _NpyRef:
    """An array saved to a file for the workers (memory-mapped there, read only)."""

    def __init__(self, path):
        self.path = path


class _NpyStim:
    """The stimulus operator (models.StimOperator) saved for the workers: its arrays' files."""

    def __init__(self, paths):
        self.paths = dict(paths)


def _restore_arrays(static):
    from .models import StimOperator
    st = static["stim"]
    if isinstance(st, _NpyStim):
        static["stim"] = StimOperator.from_arrays(
            {name: np.load(path, mmap_mode="r") for name, path in st.paths.items()})
    pre = static["prefit"]
    if pre is not None and isinstance(pre.get("modelResponse"), _NpyRef):
        pre.modelResponse = np.load(pre.modelResponse.path, mmap_mode="r")


def _static_for_workers(static, folder):
    """A copy of ``static`` whose big arrays are .npy files in ``folder``: the stimulus
    operator's arrays (StimOperator.arrays: the frames, and for a double operator the frames in
    double, written once for all workers) and the prefit's model responses."""
    out = dict(static)
    paths = {}
    for name, arr in static["stim"].arrays().items():
        path = os.path.join(folder, "stim_%s.npy" % name)
        np.save(path, np.asarray(arr))           # (np.save keeps Fortran order)
        paths[name] = path
    out["stim"] = _NpyStim(paths)
    pre = static["prefit"]
    if pre is not None and "modelResponse" in pre:
        pre2 = pre.copy(deep=False)
        path = os.path.join(folder, "prefitModelResponse.npy")
        np.save(path, np.asarray(pre.modelResponse))
        pre2.modelResponse = _NpyRef(path)
        out["prefit"] = pre2
    return out


@contextlib.contextmanager
def _main_hidden():
    """While worker processes start ('spawn'), keep them from importing the parent's main
    script: an unguarded script would run again in every child (and the GUI's would load Qt
    there). multiprocessing's spawn preparation reads __main__'s __spec__ and __file__ when it
    starts a process: they are hidden meanwhile. ProcessPoolExecutor starts its processes as
    tasks are submitted, so the submissions run inside this."""
    main = sys.modules.get("__main__")
    saved = {}
    if main is not None:
        for attr in ("__spec__", "__file__"):
            if hasattr(main, attr):
                saved[attr] = getattr(main, attr)
    try:
        if main is not None:
            main.__spec__ = None
            if "__file__" in saved:
                del main.__file__
        yield
    finally:
        if main is not None:
            for k, val in saved.items():
                setattr(main, k, val)


def _spawn_executor(n, static_file):
    """A concurrent.futures ProcessPoolExecutor of ``n`` 'spawn' processes (started as tasks
    are submitted, each running :func:`_worker_init` first). A process that dies breaks it:
    every pending task then raises BrokenProcessPool."""
    return _cf.ProcessPoolExecutor(max_workers=n, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_worker_init, initargs=(static_file,))


def _end_processes(executor):
    """Terminate an executor's processes now (Cancel, an error) and wait for them to end."""
    terminate = getattr(executor, "terminate_workers", None)    # (Python 3.14)
    procs = list((getattr(executor, "_processes", None) or {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    if terminate is not None:
        try:
            terminate()
        except Exception:  # noqa: BLE001  (already shut down: the processes below are ended)
            pass
    for p in procs:
        try:
            if p.is_alive():
                p.terminate()
        except Exception:  # noqa: BLE001
            pass
    for p in procs:
        try:
            p.join(5)
            if p.is_alive():
                p.kill()
                p.join(5)
        except Exception:  # noqa: BLE001
            pass


class FitPool:
    """The per-voxel fits of one scan: ``n_workers`` 'spawn' processes (a concurrent.futures
    ProcessPoolExecutor) given the scan's static data -- the stimulus operator's arrays and the
    prefit's model responses as memory-mapped files in a temporary folder -- and used for every
    block, or -- one worker -- this thread. A context manager: leaving it ends the processes and
    removes the folder (so does a failure while it starts)."""

    def __init__(self, static, n_workers, n_tasks_hint=None):
        self.static = static
        self.n_workers = int(n_workers)
        self.executor = None
        self.folder = None
        if self.n_workers > 1 and (n_tasks_hint is None or n_tasks_hint > 1):
            n = self.n_workers if n_tasks_hint is None else min(self.n_workers, n_tasks_hint)
            try:
                self.folder = tempfile.mkdtemp(prefix="mrpy_prf_")
                static_file = os.path.join(self.folder, "static.pkl")
                with open(static_file, "wb") as f:
                    pickle.dump(_static_for_workers(static, self.folder), f,
                                protocol=pickle.HIGHEST_PROTOCOL)
                self.executor = _spawn_executor(n, static_file)
            except BaseException:
                self.close(terminate=True)
                raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close(terminate=exc[0] is not None)
        return False

    def close(self, terminate=False):
        """End the processes -- at once with ``terminate``, else after their tasks -- and remove
        the temporary folder."""
        executor, self.executor = self.executor, None
        try:
            if executor is not None:
                if terminate:
                    _end_processes(executor)
                else:
                    executor.shutdown(wait=True)
        finally:
            if self.folder is not None:
                shutil.rmtree(self.folder, ignore_errors=True)
                self.folder = None

    def run(self, tasks, *, cancelled, on_done=None):
        """The results of ``tasks`` (:func:`_fit_voxels`' tasks) in their order. ``cancelled()``
        is polled while waiting (a Cancel terminates the processes and raises
        :class:`~mrpytools.core.jobs.Cancelled`); ``on_done(k, result)`` as task k ends. A
        worker's error is raised here; a worker that died raises RuntimeError
        (:data:`BROKEN_POOL_MESSAGE`). Either way the processes are terminated."""
        if self.executor is None:
            results = []
            for k, task in enumerate(tasks):
                check_cancelled(cancelled)
                res = _fit_voxels(self.static, task)
                results.append(res)
                if on_done is not None:
                    on_done(k, res)
            return results
        results = [None] * len(tasks)
        try:
            with _main_hidden():
                futures = [self.executor.submit(_worker_fit, task) for task in tasks]
            index = {f: k for k, f in enumerate(futures)}
            pending = set(futures)
            while pending:
                if cancelled():
                    raise Cancelled()
                done, pending = _cf.wait(pending, timeout=0.1, return_when=_cf.FIRST_COMPLETED)
                for f in sorted(done, key=index.get):
                    k = index[f]
                    results[k] = f.result()
                    if on_done is not None:
                        on_done(k, results[k])
        except _cf.process.BrokenProcessPool as e:
            self.close(terminate=True)
            raise RuntimeError(BROKEN_POOL_MESSAGE) from e
        except BaseException:
            self.close(terminate=True)
            raise
        return results


def fit_pool(static, tasks, n_workers, *, cancelled, on_done=None):
    """:class:`FitPool` for one list of tasks (the processes end when it returns)."""
    with FitPool(static, n_workers, len(tasks)) as pool:
        return pool.run(tasks, cancelled=cancelled, on_done=on_done)


class _ScanMessages:
    """What compute says for one scan (the job's Messages): pRFFit's scan-length warning, which
    every voxel's call gives -- the workers' too --, once per text."""

    def __init__(self, messages):
        from .fit import SCAN_LENGTH_WARNING
        self._messages = messages
        self._prefix = SCAN_LENGTH_WARNING
        self._said = set()

    def disp(self, msg):
        self._messages.disp(msg)

    def warn(self, msg):
        if msg.startswith(self._prefix):
            if msg in self._said:
                return
            self._said.add(msg)
        self._messages.warn(msg)


def _canonical(job, sj, state, x, y, z, raw_params, ts_of, static, messages):
    """The canonical model after a block (pRF.m:264-289, MATLAB's ``global canonIdx`` in
    ``state['canonIdx']``): pRFFit's getModelResponse on voxel canonIdx; when that fails, the
    next voxels until one gives a fit. Returns the canonical (MatStruct) or None."""
    from .fit import pRFFit
    n = x.size
    say = messages.disp

    def model(idx, guarded=True):
        """pRFFit's getModelResponse on voxel idx; a fit that raises counts as none (MATLAB's
        try/catch; MATLAB's while loop has none: ``matlab`` lets its error through)."""
        try:
            return _model(idx)
        except Exception as e:  # noqa: BLE001
            if job.matlab and not guarded:
                raise
            messages.disp("(pRF) canonical model of voxel [%i %i %i] failed: %s"
                          % (x[idx], y[idx], z[idx], e))
            return None

    def _model(idx):
        p = raw_params[:, 0] if job.matlab else raw_params[:, idx]
        return pRFFit(None, sj.scan, float(x[idx]), float(y[idx]), float(z[idx]),
                      params=p.reshape(1, -1), stim=static["stim"],
                      concatInfo=static["concatInfo"], prefit=static["prefit"],
                      fitTypeParams=static["fitTypeParams"], dispIndex=float(n),
                      dispN=float(n), framePeriod=sj.frame_period, junkFrames=sj.junk_frames,
                      paramsInfo=static["paramsInfo"], getModelResponse=1,
                      tSeries=ts_of(idx), matlab=job.matlab, disp=messages.disp,
                      warn=messages.warn)

    if state.get("canonIdx") is None:
        state["canonIdx"] = 1
    ci = state["canonIdx"]
    fit = None
    if ci <= n:
        say("\n(pRF) Attempting to obtain canonical from voxel [%i %i %i]."
            % (x[ci - 1], y[ci - 1], z[ci - 1]))
        fit = model(ci - 1)
        if fit is not None:
            say("\n(pRF) Using valid voxel: [%i %i %i].\n" % (x[ci - 1], y[ci - 1], z[ci - 1]))
            return fit.canonical
        say("\n(pRF) Current voxel invalid [%i %i %i], attempting to find valid voxel...\n"
            % (x[ci - 1], y[ci - 1], z[ci - 1]))
    elif job.matlab:
        raise IndexError("Index exceeds the number of array elements (canonIdx %i of %i voxels)"
                         % (ci, n))
    else:
        state["canonIdx"] = ci = 1
        fit = model(0)
        if fit is not None:
            return fit.canonical
    while state["canonIdx"] < n:
        idx = state["canonIdx"] - 1
        fit = model(idx, guarded=False)
        state["canonIdx"] += 1
        if fit is not None:
            k = min(state["canonIdx"], n) - 1
            say("\n(pRF) Valid voxel found: [%i %i %i]! Using for the rest of the analysis...\n"
                % (x[k], y[k], z[k]))
            if not job.matlab:
                state["canonIdx"] = idx + 1            # (the voxel found, not the next one)
            return fit.canonical
    if job.matlab:
        raise RuntimeError("(pRF) no voxel gives a canonical model (MATLAB: fit.canonical of "
                           "an empty fit)")
    messages.warn("(pRF) No voxel of scan %i gives a canonical model: canonicalModel left "
                  "empty" % sj.scan)
    return None


def _stim_cell(stim) -> list:
    """The stim cell (a list of stim structs) of what pRFFit returned as ``fit.stim``: the
    structs themselves, or a StimOperator's."""
    from .models import StimOperator
    if isinstance(stim, StimOperator):
        return list(stim.stim)
    return list(stim) if isinstance(stim, (list, tuple)) else list(mlab.as_cell_items(stim))


def _clear_fit_caches():
    """models.clear_caches() -- the fitting core's caches, if it keeps any -- when a job ends."""
    from . import models
    clear = getattr(models, "clear_caches", None)
    if clear is not None:
        clear()


def compute_prf(job, progress, cancelled):
    """pRF's compute stage: per scan the stimulus operator (models.prepare_stim, once: in double
    for 'levenberg-marquardt', fit.fit_in_double), pRFFit's first call (returnPrefit; Cancel is
    polled while the prefit computes), the voxels in blocks of :data:`BLOCK_SIZE` -- in
    loadROITSeries' order, their time series read from the file -- fitted by pRFFit in a
    :class:`FitPool`, the canonical model after each block. Every pRFFit call gets the
    paramsInfo prepare made (no dialog) and dispFit off. Never touches ``mlr``, a view or Qt.
    Returns a :class:`PRFResult`."""
    from . import models as M
    from .fit import fit_in_double, pRFFit
    msgs = job.messages
    fit_params = _compute_fit_params(job.params)
    result = PRFResult(job)
    state: dict = {"canonIdx": None}             # clear global canonIdx
    total = sum(sj.x.size for sj in job.scans)
    done_before = 0
    double = bool(fit_in_double(fit_params, matlab=job.matlab))
    try:
        for sj in job.scans:
            check_cancelled(cancelled)
            t_scan = time.time()
            say = _ScanMessages(msgs)
            op = M.prepare_stim(sj.stim, double=double)

            def prefit_progress(fraction=None, text=None):
                check_cancelled(cancelled)             # (Cancel during the prefit)
                progress(None, "(pRFFit) Computing prefit model responses")

            # pRF.m's first call passes no concatInfo: pRFFit makes its own, as prepare did
            # (concatInfoIsOwn: isConcat kept -- false for a scan that is no concatenation)
            first = pRFFit(None, sj.scan, [], [], [], stim=op, concatInfo=sj.concat_info,
                           concatInfoIsOwn=True, fitTypeParams=fit_params, returnPrefit=True,
                           framePeriod=sj.frame_period, junkFrames=sj.junk_frames,
                           paramsInfo=sj.params_info, matlab=job.matlab, disp=say.disp,
                           warn=say.warn, progress=prefit_progress)
            if first is None:
                result.aborted = True
                return result
            x, y, z = sj.x.copy(), sj.y.copy(), sj.z.copy()
            n = x.size
            d = MatStruct()
            d.ver = float(PRF_VERSION)
            d.linearCoords = np.zeros((1, 0))
            d.params = None
            d.stim = _stim_cell(first.stim)
            d.stimX = first.stimX
            d.stimY = first.stimY
            d.stimT = first.stimT
            concat_info = first.concatInfo
            d.concatInfo = concat_info
            prefit = first.prefit
            params_info = first.paramsInfo
            d.paramsInfo = params_info
            n_params = int(_num(first.nParams))
            n_runs = int(_num(concat_info.n))
            raw_params = np.full((n_params, n), np.nan)
            r = np.full((n, n_runs), np.nan)
            vals = {name: np.full(n, np.nan) for name in OVERLAY_NAMES}
            fit = fit_params
            algorithm = "prefit-only" if bool(_num(_get(fit, "prefitOnly"), 0)) else \
                str(_get(fit, "algorithm", ""))
            msgs.disp(_header())
            msgs.disp("(pRF) Scan %s:%i (restrict %s) running on %i processor(s)"
                      % (job.group_name, sj.scan, job.params.restrict, job.n_workers))
            msgs.disp("(pRF) Computing %s fits using %s for %i voxels"
                      % (_get(fit, "rfType", ""), algorithm, n))
            msgs.disp(_header())
            static = {"scan": sj.scan, "groupName": job.group_name, "stim": op,
                      "concatInfo": concat_info, "prefit": prefit, "fitTypeParams": fit_params,
                      "n": n, "framePeriod": sj.frame_period, "junkFrames": sj.junk_frames,
                      "paramsInfo": params_info, "matlab": job.matlab}
            lin_all = []
            t0 = time.time()
            n_tasks = -(-min(n, BLOCK_SIZE) // CHUNK_VOXELS)
            check_cancelled(cancelled)                # (before the processes start)
            pool = FitPool(static, job.n_workers, n_tasks)
            try:
                canonical = _fit_blocks(job, sj, pool, static, x, y, z, n, n_params, n_runs,
                                        raw_params, r, vals, lin_all, state, say, progress,
                                        cancelled, done_before, total, t0)
            except BaseException:
                pool.close(terminate=True)
                raise
            pool.close()
            d.linearCoords = np.hstack(lin_all).reshape(1, -1) if lin_all else np.zeros((1, 0))
            d.params = raw_params
            d.r = r
            d.canonicalModel = canonical
            result.scans[sj.scan] = {"x": x, "y": y, "z": z, "vals": vals, "d": d,
                                     "dims": sj.scan_dims}
            msgs.disp("(pRF) Fitting for %s:%i took in total: %s"
                      % (job.group_name, sj.scan, elapsed_text(time.time() - t_scan)))
            done_before += n
    finally:
        _clear_fit_caches()
    return result


def _fit_blocks(job, sj, pool, static, x, y, z, n, n_params, n_runs, raw_params, r, vals,
                lin_all, state, msgs, progress, cancelled, done_before, total, t0):
    """pRF.m's block loop for one scan (fills raw_params, r, vals, lin_all; x, y, z reordered
    in place as loadROITSeries returns each block). Returns the last block's canonical model."""
    canonical = None
    for block_start in range(0, n, BLOCK_SIZE):
        check_cancelled(cancelled)
        block_end = min(block_start + BLOCK_SIZE, n)
        order = loadroitseries_order(x[block_start:block_end], y[block_start:block_end],
                                     z[block_start:block_end])
        x[block_start:block_end] = x[block_start:block_end][order]
        y[block_start:block_end] = y[block_start:block_end][order]
        z[block_start:block_end] = z[block_start:block_end][order]
        bx, by, bz = x[block_start:block_end], y[block_start:block_end], \
            z[block_start:block_end]
        ts = read_voxels(sj.tseries_path, bx, by, bz)
        nan_vox = np.isnan(ts).any(axis=1)
        if nan_vox.any():
            msgs.disp("(loadROITSeries) %s %s:%i has %i/%i (%0.2f%%) voxels with NaNs in "
                      "timeseries" % ("ROI", job.group_name, sj.scan, int(nan_vox.sum()),
                                      ts.shape[0], 100 * nan_vox.sum() / ts.shape[0]))
        dims = sj.scan_dims
        lin_all.append(_mr_sub2ind(dims, bx, by, bz))
        if block_start != 0:
            el = time.time() - t0
            msgs.disp(_header("(pRF) %0.1f%% done in %s (Estimated time remaining: %s)" % (
                100 * (block_start + 1) / n, elapsed_text(el),
                elapsed_text(el * n / (block_start + 1) - el))))
        idx = np.arange(block_start, block_end)
        tasks = []
        for c in range(0, idx.size, CHUNK_VOXELS):
            sel = slice(c, min(c + CHUNK_VOXELS, idx.size))
            tasks.append((idx[sel], bx[sel], by[sel], bz[sel], ts[sel]))
        done_count = [0]

        def on_done(k, res, tasks=tasks, done_count=done_count, base=done_before + block_start):
            done_count[0] += len(tasks[k][0])
            progress((base + done_count[0]) / max(total, 1),
                     "(pRF) Fitting scan %i: %i of %i voxels"
                     % (sj.scan, block_start + done_count[0], n))

        results = pool.run(tasks, cancelled=cancelled, on_done=on_done)
        for task, (res, task_msgs) in zip(tasks, results):
            for kind, m in task_msgs:
                (msgs.warn if kind == "warn" else msgs.disp)(m)
            for i, one in zip(task[0], res):
                if one is None:
                    continue
                vals["r2"][i], vals["polarAngle"][i], vals["eccentricity"][i], \
                    vals["rfHalfWidth"][i], p, rr = one
                raw_params[:, i] = p[:n_params]
                r[i, :] = rr[:n_runs]
        msgs.disp(_header())
        msgs.disp("(pRF) Fitting %i voxels took %s." % (n, elapsed_text(time.time() - t0)))
        msgs.disp(_header())
        block_ts = {int(i): ts[k] for k, i in enumerate(idx)}

        def ts_of(i, block_ts=block_ts, path=sj.tseries_path):
            if i in block_ts:
                return np.asarray(block_ts[i], dtype=float).reshape(-1, 1)
            return read_voxels(path, x[i:i + 1], y[i:i + 1], z[i:i + 1]).reshape(-1, 1)

        canonical = _canonical(job, sj, state, x, y, z, raw_params, ts_of, static, msgs)
    return canonical


def prf_overlays(group_name, n_scans, date):
    """pRF.m's four overlay structs (r2, polarAngle, eccentricity, rfHalfWidth) before data:
    their names, ranges, clips, colormaps (hot(312)'s last 256 rows, hsv, copper, pink),
    colormapTypes, interrogator pRFPlot and merge function pRFMergeParams."""
    r2 = MatStruct()
    r2.name = "r2"
    r2.groupName = group_name
    r2.function = "pRF"
    r2.reconcileFunction = "defaultReconcileParams"
    r2.data = to_cell([None] * n_scans)
    r2.date = date
    r2.params = to_cell([None] * n_scans)
    r2.range = np.array([[0.0, 1.0]])
    r2.clip = np.array([[0.0, 1.0]])
    r2.colormap = mlab.hot(312)[-256:, :]
    r2.alpha = 1.0
    r2.colormapType = "setRangeToMax"
    r2.interrogator = "pRFPlot"
    r2.mergeFunction = "pRFMergeParams"
    pa = r2.copy(deep=False)
    pa.name = "polarAngle"
    pa.range = np.array([[-np.pi, np.pi]])
    pa.clip = np.array([[-np.pi, np.pi]])
    pa.colormapType = "normal"
    pa.colormap = mlab.hsv(256)
    ecc = r2.copy(deep=False)
    ecc.name = "eccentricity"
    ecc.range = np.array([[0.0, 15.0]])
    ecc.clip = np.array([[0.0, np.inf]])
    ecc.colormapType = "normal"
    ecc.colormap = mlab.copper(256)
    hw = r2.copy(deep=False)
    hw.name = "rfHalfWidth"
    hw.range = np.array([[0.0, 15.0]])
    hw.clip = np.array([[0.0, np.inf]])
    hw.colormapType = "normal"
    hw.colormap = mlab.pink(256)
    return [r2, pa, ecc, hw]


def install_prf(v, result):
    """pRF's install stage (GUI thread): the view on the job's group, the analysis struct and its
    overlays (viewSet newAnalysis), saveAnalysis -- Merge for a continued analysis, without
    touching the overwritePolicy preference --, the redraw. Returns MATLAB's ``d`` (None when
    MATLAB's pRF returned before installing)."""
    from ...io.matfile import MatStructArray
    job = result.job
    if result.aborted:
        return None
    params = job.params
    group_num = int(view_get(v, "groupNum", job.group_name))
    if group_num != int(view_get(v, "curGroup")):
        view_set(v, "curGroup", group_num)
    overlays = prf_overlays(job.group_name, job.n_scans, job.date)
    max_scan = max([job.n_scans] + list(result.scans))
    dcell = [None] * max(result.scans) if result.scans else []
    for o in overlays:
        o.data = to_cell([None] * max_scan)
        o.params = to_cell([None] * max_scan)
    for scan, sres in result.scans.items():
        dims = sres["dims"]
        xi = sres["x"].astype(int) - 1
        yi = sres["y"].astype(int) - 1
        zi = sres["z"].astype(int) - 1
        this = MatStruct()
        this.scanNum = float(scan)
        for o, name in zip(overlays, OVERLAY_NAMES):
            data = np.full(dims, np.nan)
            data[xi, yi, zi] = sres["vals"][name]
            cell = o.data.copy()
            cell[0, scan - 1] = data
            o.data = cell
            pc = o.params.copy()
            pc[0, scan - 1] = this
            o.params = pc
        dcell[scan - 1] = sres["d"]
    a = MatStruct()
    a.name = params.saveName
    a.type = "pRFAnal"
    a.groupName = job.group_name
    a.function = "pRF"
    a.reconcileFunction = "defaultReconcileParams"
    a.mergeFunction = "pRFMergeParams"
    a.guiFunction = "pRFGUI"
    a.params = params
    a.overlays = MatStructArray(overlays, overlays[0].fieldnames)
    a.curOverlay = 1.0
    a.date = job.date
    a.d = to_cell(dcell)
    view_set(v, "newAnalysis", a)
    if job.save:
        from ...edit.filesave import save_analysis
        merge = bool(_num(_get(params, "mergeAnalysis"), 0))
        save_analysis(v, a.name, method="Merge" if merge else None)
    if view_get(v, "fignum") is not None:
        mlr.refresh_display(view_get(v, "viewNum"))
    out = []
    for i, dd in enumerate(dcell):
        if dd is not None and not job.matlab:
            dd = dd.copy(deep=False)
            dd.r2 = overlays[0].data[0, i]
        out.append(dd)
    if len(out) == 1:
        return out[0]
    return to_cell(out)


def pRF(v, params=None, justGetParams=0, defaultParams=0, scanList=None, groupNum=None, *,
        save=True, progress=None, runner=None, n_workers=None, matlab=False):
    """``[v d] = pRF(v, params, 'justGetParams=..', 'defaultParams=..', 'scanList=..',
    'groupNum=..')``: returns MATLAB's ``d`` (the view is changed in place) -- the params with
    justGetParams --, or None when cancelled, refused or nothing was computed. Without params
    pRFGUI asks (analysis/prf/gui.py). Then prepare / compute / install in this thread, or with a
    job ``runner`` (the GUI's) compute in the background: the started job is returned at once.
    In a window opened read-only (``--read-only``) the analysis, which saves into the session,
    is refused before any dialog (:data:`READ_ONLY_MESSAGE` in the status bar); justGetParams
    and ``save=False`` write nothing and run. ``n_workers``: processes for the fits (default
    :func:`default_workers`); ``progress``: the old ``progress(text, fraction)`` callback
    (mlr.progress by default)."""
    from ...core.jobs import old_style_progress
    from ..reconcile import default_reconcile_params
    from .gui import pRFGUI
    if save and not justGetParams and _refuse_read_only(v):
        return None
    if params is None:
        if groupNum is None:
            groupNum = view_get(v, "curGroup")
        params = pRFGUI(v=v, groupNum=groupNum, defaultParams=defaultParams, scanList=scanList)
    if justGetParams:
        return params
    if params is None or is_empty(params):
        return None
    params = default_reconcile_params(None, params)[0]
    if params is None or is_empty(params):
        return None
    params = check_prf_params(params)
    job = prepare_prf(v, params, save=save, n_workers=n_workers, matlab=matlab)
    if job is None:
        return None
    return run_task(Task("pRF", v, job, compute_prf, install_prf), runner,
                    old_style_progress(progress))


#: snake_case name of :func:`pRF`
prf = pRF
