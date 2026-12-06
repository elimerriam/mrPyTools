"""The canonical-HRF GLM (``Analysis/EventRelated/eventRelatedGlm.m``).

Where :mod:`mrpytools.analysis.eventrelated` estimates a free-form response per condition by
deconvolution, this fits a *fixed* haemodynamic response shape -- by default the difference of
two gamma functions (``hrfDiffGamma.m``) -- so each condition costs one parameter (two with the
derivative) instead of one per time point. Ports ``hrfDiffGamma.m``, ``makeglm.m``,
``getGlmContrast.m``, ``eventRelatedGlm.m`` and ``eventRelatedGlmGUI.m``.

With ``params.contrast`` set, the design is rotated so that the contrasts of interest are
estimated with the variance explained by everything else projected out, and one beta-weight
overlay is added per contrast.

After its dialog the driver runs in three stages (core/jobs.py, notes/05 "An analysis runs in
three stages"), like eventrelated.py's: :func:`prepare_event_related_glm`,
:func:`compute_event_related_glm` (in a worker thread when the GUI runs it) and
:func:`install_event_related_glm`.

The model detrended like the data (FIX by default, the user's decision of 2026-12-06;
docs/differences.md "The model detrended like the data"): makeglm puts the columns through the
concatenation's high-pass filter but not through the linear detrend concatTSeries applied to the
data before it; :func:`make_glm` does both, in the data's order (``fix_detrend``; for an old
concatInfo without a filterType the params of the concatenation's .mat file say whether it
detrended: eventrelated.py ``scan_filter_type``), and ``event_related_glm(..., matlab=True)``
computes MATLAB's model (and takes getStimvol's MATLAB behaviour). The analysis' params record
which (``params.mrpytoolsStatistics`` 'corrected' or 'matlab' with
``mrpytoolsStatisticsVersion``, eventrelated.py STATISTICS_FIELD), read by GLM_v2's View/Modify
Params & Recompute.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.jobs import Job, Task, check_cancelled, job_group_num, old_style_progress, \
    run_task, slice_blocks
from ..core.mlr import mlr
from ..core.mlrutil import datestr_now, hot
from ..core.view import to_cell, view_get, view_set
from ..io.matfile import MatStruct, is_empty
from .eventrelated import (SCAN_LIST_TITLE, _scan_param, _set_cell, concat_detrended,
                           detrend_columns, get_num_slices_at_a_time, get_r2, load_scan,
                           load_scan_block, record_statistics, scan_filter_type)

__all__ = ["hrf_diff_gamma", "hrf_diff_gamma_params", "make_glm", "get_glm_contrast",
           "event_related_glm", "prepare_event_related_glm", "compute_event_related_glm",
           "install_event_related_glm", "GlmJob", "GlmScan", "GlmResult", "GlmScanResult",
           "event_related_glm_gui", "gampdf", "null_space"]


# ------------------------------------------------------------------------- hrfDiffGamma.m
def gampdf(x, a, b=1.0):
    """``gampdf(x,a,b)``: the gamma density, without needing scipy.

    ``x**(a-1) * exp(-x/b) / (b**a * gamma(a))``, and 0 for x < 0 (MATLAB gives 0 at x == 0 for
    a > 1, which this reproduces).
    """
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    ok = x > 0
    out[ok] = np.exp((a - 1) * np.log(x[ok]) - x[ok] / b - a * np.log(b) - math.lgamma(a))
    if a < 1:                                   # density is infinite at 0
        out[x == 0] = np.inf
    elif a == 1:
        out[x == 0] = 1.0 / b
    return out


def hrf_diff_gamma_params():
    """``hrfDiffGamma('params')``: the paramsInfo list for the HRF model's own dialog."""
    return [["description", "hrfDiffGamma", "comment describing the hdr model"],
            ["x", 6, "hrf = gampdf(...,x,1)-gampdf(...,y,1)/z"],
            ["y", 16, "hrf = gampdf(...,x,1)-gampdf(...,y,1)/z"],
            ["z", 6, "hrf = gampdf(...,x,1)-gampdf(...,y,1)/z"],
            ["stimDur", 0.01, "duration of stimulation/event (seconds, min=0.01s). a boxcar "
             "function that is convolved with hrf"],
            ["incDeriv", 0, "type=checkbox", "include derivative of the hrf in the model?"]]


def hrf_diff_gamma(tr, params):
    """``hrf = hrfDiffGamma(tr, params)``: the canonical response sampled at the frame period.

    Difference of two gamma densities, convolved with a boxcar of ``stimDur``, sampled at
    ``tr/2 : tr : max(t)``, mean removed and normalised to unit norm. With ``incDeriv`` a second
    column holds its derivative, orthogonalised against the first. Returns ``(n, 1)`` or
    ``(n, 2)``.
    """
    p = params
    x, y, z = (float(np.ravel(p[k])[0]) for k in ("x", "y", "z"))
    stim_dur = float(np.ravel(p.stimDur)[0]) if "stimDur" in p else 0.01
    tmax = float(np.ravel(p.tmax)[0]) if "tmax" in p and not is_empty(p.get("tmax")) \
        else max(y * 3, 20)
    shift = float(np.ravel(p.shift)[0]) if "shift" in p and not is_empty(p.get("shift")) else 0.0
    dt = 0.01

    t = np.arange(0.0, tmax + dt / 2, dt)
    hrf = gampdf(t, x, 1.0) - gampdf(t, y, 1.0) / z
    hrf = np.convolve(hrf, np.ones(max(1, int(np.ceil(stim_dur / dt)))))
    if shift < 0:
        hrf = np.concatenate([np.zeros(int(np.ceil(-shift / dt))), hrf])
    elif shift > 0:
        hrf = hrf[int(np.ceil(shift / dt)) - 1:]

    t = np.arange(hrf.size) * dt
    sample = _colon(tr / 2.0, tr, t[-1])
    h = np.interp(sample, t, hrf)
    h = h - h.mean()
    h = h / np.linalg.norm(h)

    if not is_empty(p.get("incDeriv")) and float(np.ravel(p.incDeriv)[0]):
        hrfd = np.append(np.diff(hrf), 0.0)
        hd = np.interp(sample, t, hrfd)
        hd = hd - hd.mean()
        hd = hd - h * (float(hd @ h) / float(h @ h))     # MATLAB's hd_intp/h_intp (mrdivide)
        hd = hd / np.linalg.norm(hd)
        return np.stack([h, hd], axis=1)
    return h.reshape(-1, 1)


def _colon(first, step, last):
    """MATLAB ``first:step:last`` (never overshoots ``last``)."""
    n = int(np.floor((last - first) / step + 1e-12)) + 1
    return first + step * np.arange(max(n, 0))


# ------------------------------------------------------------------------------ makeglm.m
def make_glm(d, hrf=None, *, fix_detrend=True, filter_type=None):
    """``d = makeglm(d,hrf)``: convolve each condition's stimulus train with the HRF.

    One design column per condition per HRF component. Columns are mean-removed and then put
    through the concatenation's hipass filter (makescm does it the other way round, and only on
    request -- makeglm always filters when a concatInfo is present). Sets ``nhdr`` (conditions),
    ``hdrlen`` (HRF components), ``scm``, ``volumes`` and ``simulatedhrf``.

    ``fix_detrend`` (the default; docs/differences.md "The model detrended like the data"): when
    the concatenation detrended its runs (eventrelated.py :func:`concat_detrended`, with
    ``filter_type``: the concatenation's filterType when concatInfo holds none, eventrelated.py
    ``scan_filter_type``), each run's downsampled columns get that detrend (eventRelatedDetrend,
    the slope only) before the filter, as the data did, and their mean is removed again after it
    (the slope removal moves it; the data's mean is removed by the percent-signal conversion of
    getr2 / getGlmContrast). ``fix_detrend=False``: MATLAB's makeglm (makeglm.m:52-59). makeglm
    applies no mean-vector projection (MATLAB's), so a projection's own detrend is not applied
    either.
    """
    if hrf is None:
        hrf = d.hrf
    hrf = np.atleast_2d(np.asarray(hrf, dtype=float))
    if hrf.shape[0] == 1 and hrf.shape[1] > 1:
        hrf = hrf.T
    hrf = hrf - hrf[0:1, :]                              # make sure hrf starts from zero

    ss = int(np.ravel(d.supersampling)[0]) if "supersampling" in d else 1
    concat = d.get("concatInfo") if "concatInfo" in d else None
    n_vol = int(np.ravel(d.dim)[3])
    if is_empty(concat):
        run_transition = np.array([[1, n_vol]], dtype=float)
        hipass = None
    else:
        run_transition = np.atleast_2d(np.asarray(concat.runTransition, dtype=float))
        hipass = concat.get("hipassfilter")
    detrend = bool(fix_detrend) and concat_detrended(concat, filter_type)

    from .eventrelated import _as_stimvol_list, _cell_item
    stimvol = _as_stimvol_list(d.stimvol)
    runs = []
    for runnum in range(run_transition.shape[0]):
        first, last = float(run_transition[runnum, 0]), float(run_transition[runnum, 1])
        run_len = int((last - first + 1) * ss)
        cols = []
        for vols in stimvol:
            stimarray = np.zeros(run_len)
            v = np.asarray(vols, dtype=float).ravel()
            v = v[(v >= first * ss) & (v <= last * ss)]
            stimarray[(v - first * ss).astype(int)] = 1.0 / ss
            m = np.stack([np.convolve(stimarray, hrf[:, k])[:run_len]
                          for k in range(hrf.shape[1])], axis=1)
            m = m - m.mean(axis=0, keepdims=True)
            m = _downsample(m, ss)
            if detrend:                             # concatTSeries' detrend, before its filter
                m = detrend_columns(m)
            filt = _cell_item(hipass, runnum)
            if not is_empty(filt):
                f = np.asarray(filt, dtype=float).ravel()
                m = np.real(np.fft.ifft(np.fft.fft(m, axis=0) * f[:, None], axis=0))
            if detrend:
                m = m - m.mean(axis=0, keepdims=True)
            cols.append(m)
        runs.append(np.hstack(cols))
    d.nhdr = float(len(stimvol))
    d.scm = np.vstack(runs)
    d.hdrlen = float(hrf.shape[1])
    d.volumes = np.arange(1, n_vol + 1, dtype=float)
    d.simulatedhrf = _downsample(hrf, ss)
    return d


def _downsample(s, factor):
    """makeglm's downsample: block sums, so the original and the result have equal integrals.

    No shortcut for ``factor == 1``: MATLAB still runs the cumsum/diff round trip there, and
    ``fl(fl(a+b)-a) != b``, so skipping it would cost bit-exactness against the reference.
    """
    factor = int(factor)
    a = np.cumsum(np.asarray(s, dtype=float), axis=0)
    picked = a[factor - 1::factor, :]
    return np.diff(np.vstack([np.zeros((1, picked.shape[1])), picked]), axis=0)


# ------------------------------------------------------------------------ getGlmContrast.m
def null_space(a):
    """``null(A)``: an orthonormal basis of the null space, with MATLAB's rank tolerance."""
    a = np.asarray(a, dtype=float)
    _, s, vh = np.linalg.svd(a)
    tol = max(a.shape) * np.finfo(float).eps * (s[0] if s.size else 0.0)
    rank = int((s > tol).sum())
    return vh[rank:].T.conj()


def get_glm_contrast(d, contrasts, max_bytes: int = 400_000_000, *, disp=None):
    """``d = getGlmContrast(d, contrasts)``: betas for each contrast, other effects projected out.

    The design is split into the contrasts of interest (``scm*contrasts'``) and everything else
    (``scm*null(cmat)``); the latter is regressed out of both the data and the contrast columns
    before fitting, so each contrast's beta is uncontaminated by the rest of the model.
    ``disp`` replaces ``mlr.disp`` for its message (an analysis' compute stage passes its own,
    core/jobs.py).
    """
    contrasts = np.atleast_2d(np.asarray(contrasts, dtype=float))
    scm = np.asarray(d.scm, dtype=float)
    n_ev = scm.shape[1]
    cmat = np.zeros((n_ev, n_ev))
    cmat[:contrasts.shape[0], :] = contrasts

    scm2 = scm @ contrasts.T
    nullmat = null_space(cmat)
    scm1 = None if nullmat.size == 0 else scm @ nullmat
    if scm1 is not None:
        scm2 = scm2 - scm1 @ (np.linalg.pinv(scm1) @ scm2)

    hdrlen = int(np.ravel(d.hdrlen)[0])
    d.nhdr = float(scm2.shape[1] / hdrlen)
    n_hdr = int(d.nhdr)

    precalc1 = None if scm1 is None else _normal_equations(scm1, "getGlmContrast", disp)
    precalc2 = _normal_equations(scm2, "getGlmContrast", disp)
    diag_inv = np.diag(np.linalg.pinv(scm2.T @ scm2)).copy()

    data = np.asarray(d.data)
    nx, ny, nz = (int(x) for x in data.shape[:3])
    volumes = np.asarray(d.volumes, dtype=int) - 1 if "volumes" in d else np.arange(data.shape[3])
    n_vol, n_cols2 = scm2.shape
    # Deviation (docs/differences.md, "Fixed on purpose"): getGlmContrast.m:115 takes the residual
    # degrees of freedom as n - size(scm2,2), but the null-space columns (scm1) were fitted too,
    # so its S2 -- and every contrast standard error -- comes out too small by
    # sqrt((n-nEV)/(n-nC)) (0.9991 for the 7T concatenation, ~0.96 for one short run).
    n_cols1 = 0 if scm1 is None else scm1.shape[1]
    dof = n_vol - n_cols2 - n_cols1
    n_vox = nx * ny * nz
    ehdr = np.empty((n_cols2, n_vox))
    ehdrste = np.empty((n_cols2, n_vox))
    r2 = np.empty(n_vox)
    chunk = max(1, int(max_bytes // (8 * n_vol * 3)))
    flat = data.reshape(n_vox, data.shape[3])
    with np.errstate(invalid="ignore", divide="ignore"):
        for start in range(0, n_vox, chunk):
            stop = min(n_vox, start + chunk)
            x = np.array(flat[start:stop][:, volumes].T, dtype=float, order="C")
            colmeans = x.mean(axis=0)
            x -= colmeans
            x *= 100.0
            x /= colmeans
            sst = np.einsum("ij,ij->j", x, x)
            resid1 = x if scm1 is None else x - scm1 @ (precalc1 @ x)
            e = precalc2 @ resid1
            resid = resid1 - scm2 @ e
            ssr = np.einsum("ij,ij->j", resid, resid)
            s2 = ssr / dof
            ehdr[:, start:stop] = e
            ehdrste[:, start:stop] = np.sqrt(diag_inv[:, None] * s2[None, :])
            r2[start:stop] = 1.0 - ssr / sst

    d.ehdr = np.moveaxis(ehdr.reshape(n_hdr, hdrlen, n_vox), 2, 0).reshape(nx, ny, nz, n_hdr, hdrlen)
    d.ehdrste = np.moveaxis(ehdrste.reshape(n_hdr, hdrlen, n_vox), 2, 0).reshape(nx, ny, nz, n_hdr, hdrlen)
    d.r2 = r2.reshape(nx, ny, nz)
    return d


def _normal_equations(m, who, disp=None):
    """``(m'*m)^-1 * m'``, falling back to pinv when the inverse comes out all NaN (as MATLAB does)."""
    try:
        out = np.linalg.inv(m.T @ m) @ m.T
    except np.linalg.LinAlgError:
        out = np.full((m.shape[1], m.shape[0]), np.nan)
    if np.isnan(out).all():
        (disp or mlr.disp)(f"({who}) Using pseudo inverse to invert convolution matrix")
        out = np.linalg.pinv(m)
    return out


# ----------------------------------------------------------------------- eventRelatedGlm.m
def _stim_var(sp):
    """What to hand getStimvol for a scan.

    MATLAB's eventRelatedGlm passes the whole scanParams struct, whose varname/taskNum/
    segmentBegin/segmentEnd sit at the top level. The port shares eventRelated's scan-params
    builder, which collects them in ``stimvolVarInfo`` (what checkEventRelatedParams does), so
    hand that over when it is there -- the two carry the same fields.
    """
    return sp.stimvolVarInfo if "stimvolVarInfo" in sp and not is_empty(sp.stimvolVarInfo) else sp


def _parse_contrast(params, v, scan, stimvol=None, group=None, matlab=False):
    """params.contrast: 'None' -> None, 'All' -> the identity, otherwise a numeric matrix. 'All'
    counts the conditions of ``scan`` in ``group`` (None: the view's current group); ``matlab``:
    getStimvol's MATLAB behaviour for that count."""
    c = params.get("contrast") if "contrast" in params else None
    if is_empty(c):
        return None
    if isinstance(c, str):
        if c.lower() == "none":
            return None
        if c.lower() == "all":
            if stimvol is None:
                from .stimvol import get_stimvol
                mlr.disp(f"Getting number of conditions from scan {scan}")
                stimvol = get_stimvol(load_scan(v, scan, group, 0),
                                      _stim_var(_scan_param(params, scan)),
                                      matlab=True if matlab else None).stimvol
            n = len(stimvol)
            mlr.disp(f"{n} conditions found")
            return np.eye(n)
        from .stimvol import _parse_cond
        return np.atleast_2d(_parse_cond(c))
    return np.atleast_2d(np.asarray(c, dtype=float))


# ------------------------------------------------------- the three stages of eventRelatedGlm.m
def _no_progress(text=None, fraction=None):
    """getr2's progress inside a compute stage: the driver reports per slice block instead."""


@dataclass(eq=False)
class GlmScan:
    """One scan of a GLM job: what eventRelatedGlm's scan loop reads through viewGet and
    loadScan, worked out in the GUI thread (fields as :class:`~.eventrelated.EventRelatedScan`)."""
    scan: int
    sp: Any                  # params.scanParams{scan}: its hdrlen, and the overlays' params{scan}
    template: Any            # loadScan(view,scan,groupNum,0): a block's d, all but its data
    path: Any
    nslices: Any
    n_slices: int
    junk: int
    precision: str
    blocks: list
    supersampling: float     # params.trSupersampling
    stimvol: Any             # getStimvol's (on loadScan(...,0)), or the caller's
    stim_names: Any
    hrf: Any                 # hrfDiffGamma(tr/supersampling, params.hrfParams)
    filter_type: Any = None  # the concatenation's filterType when concatInfo holds none
    #                          (eventrelated.py scan_filter_type), for makeglm's detrend


@dataclass(eq=False, kw_only=True)
class GlmJob(Job):
    """eventRelatedGlm's job (core/jobs.py Job): ``params`` (with the record
    :data:`~.eventrelated.STATISTICS_FIELD` and its version), the group's ``n_scans``, the
    analysis' ``date``, the parsed ``contrast`` (None without contrasts), a :class:`GlmScan` per
    analysed scan and ``matlab`` (MATLAB's model: makeglm without the detrend)."""
    params: Any
    n_scans: int
    date: str
    contrast: Any
    scans: list
    matlab: bool = False
    verbose: bool = True
    save: bool = True


@dataclass(eq=False)
class GlmScanResult:
    """One scan's results: the r2 (r2c) overlay's data, each contrast's beta map (``amp_data``,
    scaled by the HRF's range) and the beta overlays' names."""
    scan: int
    r2: Any
    amp_data: list
    names: list


@dataclass(eq=False)
class GlmResult:
    """What :func:`compute_event_related_glm` returns: ``er_d``, the analysis' ``d`` (one struct
    per scan of the group, None where not analysed), and a :class:`GlmScanResult` per scan, in
    order."""
    job: GlmJob
    er_d: list
    scans: list


def prepare_event_related_glm(v, params, *, stimvol=None, verbose=True, save=True, matlab=False):
    """eventRelatedGlm's prepare stage (GUI thread): the contrast (for 'All', the number of
    conditions of the first scan), and for each scan the slice blocks getNumSlicesAtATime
    allows, loadScan's metadata, the time series' file and junk frames, the stim volumes
    (getStimvol's, or ``stimvol``: a list, or a dict keyed by scan), the HRF and, for a
    concatenation whose concatInfo holds no filterType, the filterType of its .mat params
    (eventrelated.py ``scan_filter_type``). Changes nothing in the view. Returns a
    :class:`GlmJob`, or None after "No stim volumes found". ``matlab``: MATLAB's model (makeglm
    without the detrend) and getStimvol's MATLAB behaviour, recorded in the job's params."""
    group_name = params.groupName
    group_num = job_group_num(v, group_name)
    n_scans = int(view_get(v, "nScans", group_num))
    # the record is not a parameter: the one given is replaced (GLM_v2's convention)
    params = record_statistics(params.copy(deep=False), matlab)
    scans = [int(s) for s in np.ravel(np.asarray(params.scanNum, dtype=float))]
    contrast = _parse_contrast(params, v, scans[0],
                               stimvol[scans[0]] if isinstance(stimvol, dict) else stimvol,
                               group=group_num, matlab=matlab)
    date_string = datestr_now()
    plans = []
    for scan in scans:
        sp = _scan_param(params, scan)
        n_slices = int(view_get(v, "nSlices", scan, group_num))
        n_volumes = int(view_get(v, "nFrames", scan, group_num))
        dims = [int(x) for x in np.ravel(view_get(v, "dims", scan, group_num))[:3]]
        n_at_a_time, _, n_rows, precision = get_num_slices_at_a_time(n_volumes, dims)
        if n_rows != dims[0]:
            raise NotImplementedError("(eventRelatedGlm) maxBlocksize is too small to hold one "
                                      "slice; the row-by-row path is not ported.")
        if not is_empty(sp.get("preprocess")):
            raise NotImplementedError("(eventRelatedGlm) eventRelatedPreProcess is not ported; "
                                      "leave the preprocess field empty")
        supersampling = float(np.ravel(params.trSupersampling)[0]) \
            if "trSupersampling" in params else 1.0

        from .stimvol import get_stimvol
        template = load_scan(v, scan, group_num, 0)
        base = template.copy(deep=False)          # getStimvol adds its fields to base only
        base.supersampling = supersampling
        this_stimvol = stimvol[scan] if isinstance(stimvol, dict) else stimvol
        if this_stimvol is None:
            base = get_stimvol(base, _stim_var(sp), matlab=True if matlab else None)
        else:
            base.stimvol = this_stimvol
            base.stimNames = to_cell([str(i + 1) for i in range(len(this_stimvol))])
        if is_empty(base.stimvol):
            mlr.warn("No stim volumes found")
            return None
        plans.append(GlmScan(
            scan=scan, sp=sp, template=template,
            path=view_get(v, "tseriesPathStr", scan, group_num),
            nslices=view_get(v, "nslices", scan, group_num), n_slices=n_slices,
            junk=int(view_get(v, "junkframes", scan, group_num)), precision=precision,
            blocks=slice_blocks(n_slices, n_at_a_time), supersampling=supersampling,
            stimvol=base.stimvol, stim_names=base.stimNames,
            hrf=hrf_diff_gamma(base.tr / supersampling, params.hrfParams),
            filter_type=scan_filter_type(v, scan, group_num, template.get("concatInfo"))))
    return GlmJob(group_name=group_name, params=params, n_scans=n_scans, date=date_string,
                  contrast=contrast, scans=plans, matlab=bool(matlab), verbose=verbose,
                  save=save)


def compute_event_related_glm(job, progress, cancelled):
    """eventRelatedGlm's compute stage: for each scan and block of slices, loadScan, makeglm and
    getr2 (or getGlmContrast) on the job's plain data -- it reads the time series itself and
    touches neither the view nor ``mlr`` (core/jobs.py) --; the estimates stored as single
    precision, the contrasts' beta maps and names. Polls ``cancelled()`` before each block.
    Returns a :class:`GlmResult`."""
    contrast = job.contrast
    er_d = [None] * job.n_scans
    outs = []
    d = None
    for s in job.scans:
        hrf = s.hrf
        ehdr = ehdrste = thisr2 = None
        for first, last in s.blocks:
            check_cancelled(cancelled)
            d = load_scan_block(s.template, s.path, (first, last), s.precision, s.junk, s.nslices)
            d.supersampling = s.supersampling
            d.impulse = 0.0
            d.stimvol, d.stimNames = s.stimvol, s.stim_names
            d = make_glm(d, hrf, fix_detrend=not job.matlab, filter_type=s.filter_type)
            if contrast is None:
                d = get_r2(d, verbose=job.verbose, disp=job.messages.disp, progress=_no_progress)
            else:
                if d.scm.shape[1] != contrast.shape[1] * hrf.shape[1]:
                    raise ValueError(f"contrast incompatible with scan {s.scan}")
                nhr = hrf.shape[1]
                c = np.zeros((contrast.shape[0] * nhr, contrast.shape[1] * nhr))
                for h in range(nhr):
                    c[h::nhr, h::nhr] = contrast
                d = get_glm_contrast(d, c, disp=job.messages.disp)
            ehdr = d.ehdr if ehdr is None else np.concatenate((ehdr, d.ehdr), axis=2)
            ehdrste = d.ehdrste if ehdrste is None else np.concatenate((ehdrste, d.ehdrste), axis=2)
            thisr2 = d.r2 if thisr2 is None else np.concatenate((thisr2, d.r2), axis=2)
            progress(last / s.n_slices, f"GLM analysis of scan {s.scan}")

        d.ehdr = np.asarray(ehdr, dtype=np.float32)
        d.ehdrste = np.asarray(ehdrste, dtype=np.float32)
        d.r2 = np.asarray(thisr2, dtype=np.float32)
        dim = np.asarray(d.dim, dtype=float).reshape(1, -1)
        dim[0, :3] = d.r2.shape
        d.dim = dim

        stim_names = list(s.stim_names.ravel(order="F")) if hasattr(s.stim_names, "ravel") \
            else list(s.stim_names)
        amp_data, names = [], []
        if contrast is not None:
            temp = np.asarray(d.simulatedhrf)[:, 0]
            sc = float(temp.max() - temp.min())
            for j in range(contrast.shape[0]):
                amp_data.append(np.asarray(d.ehdr)[:, :, :, j, 0] * sc)
                nz = np.flatnonzero(contrast[j])
                if nz.size == 1:
                    names.append(str(stim_names[nz[0]]) if len(stim_names) > nz[0]
                                 else f"C_{nz[0] + 1}")
                else:
                    names.append("c " + num2str_row(contrast[j]))
            stim_names = names

        keep = MatStruct()
        t = float(d.tr) * (0.5 + np.arange(np.asarray(d.simulatedhrf).shape[0]))
        keep.hrf = np.asarray(d.simulatedhrf)[t <= float(np.ravel(s.sp.hdrlen)[0]), :]
        keep.actualhrf = hrf
        keep.trsupersampling = s.supersampling
        for f in ("ver", "filename", "filepath", "dim", "ehdr", "ehdrste", "nhdr", "hdrlen",
                  "tr", "scm", "expname", "fullpath"):
            keep[f] = d.get(f)
        keep.stimNames = to_cell([str(n) for n in stim_names])
        keep.stimvol = to_cell([np.unique(np.ceil(np.asarray(sv, dtype=float) / s.supersampling))
                                for sv in s.stimvol])
        er_d[s.scan - 1] = keep
        outs.append(GlmScanResult(scan=s.scan, r2=d.r2, amp_data=amp_data, names=names))
    return GlmResult(job, er_d, outs)


def install_event_related_glm(v, result):
    """eventRelatedGlm's install stage (GUI thread): puts the view on the job's group, builds the
    r2 (r2c) overlay and one beta overlay per contrast (their clip ranges widened to the data, as
    MATLAB does scan by scan), installs the analysis (glmAnal, glmcAnal with contrasts) and its
    overlays, redraws and saves ``<group>/<type>/<saveName>.mat``. Returns the last scan's ``d``
    with its r2 (a copy)."""
    job = result.job
    params, group_name, contrast = job.params, job.group_name, job.contrast
    view_set(v, "groupName", group_name)
    n_scans = job.n_scans

    r2 = MatStruct()
    r2.name = "r2" if contrast is None else "r2c"
    r2.groupName = group_name
    r2.function = "eventRelatedGlm"
    r2.reconcileFunction = "defaultReconcileParams"
    r2.data = to_cell([None] * n_scans)
    r2.date = job.date
    r2.params = to_cell([None] * n_scans)
    r2.range = np.array([[0.0, 1.0]])
    r2.clip = np.array([[0.0, 1.0]])
    r2.colormap = hot(312)[-256:, :]
    r2.alpha = 1.0
    r2.interrogator = "glmContrastPlot"
    r2.mergeFunction = "defaultMergeParams"

    amps = []
    if contrast is not None:
        for i in range(contrast.shape[0]):
            amp = MatStruct()
            for f in r2.fieldnames:
                amp[f] = r2[f]
            amp.name = "c " + num2str_row(contrast[i])
            amp.range = np.array([[-0.25, 0.25]])
            amp.clip = np.array([[-0.25, 0.25]])
            amp.colormap = hot(256)
            amp.data = to_cell([None] * n_scans)
            amp.params = to_cell([None] * n_scans)
            amps.append(amp)

    # MATLAB sets this *after* copying r2 into the amps, so the beta overlays do not inherit it
    r2.colormapType = "setRangeToMax"

    for s, out in zip(job.scans, result.scans):
        sp = s.sp
        _set_cell(r2, "data", out.scan, out.r2)
        _set_cell(r2, "params", out.scan, sp)
        if contrast is not None:
            for j in range(contrast.shape[0]):
                amp_data = out.amp_data[j]
                _set_cell(amps[j], "data", out.scan, amp_data)
                clip = np.ravel(amps[j].clip).astype(float)
                if np.isfinite(amp_data).any():          # MATLAB's min([], c) just keeps c
                    amps[j].clip = np.array([[min(float(np.nanmin(amp_data)), clip[0]),
                                              max(clip[1], float(np.nanmax(amp_data)))]])
                _set_cell(amps[j], "params", out.scan, sp)
                amps[j].name = out.names[j]

    analysis = MatStruct()
    analysis.name = params.saveName
    analysis.type = "glmAnal" if contrast is None else "glmcAnal"
    analysis.groupName = group_name
    analysis.function = "eventRelatedGlm"
    analysis.reconcileFunction = "defaultReconcileParams"
    analysis.mergeFunction = "defaultMergeParams"
    analysis.guiFunction = "eventRelatedGlmGUI"
    analysis.params = params
    analysis.date = job.date
    analysis.d = to_cell(result.er_d)
    view_set(v, "newAnalysis", analysis)
    view_set(v, "newOverlay", r2)
    for amp in amps:
        view_set(v, "newOverlay", amp)
    mlr.refresh_display(view_get(v, "viewNum"))
    if job.save:
        from ..edit.filesave import save_analysis
        save_analysis(v, analysis.name, confirm=False)
    # a copy, so attaching r2 does not mutate the analysis that was just installed and saved
    # (MATLAB's value semantics give the caller its own struct)
    out = result.er_d[job.scans[-1].scan - 1]
    if out is not None:
        out = out.copy(deep=False)
        out.r2 = result.scans[-1].r2
    return out


def event_related_glm(v, params=None, *, just_get_params=False, default_params=False,
                      scan_list=None, save=True, progress=None, verbose=True, stimvol=None,
                      runner=None, matlab=False):
    """``[view d] = eventRelatedGlm(view,params)``: fit the canonical HRF model and install it.

    Installs an analysis of type ``glmAnal`` (``glmcAnal`` with contrasts) with an ``r2``/``r2c``
    overlay and, for each contrast, a beta-weight overlay. ``stimvol`` supplies the stim volumes
    (a list, or a dict keyed by scan) instead of reading them from the stimfiles. Returns the
    last scan's ``d``. After the dialog, prepare -> compute -> install in this thread
    (``progress(text, fraction)`` per slice block, mlr.progress by default) -- or, given a job
    ``runner`` (core/jobs.py; the GUI passes its own), compute in the background: the started job
    is returned at once and the runner installs the result when it ends.

    ``matlab=True``: MATLAB's model -- makeglm filters the columns without the detrend
    concatTSeries applied to the data (module docstring) -- and getStimvol's MATLAB behaviour
    (analysis/stimvol.py ``get_stimvol(..., matlab=True)``), recorded as
    ``params.mrpytoolsStatistics`` 'matlab' ('corrected' by default) with
    ``params.mrpytoolsStatisticsVersion``.
    """
    progress = old_style_progress(progress)
    if params is None:
        group_name = view_get(v, "groupName")
        if mlr.glm_dialog is not None:
            params = mlr.glm_dialog(group_name, scan_list, default_params)
        else:
            params = event_related_glm_gui(v, group_name, scan_list, use_default=default_params)
        if params is None:
            mlr.disp("eventRelatedGlm cancelled")
            return None
    if just_get_params:
        return params
    job = prepare_event_related_glm(v, params, stimvol=stimvol, verbose=verbose, save=save,
                                    matlab=matlab)
    if job is None:
        return None
    return run_task(Task("eventRelatedGlm", v, job, compute_event_related_glm,
                         install_event_related_glm), runner, progress)


def num2str_row(row) -> str:
    """``num2str(rowVector)`` (mlab.num2str: num2str.m's int2str for whole numbers -- every field
    the digits of the largest magnitude plus two, no column for a minus sign -- outer blanks
    trimmed). ``num2str([1 0 -1])`` is ``'1  0 -1'``: these strings become the contrast overlays'
    names ('c ' num2str(contrast), eventRelatedGlm.m:96), so they match MATLAB character for
    character (MATLAB R2025b's num2str of [-24 -121 -77] is '-24 -121  -77', recorded by
    validation/glmv2plots_check.m; the port padded for the sign before 2026-11-29)."""
    from ..mlab import num2str
    vals = np.ravel(np.asarray(row, dtype=float))
    if vals.size == 0:
        return ""
    return num2str(vals)


# -------------------------------------------------------------------- eventRelatedGlmGUI.m
def event_related_glm_gui(v, group_name=None, scan_list=None, use_default=False):
    """``params = eventRelatedGlmGUI(...)``: group/saveName/HRF model/supersampling/contrast,
    then the HRF model's own parameters, the scans, and the per-scan stimulus variable."""
    from ..core.paramsinfo import defaults_of, parse_params_info
    from ..roi.commands import select_in_list
    from .eventrelated import event_related_scan_params
    group_names = list(view_get(v, "groupNames"))
    if group_name and group_name in group_names:
        group_names.insert(0, group_names.pop(group_names.index(group_name)))
    info = [["groupName", group_names, "type=popupmenu",
             "Name of group from which to do eventRelated analysis"],
            ["saveName", "glmAnal", "File name to try to save as"],
            ["hrfModel", "hrfDiffGamma", "Name of the function that defines the hrf used in glm"],
            ["trSupersampling", 1, "minmax=[1 100]", "TR supersampling factor (1=no supersampling)"],
            ["contrast", ["None", "All", "User defined"], "type=popupmenu",
             "None computes the r2 overlay only; All adds a beta-weight overlay per condition; "
             "User defined asks for a contrast vector"]]
    defaults = defaults_of(parse_params_info(info))
    answer = defaults if use_default else mlr.params_dialog("GLM parameters", info, defaults,
                                                            modal=True)
    if answer is None:
        return None
    params = MatStruct()
    for k, val in dict(answer).items():
        params[k] = val
    params.trSupersampling = float(np.ravel(np.asarray(params.trSupersampling, dtype=float))[0])

    if str(params.contrast) == "User defined":
        c = mlr.params_dialog("Input contrast to compute",
                              [["contrast", "", "Vector defining the contrast of interest, e.g. "
                                "[1 0 -1 0] for the difference between conditions 1 and 3"]],
                              {"contrast": ""}, modal=True)
        if c is None:
            return None
        params.contrast = c["contrast"]

    if str(params.hrfModel) != "hrfDiffGamma":
        raise NotImplementedError(f"(eventRelatedGlmGUI) hrf model '{params.hrfModel}' is not "
                                  "ported (only hrfDiffGamma)")
    hinfo = hrf_diff_gamma_params()
    hdefaults = defaults_of(parse_params_info(hinfo))
    hanswer = hdefaults if use_default else mlr.params_dialog("hrfModel:hrfDiffGamma", hinfo,
                                                              hdefaults, modal=True)
    if hanswer is None:
        return None
    hp = MatStruct()
    for k, val in dict(hanswer).items():
        hp[k] = float(val) if k != "description" else val
    if "description" not in hp:
        hp.description = params.hrfModel
    params.hrfParams = hp

    view_set(v, "groupName", params.groupName)
    group_num = view_get(v, "groupNum", params.groupName)
    n_scans = int(view_get(v, "nScans", group_num))
    if scan_list is not None:
        scans = [int(s) for s in np.ravel(np.asarray(scan_list, dtype=float))]
    elif use_default:
        scans = list(range(1, n_scans + 1))
    else:
        names = [f"{s}: {view_get(v, 'description', s, group_num)}" for s in range(1, n_scans + 1)]
        scans = select_in_list(SCAN_LIST_TITLE, names, list(range(1, n_scans + 1)))
    if not scans:
        return None
    params.scanNum = np.asarray(scans, dtype=float).reshape(1, -1)
    # the GLM's own scan dialog asks for a segment *range* (the stimulus lasts from segmentBegin
    # to segmentEnd), unlike eventRelatedGUI's single segmentNum
    scan_params = event_related_scan_params(v, group_num, scans, use_default, segment_range=True)
    if scan_params is None:
        return None
    params.scanParams = to_cell(scan_params)
    return params
