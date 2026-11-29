"""GLM_v2's getOverlayFromGlmAnalysis interrogator (Plugin/GLM_v2/interrogatorFunctions/
getOverlayFromGlmAnalysis.m, whose function line names it hdrSingleValue; Julien Besle 2010):
"extract overlays from GLM/event-related analysis" -- one new overlay per condition, each voxel's
estimated response (``d.ehdr``: x y z conditions samples, of an erAnal, a glmAnal or a GLM_v2
analysis) reduced to one value:

* 'average': the mean over the samples in ``sampleRange`` (the class of ehdr kept: single);
* 'max': their maximum (NaN ignored);
* 'dotProduct': each condition's response projected on the mean response over conditions,
  ``data*mean'/norm(mean)^2`` (1 when a condition's response is the mean response);
* 'er2beta': how much of the mean response each condition's events explain -- the design of
  0/1 event volumes convolved with the voxel's mean response, fitted (pinv) to its demeaned time
  series;
* 'delay' and 'diffGammaDelay': "not yet implemented" (MATLAB's warning).

The overlays, '<valueType>(<stimName>)', are installed into the current analysis (in memory, as
MATLAB's viewSet 'newoverlay': save the analysis to keep them), their range and clip the values'
minimum and maximum. The interrogator acts: it is registered with ``background=True`` and its
work runs as an analysis does (core/jobs.py: prepare, compute -- 'er2beta' reads every slice's
time series -- install).

Deviations (docs/differences.md, "GLM_v2 interrogators"):

* MATLAB takes the overlays' range and clip from **scan 1 only** (``for iScan =
  1:size(singleValue,1)`` of a 1 x nScans cell), so in the other scans every value outside scan
  1's range is clipped away -- and with scan 1 not chosen the range is empty, which isoverlay
  makes [-1 1] (the clip too): here the minimum and maximum over every scan chosen (``matlab=True``:
  MATLAB's; :func:`overlay_range`). Without a finite value the range is [-1 1] here too.
* 'er2beta' fits the design (``size(d.scm,1)`` volumes after the junk frames) to loadTSeries'
  whole series, junk frames included: MATLAB errors whenever there are junk frames; here the
  junk frames are left out (and the series demeaned over the frames fitted). ``mean(data)`` of
  one condition's samples averages over the samples (MATLAB's mean of a column vector): MATLAB
  then convolves the design with a single number; here the mean over conditions is that
  condition's response (``matlab=True``: MATLAB's number).
* 'dotProduct' of a single condition errors in MATLAB (a vector assigned to one value): here 1.
* An analysis whose ``d`` is shorter than the group (an erAnal grows it only to its last scan)
  errors in MATLAB (``analysis.d{iScan}``): the missing scans count as not analysed.
* ``sampleRange`` is MATLAB text that MATLAB evals: here numbers, ``a:b``, ``a:s:b`` and brackets
  (:func:`eval_sample_range`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .. import mlab
from ..core.jobs import Job, Task, check_cancelled, run_task
from ..core.mlr import mlr
from ..core.view import view_get, view_set
from ..io.matfile import MatStruct, as_list, is_empty
from .glmv2_interrogators import select_in_list

__all__ = ["VALUE_TYPES", "eval_sample_range", "get_overlay_from_glm_analysis",
           "prepare_hdr_single_value", "compute_hdr_single_value", "install_hdr_single_value",
           "HdrSingleValueJob", "single_values", "overlay_range"]

#: getOverlayFromGlmAnalysis.m:47's valuteTypeMenu
VALUE_TYPES = ("er2beta", "average", "dotProduct", "max", "delay", "diffGammaDelay")
IMPLEMENTED = ("average", "max", "dotProduct", "er2beta")
_BLOCK = 512                               # voxels fitted at a time ('er2beta')


def _cells(x) -> list:
    if is_empty(x):
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    return as_list(x)


def _ehdr5(d) -> np.ndarray:
    e = np.asarray(d.ehdr)
    return e.reshape(e.shape + (1,) * (5 - e.ndim))


def eval_sample_range(text) -> np.ndarray:
    """``eval(params.sampleRange)`` for what the field holds: numbers, MATLAB ranges ``a:b`` and
    ``a:s:b`` (mlab.mcolon), separated by spaces or commas, with or without brackets ('1:17',
    '[3 5:8]'). Returns the 1-based sample numbers (int64). ValueError for anything else."""
    if not isinstance(text, str):
        vals = np.ravel(np.asarray(text, dtype=float))
        return vals.astype(np.int64)
    s = text.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    s = re.sub(r"\s*:\s*", ":", s)
    out = []
    num = r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?"
    for tok in re.split(r"[\s,]+", s.strip()):
        if not tok:
            continue
        parts = tok.split(":")
        if not all(re.fullmatch(num, p) for p in parts) or len(parts) > 3:
            raise ValueError(f"(getOverlayFromGlmAnalysis) cannot evaluate sampleRange "
                             f"'{text}': numbers and a:b or a:s:b ranges only")
        p = [float(x) for x in parts]
        if len(p) == 1:
            out.append(np.array([p[0]]))
        elif len(p) == 2:
            out.append(np.ravel(mlab.mcolon(p[0], 1.0, p[1])))
        else:
            out.append(np.ravel(mlab.mcolon(p[0], p[1], p[2])))
    vals = np.concatenate(out) if out else np.zeros(0)
    if vals.size == 0 or np.any(vals != np.round(vals)) or np.any(vals < 1):
        raise ValueError(f"(getOverlayFromGlmAnalysis) sampleRange '{text}' must give positive "
                         "integers (sample numbers)")
    return vals.astype(np.int64)


@dataclass(eq=False, kw_only=True)
class HdrSingleValueJob(Job):
    """What prepare reads for compute: the analysis' d per scan chosen, the value type and the
    samples, and for 'er2beta' each scan's time-series file, slices, junk frames and frames."""
    group_num: int
    analysis_num: int
    analysis_name: str
    n_scans: int
    scans: list
    value_type: str
    sample_range: np.ndarray
    params: MatStruct
    d: dict
    stim_names: list
    tseries: dict = field(default_factory=dict)
    precision: str = "double"
    matlab: bool = False


@dataclass(eq=False)
class HdrSingleValueResult:
    job: HdrSingleValueJob
    values: dict          # scan -> x y z conditions


def get_overlay_from_glm_analysis(v, overlay_num=None, scan=None, x=None, y=None, z=None,
                                  roi=None, *, shift_down=False, runner=None, params=None,
                                  scan_list=None, matlab=False, progress=None):
    """getOverlayFromGlmAnalysis.m (see the module docstring): asks for the scans (when more
    than one has an analysis) and for ``valueType`` / ``sampleRange``, then computes and installs
    one overlay per condition. ``params`` ({'valueType', 'sampleRange'}) and ``scan_list``
    replace the dialogs. Returns the names of the installed overlays, the started BackgroundJob
    (``runner``: the GUI's job runner), or None (no analysis, cancelled, not implemented)."""
    job = prepare_hdr_single_value(v, params, scan_list, matlab=matlab)
    if job is None:
        return None
    return run_task(Task("getOverlayFromGlmAnalysis", v, job, compute_hdr_single_value,
                         install_hdr_single_value), runner, progress)


def prepare_hdr_single_value(v, params=None, scan_list=None, *, matlab=False):
    """The dialogs and what compute needs (GUI thread; changes nothing). None when there is
    nothing to do."""
    from ..core.paramsinfo import defaults_of, parse_params_info
    from ..core.prefs import get_pref
    analysis = view_get(v, "analysis")
    if is_empty(analysis) or "d" not in analysis or is_empty(analysis.d):
        mlr.disp("(eventRelatedPlot) No Event-Related analysis")
        return None
    n_scans = int(view_get(v, "nscans") or 0)
    items = _cells(analysis.d)
    has_d = [s for s in range(1, n_scans + 1) if s <= len(items) and not is_empty(items[s - 1])]
    if scan_list is None:
        if len(has_d) > 1:
            scan_list = select_in_list(v, "scan", "Select scans to include")
        else:
            scan_list = has_d
    scan_list = [] if scan_list is None else [int(s) for s in np.ravel(scan_list)]
    if not scan_list:
        return None
    first = items[scan_list[0] - 1] if scan_list[0] <= len(items) else None
    if is_empty(first):
        raise ValueError(f"(getOverlayFromGlmAnalysis) scan {scan_list[0]} has no analysis")
    info = [["valueType", list(VALUE_TYPES), "type=popupmenu"],
            ["sampleRange", "1:%d" % _ehdr5(first).shape[4],
             "Type of the combination function to apply.  s, or a custom function"]]
    if params is None:
        params = mlr.ui.params_dialog("HDR to single value parameters", info)
        if params is None:
            return None
    else:
        values = defaults_of(parse_params_info(info))
        values.update(dict(params))
        params = values
    value_type = str(params["valueType"])
    sample_range = eval_sample_range(params["sampleRange"])
    if value_type not in IMPLEMENTED:
        mlr.warn(f"(hdrSingleValue) Value type '{value_type}' is not yet implemented")
        return None
    out_params = MatStruct(valueType=value_type,
                           sampleRange=sample_range.astype(float).reshape(1, -1))
    d_by_scan, tseries, scans = {}, {}, []
    for s in scan_list:
        d = items[s - 1] if s <= len(items) else None
        if is_empty(d):
            mlr.warn(f"(getOverlayFromGlmAnalysis) skipping scan {s} because analysis is empty")
            continue
        n_samples = _ehdr5(d).shape[4]
        if np.any(sample_range > n_samples):
            raise IndexError(f"(getOverlayFromGlmAnalysis) sampleRange goes beyond the {n_samples} "
                             f"samples of scan {s} (Index exceeds matrix dimensions)")
        d_by_scan[s] = d
        scans.append(s)
        if value_type == "er2beta":
            tseries[s] = (view_get(v, "tseriesPathStr", s), int(view_get(v, "nslices", s)),
                          int(view_get(v, "junkFrames", s)), int(view_get(v, "nFrames", s)))
    if not scans:
        return None
    precision = str(get_pref("defaultPrecision") or "double")
    stim = first.get("stimNames") if "stimNames" in first else None
    stim_names = [str(n) for n in _cells(stim)]
    return HdrSingleValueJob(
        group_name=str(view_get(v, "groupName")), group_num=int(view_get(v, "curGroup")),
        analysis_num=int(view_get(v, "currentAnalysis")), analysis_name=str(analysis.name),
        n_scans=n_scans, scans=scans, value_type=value_type, sample_range=sample_range,
        params=out_params, d=d_by_scan, stim_names=stim_names, tseries=tseries,
        precision=precision, matlab=matlab)


def single_values(d, value_type, sample_range, *, tseries_reader=None, junk=0, n_frames=None,
                  matlab=False, progress=None, cancelled=None, messages=None):
    """One scan's values (x y z conditions) for ``value_type`` from its ``d`` (getOverlayFrom-
    GlmAnalysis.m:70-129). 'er2beta' reads each slice's time series with ``tseries_reader(z)``
    (1-based; x y t, every frame of the file)."""
    ehdr = _ehdr5(d)
    sr = np.asarray(sample_range, dtype=np.int64) - 1
    if value_type == "average":
        return np.mean(ehdr[..., sr], axis=4)
    if value_type == "max":
        sel = ehdr[..., sr]
        with np.errstate(invalid="ignore"):
            out = np.fmax.reduce(sel, axis=4)              # max ignores NaN (NaN when all are)
        return out
    nx, ny, nz, nc, _ = ehdr.shape
    valid = ~np.any(np.isnan(ehdr), axis=(3, 4))           # any(isnan(d.ehdr(x,y,z,:,:)))
    data = ehdr[..., sr].astype(float)                     # x y z C S
    if matlab and nc == 1 and data.shape[4] > 1:
        # squeeze(...) of one condition is a column: MATLAB's mean(data) averages its samples
        if value_type == "dotProduct":
            raise ValueError("Unable to perform assignment because the left and right sides "
                             "have a different number of elements.")
        mean = np.mean(data[:, :, :, 0, :], axis=3, keepdims=True)    # x y z 1: one number
    else:
        mean = np.mean(data, axis=3)                       # x y z S: the mean response
    if value_type == "dotProduct":
        with np.errstate(invalid="ignore", divide="ignore"):
            num = np.einsum("xyzcs,xyzs->xyzc", data, mean)
            out = num / np.sum(mean ** 2, axis=3)[..., None]
        out[~valid] = np.nan
        return out
    if value_type != "er2beta":
        raise ValueError(f"(hdrSingleValue) Value type '{value_type}' is not yet implemented")
    # ---- er2beta
    n = int(np.asarray(d.scm).shape[0])                    # number_of_samples = size(d.scm,1)
    design = np.zeros((n, nc))
    for i, sv in enumerate(_cells(d.stimvol)[:nc]):
        idx = np.asarray(sv, dtype=float).ravel().astype(np.int64) - 1
        idx = idx[(idx >= 0) & (idx < n)]
        design[idx, i] = 1.0
    n_lags = mean.shape[3]
    conv = np.stack([_stimconv(design[:, i], n_lags) for i in range(nc)])   # C x N x S
    out = np.full((nx, ny, nz, nc), np.nan)
    for zi in range(nz):
        if cancelled is not None:
            check_cancelled(cancelled)
        vox = np.flatnonzero(valid[:, :, zi].ravel(order="F"))
        if vox.size:
            ts = np.asarray(tseries_reader(zi + 1), dtype=float)
            ts = ts.reshape(nx, ny, -1, order="F") if ts.ndim != 3 else ts
            frames = ts.shape[2]
            nf = n if n_frames is None else int(n_frames)
            if junk or frames != n:
                ts = ts[:, :, junk:junk + nf]
            if ts.shape[2] != n:
                raise ValueError(f"(getOverlayFromGlmAnalysis) the design has {n} volumes but the "
                                 f"time series {ts.shape[2]} after its junk frames")
            ts = ts - ts.mean(axis=2, keepdims=True)       # demeaned over the frames fitted
            ys = ts.reshape(nx * ny, n, order="F")[vox]    # voxels x N
            rs = mean[:, :, zi, :].reshape(nx * ny, n_lags, order="F")[vox]   # voxels x S
            betas = np.full((vox.size, nc), np.nan)
            for b0 in range(0, vox.size, _BLOCK):
                sl = slice(b0, b0 + _BLOCK)
                X = np.einsum("cns,vs->vnc", conv, rs[sl])                    # voxels x N x C
                betas[sl] = _pinv_solve(X, ys[sl])
            plane = np.full(nx * ny * nc, np.nan).reshape(nx * ny, nc)
            plane[vox] = betas
            out[:, :, zi, :] = plane.reshape(nx, ny, nc, order="F")
        if progress is not None:
            progress((zi + 1) / nz, f"Computing er2beta, slice {zi + 1} of {nz}")
    return out


def _stimconv(sig, n):
    """MATLAB's ``conv(design', r)`` truncated to the design's length, as a matrix: column s is
    the design delayed by s volumes."""
    from ..analysis.eventrelated import stimconv
    return stimconv(sig, n)


def _pinv_solve(X, y):
    """``pinv(X_v)*y_v`` for each voxel v of a stack X (v x N x C), y (v x N): the SVD with
    MATLAB's pinv tolerance ``max(size(X))*norm(X)*eps``."""
    u, s, vt = np.linalg.svd(X, full_matrices=False)       # v x N x C, v x C, v x C x C
    tol = max(X.shape[1], X.shape[2]) * s[:, :1] * np.finfo(float).eps
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_s = np.where(s > tol, 1.0 / s, 0.0)
    uy = np.einsum("vnc,vn->vc", u, y)
    return np.einsum("vkc,vk->vc", vt, inv_s * uy)


def compute_hdr_single_value(job, progress, cancelled):
    """The values of every scan chosen (no view, no mlr: may run in a worker thread)."""
    from ..io.tseries import read_tseries
    values = {}
    total = len(job.scans)
    for k, s in enumerate(job.scans):
        reader, junk, nframes = None, 0, None
        if job.value_type == "er2beta":
            path, nslices, junk, nframes = job.tseries[s]

            def reader(z, path=path, nslices=nslices):
                data = read_tseries(path, z, None, None, None, job.precision, nslices=nslices)
                a = np.asarray(data)
                return a.reshape(a.shape[0], a.shape[1], a.shape[-1]) if a.ndim == 4 else a

        def scan_progress(fraction, text=None, k=k):
            progress((k + fraction) / total, text)
        values[s] = single_values(job.d[s], job.value_type, job.sample_range,
                                  tseries_reader=reader, junk=junk, n_frames=nframes,
                                  matlab=job.matlab, progress=scan_progress, cancelled=cancelled)
    return HdrSingleValueResult(job, values)


def overlay_range(values, scans, matlab=False) -> np.ndarray:
    """getOverlayFromGlmAnalysis.m:136-141's ``[minValue maxValue]``, the overlays' range and clip.
    Here the minimum and maximum of the finite values of every scan chosen. ``matlab``: MATLAB's
    loop ``for iScan = 1:size(singleValue,1)`` over the 1 x nScans cell -- scan 1 only, with
    ``max(-inf, ...)`` and ``min(inf, ...)``: NaN ignored, Inf kept, [Inf -Inf] when every value is
    NaN, and [] when scan 1 was not chosen (``max(-inf, [])`` is empty). An empty result (also
    here when no value is finite) is what isoverlay turns into [-1 1] (isoverlay.m:59-61; the clip
    then too, :104-106)."""
    if matlab:
        if 1 not in values:
            return np.zeros((0, 0))
        a = np.asarray(values[1], dtype=float)
        a = a[~np.isnan(a)]
        if a.size == 0:
            return np.array([[np.inf, -np.inf]])
        return np.array([[float(a.min()), float(a.max())]])
    finite = [np.asarray(values[s], dtype=float) for s in scans if s in values]
    finite = [a[np.isfinite(a)] for a in finite]
    finite = [a for a in finite if a.size]
    if not finite:
        return np.zeros((0, 0))
    return np.array([[float(min(a.min() for a in finite)), float(max(a.max() for a in finite))]])


def install_hdr_single_value(v, result):
    """getOverlayFromGlmAnalysis.m:136-163: one overlay per condition into the job's analysis
    (the view put back on its group and analysis first), range and clip the values' minimum and
    maximum (:func:`overlay_range`; [] becomes [-1 1] in isoverlay, as in MATLAB). Returns the
    names of the overlays viewSet 'newOverlay' installed (it can refuse one, with a warning)."""
    from ..core.mlrutil import datestr_now
    job = result.job
    if int(view_get(v, "curGroup")) != job.group_num:
        view_set(v, "curGroup", job.group_num)
    if int(view_get(v, "currentAnalysis") or 0) != job.analysis_num:
        view_set(v, "curAnalysis", job.analysis_num)
    if str(view_get(v, "analysisName")) != job.analysis_name:
        raise RuntimeError(f"(getOverlayFromGlmAnalysis) the analysis {job.analysis_name} is "
                           "no longer loaded: the overlays were not installed")
    values = result.values
    rng = overlay_range(values, job.scans, job.matlab)
    n_cond = values[job.scans[-1]].shape[3]                 # dimensions(4) of the last scan
    names = []
    for i in range(n_cond):
        stim = job.stim_names[i] if i < len(job.stim_names) else str(i + 1)
        data = [values[s][:, :, :, i] if s in values and values[s].shape[3] > i else None
                for s in range(1, job.n_scans + 1)]
        ov = MatStruct(groupName=job.group_name, function="hdrSingleValue", type="beta",
                       params=job.params, name=f"{job.value_type}({stim})",
                       data=mlab.cell_row(data), date=datestr_now(), range=rng.copy(),
                       clip=rng.copy())
        before = view_get(v, "analysis").get("overlays")
        view_set(v, "newOverlay", ov)
        if view_get(v, "analysis").get("overlays") is not before:   # (the setter replaces them)
            names.append(ov.name)
    mlr.refresh_display(view_get(v, "viewNum"))
    return names


#: An interrogator that acts: the GUI passes its job runner and opens no graph window
get_overlay_from_glm_analysis.background = True
