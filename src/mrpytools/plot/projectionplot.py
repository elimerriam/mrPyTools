"""projectOutMeanVectorPlot (mrLoadRet/Analysis/projectOutMeanVectorPlot.m): the interrogator of
concatTSeries' projectionAnal (analysis/concat.py), drawn in the graph window.

For the clicked voxel and the current overlay -- 'r' (a concatenation of one scan), 'r<n>' (run
n) or 'mean_r' (every run) -- the concatenation's time series of that run (or of each run,
averaged), demeaned and normalised, is drawn with the run's projection vector (the source's unit
mean vector, as concatInfo stores it); for a voxel of the target, the vector scaled by the
voxel's reconProjectionMagnitude and the series as it was before the projection (the two
added, normalised); the title gives the voxel, its r, the source's name and what is left of the
series along the vector (its dot product with it: ~0). The second panel: their Fourier
amplitudes up to half the number of frames. With 'mean_r' and an event-related analysis
(erAnal, or GLM_v2's deconvAnal) loaded in the group, a third row: the event-related responses
(getr2timecourse with that analysis' design) of the series, of the series before the projection
and of the projection vector.

MATLAB errors fixed (``matlab=True`` reproduces MATLAB; docs/differences.md "Concatenate:
projectOutMeanVector"):

* :114 ``strcmp('erAnal',analysisTypes)||strcmp('deconvAnal',analysisTypes)``: with more than
  one analysis loaded in the group the operands are arrays and ``||`` fails, so the plot fails
  whenever another analysis is loaded besides projectionAnal -- and the event-related row, which
  needs one, is never reached. Fixed: element-wise.
* The event-related row as it would run (it never has): getr2timecourse transposes ehdr for a
  single condition (nhdr == 1), and ``ehdr(tnum,rnum,:)`` then reads the wrong values; here the
  responses of each of the three series; an event-related analysis without a d for the scan
  (MATLAB: undefined scm, an error) leaves the row out, with a message.
* 'mean_r' over runs of different lengths: the rows cannot be stacked (an error in MATLAB); here
  a message and no figure.
* An overlay of a run the clicked scan does not have -- r3 of a three-run concatenation merged
  into the analysis of a two-run one, clicked in the latter --: MATLAB reads that run's frames
  from the scan's concatInfo (:38) before it checks that the overlay has data for the scan (:53),
  and fails; here the check comes first, with MATLAB's message 'Overlay does not exist for scan
  N' (also for a run past the scan's runs).
"""

from __future__ import annotations

import re

import numpy as np

from ..core.mlr import mlr
from ..core.view import view_get
from ..io.matfile import MatStruct, is_empty
from ..io.tseries import load_tseries
from ..mlab import mcolon
from .figure import MATLAB_COLORS, FigureSpec, Panel, Trace
from .interrogators import getcolor, getsymbol

__all__ = ["project_out_mean_vector_plot", "get_r2_timecourse", "FIGURE_NAME"]

#: the line specs' colours: 'k.-', 'r.-', 'g.-'
BLACK, RED, GREEN = (MATLAB_COLORS["k"], MATLAB_COLORS["r"], MATLAB_COLORS["g"])

FIGURE_NAME = "projectOutMeanVectorPlot"


def _cells(x) -> list:
    if x is None or (not isinstance(x, (list, tuple)) and is_empty(x)):
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    return [x]


def _num(x) -> str:
    """A number as MATLAB's %f / %0.3f print non-finite values: NaN, Inf, -Inf."""
    return "NaN" if np.isnan(x) else ("Inf" if x > 0 else "-Inf")


def _f(spec, x) -> str:
    x = float(x)
    return spec % x if np.isfinite(x) else _num(x)


def _row(x) -> np.ndarray:
    return np.ravel(np.asarray(x, dtype=float), order="F")


def _run_frames(v, scan, overlay_name, dnums, *, matlab=False):
    """The frames of each run of ``dnums`` -- ``[first last]``, loadTSeries' range, from the
    scan's concatInfo.runTransition (projectOutMeanVectorPlot.m:38, :44); [None] (every frame)
    for 'r'. A run the scan does not have: None -- ``matlab``: MATLAB's index error."""
    if overlay_name == "r":
        return [None]
    ci = view_get(v, "concatInfo", scan)
    rt = None if is_empty(ci) or is_empty(ci.get("runTransition")) else \
        np.atleast_2d(np.asarray(ci.runTransition, dtype=float))
    if rt is None and matlab:
        raise ValueError("Dot indexing is not supported for variables of this type.")
    n = 0 if rt is None else rt.shape[0]
    if any(not 1 <= k <= n for k in dnums):
        if matlab:
            raise IndexError("Index in position 1 exceeds array bounds. Index must not exceed "
                             f"{n}.")
        return None
    return [rt[k - 1] for k in dnums]


def get_r2_timecourse(timecourses, nhdr, hdrlen, scm, tr=None, verbose=True):
    """getr2timecourse(timecourses, nhdr, hdrlen, scm, tr) (EventRelated/getr2timecourse.m):
    getr2 -- the deconvolution with the design ``scm``, each series in percent of its mean -- on
    the k series of ``timecourses`` (k x frames). Returns a MatStruct: ``ehdr`` and ``ehdrste``
    (k x nhdr x hdrlen, for every nhdr: MATLAB transposes them for nhdr == 1), ``r2`` (k) and
    ``time`` (tr/2 : tr : hdrlen*tr) when ``tr`` is given."""
    from ..analysis.eventrelated import get_r2
    tc = np.atleast_2d(np.asarray(timecourses, dtype=float))
    if np.max(np.abs(np.mean(tc, axis=1))) < 1e-10:
        if verbose:
            mlr.disp("(getr2timecourse) Adding 1 to timecourses because timecourses apparently "
                     "have 0 mean")
        tc = tc + 1
    k, n = tc.shape
    d = MatStruct()
    if k == 1:                       # MATLAB repeats a lone series so that no dimension is 1
        d.data = np.broadcast_to(tc[0], (2, 2, 2, n)).copy()
    else:
        d.data = np.broadcast_to(tc, (2, 2, k, n)).copy()
    d.scm = np.asarray(scm, dtype=float)
    d.hdrlen = float(hdrlen)
    d.nhdr = float(nhdr)
    d.dim = np.asarray(d.data.shape, dtype=float).reshape(1, -1)
    d.volumes = np.arange(1, n + 1, dtype=float)
    out = get_r2(d, verbose=False)
    nh, hl = int(nhdr), int(hdrlen)
    keep = 1 if k == 1 else k
    res = MatStruct()
    res.r2 = np.asarray(out.r2, dtype=float)[0, 0, :keep]
    res.ehdr = np.asarray(out.ehdr, dtype=float)[0, 0, :keep].reshape(keep, nh, hl)
    res.ehdrste = np.asarray(out.ehdrste, dtype=float)[0, 0, :keep].reshape(keep, nh, hl)
    if tr is not None:
        tr = float(np.ravel(np.asarray(tr, dtype=float))[0])
        res.time = np.ravel(mcolon(tr / 2, tr, hl * tr))          # tr/2:tr:(hdrlen*tr)
    return res


def project_out_mean_vector_plot(v, overlay_num, scan, x, y, s, roi=None, shift_down=False, *,
                                 matlab=False):
    """projectOutMeanVectorPlot(view, overlayNum, scan, x, y, s, roi): the FigureSpec (module
    docstring), or None where MATLAB returns early with a message (no projection for the scan,
    an overlay of another name or without data for the scan). As MATLAB's, the current overlay
    is used whatever ``overlay_num`` says."""
    analysis = view_get(v, "analysis")
    d_all = _cells(None if is_empty(analysis) else analysis.get("d"))
    d = d_all[scan - 1] if len(d_all) >= scan else None
    runs = _cells(d)
    if not runs:
        mlr.disp(f"(projectOutMeanVectorPlot) projectionAnal not for scan {scan}")
        return None
    cur = view_get(v, "curOverlay")
    overlay_num = int(np.ravel(cur)[0]) if not is_empty(cur) else overlay_num
    overlay_name = str(view_get(v, "overlayName"))

    # which run(s) the overlay is about
    m = re.search(r"[0-9]+", overlay_name)
    if overlay_name == "r":
        dnums, name = [1], ""
    elif m is not None:
        try:
            dnums = [int(overlay_name[m.start():])]
        except ValueError:
            dnums = [int(m.group(0))]
        name = f"(Scan {dnums[0]})"
    elif overlay_name == "mean_r":
        dnums = list(range(1, len(runs) + 1))
        name = "(mean)"
    else:
        mlr.disp(f"(projectOutMeanVectorPlot) Unknown overlay name {overlay_name}")
        return None
    if matlab:
        # MATLAB reads the runs' frames here (:37-45), before it checks that the overlay has data
        # for the scan: an overlay of a run this scan does not have (r3 of another
        # concatenation merged into the analysis) fails
        frames = _run_frames(v, scan, overlay_name, dnums, matlab=True)

    overlays = analysis.get("overlays")
    o = list(overlays)[overlay_num - 1]
    data = _cells(o.get("data"))
    odata = data[scan - 1] if len(data) >= scan else None
    if is_empty(odata):
        mlr.disp(f"(projectOutMeanVectorPlot) Overlay does not exist for scan {scan}")
        return None
    if not matlab:
        frames = _run_frames(v, scan, overlay_name, dnums)
        if frames is None or max(dnums) > len(runs):
            # FIX: a run the scan's projection does not have (MATLAB: an index error)
            mlr.disp(f"(projectOutMeanVectorPlot) Overlay does not exist for scan {scan}")
            return None

    # the voxel among the target's (the first run's voxels, for every run, as MATLAB)
    dims = [int(q) for q in np.ravel(view_get(v, "scanDims", scan))[:3]]
    linear = int(np.ravel_multi_index((x - 1, y - 1, s - 1), dims, order="F")) + 1
    lc = runs[dnums[0] - 1].get("linearCoords")
    hits = np.flatnonzero(_row(lc) == linear) if not is_empty(lc) else np.zeros(0, int)
    found = hits.size > 0
    od = np.asarray(odata, dtype=float)
    if od.ndim == 2:                                      # (a one-slice scan's map)
        od = od[:, :, None]
    norm_mag = float(od[x - 1, y - 1, s - 1])

    rows, recon, vectors = [], [], []
    for k, dnum in enumerate(dnums):
        fr = frames[k]
        ts = _row(load_tseries(v, scan, s, None if fr is None else [int(fr[0]), int(fr[1])],
                               x, y))
        ts = ts - np.mean(ts)
        ts = ts / np.linalg.norm(ts)
        rows.append(ts)
        if found:
            recon.append(float(_row(runs[dnum - 1].reconProjectionMagnitude)[hits[0]]))
        vectors.append(_row(runs[dnum - 1].sourceMeanVector))
    lengths = {r.size for r in rows} | {u.size for u in vectors}
    if len(lengths) > 1:
        if matlab:
            a, b = sorted(lengths)[:2]
            raise ValueError("(projectOutMeanVectorPlot) Unable to perform assignment because the "
                             f"size of the left side is 1-by-{a} and the size of the right side "
                             f"is 1-by-{b}.")
        mlr.disp("(projectOutMeanVectorPlot) The runs differ in length: their mean cannot be "
                 "shown (choose the overlay of one run)")
        return None
    tseries = np.vstack(rows)
    smv = np.vstack(vectors)

    full = None
    if len(dnums) > 1:
        full = MatStruct()
        full.tSeries = tseries.reshape(-1)                 # reshape(tSeries',1,[])
        full.sourceMeanVector = smv.reshape(-1)
        if found:
            orig = full.tSeries + (smv.T * np.asarray(recon)[None, :]).T.reshape(-1)
            full.original = orig / np.linalg.norm(orig)
        else:
            full.original = np.full(full.tSeries.shape, np.nan)
        tseries = np.mean(tseries, axis=0)
        recon_mag = float(np.mean(recon)) if found else 0.0
        smv = np.mean(smv, axis=0)
    else:
        tseries = tseries[0]
        smv = smv[0]
        recon_mag = recon[0] if found else 0.0
    if not found:                                          # nothing was projected out here
        recon_mag = 0.0
    original = tseries + recon_mag * smv
    original = original / np.linalg.norm(original)
    leftover = float(tseries @ smv)

    # an event-related analysis to show responses with (:113-123)
    types = view_get(v, "analysisTypes") or []
    types = [str(t) for t in types]
    if matlab and len(types) > 1:
        raise ValueError("(projectOutMeanVectorPlot) Operands to the logical AND (&&) and OR (||) "
                         "operators must be convertible to logical scalar values. Use the ANY or "
                         "ALL functions to reduce operands to logical scalar values.")
    er_nums = [i + 1 for i, t in enumerate(types) if t in ("erAnal", "deconvAnal")]
    er = None
    if er_nums and len(dnums) > 1:
        er_anal = view_get(v, "analysis", er_nums[0])
        er_d_all = _cells(er_anal.get("d"))
        er_d = er_d_all[scan - 1] if len(er_d_all) >= scan else None
        if is_empty(er_d) or any(f not in er_d for f in ("scm", "nhdr", "hdrlen", "tr")):
            mlr.disp(f"(projectOutMeanVectorPlot) {er_anal.name} has no d for scan {scan}: no "
                     "event-related responses")
        else:
            er = get_r2_timecourse(np.vstack([full.tSeries, full.original,
                                              full.sourceMeanVector]) + 1,
                                   er_d.nhdr, er_d.hdrlen, er_d.scm, er_d.tr)
            er.tr = float(np.ravel(er_d.tr)[0])
    nrows, ncols = (3, 3) if er is not None else (2, 3)

    t = np.arange(1, tseries.size + 1, dtype=float)
    traces = [Trace(t, tseries, "linepoints", BLACK, label=f"tSeries {name}")]
    if recon_mag == 0:
        traces.append(Trace(t, smv, "linepoints", RED, label=f"Projection vector {name}"))
    else:
        traces.append(Trace(t, smv * recon_mag, "linepoints", RED,
                            label=f"Projection vector {name}"))
        traces.append(Trace(t, original, "linepoints", GREEN,
                            label=f"tSeries before projection {name}"))
    source_name = str(runs[dnums[0] - 1].get("sourceName"))
    title = (f"{name} Voxel: [{x} {y} {s}] r: {_f('%0.3f', norm_mag)} Projection ROI: "
             f"{source_name}\nMagnitude of component left in projection direction: "
             f"{_f('%f', leftover)}")
    ys = np.concatenate([tr.y for tr in traces])
    ys = ys[np.isfinite(ys)]
    ylim = (float(ys.min()), float(ys.max())) if ys.size and ys.min() < ys.max() else None
    p1 = Panel(0, 0, colspan=ncols, title=title, xlabel="Time (TR)",
               ylabel="Normalized magnitude", traces=traces, legend=True, ylim=ylim)   # axis tight

    ffts = [Trace(t, np.abs(np.fft.fft(tseries)), "linepoints", BLACK),
            Trace(t, np.abs(np.fft.fft(smv)), "linepoints", RED)]
    if recon_mag != 0:
        ffts.append(Trace(t, np.abs(np.fft.fft(original)), "linepoints", GREEN))
    p2 = Panel(1, 0, colspan=ncols, xlabel="Frequency (Fourier component number)",
               ylabel="Magnitude", traces=ffts, xlim=(0.0, tseries.size / 2))   # xaxis(0, n/2)
    panels = [p1, p2]

    if er is not None:
        xmax = float(np.max(er.time)) + er.tr / 2
        titles = ("tSeries", "Original", "Projection tSeries")
        for tnum in range(3):
            er_traces = []
            for rnum in range(1, er.ehdr.shape[1] + 1):
                col = getcolor(rnum)
                er_traces.append(Trace(np.asarray(er.time, dtype=float), er.ehdr[tnum, rnum - 1],
                                       "linepoints", col, err=er.ehdrste[tnum, rnum - 1],
                                       symbol=getsymbol(rnum), markerfacecolor=col))
            panels.append(Panel(2, tnum, title=titles[tnum], traces=er_traces,
                                xlim=(0.0, xmax),
                                ylabel=("Normalized Signal change.\n*NOT* percent signal change"
                                        if tnum == 0 else ""),
                                xlabel="Time (sec)" if tnum == 1 else ""))
    return FigureSpec(FIGURE_NAME, nrows, ncols, panels)
