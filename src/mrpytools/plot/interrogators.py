"""Interrogator functions (``Plot/timecoursePlot.m``, ``Analysis/CorAnal/corAnalPlot.m``).

An interrogator is called as ``fn(view, overlayNum, scan, x, y, z, roi)`` when the user clicks a
voxel with *Plots > Interrogate Overlay* on (``mrInterrogator.m`` mouseDownHandler). ``roi`` is a
list of the visible ROIs (as ROI structs) that contain the clicked voxel.

MATLAB draws into a figure; here an interrogator returns a :class:`FigureSpec` -- a description of
the panels, traces, titles and labels that any plotting back end (the GUI uses pyqtgraph) can
draw. All numbers are computed here, so they can be tested without Qt.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..analysis.signalproc import compute_coranal
from ..core.mlr import mlr
from ..core.view import view_get
from ..io.matfile import is_empty
from ..io.tseries import load_roi_tseries, load_tseries
from ..render.imgproc import mround
from ..render.rois import _colon

__all__ = ["Trace", "Panel", "FigureSpec", "time_course_plot", "cor_anal_plot", "INTERROGATORS",
           "find_interrogator", "run_interrogator", "roi_hits"]


# ----------------------------------------------------------------------------------------------
# plot description
# ----------------------------------------------------------------------------------------------
@dataclass
class Trace:
    """One plotted series. ``style``: 'line' | 'points' | 'linepoints' ('k.-') | 'circles'
    ('ro', 'go'); ``color`` an RGB tuple 0-1; ``err`` optional symmetric error-bar half height."""
    x: np.ndarray
    y: np.ndarray
    style: str = "line"
    color: tuple = (0.0, 0.0, 0.0)
    width: float = 1.0
    err: np.ndarray | None = None


@dataclass
class Panel:
    """A subplot at ``(row, col)`` spanning ``rowspan`` x ``colspan`` cells of the figure grid."""
    row: int
    col: int
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""
    traces: list = field(default_factory=list)
    xlim: tuple | None = None          # None: tight to the data
    xticks: list | None = None
    xgrid: bool = False
    vlines: list = field(default_factory=list)   # [(x, color)]
    rowspan: int = 1
    colspan: int = 1


@dataclass
class FigureSpec:
    name: str
    nrows: int
    ncols: int
    panels: list = field(default_factory=list)
    font_size: int | None = None


BLACK, RED, GREEN, GRAY = (0, 0, 0), (1, 0, 0), (0, 0.5, 0), (.5, .5, .5)


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def _num(x):
    return None if is_empty(x) else float(np.ravel(x)[0])


def _single_voxel_tseries(v, scan, x, y, z):
    return np.ravel(load_tseries(v, scan, z, None, x, y))


def roi_hits(v, base_coords):
    """The ROIs a click at ``base_coords`` (rounded base voxel) falls on: mrInterrogator's
    ``showROIs`` switch + ``getROICoordinates(view,roinum,0)`` + ``ismember(...,'rows')``. Returns
    a list of ROI structs."""
    from ..core.roi_coords import get_roi_coordinates
    show = str(view_get(v, "showROIs") or "").lower()
    if show == "hide":
        nums = []
    elif show in ("selected", "selected perimeter"):
        nums = list(np.ravel(view_get(v, "currentROI"))) if not is_empty(view_get(v, "currentROI")) else []
    elif show in ("all", "all perimeter"):
        n = view_get(v, "nROIs") or 0
        nums = list(range(1, int(n) + 1))
    elif show in ("group", "group perimeter"):
        g = view_get(v, "roiGroup")
        nums = [] if is_empty(g) else list(np.ravel(g))
    else:
        nums = []
    pt = mround(np.asarray(base_coords, dtype=float)[:3])
    out = []
    for n in nums:
        coords, _ = get_roi_coordinates(v, int(n), 0)
        if coords is not None and np.any(np.all(coords[:3] == pt[:, None], axis=0)):
            out.append(view_get(v, "roi", int(n)))
    return out


# ----------------------------------------------------------------------------------------------
# timecoursePlot
# ----------------------------------------------------------------------------------------------
def time_course_plot(v, overlay_num, scan, x, y, s, roi=None, shift_down=False):
    """timecoursePlot: the voxel's time series with its linear trend, and its FFT."""
    junk = int(view_get(v, "junkFrames", scan))
    nframes = int(view_get(v, "nFrames", scan))
    ts = _single_voxel_tseries(v, scan, x, y, s)
    ts = ts[junk:junk + nframes].astype(float)

    nan_locs = np.flatnonzero(np.isnan(ts))
    if nan_locs.size:
        mlr.disp(f"(timecoursePlot) Found {nan_locs.size} nans in locs: {(nan_locs + 1).tolist()}")
        mlr.disp("(timecoursePlot) Replacing nan points with mean of tSeries")
        m = np.nanmean(ts) if nan_locs.size < ts.size else np.nan
        ts[nan_locs] = m if not np.isnan(m) else 0.0

    model = np.stack([np.arange(1, nframes + 1, dtype=float), np.ones(nframes)], axis=1)
    wgts = np.linalg.lstsq(model, ts, rcond=None)[0]
    fit = model @ wgts

    t = np.arange(1, nframes + 1, dtype=float)
    p1 = Panel(0, 0, title="Voxel: [%i, %i, %i], mean=%0.2f, trend=%0.2f (%% sig change)" % (
        x, y, s, wgts[1], 100 * wgts[0] / wgts[1] if wgts[1] != 0 else np.inf),
        xlabel="Volumes", ylabel="fMRI Signal",
        traces=[Trace(t, ts, "linepoints", BLACK), Trace(t, fit, "line", GRAY)])
    ci = view_get(v, "concatInfo", scan)
    if not is_empty(ci):
        rt = np.atleast_2d(np.asarray(ci.runTransition, dtype=float))
        p1.vlines = [(float(r), RED) for r in rt[1:, 0] - 1]

    ft = np.fft.fft(ts)
    ft[0] = 0
    nh = int(np.floor(nframes / 2)) - 1
    p2 = Panel(1, 0, title="Voxel: [%i %i %i]" % (x, y, s), xlabel="FFT components",
               ylabel="FFT of fMRI Signal",
               traces=[Trace(np.arange(1, nh + 1, dtype=float), np.abs(ft[1:nh + 1]), "linepoints", BLACK)])
    return FigureSpec("timecoursePlot", 2, 1, [p1, p2])


# ----------------------------------------------------------------------------------------------
# corAnalPlot
# ----------------------------------------------------------------------------------------------
def cor_anal_plot(v, overlay_num, scan, x, y, z, roi=None, shift_down=False):
    """corAnalPlot: time series (voxel, or the mean of the first ROI containing the voxel unless
    ``shift_down``), recomputed co/amp/ph, model fit, mean cycle and Fourier spectrum.
    Returns None where MATLAB just returns (zero cycles; frames not divisible by cycles)."""
    for name in ("co", "amp", "ph"):
        if is_empty(view_get(v, name)):
            raise RuntimeError("(corAnalPlot) corAnal must be loaded.")

    ncycles = view_get(v, "ncycles", scan)
    detrend = view_get(v, "detrend", scan)
    spatialnorm = view_get(v, "spatialnorm", scan)
    junk = int(view_get(v, "junkframes", scan))
    nframes = int(view_get(v, "nframes", scan))
    frame_period = float(view_get(v, "framePeriod", scan))
    trig = view_get(v, "trigonometricFunction", scan)

    if is_empty(ncycles) or float(ncycles) == 0:
        mlr.warn("(corAnalPlot) Number of cycles per scan for the corAnal should not be: %i" % (
            0 if is_empty(ncycles) else int(ncycles)))
        return None
    ncycles = int(ncycles)

    if shift_down:
        roi = []
    elif roi:
        mlr.disp("(corAnalPlot) To avoid showing ROI plots, hold shift down when clicking")

    ptseries_ste = None
    if roi:
        r0 = roi[0]
        names = view_get(v, "roiNames") or []
        hits = [i + 1 for i, nm in enumerate(names) if nm == r0.name]   # (viewGet roiNum takes the last match)
        if not hits:
            raise RuntimeError(f"(corAnalPlot) ROI {r0.name} is not loaded in the view")
        rd = load_roi_tseries(v, hits[-1], view_get(v, "curScan"), view_get(v, "curGroup"))
        if rd.n == 0 or is_empty(rd.tSeries):
            raise RuntimeError(f"(corAnalPlot) ROI {rd.name} has no voxels in this scan")
        tseries = rd.tSeries.mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ptseries_ste = np.std(100 * rd.tSeries / tseries.mean(), axis=0) / np.sqrt(rd.n)
        ptseries_ste = ptseries_ste[junk:junk + nframes]
        header = "Times series from roi %s (n=%i)" % (rd.name, rd.n)
    else:
        tseries = _single_voxel_tseries(v, scan, x, y, z)
        header = "Times series from voxel [%i %i %i] " % (x, y, z)
    tseries = tseries[junk:junk + nframes]

    co, amp, ph, ptseries = compute_coranal(tseries, ncycles, detrend, spatialnorm, trig)

    if nframes % ncycles:
        mlr.disp("(corAnalPlot) Scan has %i frames, not evenly divisible by %i cycles" % (nframes, ncycles))
        return None
    nper = nframes // ncycles
    cyc = ptseries.reshape((nper, ncycles), order="F")          # one column per cycle
    single_cycle = cyc.mean(axis=1)
    single_cycle_ste = (cyc.std(axis=1, ddof=1) if ncycles > 1 else np.zeros(nper)) / np.sqrt(ncycles)

    ft = np.fft.fft(ptseries)
    absft = np.abs(ft[:int(mround(len(ft) / 2))])
    signal_amp = absft[ncycles]
    noise_idx = np.arange(int(mround(2 * len(absft) / 3)), len(absft) + 1)   # 1-based
    noise_amp = absft[noise_idx - 1].mean()
    snr = signal_amp / noise_amp

    tt = 2 * np.pi * ncycles / nframes * np.arange(nframes) - ph
    model = amp * (np.cos(tt) if trig == "Cosine" else np.sin(tt))

    ylabel = ("fMRI response (% change in image intensity)" if spatialnorm == "Divide by mean"
              else "fMRI response(arbitrary units)")
    desc = view_get(v, "description", view_get(v, "curScan"))
    title = "%s co=%f amp=%f ph(%s)=%f (%i deg)\n%s" % (header, co, amp, trig, ph,
                                                       int(mround(180 * ph / np.pi)), desc)
    total = nframes * frame_period
    time = np.linspace(frame_period / 2, (nframes - .5) * frame_period, nframes)
    xstep = total / ncycles
    xticks = sorted(set(np.ceil(_colon(0.0, xstep, total)).astype(int).tolist()))   # ceil([0:step:total])
    p1 = Panel(0, 0, title=title, xlabel="Time (sec)", ylabel=ylabel, colspan=3,
               xlim=(float(np.ceil(0)), float(np.ceil(total))), xticks=xticks, xgrid=True,
               traces=[Trace(time, ptseries, "linepoints", BLACK, 1.0, ptseries_ste),
                       Trace(time, model, "line", RED, 1.5)])

    time1 = np.linspace(frame_period / 2, (nper - .5) * frame_period, nper)
    p2 = Panel(1, 0, title="Single cycle with STE across cycles", xlabel="Time (sec)", ylabel=ylabel,
               traces=[Trace(time1, single_cycle, "linepoints", BLACK, 1.0, single_cycle_ste),
                       Trace(time1, model[:nper], "line", RED, 1.5)])
    p3 = Panel(1, 1, colspan=2,
               title="Stimulus (red): %f Noise (Mean of green): %f CNR: %f" % (signal_amp, noise_amp, snr),
               xlabel="Fourier component number", ylabel="Magnitude",
               traces=[Trace(np.arange(len(absft), dtype=float), absft, "linepoints", BLACK),
                       Trace(np.array([float(ncycles)]), np.array([signal_amp]), "circles", RED),
                       Trace((noise_idx - 1).astype(float), absft[noise_idx - 1], "circles", GREEN)])
    return FigureSpec("corAnalPlot", 2, 3, [p1, p2, p3], font_size=14)


# ----------------------------------------------------------------------------------------------
# registry / dispatch
# ----------------------------------------------------------------------------------------------
def time_series_stats_plot(v, overlay_num, scan, x, y, s, roi=None, shift_down=False):
    """timeSeriesStatsPlot: the voxel's time series and FFT (as timecoursePlot, with the overlay values in
    the title) and, if the click is inside a displayed ROI, the ROI's mean time series and FFT in a second
    column."""
    junk = int(view_get(v, "junkFrames", scan))
    nframes = int(view_get(v, "nFrames", scan))
    ts = _single_voxel_tseries(v, scan, x, y, s)[junk:junk + nframes].astype(float)
    title = "Voxel: [%i, %i, %i]" % (x, y, s)
    n_ov = int(view_get(v, "nOverlays") or 0)
    for i in range(1, n_ov + 1):
        data = view_get(v, "overlayData", scan, i)
        val = float(np.asarray(data)[x - 1, y - 1, s - 1]) if not is_empty(data) else float("nan")
        title += " %s=%f" % (view_get(v, "overlayName", i), val)
        if i == 3:
            title += "\n"
    ncols = 2 if roi else 1
    panels = []
    t = np.arange(1, nframes + 1, dtype=float)
    p1 = Panel(0, 0, title=title, xlabel="Volumes", ylabel="fMRI Signal", traces=[Trace(t, ts, "linepoints", BLACK)])
    ci = view_get(v, "concatInfo", scan)
    if not is_empty(ci):
        rt = np.atleast_2d(np.asarray(ci.runTransition, dtype=float))
        p1.vlines = [(float(r), RED) for r in rt[1:, 0] - 1]
    ft = np.fft.fft(ts)
    ft[0] = 0
    half = len(ft) // 2
    p2 = Panel(1, 0, title="Voxel: [%i %i %i]" % (x, y, s), xlabel="FFT components", ylabel="FFT of fMRI Signal",
               traces=[Trace(np.arange(1, half + 1, dtype=float), np.abs(ft[:half]), "linepoints", BLACK)])
    panels = [p1, p2]
    if roi:
        names = view_get(v, "roiNames") or []
        hits = [i + 1 for i, nm in enumerate(names) if nm == roi[0].name]
        rd = load_roi_tseries(v, hits[-1], view_get(v, "curScan"), view_get(v, "curGroup"))
        mean = np.asarray(rd.tSeries, dtype=float).mean(axis=0)
        m = float(np.mean(mean))
        sd = float(np.std(mean, ddof=1)) if mean.size > 1 else 0.0
        ttl = ("Mean tSeries of %s (n=%i)\nMean: %f Median: %f STD: %f mean/std: %f"
               % (rd.name, rd.n, m, float(np.median(mean)), sd, m / sd if sd else float("inf")))
        panels.append(Panel(0, 1, title=ttl, traces=[Trace(np.arange(1, mean.size + 1, dtype=float), mean, "linepoints", BLACK)]))
        f2 = np.fft.fft(mean)
        f2[0] = 0
        h2 = len(f2) // 2
        panels.append(Panel(1, 1, title="Mean FFT of %s" % rd.name,
                            traces=[Trace(np.arange(1, h2 + 1, dtype=float), np.abs(f2[:h2]), "linepoints", BLACK)]))
    return FigureSpec("timecoursePlot", 2, ncols, panels)


INTERROGATORS = {"timecoursePlot": time_course_plot, "corAnalPlot": cor_anal_plot,
                 "timeSeriesStatsPlot": time_series_stats_plot}


def find_interrogator(name):
    """The function for an interrogator name (``which(interrogator)`` in mrInterrogator), or None."""
    return INTERROGATORS.get(str(name).strip())


def run_interrogator(v, name, scan_coords, base_coords=None, shift_down=False):
    """mrInterrogator mouseDownHandler: find the clicked ROIs, call the interrogator with the
    current overlay/scan. Returns its :class:`FigureSpec` (or None)."""
    fn = find_interrogator(name)
    if fn is None:
        mlr.disp("(mrInterrogator) Cannot find interrogator function")
        return None
    roi = roi_hits(v, base_coords) if base_coords is not None else []
    overlay = view_get(v, "currentOverlay")
    scan = view_get(v, "currentScan")
    x, y, z = (int(c) for c in np.ravel(scan_coords)[:3])
    return fn(v, overlay, scan, x, y, z, roi, shift_down=shift_down)
