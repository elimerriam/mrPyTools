"""Interrogator functions (``Plot/timecoursePlot.m``, ``Analysis/CorAnal/corAnalPlot.m``).

An interrogator is called as ``fn(view, overlayNum, scan, x, y, z, roi)`` when the user clicks a
voxel with *Plots > Interrogate Overlay* on (``mrInterrogator.m`` mouseDownHandler). ``roi`` is a
list of the visible ROIs (as ROI structs) that contain the clicked voxel.

MATLAB draws into a figure; here an interrogator returns a :class:`FigureSpec` -- a description of
the panels, traces, titles and labels that any plotting back end (the GUI uses pyqtgraph) can
draw. All numbers are computed here, so they can be tested without Qt. The figure model lives in
plot/figure.py (re-exported here: ``Trace``, ``Panel``, ``FigureSpec``).

An interrogator may act instead of plotting (makeFlat, analysis/makeflat.py, makes a flat base):
it is registered with ``background=True`` (plugins/registry.py ``register_interrogator``; a
function attribute ``background = True`` is still honoured), gets the GUI's job runner as
``runner=`` and never returns a FigureSpec, so no graph window opens for it
(:func:`run_interrogator`).
"""

from __future__ import annotations

import numpy as np

from ..analysis.signalproc import compute_coranal
from ..core.mlr import mlr
from ..core.view import view_get
from ..io.matfile import MatStruct, is_empty
from ..io.tseries import load_roi_tseries, load_tseries
from ..mlab import mround
from ..plugins import registry as _registry
from ..render.rois import _colon
from .figure import BLACK, GRAY, GREEN, RED, FigureSpec, Image, Panel, Text, Trace  # noqa: F401

__all__ = ["Trace", "Panel", "FigureSpec", "Image", "Text", "time_course_plot", "cor_anal_plot",
           "event_related_plot", "event_related_error_bars", "glm_contrast_plot", "getcolor",
           "getsymbol", "INTERROGATORS", "find_interrogator", "run_interrogator",
           "acts_in_background", "set_mouse_down_coords", "roi_hits"]

# getedgecolor's 'gkrbcm' and getsymbol's 'xov^sd<>ph' (jgMatlab): getcolor(i) is
# colors(mod(i,6)+1) and getsymbol(i) is symbols(mod(i,10)+1), both 1-based, so condition 1
# comes out black with a circle, condition 2 red with a down triangle, and so on.
_PLOT_COLORS = {"g": (0, 1, 0), "k": (0, 0, 0), "r": (1, 0, 0),
                "b": (0, 0, 1), "c": (0, 1, 1), "m": (1, 0, 1)}
_COLOR_ORDER = "gkrbcm"
_SYMBOL_ORDER = "xov^sd<>ph"


def getcolor(colornum):
    """``getcolor(colornum)`` as an RGB tuple."""
    return _PLOT_COLORS[_COLOR_ORDER[int(colornum) % len(_COLOR_ORDER)]]


def getsymbol(symbolnum):
    """``getsymbol(symbolnum)``: the MATLAB marker character."""
    return _SYMBOL_ORDER[int(symbolnum) % len(_SYMBOL_ORDER)]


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
        # Deviation (docs/differences.md, "Fixed on purpose"): corAnalPlot.m:49 takes
        # std(100*roi.tSeries/mean(tseries),1,1)/sqrt(n) -- the spread of the voxels' *raw*
        # intensities, scaled by the ROI's grand mean -- and draws it on the detrended percent
        # series of the ROI mean. Voxel baselines differ by tens of percent, so the bars mostly
        # measure that: ~4x too large on the example session's retinotopy (2.9% against 0.74%
        # for 200 voxels). Put each voxel through the same percent conversion as the plotted
        # line and take the standard error across voxels (std normalised by N, as MATLAB's),
        # with n the voxels whose conversion is finite.
        vox = np.asarray(rd.tSeries, dtype=float)[:, junk:junk + nframes].T     # frames x voxels
        with np.errstate(divide="ignore", invalid="ignore"):
            pt_vox = compute_coranal(vox, ncycles, detrend, spatialnorm, trig)[3]
        ok = np.isfinite(pt_vox).all(axis=0)
        ptseries_ste = np.std(pt_vox[:, ok], axis=1) / np.sqrt(ok.sum()) if ok.any() else None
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
# eventRelatedPlot
# ----------------------------------------------------------------------------------------------
def _plot_ehdr(time, ehdr, ehdrste=None, names=None, line=True):
    """plotEhdr: one trace per hemodynamic response, in getcolor/getsymbol order."""
    ehdr = np.atleast_2d(np.asarray(ehdr, dtype=float))
    ste = None if ehdrste is None else np.atleast_2d(np.asarray(ehdrste, dtype=float))
    traces = []
    for i in range(ehdr.shape[0]):
        label = ""
        if names is not None and i < len(names):          # MATLAB's legend() just warns if short
            label = str(names[i])
        traces.append(Trace(np.asarray(time, dtype=float), ehdr[i],
                            "linepoints" if line else "points", getcolor(i + 1),
                            err=None if ste is None else ste[i], symbol=getsymbol(i + 1),
                            label=label))
    return traces


def _roi_num_by_name(v, name):
    """The view's ROI number for a name (viewGet roiNum takes the last match), or None."""
    names = view_get(v, "roiNames") or []
    hits = [i + 1 for i, nm in enumerate(names) if nm == name]
    return hits[-1] if hits else None


def _cells(x) -> list:
    """A MATLAB cell array -- or the plain Python list the driver builds -- as a list.

    ``np.asarray`` on a list of equal-length vectors would silently make a 2-D array and lose
    the per-condition grouping, so lists are passed through untouched."""
    if is_empty(x):
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    return [x]


def event_related_plot(v, overlay_num, scan, x, y, s, roi=None, shift_down=False, *,
                       error_bars=False):
    """eventRelatedPlot: the voxel's time series with the stimulus times, its estimated
    hemodynamic responses with standard errors, and (when the click is in an ROI) the mean
    response over the ROI voxels that beat the overlay's r2 cutoff.

    ``error_bars``: also what MATLAB's 'Compute error bars' button draws into the ROI panel
    (:func:`event_related_error_bars`: the ROI's mean time series deconvolved with the
    analysis' own design, with standard errors); the button itself is not in the graph window.

    Returns None where MATLAB just returns (no analysis, or none for this scan)."""
    from ..analysis.eventrelated import gethdr
    analysis = view_get(v, "analysis")
    d_cell = None if is_empty(analysis) else analysis.get("d") if "d" in analysis else None
    d = None
    items = _cells(d_cell)
    if len(items) >= scan:
        d = items[scan - 1]
    else:
        mlr.disp(f"(eventRelatedPlot) Event related not for scan {scan}")
        return None
    if is_empty(d):
        mlr.warn(f"(eventRelatedPlot) Could not find d structure for scan {scan}. Has eventRelated "
                 "been run for this scan?")
        return None
    r2_data = np.asarray(_overlay_data(analysis, scan))

    if shift_down:
        roi = []
    elif roi:
        mlr.disp("(eventRelatedPlot) To avoid showing ROI plots, hold shift down when clicking")

    # of several overlapping ROIs show only the smallest (usually the one inside the other)
    roi, roi_coords = list(roi or []), []
    kept = []
    for r in roi:
        num = _roi_num_by_name(v, r.name)
        if num is None:
            # MATLAB hands the ROI struct straight to getROICoordinates; here the view's copy is
            # looked up by name, so an ROI that is not loaded is skipped rather than counted as
            # an empty one (which would otherwise always win the "smallest" test below)
            mlr.disp(f"(eventRelatedPlot) ROI {r.name} is not loaded in the view; skipping it")
            continue
        kept.append(r)
        roi_coords.append(get_roi_coordinates_for(v, num, scan))
    roi = kept
    if len(roi) > 1:
        sizes = [0 if c is None else c.shape[1] for c in roi_coords]
        k = int(np.argmin(sizes))
        mlr.disp("(eventRelatedPlot) Showing the ROI average for the smallest of overlapping ROIs. "
                 "If you want a different ROI then Select it and show only that ROI")
        roi, roi_coords = [roi[k]], [roi_coords[k]]

    cutoffr2 = _num(view_get(v, "overlayMin"))
    cutoffr2 = -np.inf if cutoffr2 is None else cutoffr2

    stim_names = [str(n) for n in _cells(d.get("stimNames"))] \
        if "stimNames" in d and not is_empty(d.get("stimNames")) else None
    n_hdr = int(_num(d.nhdr))

    # --- the voxel's estimated responses (MATLAB subplot(2,2,3))
    ehdr, time, ehdrste = gethdr(d, x, y, s)
    r2 = float(r2_data[x - 1, y - 1, s - 1])
    p_hdr = Panel(1, 0, title="Voxel (%i,%i,%i): r2=%0.3f" % (x, y, s, r2),
                  xlabel="Time (sec)", ylabel="% Signal change",
                  xlim=(0.0, float(np.max(time))), legend=stim_names is not None,
                  traces=_plot_ehdr(time, ehdr, ehdrste, stim_names))

    # --- the time series with the stimulus times (MATLAB subplot(2,2,1:2))
    junk = int(view_get(v, "junkFrames", scan))
    nframes = int(view_get(v, "nFrames", scan))
    ts = _single_voxel_tseries(v, scan, x, y, s)[junk:junk + nframes].astype(float)
    p_ts = Panel(0, 0, colspan=2, xlabel="Volume number", ylabel="MRI signal", legend=True,
                 traces=[Trace(np.arange(1, ts.size + 1, dtype=float), ts, "linepoints", BLACK,
                               label="TSeries")])
    stimvol = [np.asarray(c, dtype=float).ravel()
               for c in (_cells(d.get("stimvol")) if "stimvol" in d else [])]
    for i, vols in enumerate(stimvol[:n_hdr]):
        col = getcolor(i + 1)
        name = stim_names[i] if stim_names and i < len(stim_names) else str(i + 1)
        p_ts.vlines += [(float(t), col) for t in vols]
        # a zero-length trace carries the legend entry for the vlines
        p_ts.traces.append(Trace(np.zeros(0), np.zeros(0), "line", col,
                                 label="%s (n=%i)" % (name, vols.size)))

    panels = [p_ts, p_hdr]

    # --- the ROI mean (MATLAB subplot(2,2,4))
    for r, coords in zip(roi, roi_coords):
        n_total = 0 if coords is None else coords.shape[1]
        ehdrs = []
        for vox in range(n_total):
            xi, yi, si = (int(c) for c in coords[:3, vox])
            if r2_data[xi - 1, yi - 1, si - 1] >= cutoffr2:
                ehdrs.append(np.asarray(gethdr(d, xi, yi, si)[0], dtype=float))
        p_roi = Panel(1, 1, title="%s (n=%i/%i)" % (r.name, len(ehdrs), n_total),
                      xlabel="Time (sec)", ylabel="% Signal change",
                      traces=_plot_ehdr(time, np.mean(ehdrs, axis=0), None, stim_names)
                      if ehdrs else [])
        if error_bars:
            # MATLAB's callback draws into subplot(2,2,4), whose earlier lines stay (hold on)
            er = event_related_error_bars(v, scan, r, cutoffr2, analysis=analysis)
            if er is not None:
                p_roi.traces = list(p_roi.traces) + _plot_ehdr(er.time, er.ehdr, er.ehdrste,
                                                               stim_names)
        panels.append(p_roi)

    return FigureSpec("eventRelatedPlot", 2, 2, panels)


def event_related_error_bars(v, scan, roi, cutoffr2=None, *, analysis=None):
    """eventRelatedPlot's 'Compute error bars' (eventRelatedPlotComputeErrorBars,
    eventRelatedPlot.m:353-414): the time series of the ROI's voxels whose r2 (the analysis'
    first overlay) is above ``cutoffr2`` (None: the overlay's Min, viewGet overlayMin; strictly
    above, as MATLAB's ``>``) averaged into one, then deconvolved with the analysis' own design
    -- getr2timecourse with ``d.scm`` (plot/projectionplot.py get_r2_timecourse) -- whose
    standard errors come from the inverse of the design covariance and the residual. Since the
    design is the one the analysis stored, the error bars follow how the analysis was computed:
    the model detrended like the data by default, MATLAB's model with ``matlab=True`` (the
    analysis' params.mrpytoolsStatistics says which; docs/differences.md "The model detrended
    like the data").

    ``roi``: an ROI struct (the click's), name or number of a loaded ROI (one that is not
    loaded: a message, None); ``analysis``: default the view's current one. Returns a MatStruct
    -- ``time``, ``ehdr`` and ``ehdrste`` (nhdr x hdrlen), ``r2``, ``covar`` (pinv(scm'*scm)),
    ``roiName``, ``n`` (voxels averaged), ``meanTimecourse`` -- or None when no voxel is above
    the cutoff, after the message MATLAB has for it ('(eventRelatedPlot) No voxels met r2 >
    ...', eventRelatedPlot.m:396), which MATLAB itself never prints: it fails first, at :394
    (``yowsa = meanTimecourse``, undefined when no voxel passed). Fixed: the series' junk frames
    are dropped (loadROITSeries returns every frame; MATLAB's getr2 fails on a scan with junk
    frames, the design having one row per frame after them)."""
    from .projectionplot import get_r2_timecourse
    if analysis is None:
        analysis = view_get(v, "analysis")
    items = _cells(None if is_empty(analysis) else analysis.get("d") if "d" in analysis else None)
    d = items[scan - 1] if len(items) >= scan else None
    if is_empty(d):
        mlr.disp(f"(eventRelatedPlot) Event related not for scan {scan}")
        return None
    r2_data = np.asarray(_overlay_data(analysis, scan))
    if cutoffr2 is None:
        cutoffr2 = _num(view_get(v, "overlayMin"))
        cutoffr2 = -np.inf if cutoffr2 is None else cutoffr2
    if isinstance(roi, (MatStruct, dict)) and "name" in roi:
        label = str(roi["name"])
        roi_num = _roi_num_by_name(v, roi["name"])
    elif isinstance(roi, str):
        label = roi
        roi_num = _roi_num_by_name(v, roi)
    else:
        label = str(roi)
        roi_num = int(roi)
        n_rois = len(view_get(v, "roiNames") or [])
        if not 1 <= roi_num <= n_rois:
            roi_num = None
    if roi_num is None:
        mlr.disp(f"(eventRelatedPlot) ROI {label} is not loaded in the view")
        return None
    mlr.disp("(eventRelatedPlot) Computing error bars over stimulus repetitions (i.e. averaging "
             "together all voxels that meet the r2 cutoff to form a single timecourse and then "
             "computing error bars using the inverse of the design covariance matrix)")
    rd = load_roi_tseries(v, roi_num, scan, view_get(v, "curGroup"))
    coords = np.asarray(rd.scanCoords) if not is_empty(rd.get("scanCoords")) \
        else np.zeros((3, 0))
    tseries = np.atleast_2d(np.asarray(rd.tSeries, dtype=float)) if coords.shape[1] \
        else np.zeros((0, 0))
    keep = [k for k in range(coords.shape[1])
            if r2_data[int(coords[0, k]) - 1, int(coords[1, k]) - 1, int(coords[2, k]) - 1]
            > cutoffr2]
    if not keep:
        mlr.disp("(eventRelatedPlot) No voxels met r2 > %0.3f" % cutoffr2)
        return None
    scm = np.asarray(d.scm, dtype=float)
    junk = int(view_get(v, "junkFrames", scan) or 0)
    mean_tc = tseries[keep].mean(axis=0)[junk:junk + scm.shape[0]]
    er = get_r2_timecourse(mean_tc, d.nhdr, d.hdrlen, scm, d.tr, verbose=False)
    out = MatStruct()
    out.time = np.asarray(er.time, dtype=float)
    out.ehdr = np.asarray(er.ehdr, dtype=float)[0]
    out.ehdrste = np.asarray(er.ehdrste, dtype=float)[0]
    out.r2 = float(np.asarray(er.r2, dtype=float)[0])
    out.covar = np.linalg.pinv(scm.T @ scm)
    out.roiName = str(rd.name)
    out.n = len(keep)
    out.meanTimecourse = mean_tc
    return out


def _overlay_data(analysis, scan):
    """``analysis.overlays(1).data{scan}``."""
    overlays = analysis.overlays
    first = overlays if isinstance(overlays, MatStruct) else list(overlays)[0]
    return _cells(first.data)[scan - 1]


def get_roi_coordinates_for(v, roi_num, scan):
    """getROICoordinates(view, roi, scan): the ROI's voxels in the scan's frame (3 x n)."""
    from ..core.roi_coords import get_roi_coordinates
    coords, _ = get_roi_coordinates(v, int(roi_num), scan)
    return coords


# ----------------------------------------------------------------------------------------------
# glmContrastPlot
# ----------------------------------------------------------------------------------------------
def _plot_econtrast(econt, econtste=None):
    """plotEcontrast: grouped bars of the beta weights, one group per HRF component.

    MATLAB draws ``bar(econt')`` with ``econt`` nhdr x hdrlen, so the groups run over HRF
    components and the bars within a group over conditions. With a single component (the usual
    canonical-HRF case) that is one bar per condition and the x axis is labelled 'contrast'.
    """
    econt = np.atleast_2d(np.asarray(econt, dtype=float))
    ste = None if econtste is None else np.atleast_2d(np.asarray(econtste, dtype=float))
    n_hdr, hdrlen = econt.shape
    label = "contrast" if hdrlen == 1 else "hrf component"
    traces = []
    if hdrlen == 1:                                   # MATLAB transposes, one bar per condition
        x = np.arange(1, n_hdr + 1, dtype=float)
        traces.append(Trace(x, econt[:, 0], "bars", getcolor(1), width=0.8,
                            err=None if ste is None else ste[:, 0]))
    else:
        w = 0.8 / n_hdr
        for i in range(n_hdr):
            offset = (i - (n_hdr - 1) / 2.0) * w
            x = np.arange(1, hdrlen + 1, dtype=float) + offset
            traces.append(Trace(x, econt[i], "bars", getcolor(i + 1), width=w,
                                err=None if ste is None else ste[i]))
    n = max(econt.shape)
    return traces, label, (0.5, n + 0.5)


def _deconv_params(sp):
    """glmContrastPlot's reconstruction: the same stimulus variable, but triggered on the
    *start* segment only (segmentNum = segmentBegin, segmentEnd dropped), so the GLM's modelled
    time course can be deconvolved into stimulus-triggered averages."""
    var = sp.stimvolVarInfo if "stimvolVarInfo" in sp and not is_empty(sp.stimvolVarInfo) else sp
    if "segmentBegin" not in var:
        return None
    out = var.copy(deep=False)
    out.segmentNum = var.segmentBegin
    for f in ("segmentBegin", "segmentEnd"):
        if f in out:
            delattr(out, f)
    return out


def glm_contrast_plot(v, overlay_num, scan, x, y, s, roi=None, shift_down=False):
    """glmContrastPlot: the GLM's beta weights as bars, the modelled response, and -- when a
    deconvolution (erAnal) of the same conditions is also loaded -- its estimated responses
    underneath, plus the ROI means of both.

    Returns None where MATLAB just returns (no analysis for this scan).

    The modelled response deconvolves the GLM's fitted time course with a design rebuilt from
    the stimfiles (glmContrastPlot.m:60-73); its events follow how the analysis was computed
    (eventrelated.py ``analysis_matlab_mode``): MATLAB's getStimvol (``matlab=True``) for an
    analysis MATLAB made (no ``mrpytoolsStatistics`` record) or one recording 'matlab' -- so a
    concatenation with a run lacking its stimfile, whose events MATLAB took in order, is drawn
    with those events instead of refused, with a warning once per analysis and scan
    (``note_matlab_events``) --, the port's otherwise."""
    from ..analysis.eventrelated import (analysis_matlab_mode, gethdr, load_scan, make_scm,
                                         note_matlab_events)
    from ..analysis.stimvol import get_stimvol
    analysis = view_get(v, "analysis")
    items = _cells(None if is_empty(analysis) else analysis.get("d") if "d" in analysis else None)
    d = items[scan - 1] if len(items) >= scan else None
    if is_empty(d):
        mlr.disp(f"(glmContrastPlot) Event related not for scan {scan}")
        return None
    r2_data = np.asarray(_overlay_data(analysis, scan))

    # a deconvolution analysis of the same scan, if one is loaded, for the bottom panel
    der = None
    for anum in range(1, int(view_get(v, "nAnalyses") or 0) + 1):
        if view_get(v, "analysisType", anum) == "erAnal":
            er = view_get(v, "analysis", anum)
            er_items = _cells(er.get("d") if "d" in er else None)
            der = er_items[scan - 1] if len(er_items) >= scan else None

    roi, roi_coords = list(roi or []), []
    kept = []
    for r in roi:
        num = _roi_num_by_name(v, r.name)
        if num is None:
            mlr.disp(f"(glmContrastPlot) ROI {r.name} is not loaded in the view; skipping it")
            continue
        kept.append(r)
        roi_coords.append(get_roi_coordinates_for(v, num, scan))
    roi = kept
    cutoffr2 = _num(view_get(v, "overlayMin"))
    cutoffr2 = -np.inf if cutoffr2 is None else cutoffr2

    stim_names = [str(n) for n in _cells(d.get("stimNames"))] \
        if "stimNames" in d and not is_empty(d.get("stimNames")) else None

    # the modelled response: deconvolve the GLM's fitted time course when the design allows it
    sp = _cells(analysis.params.scanParams)[scan - 1] if "params" in analysis else None
    ehdr = time = ehdrste = None
    ehdr_title = "Scaled HRF"
    deconv_var = None if is_empty(sp) else _deconv_params(sp)
    if deconv_var is not None:
        scm = np.asarray(d.scm, dtype=float)
        if scm.shape[1] == np.asarray(d.ehdr).shape[3]:
            # the events as the analysis' betas were fitted to them: an analysis MATLAB made (no
            # record) or one recording MATLAB's statistics gets MATLAB's getStimvol -- a
            # concatenation with a run lacking its stimfile is then not refused (said once)
            group = view_get(v, "curGroup")
            dglm = load_scan(v, scan, group, 0)
            events_matlab = analysis_matlab_mode(analysis.get("params"))
            if events_matlab:
                note_matlab_events(dglm, "glmContrastPlot", analysis, scan, group)
            dglm = get_stimvol(dglm, deconv_var, matlab=True if events_matlab else None)
            dglm = make_scm(dglm)
            betas = np.asarray(d.ehdr)[x - 1, y - 1, s - 1].astype(float).reshape(-1)
            est_timecourse = scm @ betas
            est_responses = np.linalg.pinv(np.asarray(dglm.scm, dtype=float)) @ \
                (est_timecourse - est_timecourse.mean())
            n_hdr, hdrlen = int(dglm.nhdr), int(dglm.hdrlen)
            ehdr = est_responses.reshape(n_hdr, hdrlen)
            tr = float(dglm.tr)
            time = np.arange(tr / 2.0, hdrlen * tr + tr / 4.0, tr)[:hdrlen]
            ehdr_title = "GLM modeled response"
    if ehdr is None:
        ehdr, time, ehdrste = gethdr(d, x, y, s)

    panels = []
    # --- the voxel's beta weights (MATLAB subplot(3,2,1))
    # index, then convert: converting a whole float32 ehdr first costs a full float64 copy
    econt = np.asarray(d.ehdr)[x - 1, y - 1, s - 1].astype(float)
    econtste = np.asarray(d.ehdrste)[x - 1, y - 1, s - 1].astype(float) \
        if "ehdrste" in d and not is_empty(d.get("ehdrste")) else None
    traces, xlabel, xlim = _plot_econtrast(econt, econtste)
    panels.append(Panel(0, 0, xlabel=xlabel, ylabel="beta", xlim=xlim, traces=traces))

    # --- the modelled response (MATLAB subplot(3,2,3))
    r2 = float(r2_data[x - 1, y - 1, s - 1])
    p_hdr = Panel(1, 0, title="%s: (%i,%i,%i): r2=%0.3f" % (ehdr_title, x, y, s, r2),
                  xlabel="Time (sec)", ylabel="% Signal change",
                  xlim=(0.0, float(np.max(time))), legend=stim_names is not None)

    # --- the deconvolution underneath (MATLAB subplot(3,2,5))
    if der is not None and not is_empty(der) and \
            len(_cells(der.get("stimvol"))) == len(_cells(d.get("stimvol"))):
        deconv_ehdr, deconv_time, deconv_ste = gethdr(der, x, y, s)
        deconv_ehdr = np.atleast_2d(np.asarray(deconv_ehdr, dtype=float))
        e2 = np.atleast_2d(np.asarray(ehdr, dtype=float))
        # the glm estimates the response *before* mean subtraction (its columns are demeaned),
        # so shift the deconvolution to match
        if e2.shape[0] == deconv_ehdr.shape[0]:
            deconv_ehdr = deconv_ehdr - e2.mean(axis=1, keepdims=True)
        else:
            deconv_ehdr = deconv_ehdr - e2.mean()
        display_len = min(deconv_ehdr.shape[1], e2.shape[1])
        ehdr = e2[:, :display_len]
        time = np.asarray(time)[:display_len]
        p_hdr.xlim = (0.0, float(np.max(time)))
        names = [str(n) for n in _cells(der.get("stimNames"))] \
            if "stimNames" in der and not is_empty(der.get("stimNames")) else None
        panels.append(Panel(2, 0, title="Deconvolution", xlabel="Time (sec)",
                            ylabel="% Signal change", legend=names is not None,
                            traces=_plot_ehdr(deconv_time, deconv_ehdr, deconv_ste, names)))
    p_hdr.traces = _plot_ehdr(time, ehdr, ehdrste, stim_names)
    panels.append(p_hdr)

    # --- the ROI means (MATLAB subplot(3,2,2) and (3,2,4))
    for r, coords in zip(roi, roi_coords):
        n_total = 0 if coords is None else coords.shape[1]
        hdrs, conts = [], []
        for vox in range(n_total):
            xi, yi, si = (int(c) for c in coords[:3, vox])
            if r2_data[xi - 1, yi - 1, si - 1] >= cutoffr2:
                hdrs.append(np.asarray(gethdr(d, xi, yi, si)[0], dtype=float))
                conts.append(np.asarray(d.ehdr)[xi - 1, yi - 1, si - 1].astype(float))
        roin = len(hdrs)
        title = "%s (n=%i/%i)" % (r.name, roin, n_total)
        if hdrs:
            # Deviation (docs/differences.md, "Fixed on purpose"): glmContrastPlot.m divides the
            # std over the roin voxels that pass the r2 cutoff by sqrt(n_total), *every* voxel in
            # the ROI, which shrinks the error bars by sqrt(roin/n_total). Divide by sqrt(roin),
            # the n the std was taken over. std normalises by N-1 as MATLAB's; with a single
            # voxel MATLAB's mean/std run over *conditions* instead (the first non-singleton
            # dimension), whereas here the mean stays that voxel's values with zero-width bars.
            denom = np.sqrt(roin)
            ddof = 1 if len(hdrs) > 1 else 0
            cont_ste = np.std(conts, axis=0, ddof=ddof) / denom
            hdr_ste = np.std(hdrs, axis=0, ddof=ddof) / denom
            bars, xlabel, xlim = _plot_econtrast(np.mean(conts, axis=0), cont_ste)
            panels.append(Panel(0, 1, xlabel=xlabel, ylabel="beta", xlim=xlim, traces=bars))
            panels.append(Panel(1, 1, title=title, xlabel="Time (sec)", ylabel="% Signal change",
                                traces=_plot_ehdr(np.asarray(gethdr(d, *coords[:3, 0])[1]),
                                                  np.mean(hdrs, axis=0), hdr_ste, stim_names)))
        else:
            panels.append(Panel(1, 1, title=title, xlabel="Time (sec)", ylabel="% Signal change"))

    return FigureSpec("glmContrastPlot", 3, 2, panels)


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
        # Deviation (docs/differences.md, "Fixed on purpose"): timeSeriesStatsPlot.m averages,
        # plots and FFTs the ROI over *every* frame, junk frames included, while the voxel panel
        # and the timeSeriesStats overlays drop them; a few bright pre-steady-state frames then
        # inflate the STD several-fold. Use the same frames as the voxel. (MATLAB's
        # mean(roi.tSeries) of a one-voxel ROI also averages over time; here it is over voxels.)
        rts = np.atleast_2d(np.asarray(rd.tSeries, dtype=float))[:, junk:junk + nframes]
        mean = rts.mean(axis=0)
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


# Interrogator functions by name: the analysis registry's table (plugins/registry.py), not a copy.
# The built-in ones are registered in plugins/builtin.py, in the order of the interrogator popup;
# analyses and plugins add theirs with register_interrogator or their AnalysisType.
INTERROGATORS = _registry.INTERROGATORS


def find_interrogator(name):
    """The function for an interrogator name (``which(interrogator)`` in mrInterrogator), or
    None: a lookup in the analysis registry."""
    return _registry.find_interrogator(name)


def set_mouse_down_coords(v, scan_coords=None, base_coords=None):
    """mrInterrogator mouseDownHandler's first lines: keep the clicked base and scan
    coordinates in ``MLR.interrogator{viewNum}`` for viewGet 'mouseDownBaseCoords' /
    'mouseDownScanCoords' (1 x 3; [nan nan nan] when there are none, e.g. outside the scan)."""
    vn = view_get(v, "viewNum")
    if vn is None:
        return
    state = mlr.interrogator.get(vn)
    if not isinstance(state, dict):
        state = mlr.interrogator[vn] = {}
    nan3 = np.full((1, 3), np.nan)
    state["mouseDownBaseCoords"] = nan3 if base_coords is None else \
        np.asarray(base_coords, dtype=float).ravel()[:3].reshape(1, 3)
    state["mouseDownScanCoords"] = nan3 if scan_coords is None else \
        np.asarray(scan_coords, dtype=float).ravel()[:3].reshape(1, 3)


def run_interrogator(v, name, scan_coords, base_coords=None, shift_down=False, runner=None):
    """mrInterrogator mouseDownHandler: remember the clicked coordinates (viewGet
    'mouseDownBaseCoords' / 'mouseDownScanCoords'), find the clicked ROIs, call the interrogator
    with the current overlay/scan. Returns what it returns: a :class:`FigureSpec` (or None) for
    an interrogator that plots.

    An interrogator that acts instead (makeFlat: registered with ``background=True``) is also
    given ``runner=`` (the GUI's job runner, core/jobs.py; None without a GUI) and returns None,
    the started BackgroundJob or what it installed -- never a figure."""
    set_mouse_down_coords(v, scan_coords, base_coords)
    fn = find_interrogator(name)
    if fn is None:
        mlr.disp("(mrInterrogator) Cannot find interrogator function")
        return None
    roi = roi_hits(v, base_coords) if base_coords is not None else []
    overlay = view_get(v, "currentOverlay")
    scan = view_get(v, "currentScan")
    x, y, z = (int(c) for c in np.ravel(scan_coords)[:3])
    if acts_in_background(name):
        return fn(v, overlay, scan, x, y, z, roi, shift_down=shift_down, runner=runner)
    return fn(v, overlay, scan, x, y, z, roi, shift_down=shift_down)


def acts_in_background(name) -> bool:
    """True for an interrogator that acts rather than plots (makeFlat): registered with
    ``background=True`` (plugins/registry.py), or -- the older convention, still honoured -- a
    function with the attribute ``background = True``. The GUI gives it its job runner and opens
    no graph window for it."""
    return _registry.interrogator_acts(name)
