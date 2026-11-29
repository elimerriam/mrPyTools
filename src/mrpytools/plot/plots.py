"""The Plots menu's plots (mrLoadRetGUI.m's Plots callbacks): ``Plot/plotMeanTSeries.m``,
``Plot/plotMeanFourierAmp.m`` (with its dispFourierAmp) and
``Analysis/MotionComp/dispmotioncorrect.m``.

Each plot function computes a :class:`~mrpytools.plot.figure.FigureSpec` (the numbers are tested
without Qt), shows it with ``mlr.ui.show_figure`` -- MATLAB's ``selectGraphWin`` -- unless
``show=False``, and returns it. The ``*_command`` functions are the menu items' callbacks
(registered in plugins/builtin.py): they pick the ROIs and scans as mrLoadRetGUI.m does and call
the plot.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from ..analysis.signalproc import _index_list, _set_group, mean_tseries, tseries_roi
from ..core.mlr import mlr
from ..core.view import view_get
from ..io.matfile import as_list, is_empty
from ..mlab import num2str
from .figure import BLACK, GRAY, RED, FigureSpec, Panel, Trace, MATLAB_COLORS

__all__ = ["select_scans", "plot_mean_tseries", "plot_mean_fourier_amp", "disp_fourier_amp",
           "dispmotioncorrect", "motion_correction_angles", "mean_tseries_command",
           "mean_fourier_amp_command", "motion_correction_command"]


def _linspace(d1, d2, n):
    """MATLAB's ``linspace(d1, d2, n)`` (its formula, endpoints exact)."""
    from ..flatmesh.mesh import matlab_linspace
    return matlab_linspace(d1, d2, n)


def _show(spec, show):
    if show:
        mlr.ui.show_figure(spec)
    return spec


# ----------------------------------------------------------------------------------------------
# selectInList(view,'scans')
# ----------------------------------------------------------------------------------------------
def select_scans(v, group_num=None, title=None) -> list:
    """``selectInList(view,'scans')``: the scans chosen in a list of '<n>:<description>
    (<tseries file>)' entries plus 'All' (when there is more than one scan), the current scan
    ticked. Returns the scan numbers ('All' gives every scan), or [] when the dialog was
    cancelled or nothing was chosen (without a GUI: [])."""
    if group_num is None or is_empty(group_num):
        group_num = view_get(v, "currentGroup")
    n = int(view_get(v, "nScans", group_num) or 0)
    if n == 0:
        mlr.warn("(selectInList) No Scans found!")
        return []
    names = ["%i:%s (%s)" % (i, view_get(v, "description", i, group_num),
                             view_get(v, "tSeriesFile", i, group_num)) for i in range(1, n + 1)]
    if n > 1:
        names.append("All")
    cur = view_get(v, "currentScan")
    pre = [int(cur)] if not is_empty(cur) else []
    chosen = mlr.ui.select_from_list(title or "Choose Scans", names, pre)
    chosen = _index_list(chosen)
    if not chosen:
        return []
    if n > 1 and (n + 1) in chosen:
        return list(range(1, n + 1))
    return sorted(c for c in chosen if 1 <= c <= n)


def _roi_names(v, roi_list):
    return [view_get(v, "roiName", r) for r in roi_list]


# ----------------------------------------------------------------------------------------------
# plotMeanTSeries
# ----------------------------------------------------------------------------------------------
def plot_mean_tseries(v, group_num=None, roi_list=None, scan_list=None, *, show=True,
                      **options):
    """``plotMeanTSeries(view, groupNum, roiList, scanList, [param, value...])``: the mean time
    series of each ROI in each scan (meanTSeries: percentTSeries' defaults -- highpass
    detrending, divided by the mean, in percent -- unless ``options`` say otherwise), one panel
    per ROI (columns) and scan (rows), time ``linspace(framePeriod, nFrames*framePeriod,
    nFrames)``, x limits ``ceil([0 nFrames*framePeriod])``. An ROI without voxels in a scan's
    slices gets no panel (one with voxels in its slices but none within the field of view gets a
    titled, empty panel: meanTSeries' NaNs, as in MATLAB). Defaults as MATLAB: the current
    group, every ROI, every scan (also for an empty list -- so 'Current ROI' with no ROI
    selected plots them all, as in MATLAB)."""
    group_num = _set_group(v, group_num)
    rois = _index_list(roi_list) or list(range(1, int(view_get(v, "numberofROIs") or 0) + 1))
    scans = _index_list(scan_list) or list(range(1, int(view_get(v, "nScans", group_num) or 0) + 1))
    tseries = mean_tseries(v, group_num, rois, scans, **options)
    spec = FigureSpec("Mean timeseries, group %s" % view_get(v, "groupName", group_num),
                      nrows=max(len(scans), 1), ncols=max(len(rois), 1))
    for i, name in enumerate(_roi_names(v, rois)):
        for j, scan in enumerate(scans):
            ts = tseries[i][j]
            if ts is None or np.size(ts) == 0:
                continue
            nframes = int(view_get(v, "nFrames", scan, group_num))
            frame_period = float(view_get(v, "framePeriod", scan, group_num))
            time = _linspace(frame_period, nframes * frame_period, nframes)
            spec.panels.append(Panel(
                j, i, title="%s Scan %i" % (name, scan), xlabel="Time (sec)",
                ylabel="fMRI response", xlim=(0.0, float(math.ceil(nframes * frame_period))),
                traces=[Trace(time, np.asarray(ts, dtype=float), "linepoints", BLACK)]))
    return _show(spec, show)


# ----------------------------------------------------------------------------------------------
# plotMeanFourierAmp
# ----------------------------------------------------------------------------------------------
def _nanmean(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def _sprintf_f(digits, x) -> str:
    """MATLAB's ``sprintf('%0.<digits>f', x)``: 'NaN', 'Inf' and '-Inf' as MATLAB spells them
    (Python's '%f' gives 'nan' and 'inf')."""
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return "%0.*f" % (digits, x)


def _divide(a, b) -> float:
    """MATLAB's ``a/b`` for doubles: x/0 is +-Inf, 0/0 NaN (no exception)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.float64(a) / np.float64(b))


def disp_fourier_amp(ffts, nframes, frame_period, group_name, scan_num, ncycles, roi_name,
                     description=""):
    """plotMeanFourierAmp's dispFourierAmp, without the drawing: the mean over voxels of the
    Fourier amplitudes ``ffts`` (nFrames x nVoxels, ``abs(fft(tseries))``) divided by nFrames/2,
    for the first floor(nFrames/2) frequencies ``(0:nFrames-1)/(nFrames*framePeriod)``; the noise
    is the top third of those frequencies (from ``ceil(n*2/3)``); the signal is component
    ``ncycles(scanNum)+1`` when the scan's ncycles is positive. ``ncycles`` is a sequence indexed
    by scan number (1-based). Returns a :class:`Panel` (row and column 0) and its maximum
    amplitude (MATLAB's ``axis tight`` top, for the common y limits)."""
    ffts = np.asarray(ffts, dtype=float)
    if ffts.ndim == 1:
        ffts = ffts[:, None]
    half = nframes // 2
    meanfft = _nanmean(ffts, axis=1) / (nframes / 2)
    frequencies = np.arange(nframes, dtype=float) / (nframes * frame_period)
    meanfft = meanfft[:half]
    frequencies = frequencies[:half]
    n = meanfft.size
    noise_idx = np.arange(int(math.ceil(n * 2 / 3)), n + 1)          # 1-based
    noise_idx = noise_idx[noise_idx >= 1]
    noise_amp = meanfft[noise_idx - 1]
    mean_noise = float(_nanmean(noise_amp)) if noise_amp.size else float("nan")
    lowest_noise_freq = float(frequencies[noise_idx.min() - 1]) if noise_idx.size else float("nan")
    noise_freqs = frequencies[noise_idx - 1]
    scan_first = int(np.ravel(scan_num)[0])
    nc = int(ncycles[scan_first - 1]) if 0 < scan_first <= len(ncycles) else 0
    signal_freq = signal_amp = 0.0
    if nc > 0 and nc + 1 <= n:              # (beyond the spectrum MATLAB errors; no signal here)
        signal_freq = float(frequencies[nc])
        signal_amp = float(meanfft[nc])
    scan_str = num2str(np.ravel(np.asarray(scan_num, dtype=float)))  # num2str: '1  2' for two
    header = "%s group: %s scan: %s roi: %s" % (description, group_name, scan_str, roi_name)
    traces = [Trace(frequencies, meanfft, "linepoints", BLACK, 1.0),
              Trace(noise_freqs, noise_amp, "circles", GRAY)]
    if signal_freq != 0:
        traces.append(Trace(np.array([signal_freq]), np.array([signal_amp]), "circles", RED))
        header += ("\nSignal (%s Hz) = %s Noise (%sHz and above) = %s SNR=%s"
                   % (_sprintf_f(4, signal_freq), _sprintf_f(2, signal_amp),
                      _sprintf_f(4, lowest_noise_freq), _sprintf_f(2, mean_noise),
                      _sprintf_f(3, _divide(signal_amp, mean_noise))))
    else:
        header += "\nNoise (%sHz and above) = %s" % (_sprintf_f(4, lowest_noise_freq),
                                                     _sprintf_f(2, mean_noise))
    finite = meanfft[np.isfinite(meanfft)]
    maxy = float(finite.max()) if finite.size else float("nan")
    xlim = (float(frequencies[0]), float(frequencies[-1])) if n > 1 else None    # axis tight
    panel = Panel(0, 0, title=header, xlabel="Frequency (Hz)", ylabel="Fourier Amplitude",
                  traces=traces, xlim=xlim)
    return panel, maxy


def _analysis_ncycles(v, scans):
    """``ncycles(1:max(scanList)) = 0`` then the current analysis' params.ncycles, if any."""
    from ..core.view import view_get as vg
    nc = [0] * (max(scans) if scans else 0)
    cur = vg(v, "currentAnalysis")
    if not is_empty(cur):
        params = vg(v, "analysisParams", cur)
        if params is not None and not is_empty(params) and "ncycles" in params \
                and not is_empty(params.ncycles):
            vals = [float(x) for x in np.ravel(np.asarray(params.ncycles, dtype=float))]
            if len(vals) > len(nc):
                nc.extend([0] * (len(vals) - len(nc)))
            nc[:len(vals)] = vals
    return nc


def plot_mean_fourier_amp(v, group_num=None, roi_list=None, scan_list=None, *, show=True,
                          per_scan_frames=True, **options):
    """``plotMeanFourierAmp(view, groupNum, roiList, scanList, [param, value...])``: for each ROI
    (columns) and scan (rows) the mean over the ROI's voxels of the Fourier amplitude of each
    voxel's percent time series (tseriesROI with ``options``; the menu passes
    ``detrend='Linear'``), with the noise (top third of the frequencies, gray) and -- when the
    current analysis has a positive ``ncycles`` for the scan (a corAnal) -- the signal
    component (red) and the SNR in the title. All panels share the y limits ``[0 max]``.
    Defaults as MATLAB: the current group, the current ROI(s), every scan (also for an empty
    list).

    ``per_scan_frames``: each scan's spectrum uses its own frame count and frame period.
    MATLAB's (``False``) takes both from the first scan of the list for every scan, so a longer
    scan's spectrum is cut short and every frequency of a scan of another length is mislabelled
    (a scan with fewer than half the first scan's frames errors) -- docs/differences.md.
    Equal-length scans give the same plot."""
    group_num = _set_group(v, group_num)
    rois = _index_list(roi_list)
    if not rois:
        rois = _index_list(view_get(v, "currentROI"))
    scans = _index_list(scan_list) or list(range(1, int(view_get(v, "nScans", group_num) or 0) + 1))
    group_name = view_get(v, "groupName", group_num)
    spec = FigureSpec("Mean Fourier amplitude, group %s" % group_name,
                      nrows=max(len(scans), 1), ncols=max(len(rois), 1), font_size=14)
    if not scans:
        return _show(spec, show)
    nframes1 = int(view_get(v, "nFrames", scans[0], group_num))
    frame_period1 = float(view_get(v, "framePeriod", scans[0], group_num))
    ncycles = _analysis_ncycles(v, scans)
    tseries = tseries_roi(v, group_num, rois, scans, **options)
    maxy = 0.0
    for i, name in enumerate(_roi_names(v, rois)):
        for j, scan in enumerate(scans):
            ts = tseries[i][j]
            if per_scan_frames:
                nframes = int(view_get(v, "nFrames", scan, group_num))
                frame_period = float(view_get(v, "framePeriod", scan, group_num))
            else:
                nframes, frame_period = nframes1, frame_period1
            if ts is None:                       # MATLAB: abs(fft([])) -> an empty panel
                ffts = np.full((nframes, 1), np.nan)
            else:
                ffts = np.abs(np.fft.fft(np.asarray(ts, dtype=float), axis=0))
                if ffts.shape[0] < nframes // 2:     # meanfft(1:floor(nframes/2)) of a shorter
                    raise ValueError(                # spectrum (only with per_scan_frames=False)
                        f"(plotMeanFourierAmp) scan {scan} has {ffts.shape[0]} frames, fewer "
                        f"than half the {nframes} of scan {scans[0]} (MATLAB errors too)")
            panel, top = disp_fourier_amp(ffts, nframes, frame_period, group_name, scan,
                                          ncycles, name,
                                          view_get(v, "description", scan, group_num))
            panel.row, panel.col = j, i
            spec.panels.append(panel)
            if np.isfinite(top):
                maxy = max(maxy, top)
    if maxy > 0:                                  # yaxis(0, maxy) on every panel
        for p in spec.panels:
            p.ylim = (0.0, maxy)
    return _show(spec, show)


# ----------------------------------------------------------------------------------------------
# dispmotioncorrect
# ----------------------------------------------------------------------------------------------
def _matlab_acos(z):
    """MATLAB's ``acos`` of real or complex values. numpy's complex arccos of a real x > 1 is
    ``-i*acosh(x)`` (C99's branch for +0 imaginary part); MATLAB's ``acos(2)`` is ``+1.3170i``
    -- a real argument above 1 gets ``+i*acosh(x)``. Elsewhere (|x| <= 1, x < -1, or a
    genuinely complex argument) the two agree."""
    z = np.asarray(z, dtype=complex)
    out = np.arccos(z)
    above = (z.imag == 0) & (z.real > 1)
    if np.any(above):
        out = np.where(above, 1j * np.arccosh(np.where(above, z.real, 1.0)), out)
    return out


def motion_correction_angles(mats):
    """dispmotioncorrect's rotation angle of each transform, ``2*acosd(0.5*sqrt(trace(R)+1))``
    with R the upper-left 3 x 3: complex where the argument leaves [-1, 1] (a trace a hair above
    3 from rounding gives a tiny positive imaginary part, as MATLAB's ``acos(x)`` of a real x > 1
    is ``+i*acosh(x)``), as MATLAB computes it. ``mats`` is n x 4 x 4."""
    mats = np.asarray(mats, dtype=float)
    tr = np.trace(mats[:, :3, :3], axis1=1, axis2=2)
    arg = 0.5 * np.sqrt((tr + 1).astype(complex))       # MATLAB's sqrt: real for tr+1 >= 0
    return 2 * (_matlab_acos(arg) * (180 / np.pi))       # acosd


def dispmotioncorrect(v, scan_num=None, group_num=None, titlestr="", *, show=True,
                      matlab_complex_angles=False):
    """``dispmotioncorrect(v, 'scanNum=...', 'groupNum=...', 'titlestr=...')``: the motion
    compensation transforms of a scan (viewGet 'transforms': what motionComp saved beside the
    time series) as three panels against the image number -- the translations (x, y, z: entries
    (1,4), (2,4), (3,4)), the shears (xy, xz, yz: (1,2), (1,3), (2,3)) and the rotation angle --
    with MATLAB's ``hline(0)`` on the first two. Returns None, after MATLAB's message, when the
    scan has no transforms.

    The angle is ``2*acosd(0.5*sqrt(trace(R)+1))``; where rounding puts the argument above 1,
    MATLAB's angle becomes complex and ``plot(theta,'ko')`` then draws the imaginary parts
    against the real parts, a different plot altogether. Here the real part is plotted (0 for
    those frames); ``matlab_complex_angles=True`` reproduces MATLAB (docs/differences.md)."""
    if scan_num is None or is_empty(scan_num):
        scan_num = view_get(v, "curScan")
    if group_num is None or is_empty(group_num):
        group_num = view_get(v, "curGroup")
    group_num = view_get(v, "groupNum", group_num) if isinstance(group_num, str) else group_num
    scan_num, group_num = int(scan_num), int(group_num)
    title = "%s scan=%i" % (titlestr or "", scan_num)
    transforms = view_get(v, "transforms", scan_num, group_num)
    if transforms is None or is_empty(transforms):
        mlr.disp("No associated motion correction transforms")
        return None
    mats = np.stack([np.asarray(t, dtype=float).reshape(4, 4) for t in as_list(transforms)])
    n = mats.shape[0]
    x = np.arange(1, n + 1, dtype=float)
    xlim = (1.0, float(n)) if n > 1 else None          # xaxis(1, n) needs 1 < n
    k, r, c = MATLAB_COLORS["k"], MATLAB_COLORS["r"], MATLAB_COLORS["c"]
    zero = [(0.0, BLACK, ":")]                          # hline(0): 'k:'
    p1 = Panel(0, 0, title="%s Translation parameters" % title, xlabel="Image number",
               ylabel="Translation (voxels)", legend=True, xlim=xlim, hlines=list(zero),
               traces=[Trace(x, mats[:, 0, 3], "linepoints", k, label="x"),
                       Trace(x, mats[:, 1, 3], "linepoints", r, label="y"),
                       Trace(x, mats[:, 2, 3], "linepoints", c, label="z")])
    p2 = Panel(1, 0, title="Shear parameters", xlabel="Image number", ylabel="Shear",
               legend=True, xlim=xlim, hlines=list(zero),
               traces=[Trace(x, mats[:, 0, 1], "linepoints", k, label="xy"),
                       Trace(x, mats[:, 0, 2], "linepoints", r, label="xz"),
                       Trace(x, mats[:, 1, 2], "linepoints", c, label="yz")])
    theta = motion_correction_angles(mats)
    if matlab_complex_angles and np.any(theta.imag != 0):
        tx, ty = theta.real, theta.imag                 # plot(complex) = imag against real
    else:
        tx, ty = x, theta.real
    p3 = Panel(2, 0, xlabel="Image number", ylabel="Rotation (degrees)", xlim=xlim,
               traces=[Trace(tx, ty, "circles", k)])
    return _show(FigureSpec("dispmotioncorrect", 3, 1, [p1, p2, p3]), show)


# ----------------------------------------------------------------------------------------------
# the menu items (mrLoadRetGUI.m's Plots callbacks)
# ----------------------------------------------------------------------------------------------
def _menu_lists(v, rois, scans):
    """The ROI and scan lists of a Plots > Mean ... item: 'current' or 'all' ROIs; 'current',
    'all' or 'select' scans (selectInList; [] when cancelled). 'current' in a group without
    scans (viewGet 'currentScan' is then 0) gives []."""
    group = view_get(v, "currentGroup")
    if rois == "current":
        roi_list = _index_list(view_get(v, "currentROI"))
    elif rois == "all":
        roi_list = list(range(1, int(view_get(v, "numberofROIs") or 0) + 1))
    else:
        raise ValueError(f"rois: 'current' or 'all', got {rois!r}")
    if scans == "current":
        n = int(view_get(v, "nScans") or 0)
        scan_list = [s for s in _index_list(view_get(v, "currentScan")) if 1 <= s <= n][:1]
    elif scans == "all":
        scan_list = list(range(1, int(view_get(v, "nScans") or 0) + 1))
    elif scans == "select":
        scan_list = select_scans(v, group)
    else:
        raise ValueError(f"scans: 'current', 'select' or 'all', got {scans!r}")
    return group, roi_list, scan_list


def mean_tseries_command(v, rois="current", scans="current"):
    """Plots > Mean Time Series > <ROIs>, <Scans> (plotMeanTseries<ROIs><Scans>_Callback,
    mrLoadRetGUI.m:2481-2546): plotMeanTSeries of the current group with the current ROI(s) or
    all ROIs and the current, selected or all scans. A cancelled scan selection, or 'Current
    Scan' in a group without scans (MATLAB errors: tseriesROI reads scan 0's dimensions),
    plots nothing (returns None); otherwise returns the FigureSpec shown."""
    group, roi_list, scan_list = _menu_lists(v, rois, scans)
    if scans in ("select", "current") and not scan_list:
        return None
    return plot_mean_tseries(v, group, roi_list, scan_list)


def mean_fourier_amp_command(v, rois="current", scans="current"):
    """Plots > Mean Fourier Amp > <ROIs>, <Scans> (plotMeanFourierAmp<ROIs><Scans>_Callback,
    mrLoadRetGUI.m:2549-2609): plotMeanFourierAmp(..., 'detrend', 'Linear'). MATLAB's 'Select'
    callbacks do not check the selection, so cancelling it falls through to
    plotMeanFourierAmp's default and plots every scan; here a cancelled selection plots nothing
    and returns None (docs/differences.md) -- as 'Current Scan' in a group without scans
    (MATLAB errors)."""
    group, roi_list, scan_list = _menu_lists(v, rois, scans)
    if scans in ("select", "current") and not scan_list:
        return None
    return plot_mean_fourier_amp(v, group, roi_list, scan_list, detrend="Linear")


def motion_correction_command(v):
    """Plots > Motion Correction Matrices (plotMotionCorrectionMatrices_Callback,
    mrLoadRetGUI.m:2612): dispmotioncorrect for the current scan and group; None when the scan
    has no transforms."""
    return dispmotioncorrect(v, view_get(v, "curScan"), view_get(v, "currentGroup"), "")
