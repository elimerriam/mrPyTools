"""Time-series signal processing used by corAnal, its interrogator and the Plots menu:
``SignalProc/removeBaseline.m``, ``SignalProc/percentTSeries.m``, ``CorAnal/computeCoranal.m``,
and ``SignalProc/tseriesROI.m`` / ``SignalProc/meanTSeries.m`` (which read an ROI's voxels from
the view's scans).

The array functions take a ``(nFrames, nVoxels)`` array (time is the first axis, as in MATLAB); a
1-D array is treated as one voxel and the result has the same rank as the input.
"""

from __future__ import annotations

import numpy as np

from ..core.mlr import mlr
from ..mlab import mround

__all__ = ["remove_baseline", "percent_tseries", "compute_coranal", "event_related_detrend",
           "hipass_filter", "apply_hipass", "tseries_roi", "mean_tseries"]


def _as2d(a):
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        return a[:, None], True
    return a, False


def remove_baseline(tseries, period: int):
    """removeBaseline: two boxcar smoothings (``period`` frames) of the series padded by the mean of
    its first/last ``period`` frames; the smoothed baseline is subtracted."""
    ts, vec = _as2d(tseries)
    period = int(period)
    n, nser = ts.shape
    num_iterations = 2
    kernel = np.ones(period) / period
    nb = n + 2 * period
    bline = np.zeros((nb, nser))
    bline[:period] = ts[:period].mean(axis=0)
    bline[period:period + n] = ts
    bline[period + n:] = ts[n - period:n].mean(axis=0)
    add_pts = num_iterations * (period - 1)
    start = add_pts // 2 + 1
    stop = nb + add_pts // 2
    for _ in range(num_iterations):                      # conv2(bLine, kernel): 'full', per column
        bline = np.stack([np.convolve(bline[:, j], kernel) for j in range(nser)], axis=1)
    bline = bline[start - 1:stop]
    out = ts - bline[period:period + n]
    return out[:, 0] if vec else out


def percent_tseries(tseries, *, detrend: str = "Highpass", highpass_period=None,
                    spatial_normalization: str = "Divide by mean", spatial_norm=None,
                    subtract_mean: str = "Yes", temporal_normalization: str = "No",
                    warn=None, disp=None):
    """percentTSeries(tSeries, 'detrend', ..., 'highpassPeriod', ..., 'spatialNormalization', ...,
    'spatialNorm', ..., 'subtractMean', ..., 'temporalNormalization', ...)

    ``warn`` / ``disp`` replace ``mlr.warn`` / ``mlr.disp`` for its messages: an analysis'
    compute stage, which must not touch mlr (core/jobs.py), passes its own."""
    ts, vec = _as2d(tseries)
    n, nvox = ts.shape
    if detrend == "Highpass" and highpass_period is None:
        highpass_period = int(mround(n / 6))
    if spatial_normalization == "Arbitrary" and spatial_norm is None:
        spatial_norm = ts.mean(axis=0)

    if temporal_normalization == "No":
        pass
    elif temporal_normalization == "Yes":
        (disp or mlr.disp)("Temporal normalization to first frame")
        mean_frames = ts.mean(axis=1, keepdims=True)
        ts = ts / mean_frames * mean_frames[0]
    else:
        raise ValueError(f"Invalid termporalNormalization option: {temporal_normalization}")

    if spatial_normalization == "None":
        pt = ts
    elif spatial_normalization == "Divide by mean":
        dc = ts.mean(axis=0)
        if np.any(dc < 0):
            (warn or mlr.warn)("(percentTSeries) Dividing some time-series by a negative value "
                               "during spatial normalization. Is that really what you want ?")
        with np.errstate(divide="ignore", invalid="ignore"):   # MATLAB: Inf/NaN, no error
            pt = ts / dc[None, :]
    elif spatial_normalization == "Arbitrary":
        sn = np.asarray(spatial_norm, dtype=float).ravel()
        if sn.size != nvox:
            raise ValueError("Invalid normalizationVol option.")
        with np.errstate(divide="ignore", invalid="ignore"):
            pt = ts / sn[None, :]
    else:
        raise ValueError(f"Invalid spatialNormalization option: {spatial_normalization}")

    if detrend == "None":
        pass
    elif detrend == "Highpass":
        pt = remove_baseline(pt, highpass_period)
    elif detrend in ("Linear", "Quadratic"):
        t = np.arange(1, n + 1, dtype=float)
        cols = [t * t, t, np.ones(n)] if detrend == "Quadratic" else [t, np.ones(n)]
        model = np.stack(cols, axis=1)
        wgts = np.linalg.lstsq(model, pt, rcond=None)[0]       # model \ ptSeries
        pt = pt - model @ wgts
    else:
        raise ValueError(f"Invalid detrend option: {detrend}")

    if subtract_mean == "No":
        pass
    elif subtract_mean == "Yes":
        pt = pt - pt.mean(axis=0)[None, :]
        if spatial_normalization != "None":
            pt = 100 * pt                                       # percent
    else:
        raise ValueError(f"Invalid subtractMean option: {subtract_mean}")
    return pt[:, 0] if vec else pt


def compute_coranal(tseries, ncycles, detrend, spatial_normalization, trigonometric_function, *,
                    warn=None):
    """``[co, amp, ph, ptSeries] = computeCoranal(tSeries,nCycles,detrend,spatialNormalization,
    trigonometricFunction)``. ``co`` is single precision (as in MATLAB). ``warn``: see
    :func:`percent_tseries`."""
    ts, vec = _as2d(tseries)
    n = ts.shape[0]
    ncycles = int(ncycles)
    highpass_period = int(mround(n / ncycles))
    pt = percent_tseries(ts, detrend=detrend, highpass_period=highpass_period,
                         spatial_normalization=spatial_normalization, subtract_mean="Yes",
                         temporal_normalization="No", warn=warn)
    ft = np.fft.fft(pt, axis=0)
    ft = ft[:1 + n // 2]                                        # 1:1+fix(n/2)
    amp_ft = 2 * np.abs(ft) / n
    amp = amp_ft[ncycles]                                       # row nCycles+1
    co = np.zeros(amp.shape, dtype=np.float32)
    sum_amp = np.sqrt((amp_ft ** 2).sum(axis=0))
    nz = sum_amp > 0
    co[nz] = amp[nz] / sum_amp[nz]
    if trigonometric_function == "Sine":
        ph = -(np.pi / 2) - np.angle(ft[ncycles])
    elif trigonometric_function == "Cosine":
        ph = -np.angle(ft[ncycles])
    else:
        raise ValueError(f"Invalid trigonometricFunction: {trigonometric_function!r}")
    ph = np.where(ph < 0, ph + 2 * np.pi, ph)
    if vec:
        return co[0], amp[0], ph[0], pt[:, 0]
    return co, amp, ph, pt


def event_related_detrend(data, demean=False):
    """``eventRelatedDetrend(data, demean)``: time is the first axis of ``data`` (T x N or T). Removes the
    linear trend (regression on [t 1], t = 0..1); the mean is kept unless ``demean``."""
    a = np.asarray(data, dtype=float)
    vec = a.ndim == 1
    if vec:
        a = a[:, None]
    n = a.shape[0]
    A = np.column_stack([np.arange(n) / (n - 1) if n > 1 else np.zeros(n), np.ones(n)])
    coef = np.linalg.solve(A.T @ A, A.T @ a)
    out = a - A @ coef if demean else a - np.outer(A[:, 0], coef[0])
    return out[:, 0] if vec else out


def hipass_filter(n, tr, cutoff, notch=0):
    """The frequency-domain filter of ``eventRelatedHighpass(d, cutoff, 'init')``: 0 below the cutoff, a
    Gaussian edge above it, mirrored for the negative frequencies; the DC component is kept.
    ``notch`` (tSense acceleration 2 or 4) additionally zeroes the highest frequencies."""
    n = int(n)
    freqdelta = 1.0 / (n * tr)
    freqs = np.arange(n) * freqdelta
    f = np.ones(n)
    f[freqs < cutoff] = 0
    smooth = 1 - np.exp(-((freqs - cutoff) ** 2) / (2 * (cutoff / 2) ** 2))
    above = freqs > cutoff
    f[above] = smooth[above]
    if n % 2:                                           # isodd: f(n:-1:round(n/2)+1) = f(2:round(n/2))
        half = int(np.floor(n / 2 + 0.5))
        f[n - 1:half - 1 + 0:-1] = f[1:half]
    else:                                               # f(n:-1:n/2+2) = f(2:n/2)
        f[n - 1:n // 2:-1] = f[1:n // 2]
    if notch:
        if n % 2 == 0:
            if notch == 2:
                f[n // 2] = 0
            elif notch == 4:
                f[n // 2] = f[n // 4] = f[3 * n // 4] = 0
        else:
            f[(n + 1) // 2 - 1:(n + 1) // 2 + 1] = 0
    f[0] = 1
    return f


def apply_hipass(data, filt):
    """The 'filter' step of eventRelatedHighpass for ``data`` (N voxels x T): linear detrend (slope only),
    then multiply the spectrum by ``filt`` and keep the real part."""
    a = event_related_detrend(np.asarray(data, dtype=float).T).T
    return np.real(np.fft.ifft(np.fft.fft(a, axis=1) * np.asarray(filt)[None, :], axis=1))


# ----------------------------------------------------------------------------------------------
# an ROI's time series from the view's scans (tseriesROI, meanTSeries)
# ----------------------------------------------------------------------------------------------
def _index_list(x) -> list:
    """A MATLAB index vector (None / [] / scalar / array / list) as a list of ints."""
    from ..io.matfile import is_empty
    if x is None or is_empty(x):
        return []
    return [int(round(float(i))) for i in np.ravel(np.asarray(x, dtype=float))]


def _set_group(v, group_num):
    """``if ieNotDefined('groupNum'), groupNum = curGroup; end; view = viewSet(view,
    'currentGroup',groupNum)`` -- the group number; the view changes only for another group."""
    from ..core.view import view_get, view_set
    from ..io.matfile import is_empty
    if group_num is None or is_empty(group_num):
        group_num = view_get(v, "currentGroup")
    if isinstance(group_num, str):
        group_num = view_get(v, "groupNum", group_num)
    group_num = int(np.ravel(group_num)[0])
    if int(view_get(v, "currentGroup")) != group_num:
        view_set(v, "currentGroup", group_num)
    return group_num


def tseries_roi(v, group_num=None, roi_list=None, scan_list=None, **options):
    """``tseries = tseriesROI(view, groupNum, roiList, scanList, [param, value...])``: the time
    series of every voxel of each ROI in each scan, junk frames excluded, each voxel converted by
    percentTSeries with ``options`` (:func:`percent_tseries`'s keywords: ``detrend='Linear'``,
    ...). Returns a list (ROIs) of lists (scans) of ``nFrames x nVoxels`` arrays, None where the
    ROI has no voxel within the scan's slices (MATLAB's ``[]``) -- ``nFrames x 0`` where it has
    some in the scan's slices but none within the field of view, as MATLAB.

    As MATLAB: the default group is the current one (the view moves to ``group_num``), the
    default ROI and scan lists are all of them (also for an empty list, ``ieNotDefined``); the ROI
    goes to the scan with ``round(xformROIcoords(roiCoords, inv(scan2roi), ...))``, voxels outside
    the scan's slices or field of view are dropped, and each slice's voxels are taken once, in the
    order of their linear index (``unique(sub2ind(sliceDims, x, y))``), slice by slice -- each
    slice read whole with loadTSeries and converted on its own. Voxels with NaNs are kept (their
    columns are NaN; meanTSeries' nanmean skips them). An ROI without coordinates gives None
    (MATLAB errors)."""
    from ..core.view import view_get
    from ..io.matfile import is_empty
    from ..io.tseries import load_tseries
    from ..render.rois import xform_roi_coords
    group_num = _set_group(v, group_num)
    rois = _index_list(roi_list) or list(range(1, int(view_get(v, "numberofROIs") or 0) + 1))
    scans = _index_list(scan_list) or list(range(1, int(view_get(v, "nScans", group_num) or 0) + 1))
    out = [[None] * len(scans) for _ in rois]
    for i, roi in enumerate(rois):
        roi_coords = view_get(v, "roiCoords", roi)
        roi_vox = view_get(v, "roiVoxelSize", roi)
        if not is_empty(roi_coords):
            roi_coords = np.asarray(roi_coords, dtype=float)
            if roi_coords.shape[0] == 3:
                roi_coords = np.vstack([roi_coords, np.ones(roi_coords.shape[1])])
        for j, scan in enumerate(scans):
            scan_vox = view_get(v, "scanVoxelSize", scan, group_num)
            dims = [int(d) for d in np.ravel(view_get(v, "scanDims", scan, group_num))]
            slice_dims = dims[:2]
            junk = int(view_get(v, "junkFrames", scan, group_num))
            nframes = int(view_get(v, "nFrames", scan, group_num))
            scan2roi = view_get(v, "scan2roi", roi, scan, group_num)
            mlr.disp(f"Loading tseries from scan {scan}")
            if is_empty(roi_coords) or is_empty(scan2roi):
                continue
            coords = xform_roi_coords(roi_coords, np.linalg.inv(np.asarray(scan2roi, dtype=float)),
                                      roi_vox, scan_vox)
            if coords is None or np.size(coords) == 0:
                continue
            coords = mround(np.asarray(coords, dtype=float))
            coords = coords[:, ~((coords[2] < 1) | (coords[2] > dims[2]))]
            blocks = []
            for s in np.unique(coords[2]):
                sc = coords[:2, coords[2] == s]
                for k in (0, 1):                        # within the field of view
                    sc = sc[:, (sc[k] > 0) & (sc[k] <= slice_dims[k])]
                if sc.shape[1] == 0:                    # MATLAB: an nFrames x 0 block
                    continue
                lin = np.unique((sc[0] - 1) + (sc[1] - 1) * slice_dims[0]).astype(np.int64)
                ts = np.asarray(load_tseries(v, scan, int(s), group=group_num))
                ts = ts.reshape(slice_dims[0] * slice_dims[1], -1, order="F")    # reshapeTSeries
                sub = ts[lin][:, junk:junk + nframes].T.astype(float)
                del ts
                blocks.append(percent_tseries(sub, **options))
            if blocks:
                out[i][j] = np.concatenate(blocks, axis=1)
            elif coords.shape[1]:
                # slices within the scan but no voxel within the field of view: MATLAB's
                # [tseriesROI{..}, ptSeries] of nFrames x 0 blocks -- meanTSeries makes it NaN
                out[i][j] = np.zeros((nframes, 0))
    return out


def mean_tseries(v, group_num=None, roi_list=None, scan_list=None, **options):
    """``tseries = meanTSeries(view, groupNum, roiList, scanList, [param, value...])``: for each
    ROI and scan the mean over the ROI's voxels (``nanmean(...,2)``: voxels with NaN skipped
    frame by frame; NaN where all are -- and all NaN for an ``nFrames x 0`` block) of
    :func:`tseries_roi`'s percent time series. Returns a list (ROIs) of lists (scans) of nFrames
    vectors, None where the ROI has no voxel in the scan's slices."""
    import warnings
    out = tseries_roi(v, group_num, roi_list, scan_list, **options)
    for row in out:
        for j, ts in enumerate(row):
            if ts is not None:
                with warnings.catch_warnings():         # 'Mean of empty slice': NaN, as MATLAB
                    warnings.simplefilter("ignore", RuntimeWarning)
                    row[j] = np.nanmean(ts, axis=1)
    return out
