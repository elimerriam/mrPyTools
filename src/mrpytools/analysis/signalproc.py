"""Time-series signal processing used by corAnal and its interrogator:
``SignalProc/removeBaseline.m``, ``SignalProc/percentTSeries.m`` and
``CorAnal/computeCoranal.m``.

All functions take a ``(nFrames, nVoxels)`` array (time is the first axis, as in MATLAB); a 1-D
array is treated as one voxel and the result has the same rank as the input.
"""

from __future__ import annotations

import numpy as np

from ..core.mlr import mlr
from ..mlab import mround

__all__ = ["remove_baseline", "percent_tseries", "compute_coranal", "event_related_detrend",
           "hipass_filter", "apply_hipass"]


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
