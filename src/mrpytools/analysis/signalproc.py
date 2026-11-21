"""Time-series signal processing used by corAnal and its interrogator:
``SignalProc/removeBaseline.m``, ``SignalProc/percentTSeries.m`` and
``CorAnal/computeCoranal.m``.

All functions take a ``(nFrames, nVoxels)`` array (time is the first axis, as in MATLAB); a 1-D
array is treated as one voxel and the result has the same rank as the input.
"""

from __future__ import annotations

import numpy as np

from ..core.mlr import mlr
from ..render.imgproc import mround

__all__ = ["remove_baseline", "percent_tseries", "compute_coranal"]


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
                    subtract_mean: str = "Yes", temporal_normalization: str = "No"):
    """percentTSeries(tSeries, 'detrend', ..., 'highpassPeriod', ..., 'spatialNormalization', ...,
    'spatialNorm', ..., 'subtractMean', ..., 'temporalNormalization', ...)"""
    ts, vec = _as2d(tseries)
    n, nvox = ts.shape
    if detrend == "Highpass" and highpass_period is None:
        highpass_period = int(mround(n / 6))
    if spatial_normalization == "Arbitrary" and spatial_norm is None:
        spatial_norm = ts.mean(axis=0)

    if temporal_normalization == "No":
        pass
    elif temporal_normalization == "Yes":
        mlr.disp("Temporal normalization to first frame")
        mean_frames = ts.mean(axis=1, keepdims=True)
        ts = ts / mean_frames * mean_frames[0]
    else:
        raise ValueError(f"Invalid termporalNormalization option: {temporal_normalization}")

    if spatial_normalization == "None":
        pt = ts
    elif spatial_normalization == "Divide by mean":
        dc = ts.mean(axis=0)
        if np.any(dc < 0):
            mlr.warn("(percentTSeries) Dividing some time-series by a negative value during spatial "
                     "normalization. Is that really what you want ?")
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


def compute_coranal(tseries, ncycles, detrend, spatial_normalization, trigonometric_function):
    """``[co, amp, ph, ptSeries] = computeCoranal(tSeries,nCycles,detrend,spatialNormalization,
    trigonometricFunction)``. ``co`` is single precision (as in MATLAB)."""
    ts, vec = _as2d(tseries)
    n = ts.shape[0]
    ncycles = int(ncycles)
    highpass_period = int(mround(n / ncycles))
    pt = percent_tseries(ts, detrend=detrend, highpass_period=highpass_period,
                         spatial_normalization=spatial_normalization, subtract_mean="Yes",
                         temporal_normalization="No")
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
