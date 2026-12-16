"""GLMsingle's library of 20 HRFs for pRF (v2)'s HRF option 'GLMsingle library' -- the port's
own (2026-12-03, the user's decision; MATLAB's pRFv2 has only its canonical gamma HRF).

**The library.** GLMsingle (Prince, Charest, Kurzawski, Pyles, Tarr & Kay, eLife 2022;
https://github.com/cvnlab/GLMsingle, BSD 3-Clause, Copyright (c) 2021 Kendrick Kay) chooses each
voxel's HRF from 20 HRFs derived from the Natural Scenes Dataset: its
``matlab/utilities/getcanonicalhrflibrary.tsv`` holds them as 501 rows x 20 columns -- for each
HRF ``spm_hrf(0.1, params)`` with NSD's parameters, the response to a 0.1-s stimulus sampled at
0.1 s from 0 to 50 s, written with 5 significant digits (the .m file's comment "FOR OUR RECORDS").
The port bundles that file byte for byte (``data/getcanonicalhrflibrary.tsv``, SHA-256
:data:`TSV_SHA256`, identical to GLMsingle's ``glmsingle/hrf/`` copy) with GLMsingle's license
beside it (``data/GLMsingle_LICENSE.txt``, which the BSD notice requires; pyproject.toml ships
both as package data). :func:`base_library` reads it (MATLAB's ``load(file0)'``: 20 x 501),
checking the SHA-256 (the repository's .gitattributes marks ``data/`` ``-text``, so that no
checkout converts its line ends).

**getcanonicalhrflibrary(duration, tr)** is GLMsingle's .m transcribed: ``duration`` 0 means 0.1;
each HRF convolved with a boxcar of ``max(1, round(duration/0.1))`` samples (``conv2``: the
response to a stimulus of that duration, MATLAB's round), resampled at ``0:tr:(n-1)*0.1``
(MATLAB's colon, :func:`mlab.mcolon`) from the knots ``(0:n-1)*0.1`` by MATLAB's
``interp1(..., 'pchip')`` (:func:`pchip`), each row divided by its maximum. (GLMsingle's own
Python getcanonicalhrflibrary differs from its MATLAB one -- it divides by the library's overall
maximum, samples to ``ceil(n*0.1)`` and returns float32 --: the port follows the MATLAB file.)

**pchip** is a literal port of MATLAB's ``pchip`` (pchip.m with pchipslopes, pwch and ppval):
the interior slopes the weighted harmonic mean of the two neighbouring secants where they have
the same sign, 0 where they differ in sign or one is 0 (Fritsch-Carlson as Moler writes it,
``dmin./(w1.*(del(k)./dmax) + w2.*(del(k+1)./dmax))``); the end slopes MATLAB's non-centred
three-point formula with its shape-preserving corrections (0 when its sign is not the first
secant's; three times the secant when the secants change sign and it is larger); the cubic
Hermite pieces in pp form evaluated by Horner's rule, ``x`` in a piece from its left knot on
(ppval: the last piece from the second last knot, extrapolation by the end pieces). No scipy.
MATLAB's interp1 may compute 'pchip' through griddedInterpolant, whose order of operations is
not public: the same numbers to rounding, which validation/hrflib_check.m (suite 'hrflib')
measures against MATLAB.

**The kernels pRF uses** (:func:`prf_library`): ``getcanonicalhrflibrary(dt, dt)`` with ``dt``
the stimulus' time step (pRFFit's ``stimDeltaT = median(diff(stimT))``, at which the canonical
HRF is sampled too) -- the response to a stimulus lasting one time step, sampled at that step:
pRFv2's model holds each frame's stimulus product for its whole frame (a bar shown for the frame
period), so each frame's drive is a pulse of one time step, not an impulse (the canonical
getCanonicalHRF is the impulse response at that step; both are normalised to a peak of 1, and
the scale is the regression's either way). A time step that is not a multiple of 0.1 s gets a
boxcar of the nearest multiple (MATLAB's rounding in the .m: 1.75 s -> 18 samples). The
kernels run to the library's end (~50 s: 35 samples at 1.5 s) where the canonical runs to 25 s.
Responses to a whole frame, they peak later than the file's responses to 0.1 s (2.7 to 5.7 s):
with frames of 1.5 s 3.4 to 6.5 s after the frame's onset, non-decreasing in GLMsingle's order
(hrfIndex 1 to 20). :func:`library_hrf` gives one kernel as a struct with ``time`` and ``hrf``
rows, like getCanonicalHRF's (convolveModelResponseWithHRF reads ``hrf``); with ``tr`` the same
response sampled at ``tr`` -- the frame period: the kernel as canonicalModel keeps it and the
figures draw it, as MATLAB's canonicalModel is the canonical gamma at the frame period.

Pure numpy, no mlr and no view: pRFFit's worker calls use this.
"""

from __future__ import annotations

import hashlib
import math
import os

import numpy as np

from ...io.matfile import MatStruct
from ...mlab import mcolon, mround

__all__ = ["LIBRARY_SIZE", "TSV_NAME", "TSV_SHA256", "CANONICAL", "LIBRARY", "HRF_TYPES",
           "tsv_path", "license_path", "base_library", "pchip", "getcanonicalhrflibrary",
           "boxcar_length", "conv2_ones", "prf_library", "library_time", "library_hrf",
           "hrf_type", "check_hrf_index", "clear_cache"]

#: How many HRFs the library holds.
LIBRARY_SIZE = 20

#: The bundled file's name (data/), GLMsingle's.
TSV_NAME = "getcanonicalhrflibrary.tsv"

#: The SHA-256 of the bundled file -- GLMsingle's matlab/utilities/getcanonicalhrflibrary.tsv
#: and glmsingle/hrf/getcanonicalhrflibrary.tsv (the same bytes), as of its commit of Nov 2022.
TSV_SHA256 = "9e7b5c293819dc0d85b0006bc8712459db82d0d2a7695ce7219fde0efb5f0106"

#: fitParams.hrfType's two values: pRFv2's canonical gamma HRF (the default, also when the field
#: is missing) and GLMsingle's library.
CANONICAL = "canonical"
LIBRARY = "GLMsingle library"
HRF_TYPES = (CANONICAL, LIBRARY)

_TROLD = 0.1                    # the library's sampling (the .m's trold)
_N_BASE = 501                   # its samples, 0 to 50 s


def tsv_path() -> str:
    """The bundled library file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", TSV_NAME)


def license_path() -> str:
    """GLMsingle's license, bundled beside the library file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                        "GLMsingle_LICENSE.txt")


_BASE = []
_PRF: dict = {}


def clear_cache():
    """Forget the library read and the kernels made (they are made again when asked for)."""
    _BASE.clear()
    _PRF.clear()
    _TIMES.clear()


def base_library() -> np.ndarray:
    """The library as GLMsingle's .m loads it, ``load(file0)'``: 20 HRFs x 501 samples (float64,
    read only; read once and kept). Each number parsed as MATLAB's load parses it (the decimal
    text correctly rounded to a double). RuntimeError when the bundled file is not GLMsingle's
    (its SHA-256 is not :data:`TSV_SHA256`) or not 501 x 20 numbers."""
    if _BASE:
        return _BASE[0]
    path = tsv_path()
    with open(path, "rb") as f:
        raw = f.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != TSV_SHA256:
        raise RuntimeError("(hrflibrary) %s is not GLMsingle's getcanonicalhrflibrary.tsv (its "
                           "SHA-256 is %s, not %s): reinstall mrpytools" % (path, digest,
                                                                            TSV_SHA256))
    rows = [line.split() for line in raw.decode("ascii").splitlines() if line.strip()]
    if len(rows) != _N_BASE or any(len(r) != LIBRARY_SIZE for r in rows):
        raise RuntimeError("(hrflibrary) %s does not hold %i x %i numbers" % (
            path, _N_BASE, LIBRARY_SIZE))
    a = np.array([[float(v) for v in r] for r in rows], dtype=float)
    base = np.ascontiguousarray(a.T)
    base.setflags(write=False)
    _BASE.append(base)
    return base


# ----------------------------------------------------------------------------------------------
# MATLAB's pchip
# ----------------------------------------------------------------------------------------------
def pchip(x, y, xq) -> np.ndarray:
    """MATLAB's ``interp1(x, y, xq, 'pchip')`` for a 1-D ``x``, of each ROW of ``y`` (a series
    over ``x`` along the last axis; a 1-D ``y`` is one series) -- MATLAB's interp1 interpolates
    the columns: ``pchip(x, Y, xq)`` is ``interp1(x, Y', xq, 'pchip')'``. Returns the rows at
    ``xq`` (``y.shape[:-1] + xq.shape``; for 1-D ``y`` ``xq.shape``). A literal port of pchip.m:
    pchipslopes (:func:`_pchip_slopes`), pwch's pp coefficients and ppval's Horner evaluation
    (:func:`_pwch_eval`; points outside ``x`` extrapolated by the end pieces, as interp1's
    default for 'pchip'). ``x`` must be strictly increasing with at least 2 points (2 points:
    linear, as pchip.m); ValueError otherwise. ``y`` is used as it is (pchip.m's chckxy, which
    drops NaN data points, is not ported: a NaN reaches the pieces next to it)."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float)
    vec = y.ndim == 1
    Y = y.reshape(1, -1) if vec else y.reshape(-1, y.shape[-1])
    n = x.size
    if Y.shape[1] != n:
        raise ValueError("(pchip) x has %i points, y's rows %i" % (n, Y.shape[1]))
    if n < 2:
        raise ValueError("(pchip) There should be at least two data points.")
    h = np.diff(x)
    if not np.all(h > 0):
        raise ValueError("(pchip) The data sites x must be strictly increasing.")
    xq = np.asarray(xq, dtype=float)
    delta = np.diff(Y, axis=1) / h[None, :]
    slopes = np.empty_like(Y)
    for r in range(Y.shape[0]):
        slopes[r] = _pchip_slopes(h, delta[r])
    v = _pwch_eval(x, Y, slopes, h, delta, xq.ravel())
    if vec:
        return v[0].reshape(xq.shape)
    return v.reshape(y.shape[:-1] + xq.shape)


def _sign(v) -> float:
    """MATLAB's ``sign`` of a scalar (NaN for NaN)."""
    return float(np.sign(v))


def _pchip_slopes(h, d) -> np.ndarray:
    """pchip.m's ``pchipslopes(x,y,del)`` for one series: the derivatives at the knots from the
    knot spacings ``h`` and the secants ``d`` (``del``), MATLAB's statements in its order."""
    n = h.size + 1
    if n == 2:
        # special case n=2, use linear interpolation
        return np.full(2, d[0])
    s = np.zeros(n)
    # slopes at interior points: d(k) = weighted average of del(k-1) and del(k) when they have
    # the same sign, 0 when they have opposite signs or either is zero
    k = np.flatnonzero(np.sign(d[:n - 2]) * np.sign(d[1:n - 1]) > 0)
    hs = h[k] + h[k + 1]
    w1 = (h[k] + hs) / (3 * hs)
    w2 = (hs + h[k + 1]) / (3 * hs)
    dmax = np.fmax(np.abs(d[k]), np.abs(d[k + 1]))      # (MATLAB's max/min leave NaN out)
    dmin = np.fmin(np.abs(d[k]), np.abs(d[k + 1]))
    s[k + 1] = dmin / (w1 * (d[k] / dmax) + w2 * (d[k + 1] / dmax))
    # slopes at the end points: non-centred, shape-preserving three-point formulae
    s0 = ((2 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1])
    if _sign(s0) != _sign(d[0]):
        s0 = 0.0
    elif (_sign(d[0]) != _sign(d[1])) and (abs(s0) > abs(3 * d[0])):
        s0 = 3 * d[0]
    s[0] = s0
    sn = ((2 * h[n - 2] + h[n - 3]) * d[n - 2] - h[n - 2] * d[n - 3]) / (h[n - 2] + h[n - 3])
    if _sign(sn) != _sign(d[n - 2]):
        sn = 0.0
    elif (_sign(d[n - 2]) != _sign(d[n - 3])) and (abs(sn) > abs(3 * d[n - 2])):
        sn = 3 * d[n - 2]
    s[n - 1] = sn
    return s


def _pwch_eval(x, Y, s, h, d, xq) -> np.ndarray:
    """pwch.m's pp form of the cubic Hermite pieces (per row: the values ``Y``, slopes ``s``,
    spacings ``h``, secants ``d``) evaluated by ppval.m at the points ``xq`` (1-D): rows x
    points."""
    dzzdx = (d - s[:, :-1]) / h[None, :]
    dzdxdx = (s[:, 1:] - d) / h[None, :]
    c1 = (dzdxdx - dzzdx) / h[None, :]
    c2 = 2 * dzzdx - dzdxdx
    c3 = s[:, :-1]
    c4 = Y[:, :-1]
    # ppval: histc(xx, [-inf, breaks(2:end-1), inf]) -- each point in the piece of the last
    # knot at or below it, the first piece below x(1), the last from x(n-1) on
    idx = np.searchsorted(x[1:-1], xq, side="right")
    t = xq - x[idx]
    v = c1[:, idx]
    v = t * v + c2[:, idx]
    v = t * v + c3[:, idx]
    v = t * v + c4[:, idx]
    return v


# ----------------------------------------------------------------------------------------------
# getcanonicalhrflibrary
# ----------------------------------------------------------------------------------------------
def boxcar_length(duration) -> int:
    """The .m's ``max(1, round(duration/trold))`` -- the samples (of 0.1 s) of the boxcar a
    stimulus of ``duration`` seconds is (MATLAB's round, half away from zero; its max leaves a
    NaN out). ValueError for an infinite duration."""
    k = float(mround(duration / _TROLD))
    if not k >= 1:                                       # (also NaN: max(1, NaN) is 1)
        return 1
    if not math.isfinite(k):
        raise ValueError("(getcanonicalhrflibrary) duration %r is not finite" % duration)
    return int(k)


def conv2_ones(a, k) -> np.ndarray:
    """``conv2(a, ones(1, k))`` -- each row's full convolution with a boxcar of k ones (the
    shifted rows summed in the kernel's order), as getcanonicalhrflibrary convolves the
    library's curves (``a``: rows x samples)."""
    n = a.shape[1]
    out = np.zeros((a.shape[0], n + k - 1))
    for j in range(k):
        out[:, j:j + n] += a
    return out


#: (the names the tests use for the two: tests/test_prf_hrflibrary.py, test_prf_hrflibrary_app.py,
#: and test_prf_hrflibrary_reference.py, which looks the port's convolution up by its name)
_boxcar = boxcar_length
_conv2_ones = conv2_ones


def getcanonicalhrflibrary(duration, tr) -> np.ndarray:
    """GLMsingle's ``hrfs = getcanonicalhrflibrary(duration,tr)``: the library's 20 HRFs as the
    predicted responses to a stimulus of ``duration`` seconds (a multiple of 0.1; else rounded
    to the nearest 0.1; 0 is taken as 0.1), sampled at a TR of ``tr`` seconds from the stimulus'
    onset -- 20 x time, each row normalised to a maximum of 1 (module docstring: the .m's
    statements transcribed). A ``tr`` that gives no sample (0, negative, NaN): 20 x 0."""
    duration = float(np.asarray(duration, dtype=float).ravel()[0])
    tr = float(np.asarray(tr, dtype=float).ravel()[0])
    if duration == 0:
        duration = 0.1
    hrfs = base_library()                                # 20 HRFs x 501 time points
    # convolve to get the predicted response to the desired stimulus duration
    hrfs = conv2_ones(hrfs, boxcar_length(duration))
    # resample to desired TR
    n = hrfs.shape[1]
    knots = np.arange(n, dtype=float) * _TROLD           # (0:size(hrfs,2)-1)*trold
    xq = mcolon(0, tr, (n - 1) * _TROLD).ravel()
    if xq.size == 0:
        return np.zeros((LIBRARY_SIZE, 0))
    hrfs = pchip(knots, hrfs, xq)                        # 20 HRFs x time
    # make the peak equal to one
    return hrfs / np.fmax.reduce(hrfs, axis=1)[:, None]


def library_time(sample_rate, tr=None) -> np.ndarray:
    """The sample times (1-D, seconds from the onset; read only, kept per time step and TR) of
    :func:`prf_library`'s kernels: ``0:tr:(n-1)*0.1`` with n the library's samples after the
    boxcar of the duration ``sample_rate`` -- ``tr`` the time step itself unless given."""
    dt = _rate(sample_rate)
    step = dt if tr is None else _frame_period(tr)
    t = _TIMES.get((dt, step))
    if t is None:
        n = _N_BASE + boxcar_length(dt) - 1
        t = mcolon(0, step, (n - 1) * _TROLD).ravel()
        t.setflags(write=False)
        _TIMES[(dt, step)] = t
    return t


_TIMES: dict = {}


def _rate(sample_rate) -> float:
    dt = float(np.asarray(sample_rate, dtype=float).ravel()[0])
    if not (math.isfinite(dt) and dt > 0):
        raise ValueError("(pRFFit) the GLMsingle library needs a positive time step of the "
                         "stimulus, not %r" % dt)
    return dt


def _frame_period(tr) -> float:
    t = float(np.asarray(tr, dtype=float).ravel()[0])
    if not (math.isfinite(t) and t > 0):
        raise ValueError("(pRFFit) the GLMsingle library's kernels at the frame period need a "
                         "positive frame period, not %r" % t)
    return t


def prf_library(sample_rate, tr=None) -> np.ndarray:
    """The kernels of hrfType 'GLMsingle library' at the stimulus' time step ``sample_rate``
    (pRFFit's stimDeltaT): ``getcanonicalhrflibrary(sample_rate, sample_rate)`` -- each frame's
    drive held for one time step (module docstring) --, 20 x n, read only, made once per time
    step and kept. Row k-1 is HRF k (hrfIndex, 1-based). ``tr``: the same responses (to a
    stimulus lasting one time step) sampled at ``tr`` instead, ``getcanonicalhrflibrary(
    sample_rate, tr)`` -- with the frame period, the kernels as canonicalModel and the figures
    show them, as getCanonicalHRF(p.canonical, framePeriod) samples the canonical HRF's gamma
    at the frame period while the fit samples it at the time step. ValueError for a time step
    (or ``tr``) that is not positive and finite."""
    return _kernels(sample_rate, tr)


def _kernels(sample_rate, tr=None) -> np.ndarray:
    """:func:`prf_library` itself, which :func:`library_hrf` calls for a ``tr`` given: a caller
    that puts another prf_library in its place (tools/prf_hrf_recovery.py, while it computes a
    truth with a kernel of its own) replaces the kernels the fit convolves with, which
    library_hrf takes from prf_library with the time step alone, as before -- not those at the
    frame period."""
    dt = _rate(sample_rate)
    step = dt if tr is None else _frame_period(tr)
    lib = _PRF.get((dt, step))
    if lib is None:
        lib = np.ascontiguousarray(getcanonicalhrflibrary(dt, step))
        lib.setflags(write=False)
        _PRF[(dt, step)] = lib
    return lib


def library_hrf(sample_rate, index, tr=None) -> MatStruct:
    """One kernel of :func:`prf_library` -- HRF ``index`` (1-based, 1 to 20) at the time step
    ``sample_rate`` (sampled at ``tr`` when given) -- as getCanonicalHRF gives its HRF: ``time``
    and ``hrf`` as (1, n) rows."""
    k = check_hrf_index(index)
    if k is None:
        raise ValueError("(pRFFit) hrfIndex must be a whole number from 1 to %i, not %r"
                         % (LIBRARY_SIZE, index))
    lib = prf_library(sample_rate) if tr is None else _kernels(sample_rate, tr)
    return MatStruct(time=np.array(library_time(sample_rate, tr)).reshape(1, -1),
                     hrf=np.array(lib[k - 1], dtype=float).reshape(1, -1))


# ----------------------------------------------------------------------------------------------
# fitParams' hrfType and hrfIndex
# ----------------------------------------------------------------------------------------------
def _text(v):
    """A string value as MATLAB data gives it (str, numpy str, a char row / 1-element array) or
    None (empty: [], '', None)."""
    if v is None:
        return None
    if isinstance(v, (str, np.str_)):
        return str(v) if len(v) else None
    a = np.asarray(v)
    if a.size == 0:
        return None
    if a.dtype.kind in "US" and a.size == 1:
        s = str(a.ravel()[0])
        return s if s else None
    if a.dtype == object and a.size == 1:
        return _text(a.ravel()[0])
    return v                                             # (another value: refused by hrf_type)


def hrf_type(params) -> str:
    """The HRF option of fitParams / fitTypeParams ``params`` (a struct or dict; or the value of
    its field itself, a string): its field ``hrfType`` -- 'canonical' (pRFv2's gamma HRF: the
    default, also when the field is missing or empty, as in MATLAB's analyses and old scripts)
    or 'GLMsingle library'. Anything else: ValueError naming the two values."""
    if params is None or isinstance(params, (str, np.str_, np.ndarray)):
        value = params
    elif hasattr(params, "get"):
        value = params.get("hrfType")
    else:
        value = getattr(params, "hrfType", None)
    t = _text(value)
    if t is None:
        return CANONICAL
    if isinstance(t, str) and t in HRF_TYPES:
        return t
    raise ValueError("(pRFFit) hrfType must be '%s' or '%s', not %r" % (CANONICAL, LIBRARY,
                                                                       value))


def check_hrf_index(value):
    """pRFFit's ``hrfIndex`` (1-based) as an int, or None when not given (None, empty, NaN).
    ValueError for anything else than a whole number from 1 to :data:`LIBRARY_SIZE`."""
    if value is None:
        return None
    a = np.asarray(value)
    if a.size == 0:
        return None
    if a.size != 1 or a.dtype.kind not in "iuf" or a.dtype == bool:
        raise ValueError("(pRFFit) hrfIndex must be a whole number from 1 to %i, not %r"
                         % (LIBRARY_SIZE, value))
    k = float(a.ravel()[0])
    if k != k:
        return None
    if not math.isfinite(k) or k != math.floor(k) or not 1 <= k <= LIBRARY_SIZE:
        raise ValueError("(pRFFit) hrfIndex must be a whole number from 1 to %i, not %r"
                         % (LIBRARY_SIZE, value))
    return int(k)
