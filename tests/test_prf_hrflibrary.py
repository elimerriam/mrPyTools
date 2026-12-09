"""Tests of GLMsingle's HRF library (analysis/prf/hrflibrary.py) and of pRF (v2)'s HRF option
'GLMsingle library' in the fitting core (fit.py, models.py, lean.py) -- the port's own,
2026-12-03 (the user's decisions: an HRF option for every rfType but gaussian-hdr; the voxel's
HRF chosen by a joint prefit, re-checked after the fit):

1. the library -- the bundled file is GLMsingle's (its SHA-256; against GLMsingle's own copies
   when ~/proj/GLMsingle is reachable) with GLMsingle's license; getcanonicalhrflibrary against
   a literal transcription of GLMsingle's .m written here (conv2 with the boxcar by numpy's
   convolve; MATLAB's interp1 'pchip' written out from MATLAB's documented algorithm --
   Fritsch-Carlson's weighted harmonic mean as Moler's pchiptx writes it, the non-centred
   three-point end slopes, the cubic Hermite basis -- not by calling hrflibrary.pchip); MATLAB's
   rounding of the duration; several TRs; each row's maximum 1; what MATLAB's documentation
   promises of pchip (P interpolates the data, P' is continuous, P is monotone where the data
   are and has the data's local extrema -- no overshoot) and what it does not (exact on cubics:
   not, unlike a spline; exact on linear data, which the slopes give);
2. 'canonical' (or no hrfType) unchanged: the defaults bit for bit, and the differential check
   against the source before (MRPY_PRF_SOURCE_BEFORE: its src; skipped without it);
3. the joint prefit (each slab the prefit's computation with that HRF), recovery of hrfIndex
   and the RF on noise-free voxels made with library HRFs (bars in eight directions), the
   re-check (a refit where the prefit's HRF is not the best at the fitted RF, none where it is),
   the rules for ties and NaN, float32 storage and near-ties, prefitOnly's pair, a forced
   hrfIndex, the interrogator's kept prefit, the refusals;
4. every rfType but gaussian-hdr fits with the library; the kernel enters before the
   nonlinearity for pRF_DoG_CSS and pRF_divNorm, after it for the others (literal
   computations); gaussian-hdr refused;
5. the lean objective with library HRFs (as tests/test_prf_lean.py: 1e-12 in double, the float32
   products through getModelResidual given the lean products), the re-check's shared
   evaluation, the per-fit cache keyed by HRF;
6. getModelResponse with hrfIndex reproduces the fit's model at its parameters.

MATLAB's own numbers of getcanonicalhrflibrary: validation/hrflib_check.m (suite 'hrflib',
tests/test_prf_hrflibrary_reference.py).

Tolerances: bit for bit where the code computes the same thing (the defaults, a slab against
the prefit with its HRF, the shared re-check evaluation, getModelResponse); 1e-13 of the
kernels' peak (1) between hrflibrary and the transcription, which computes the same numbers
with other formulas; recovery within the optimizer's own tolerances (test_prf_elliptical's
:func:`tolerances`: the end's objective excess within 3 TolFun, each parameter within what that
excess allows through the local quadratic model, plus 3 TolX).
"""

import hashlib
import math
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

from mrpytools.analysis.prf import fit as F
from mrpytools.analysis.prf import hrflibrary as HL
from mrpytools.analysis.prf import lean as L
from mrpytools.analysis.prf import models as M
from mrpytools.io.matfile import MatStruct
from mrpytools.mlab import mcolon
from test_prf_elliptical import bars, tolerances
from test_prf_lean import around, diff, inject, quiet, series_for, setup, single_ci, truth
from test_prf_lean import ftp as lean_ftp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: GLMsingle (BSD 3-Clause, Copyright (c) 2021 Kendrick Kay), beside the repository on the
#: user's computers (~/proj/GLMsingle); MRPY_GLMSINGLE names another folder
GLMSINGLE = os.environ.get("MRPY_GLMSINGLE") or os.path.join(os.path.dirname(REPO), "GLMsingle")
LIB = HL.LIBRARY
RF_TYPES = ("gaussian", "gaussian-css", "gaussian-diffs", "gaussian-divs", "gaussian-DoG-CSS",
            "divNorm", "gaussian-elliptical")                 # (every rfType but gaussian-hdr)
NM, LM = "nelder-mead", "levenberg-marquardt"


def ftp(**kw):
    return lean_ftp(**kw)


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ----------------------------------------------------------------------------------------------
# 1. the library
# ----------------------------------------------------------------------------------------------
def test_bundled_file_and_license():
    """data/getcanonicalhrflibrary.tsv is GLMsingle's file (TSV_SHA256), with GLMsingle's BSD
    3-Clause license beside it (its notice must go with every copy); pyproject.toml ships both
    as package data, so that a non-editable install has them."""
    assert _sha(HL.tsv_path()) == HL.TSV_SHA256
    with open(HL.license_path()) as f:
        lic = f.read()
    for text in ("BSD 3-Clause License", "Copyright (c) 2021, Kendrick Kay",
                 "Redistributions of source code must retain the above copyright notice",
                 "getcanonicalhrflibrary.tsv", HL.TSV_SHA256):
        assert text in lic, text
    with open(os.path.join(REPO, "pyproject.toml")) as f:
        py = f.read()
    assert "[tool.setuptools.package-data]" in py
    assert '"data/getcanonicalhrflibrary.tsv"' in py and '"data/GLMsingle_LICENSE.txt"' in py


@pytest.mark.skipif(not os.path.isdir(GLMSINGLE), reason="GLMsingle not reachable (~/proj/"
                    "GLMsingle, or MRPY_GLMSINGLE)")
def test_bundled_file_is_glmsingles():
    """Against GLMsingle itself (read only): both its copies of the library have the bundled
    file's SHA-256, and the license reproduced is its LICENSE, unchanged."""
    for rel in ("matlab/utilities/getcanonicalhrflibrary.tsv",
                "glmsingle/hrf/getcanonicalhrflibrary.tsv"):
        assert _sha(os.path.join(GLMSINGLE, rel)) == HL.TSV_SHA256, rel
    with open(os.path.join(GLMSINGLE, "LICENSE")) as f:
        theirs = f.read()
    with open(HL.license_path()) as f:
        ours = f.read()
    assert ours.endswith(theirs)


def test_base_library():
    """MATLAB's ``load(file0)'``: 20 HRFs x 501 samples, read once (read only), the numbers as
    numpy's own parser reads the text; each HRF 0 at the onset, the peaks from 2.7 to 5.7 s in
    order (the library runs from early to late HRFs)."""
    b = HL.base_library()
    assert b.shape == (HL.LIBRARY_SIZE, 501) and b.dtype == np.float64
    assert not b.flags.writeable and HL.base_library() is b
    np.testing.assert_array_equal(b, np.loadtxt(HL.tsv_path()).T)
    assert np.all(b[:, 0] == 0)
    peaks = np.argmax(b, axis=1) * 0.1
    assert np.all(np.diff(peaks) >= 0) and peaks[0] == pytest.approx(2.7)
    assert peaks[-1] == pytest.approx(5.7)


def _matlab_round(x):
    """MATLAB's round: half away from zero (Python's round is half to even)."""
    return math.copysign(math.floor(abs(x) + 0.5), x)


def _doc_slopes(x, y):
    """MATLAB's pchip slopes as documented (Fritsch & Carlson 1980; Moler, Numerical Computing
    with MATLAB, pchiptx): interior d(k) = (w1+w2)/(w1/delta(k-1) + w2/delta(k)), w1 =
    2h(k)+h(k-1), w2 = h(k)+2h(k-1), where delta(k-1) and delta(k) have the same sign, else 0;
    the ends by pchipend's non-centred three-point formula, 0 when its sign is not delta's,
    3*delta when the secants change sign and it is larger; two points: the secant."""
    h = np.diff(x)
    delta = np.diff(y) / h
    n = x.size
    if n == 2:
        return np.array([delta[0], delta[0]])
    d = np.zeros(n)
    for k in range(1, n - 1):
        if np.sign(delta[k - 1]) * np.sign(delta[k]) > 0:
            w1 = 2 * h[k] + h[k - 1]
            w2 = h[k] + 2 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])

    def pchipend(h1, h2, del1, del2):
        e = ((2 * h1 + h2) * del1 - h1 * del2) / (h1 + h2)
        if np.sign(e) != np.sign(del1):
            e = 0.0
        elif np.sign(del1) != np.sign(del2) and abs(e) > abs(3 * del1):
            e = 3 * del1
        return e

    d[0] = pchipend(h[0], h[1], delta[0], delta[1])
    d[-1] = pchipend(h[-1], h[-2], delta[-1], delta[-2])
    return d


def _doc_pchip(x, y, xq):
    """The piecewise cubic Hermite interpolant with :func:`_doc_slopes`, in the Hermite basis
    (h00 = (1+2t)(1-t)^2, h10 = t(1-t)^2, h01 = t^2(3-2t), h11 = t^2(t-1)), each point in the
    interval of the last knot at or below it (the first below x(1), the last at and beyond
    x(n-1))."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    d = _doc_slopes(x, y)
    k = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, x.size - 2)
    hk = x[k + 1] - x[k]
    t = (xq - x[k]) / hk
    return ((1 + 2 * t) * (1 - t) ** 2 * y[k] + t * (1 - t) ** 2 * hk * d[k]
            + t ** 2 * (3 - 2 * t) * y[k + 1] + t ** 2 * (t - 1) * hk * d[k + 1])


def _transcribed_library(duration, tr):
    """GLMsingle's getcanonicalhrflibrary.m written out here: duration 0 -> 0.1; conv2 with
    ones(1, max(1, round(duration/0.1))) (numpy's convolve, row by row); interp1 'pchip' at
    0:tr:(n-1)*0.1 (:func:`_doc_pchip`); each row over its maximum."""
    if duration == 0:
        duration = 0.1
    base = np.loadtxt(HL.tsv_path()).T
    k = int(max(1, _matlab_round(duration / 0.1)))
    conv = np.array([np.convolve(row, np.ones(k)) for row in base])
    n = conv.shape[1]
    knots = np.arange(n) * 0.1
    xq = mcolon(0, tr, (n - 1) * 0.1).ravel()
    out = np.array([_doc_pchip(knots, row, xq) for row in conv])
    return out / out.max(axis=1, keepdims=True), k


DURATIONS = (0, 0.04, 0.05, 0.15, 0.45, 1.5)
TRS = (0.1, 0.8, 1.0, 1.5, 2.0)


def test_getcanonicalhrflibrary_against_the_transcription():
    """hrflibrary.getcanonicalhrflibrary(duration, tr) against the .m written out here, for
    durations 0, 0.04, 0.05, 0.15, 0.45, 1.5 and TRs 0.1, 0.8, 1, 1.5, 2: the same shape -- the
    boxcar of MATLAB's round(duration/0.1) samples, at least 1 (0 -> 0.1 -> 1; 0.04 -> 1; 0.05:
    0.5 -> 1; 0.15: 1.4999999999999998 -> 1; 0.45: 4.5 exactly, half away from zero -> 5, where
    Python's round would give 4; 1.5 -> 15) and the samples of MATLAB's colon --, the values
    within 1e-13 (the peak is 1), each row's maximum exactly 1."""
    assert 0.45 / 0.1 == 4.5 and round(4.5) == 4 and _matlab_round(4.5) == 5
    boxcars = {0: 1, 0.04: 1, 0.05: 1, 0.15: 1, 0.45: 5, 1.5: 15}
    worst = 0.0
    for duration in DURATIONS:
        for tr in TRS:
            got = HL.getcanonicalhrflibrary(duration, tr)
            want, k = _transcribed_library(duration, tr)
            assert k == boxcars[duration]
            n_knots = 501 + k - 1
            assert got.shape == (20, mcolon(0, tr, (n_knots - 1) * 0.1).size), (duration, tr)
            assert got.shape == want.shape
            assert np.all(np.max(got, axis=1) == 1.0)
            err = float(np.max(np.abs(got - want)))
            worst = max(worst, err)
            assert err <= 1e-13, (duration, tr, err)
    print("\nlargest difference from the transcription: %.2e" % worst)
    # (a TR that gives no sample: 20 x 0, as MATLAB's empty colon)
    assert HL.getcanonicalhrflibrary(1, 0).shape == (20, 0)


def test_pchip_interpolates_and_is_continuously_differentiable():
    """MATLAB's pchip documentation: P interpolates the data (at every knot but the last exactly
    -- ppval evaluates a piece at its own left knot --, at the last to rounding) and its first
    derivative is continuous (the one-sided difference quotients at every interior knot
    agree); the same as the documented construction (:func:`_doc_pchip`) to rounding."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = int(rng.integers(3, 30))
        x = np.cumsum(rng.uniform(0.1, 2.0, n))
        y = rng.normal(0, 1, n)
        np.testing.assert_array_equal(HL.pchip(x, y, x[:-1]), y[:-1])
        assert abs(HL.pchip(x, y, x[-1:])[0] - y[-1]) <= 1e-12 * (1 + np.abs(y).max())
        e = 1e-7 * np.diff(x).min()
        for xk in x[1:-1]:
            left = (HL.pchip(x, y, [xk])[0] - HL.pchip(x, y, [xk - e])[0]) / e
            right = (HL.pchip(x, y, [xk + e])[0] - HL.pchip(x, y, [xk])[0]) / e
            assert abs(left - right) <= 1e-4 * (1 + abs(left)), (xk, left, right)
        xq = np.linspace(x[0] - 1, x[-1] + 1, 301)
        np.testing.assert_allclose(HL.pchip(x, y, xq), _doc_pchip(x, y, xq), rtol=0,
                                   atol=1e-12 * (1 + np.abs(y).max()))


def test_pchip_preserves_shape():
    """Monotone data give a monotone P (also with flat runs and jumps); every interval's piece
    stays within its two data values -- so a local extremum of the data is one of P, with no
    overshoot (on 20 random data sets with extrema, densely sampled)."""
    rng = np.random.default_rng(2)
    t = np.linspace(0, 1, 101)
    for case in range(30):
        n = int(rng.integers(3, 25))
        x = np.cumsum(rng.uniform(0.05, 3.0, n))
        if case < 10:                                  # monotone, with flat runs and jumps
            steps = rng.choice([0.0, 0.01, 1.0, 50.0], size=n - 1)
            y = np.concatenate([[0.0], np.cumsum(steps)]) * (1 if case % 2 else -1)
        else:
            y = rng.normal(0, 1, n) * rng.choice([1e-3, 1, 1e3])
        xq = (x[:-1, None] + t[None, :] * np.diff(x)[:, None]).ravel()
        v = HL.pchip(x, y, xq).reshape(n - 1, t.size)
        lo = np.minimum(y[:-1], y[1:])[:, None]
        hi = np.maximum(y[:-1], y[1:])[:, None]
        tol = 1e-12 * (1 + np.abs(y).max())
        assert np.all(v >= lo - tol) and np.all(v <= hi + tol), case
        if case < 10:
            dv = np.diff(HL.pchip(x, y, np.linspace(x[0], x[-1], 5001)))
            assert np.all(dv * (1 if case % 2 else -1) >= -tol), case


def test_pchip_on_linear_and_cubic_data():
    """Linear data come back exactly (to rounding), extrapolated too -- the slopes are the
    secant everywhere; data from a cubic do not (pchip is not a spline: MATLAB promises only
    the interpolation, the continuous derivative and the shape); two points: the line."""
    rng = np.random.default_rng(3)
    x = np.cumsum(rng.uniform(0.2, 2.0, 12))
    xq = np.linspace(x[0] - 2, x[-1] + 2, 200)
    np.testing.assert_allclose(HL.pchip(x, 3.5 * x - 2.0, xq), 3.5 * xq - 2.0, rtol=0, atol=1e-12)
    xc = np.arange(6.0)
    assert abs(HL.pchip(xc, xc ** 3, [2.5])[0] - 2.5 ** 3) > 1e-2
    np.testing.assert_allclose(HL.pchip([1.0, 3.0], [2.0, 6.0], [0.0, 2.0, 4.0]),
                               [0.0, 4.0, 8.0], rtol=0, atol=1e-15)
    # rows: each row as the 1-D series alone
    Y = rng.normal(size=(4, x.size))
    got = HL.pchip(x, Y, xq)
    for r in range(4):
        np.testing.assert_array_equal(got[r], HL.pchip(x, Y[r], xq))
    for bad in (([1.0, 1.0, 2.0], [0, 1, 2]), ([2.0, 1.0, 3.0], [0, 1, 2]), ([1.0], [1.0])):
        with pytest.raises(ValueError):
            HL.pchip(bad[0], bad[1], [1.5])


def test_prf_library_and_helpers():
    """prf_library(dt) is getcanonicalhrflibrary(dt, dt) -- each frame's drive held for one time
    step --, read only and kept per time step (and, given, per TR: the same responses sampled at
    the frame period); library_hrf gives one kernel as getCanonicalHRF
    gives its HRF (time and hrf rows); hrf_type and check_hrf_index accept what pRFFit accepts
    and refuse the rest by name."""
    lib = HL.prf_library(1.5)
    np.testing.assert_array_equal(lib, HL.getcanonicalhrflibrary(1.5, 1.5))
    assert lib.shape == (20, 35) and not lib.flags.writeable and HL.prf_library(1.5) is lib
    h = HL.library_hrf(1.5, 7)
    assert h.time.shape == (1, 35) and h.hrf.shape == (1, 35)
    np.testing.assert_array_equal(h.hrf[0], lib[6])
    np.testing.assert_array_equal(h.time[0], mcolon(0, 1.5, 51.4).ravel())
    np.testing.assert_array_equal(HL.library_time(1.5), h.time[0])
    with pytest.raises(ValueError):
        HL.prf_library(0)
    # (tr: the same responses sampled at another spacing -- the frame period, for canonicalModel
    # and the figures: getcanonicalhrflibrary(duration, tr))
    assert HL.prf_library(1.5, 1.5) is lib
    h2 = HL.library_hrf(0.75, 7, 1.5)
    np.testing.assert_array_equal(h2.hrf[0], HL.getcanonicalhrflibrary(0.75, 1.5)[6])
    np.testing.assert_array_equal(h2.time[0], mcolon(0, 1.5, 50.7).ravel())
    np.testing.assert_array_equal(HL.library_time(0.75, 1.5), h2.time[0])
    assert not HL.prf_library(0.75, 1.5).flags.writeable
    for bad in (0, -1.5, np.nan):
        with pytest.raises(ValueError, match="frame period"):
            HL.prf_library(1.5, bad)
    for v in (None, MatStruct(), {}, MatStruct(hrfType=None), {"hrfType": ""},
              {"hrfType": np.zeros((0, 0))}, "canonical", {"hrfType": "canonical"}):
        assert HL.hrf_type(v) == HL.CANONICAL
    for v in ("GLMsingle library", {"hrfType": np.array(["GLMsingle library"])}):
        assert HL.hrf_type(v) == LIB
    for v in ("glmsingle library", "library", {"hrfType": 2.0}, {"hrfType": ["a", "b"]}):
        with pytest.raises(ValueError, match="'canonical' or 'GLMsingle library'"):
            HL.hrf_type(v)
    for v, k in ((None, None), (np.nan, None), (np.zeros(0), None), (3, 3), (20.0, 20),
                 (np.array([[5.0]]), 5)):
        assert HL.check_hrf_index(v) == k
    for v in (0, 21, 2.5, "3", [1, 2], True, np.inf):
        with pytest.raises(ValueError, match="hrfIndex"):
            HL.check_hrf_index(v)


# ----------------------------------------------------------------------------------------------
# helpers: the 8-direction bars, library fits
# ----------------------------------------------------------------------------------------------
_BARS = {}


def _bars(dtype=np.float32):
    """test_prf_elliptical's bars in eight directions (33 x 33 pixels of 0.625 deg, 108 frames,
    1.5 s), made once per precision."""
    if dtype not in _BARS:
        stim = bars(dtype=dtype)
        _BARS[dtype] = (stim, single_ci(stim[0].im.shape[2]))
    return _BARS[dtype]


def _op(stim, alg):
    return M.prepare_stim(stim, double=F.fit_in_double(ftp(algorithm=alg)))


def _first(op, ci, rf_type="gaussian", alg=NM, **kw):
    return F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci, concatInfoIsOwn=True,
                    fitTypeParams=ftp(rfType=rf_type, algorithm=alg, **kw), returnPrefit=True,
                    framePeriod=1.5, junkFrames=0.0, disp=quiet, warn=quiet)


def _fit(fit0, op, ci, ts, rf_type="gaussian", alg=NM, info=None, prefit=None, disp=quiet,
         hrf_index=None, lean=None, **kw):
    extra = {} if hrf_index is None else {"hrfIndex": hrf_index}
    return F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci,
                    prefit=fit0.prefit if prefit is None else prefit,
                    fitTypeParams=ftp(rfType=rf_type, algorithm=alg, **kw), tSeries=ts,
                    framePeriod=1.5, junkFrames=0.0, paramsInfo=fit0.paramsInfo, disp=disp,
                    warn=quiet, optim_info=info, lean=lean, **extra)


def _lib_fp(op, ci, rf_type="gaussian", alg=NM, k=1, **kw):
    """fitParams and a call context as pRFFit has them before its fit, with the library and
    HRF k current."""
    fp = MatStruct()
    for key, v in ftp(rfType=rf_type, algorithm=alg, hrfType=LIB, **kw).items():
        fp[key] = v
    fp.stim = op.stim
    fp.concatInfo = ci.copy(deep=False)
    fp.framePeriod = 1.5
    fp.optimDisplay = "off"
    fp.dispFit = 0
    F.set_fit_params(fp, disp=quiet)
    ctx = F._Ctx(False, quiet, quiet, None)
    ctx.given_op = op
    ctx.double = op.double
    ctx.literal_power = False
    ctx.lean = True
    ctx.hrf_type = LIB
    ctx.hrf_index = k
    return fp, ctx


def _tc(P, fp, ctx, k):
    """The model time course pRFFit fits, with library HRF k, products in double."""
    return F._model_time_courses(np.asarray(P, float), fp, ctx, double=True, hrf_index=k)[0][0]


def _same(a, b, where=""):
    """``a`` and ``b`` equal throughout, bit for bit (structs field by field in order, dicts,
    lists, arrays by dtype, shape and values -- NaN equal NaN --, numbers, strings)."""
    if isinstance(a, MatStruct):
        assert isinstance(b, MatStruct) and list(a.keys()) == list(b.keys()), where
        for k in a.keys():
            _same(a[k], b[k], "%s.%s" % (where, k))
    elif isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), where
        for k in a:
            _same(a[k], b[k], "%s[%r]" % (where, k))
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, "%s[%d]" % (where, i))
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape, where
        if a.dtype == object:
            for i, (x, y) in enumerate(zip(a.ravel(), b.ravel())):
                _same(x, y, "%s{%d}" % (where, i))
        else:
            assert np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"), where
    elif isinstance(a, float) and a != a:
        assert isinstance(b, float) and b != b, where
    else:
        assert type(a) is type(b) and a == b, (where, a, b)


# ----------------------------------------------------------------------------------------------
# 2. 'canonical' unchanged
# ----------------------------------------------------------------------------------------------
def test_canonical_defaults_bit_for_bit():
    """No hrfType -- MATLAB's analyses, old scripts -- and hrfType None, '', [] or 'canonical'
    give the same prefit, fits (three algorithms, the lean objective on and off; pRF_gaussian,
    pRF_elliptical, pRF_DoG_CSS), prefitOnly and getModelResponse, the same printed lines and
    optim_info, bit for bit; their fits have no hrfIndex; check_hrf_type says 'canonical'."""
    stim, ci = _bars()
    assert F.check_hrf_type({}) == HL.CANONICAL and F.check_hrf_type(ftp()) == HL.CANONICAL
    rng = np.random.default_rng(4)
    for rf, alg in (("gaussian", NM), ("gaussian", LM), ("gaussian", "nelder-mead-bnd"),
                    ("gaussian-elliptical", NM), ("gaussian-DoG-CSS", LM)):
        op = _op(stim, alg)
        f_none = _first(op, ci, rf, alg)
        fp, ctx = _lib_fp(op, ci, rf, alg)
        ctx.hrf_type = HL.CANONICAL
        P = np.ravel(fp.initParams).copy()
        P[:3] = [1.5, -2.0, 1.4]
        ts = 1000 + 10 * F._model_time_courses(P, fp, ctx, double=True)[0][0] \
            + rng.normal(0, 0.5, stim[0].im.shape[2])
        runs = []
        for value in ("missing", None, "", np.zeros((0, 0)), "canonical"):
            extra = {} if isinstance(value, str) and value == "missing" else {"hrfType": value}
            f0 = _first(op, ci, rf, alg, **extra)
            _same(f0.prefit, f_none.prefit, "prefit")
            out = []
            for lean in (True, False):
                for prefit_only in (0, 1):
                    said, info = [], {}
                    fit = _fit(f0, op, ci, ts, rf, alg, info=info, disp=said.append, lean=lean,
                               prefitOnly=prefit_only, verbose=1, **extra)
                    assert "hrfIndex" not in fit
                    out.append((fit, info, said))
            m = F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, getModelResponse=1,
                         params=out[0][0].params, fitTypeParams=ftp(rfType=rf, algorithm=alg,
                                                                    **extra),
                         tSeries=ts, framePeriod=1.5, junkFrames=0.0, paramsInfo=f0.paramsInfo,
                         disp=quiet, warn=quiet)
            assert "hrfIndex" not in m
            out.append(m)
            runs.append(out)
        for other in runs[1:]:
            _same(other, runs[0], rf + " " + alg)


#: the src folder of a copy of mrPyTools from before the GLMsingle library (2026-12-03), for
#: test_differential_against_the_source_before (which skips without it)
SOURCE_BEFORE = os.environ.get("MRPY_PRF_SOURCE_BEFORE")

#: The differential check's computations, one code for both sources (exec'd by the old source's
#: process and by this one): ``run_all()`` -> for every rfType, algorithm and lean objective on /
#: off, with hrfType absent: the first call's prefit, a fit's struct, optim_info, printed lines,
#: getModelResidual at the fit's parameters and around them, getModelResponse -- as plain data.
_DIFF_CODE = r'''
def run_all():
    import numpy as np
    from mrpytools.analysis.prf import fit as F
    from mrpytools.analysis.prf import models as M
    from mrpytools.io.matfile import MatStruct

    def plain(x):
        if isinstance(x, MatStruct) or isinstance(x, dict):
            return ("S", [(k, plain(v)) for k, v in x.items()])
        if isinstance(x, (list, tuple)):
            return ("L", [plain(v) for v in x])
        if isinstance(x, np.ndarray):
            if x.dtype == object:
                return ("O", x.shape, [plain(v) for v in x.ravel()])
            return np.array(x)
        if isinstance(x, M.StimOperator):
            return "op"
        return x

    xs = np.arange(-16, 17) * 0.625
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    frames = []
    for k, ang in enumerate(range(0, 360, 45)):
        c, s = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
        c, s = (0.0 if abs(c) < 1e-12 else c), (0.0 if abs(s) < 1e-12 else s)
        for pos in np.linspace(-11, 11, 10):
            frames.append(np.abs(X * c + Y * s - pos) <= 1.25)
        if k % 2:
            frames += [np.zeros_like(X, bool)] * 2
    n = len(frames)
    stim = [MatStruct(x=X, y=Y, t=(np.arange(n) * 1.5 + 1 / 60).reshape(1, -1),
                      im=np.asfortranarray(np.stack(frames, 2).astype(np.float32)))]
    ci = MatStruct(isConcat=False, n=1.0, whichScan=np.ones((1, n)),
                   whichVolume=np.arange(1, n + 1.0).reshape(1, -1),
                   runTransition=np.array([[1.0, float(n)]]), junkFrames=0.0,
                   totalJunkedFrames=0.0)
    base = dict(rfType="gaussian", betaEachScan=0, algorithm="nelder-mead", defaultConstraints=1,
                prefitOnly=0, quickPrefit=1, verbose=1, yFlipStimulus=0, xFlipStimulus=0,
                timeShiftStimulus=0, timelag=1.0, tau=0.6, exponent=6.0, diffOfGamma=0,
                amplitudeRatio=0.3, timelag2=2.0, tau2=1.2, exponent2=6.0, saveStimImage=0,
                recomputeStimImage=0, applyFiltering=1, stimImageDiffTolerance=5)
    S = np.asarray(stim[0].im, float).reshape(-1, n, order="F")
    rf0 = np.exp(-((X - 1.7) ** 2 + (Y + 2.2) ** 2) / (2 * 1.3 ** 2)).ravel(order="F")
    t = np.arange(17) * 1.5
    h = np.where(t > 1, ((t - 1) / 0.6) ** 5 * np.exp(-(t - 1) / 0.6), 0.0)
    m = np.convolve(rf0 @ S, h)[:n]
    rng = np.random.default_rng(11)
    ts = 1000 + 10 * m / m.std() + rng.normal(0, 2, n)
    out = []
    for rf in ("gaussian", "gaussian-hdr", "gaussian-css", "gaussian-diffs", "gaussian-divs",
               "gaussian-DoG-CSS", "divNorm", "gaussian-elliptical"):
        for alg in ("nelder-mead", "nelder-mead-bnd", "levenberg-marquardt"):
            tp = dict(base, rfType=rf, algorithm=alg)
            op = M.prepare_stim(stim, double=F.fit_in_double(tp))
            said = []
            f0 = F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci,
                          concatInfoIsOwn=True, fitTypeParams=tp, returnPrefit=True,
                          framePeriod=1.5, junkFrames=0.0, disp=said.append, warn=said.append)
            out.append(plain((rf, alg, f0.prefit, f0.paramsInfo, said)))
            for lean in (True, False):
                said, info = [], {}
                fit = F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, prefit=f0.prefit,
                               fitTypeParams=tp, tSeries=ts, framePeriod=1.5, junkFrames=0.0,
                               paramsInfo=f0.paramsInfo, optim_info=info, lean=lean,
                               dispIndex=2.0, dispN=9.0, disp=said.append, warn=said.append)
                gm = F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, getModelResponse=1,
                              params=fit.params, fitTypeParams=tp, tSeries=ts, framePeriod=1.5,
                              junkFrames=0.0, paramsInfo=f0.paramsInfo, disp=said.append,
                              warn=said.append)
                fp = MatStruct(**tp)
                fp.stim = op.stim
                fp.concatInfo = ci.copy(deep=False)
                fp.concatInfo.isConcat = True
                fp.framePeriod = 1.5
                fp.optimDisplay = "off"
                fp.dispFit = 0
                for name in ("minParams", "maxParams", "initParams", "paramNames",
                             "paramDescriptions"):
                    fp[name] = f0.paramsInfo[name]
                F.set_fit_params(fp, disp=said.append)
                res = []
                for d in (0.0, 0.3, -0.7):
                    P = np.ravel(fit.params).copy()
                    P[:3] = P[:3] + d
                    res.append(F.get_model_residual(P, F.percent_tseries_linear(ts), fp))
                out.append(plain((fit, info, said, gm, res)))
    return out
'''

#: the old source's process (argv: the configuration's pickle, the results' pickle): it checks
#: that it imported the source it was given
_DIFF_CHILD = r"""
import os, pickle, sys
cfg = pickle.load(open(sys.argv[1], "rb"))
import mrpytools
here = os.path.realpath(mrpytools.__file__)
assert here.startswith(os.path.realpath(cfg["src"]) + os.sep), here
exec(cfg["code"])
pickle.dump(run_all(), open(sys.argv[2], "wb"))
"""


def _plain_same(a, b, where=""):
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape, where
        if a.dtype.kind in "fc":
            na, nb = np.isnan(a), np.isnan(b)
            assert np.array_equal(na, nb), where
            assert a[~na].tobytes() == b[~nb].tobytes(), where       # (signed zeros too)
        else:
            assert np.array_equal(a, b), where
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _plain_same(x, y, "%s[%d]" % (where, i))
    elif isinstance(a, float) and a != a:
        assert isinstance(b, float) and b != b, where
    else:
        assert type(a) is type(b) and a == b, (where, a, b)


@pytest.mark.skipif(not SOURCE_BEFORE, reason="MRPY_PRF_SOURCE_BEFORE (the src folder of the "
                    "code before the GLMsingle library) not set")
def test_differential_against_the_source_before(tmp_path):
    """The fitting core as it was before the GLMsingle library (MRPY_PRF_SOURCE_BEFORE: its src,
    in a process of its own, which checks that it imported it) and this one, with hrfType absent
    (the canonical HRF), on bars in eight directions: for every rfType and algorithm the first
    call's prefit and paramsInfo, and with the lean objective on and off a voxel's fit (its
    struct, optim_info, every printed line), getModelResponse at its parameters and
    getModelResidual around them -- all the same, bit for bit. (The full check of 2026-12-03,
    also over precisions, matlab, concatenations with junk frames and the full prefit:
    docs/differences.md, the HRF option's subsection.)"""
    import mrpytools
    src = os.path.realpath(SOURCE_BEFORE)
    here = os.path.realpath(os.path.dirname(os.path.dirname(mrpytools.__file__)))
    assert os.path.isfile(os.path.join(src, "mrpytools", "analysis", "prf", "fit.py")), src
    assert src != here, "MRPY_PRF_SOURCE_BEFORE is this source: " + src
    cfg, res = tmp_path / "cfg.pkl", tmp_path / "old.pkl"
    with open(cfg, "wb") as f:
        pickle.dump({"src": src, "code": _DIFF_CODE}, f)
    env = dict(os.environ, PYTHONPATH=src, PYTHONDONTWRITEBYTECODE="1")
    child = subprocess.run([sys.executable, "-c", _DIFF_CHILD, str(cfg), str(res)], env=env,
                           cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=150)
    assert child.returncode == 0, child.stdout.decode(errors="replace")[-3000:]
    with open(res, "rb") as f:
        old = pickle.load(f)
    ns = {}
    exec(_DIFF_CODE, ns)
    new = ns["run_all"]()
    assert len(new) == len(old) == 8 * 3 * 3
    for k, (a, b) in enumerate(zip(new, old)):
        _plain_same(a, b, "result %d" % k)


# ----------------------------------------------------------------------------------------------
# 3. the joint prefit, recovery, the re-check
# ----------------------------------------------------------------------------------------------
def test_joint_prefit_slabs():
    """The joint prefit: 20 HRFs x the grid's points x frames, float32, hrfIndices 1..20; slab k
    is exactly the prefit's computation with HRF k -- the HRF's own prefit (hrf_indices=[k]),
    and getModelResidual's time courses with that HRF (justGetModel, single precision),
    normalised as MATLAB normalises the prefit, rounded to float32; stored as float64 it rounds
    to the same float32 numbers."""
    stim, ci = _bars()
    op = _op(stim, NM)
    f0 = _first(op, ci, hrfType=LIB)
    pre = f0.prefit
    n_t = stim[0].im.shape[2]
    assert pre.modelResponse.shape == (20, 196, n_t) and pre.modelResponse.dtype == np.float32
    np.testing.assert_array_equal(pre.hrfIndices, np.arange(1.0, 21).reshape(1, -1))
    fp, ctx = _lib_fp(op, ci)
    fp.prefit = pre
    P = np.column_stack([np.ravel(pre.x), np.ravel(pre.y), np.ravel(pre.rfHalfWidth)])
    for k in (1, 8, 20):
        one = F.prefit_model_responses(fp, ctx, hrf_indices=[k])
        assert one.shape == (1, 196, n_t)
        np.testing.assert_array_equal(one[0], pre.modelResponse[k - 1])
        m = F._model_time_courses(P, fp, ctx, double=False, hrf_index=k)[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            want = (m - m.mean(axis=1, keepdims=True)) / np.sqrt(np.sum(m ** 2, axis=1))[:, None]
        np.testing.assert_array_equal(want.astype(np.float32), pre.modelResponse[k - 1])
    both = F.prefit_model_responses(fp, ctx, hrf_indices=[3, 4], dtype=np.float64)
    np.testing.assert_array_equal(both.astype(np.float32), pre.modelResponse[2:4])


#: noise-free voxels: (x, y, rfWidth, library HRF); the first four on the quick prefit's grid
#: (x, y in steps of 2.5 deg, widths 0.5, 1, 3, 8 deg on these bars), the others off it
RECOVERY = [(2.5, -5.0, 1.0, 1), (-5.0, 2.5, 3.0, 7), (0.0, 5.0, 1.0, 14), (-2.5, -2.5, 3.0, 20),
            (1.3, -2.2, 1.7, 4), (-3.1, 3.6, 2.4, 11), (4.2, 0.7, 1.2, 17)]


@pytest.mark.parametrize("alg", [NM, LM])
def test_recovery_noise_free(alg):
    """Noise-free voxels made with library HRF k (several k, positions and sizes; bars in eight
    directions; 1000 + 10 times the model pRFFit fits): on the prefit's grid the joint prefit
    (prefitOnly) returns hrfIndex k and the grid point exactly; every fit returns hrfIndex k and
    the RF within the optimizer's own tolerances (tolerances() at the truth with HRF k), r2 1."""
    stim, ci = _bars(np.float32)
    op = _op(stim, alg)
    f0 = _first(op, ci, alg=alg, hrfType=LIB)
    lines = []
    for j, (x, y, s, k) in enumerate(RECOVERY):
        fp, ctx = _lib_fp(op, ci, alg=alg, k=k)
        P = np.array([x, y, s])
        ts = 1000 + 10 * _tc(P, fp, ctx, k)
        if j < 4:
            pf = _fit(f0, op, ci, ts, alg=alg, prefitOnly=1, hrfType=LIB)
            assert pf.hrfIndex == k
            np.testing.assert_array_equal(np.ravel(pf.params), P)
        info = {}
        fit = _fit(f0, op, ci, ts, alg=alg, info=info, hrfType=LIB)
        assert fit.hrfIndex == k and isinstance(fit.hrfIndex, float), (P, k, fit.hrfIndex, info)
        got = np.ravel(fit.params)
        end = info["refit"] if info["hrfRefitKept"] else info
        excess = end["resnorm"] if alg == LM else 1 + end["fval"]
        tol = tolerances(fp, ctx, P, alg, excess, F.percent_tseries_linear(ts))
        assert np.all(np.abs(got - P) <= tol), (P, k, got, tol)
        assert fit.r2 > 1 - 1e-8
        lines.append("x %5.1f y %5.1f s %.1f HRF %2d: prefit HRF %2d, refit %s, error %.1e "
                     "(%.2f of the tolerance)" % (x, y, s, k, info["hrfIndexPrefit"],
                                                  info["hrfRefit"], np.abs(got - P).max(),
                                                  np.max(np.abs(got - P) / tol)))
    print("\n" + alg + ":\n  " + "\n  ".join(lines))


def test_recheck_refits_once_where_another_hrf_is_better():
    """The re-check: where the prefit's HRF is not the best at the fitted RF -- here the true
    HRF's slab of the joint prefit made NaN, so that the prefit starts with another --, the 20
    HRFs compared at the fitted parameters with the optimizer's own objective pick the true one,
    the fit is redone once from the fitted parameters with it, and that end is kept (hrfIndex
    and the RF recovered); with the prefit as it is, the prefit's HRF is confirmed and nothing
    is refitted."""
    stim, ci = _bars(np.float32)
    for alg in (NM, LM):
        op = _op(stim, alg)
        f0 = _first(op, ci, alg=alg, hrfType=LIB)
        k = 10
        fp, ctx = _lib_fp(op, ci, alg=alg, k=k)
        P = np.array([1.9, -1.1, 1.6])
        ts = 1000 + 10 * _tc(P, fp, ctx, k)
        info = {}
        fit = _fit(f0, op, ci, ts, alg=alg, info=info, hrfType=LIB)
        assert fit.hrfIndex == k and info["hrfIndexPrefit"] == k and not info["hrfRefit"]
        assert info["refit"] is None and not info["hrfRefitKept"] and info["hrfIndex"] == k
        values = info["hrfRecheckValues"]
        assert values.shape == (20,) and np.nanargmin(values) == k - 1
        pre = f0.prefit.copy(deep=False)
        mr = np.array(pre.modelResponse)
        mr[k - 1] = np.nan
        pre.modelResponse = mr
        info = {}
        fit = _fit(f0, op, ci, ts, alg=alg, info=info, prefit=pre, hrfType=LIB)
        assert info["hrfIndexPrefit"] != k and info["hrfRefit"] and info["hrfRefitKept"]
        assert fit.hrfIndex == k and info["hrfIndex"] == k
        assert np.nanargmin(info["hrfRecheckValues"]) == k - 1
        assert set(info["refit"]) == {"resnorm" if alg == LM else "fval", "exitflag", "output",
                                      "lean"}
        assert info["refit"]["lean"]["evaluations"] + info["refit"]["lean"]["fallbacks"] == \
            info["refit"]["output"]["funcCount"]
        np.testing.assert_allclose(np.ravel(fit.params), P, atol=2e-3)


def test_recheck_rules():
    """The re-check's choice: the lowest value; the current HRF wherever it ties with the lowest;
    among other HRFs the first of equal values; NaN never chosen (the current HRF kept when every
    value is NaN)."""
    v = np.arange(20, dtype=float)
    assert F._recheck_choice(v, 1) == 1 and F._recheck_choice(v, 5) == 1
    v = np.full(20, 2.0)
    v[[3, 7, 12]] = 1.0
    assert F._recheck_choice(v, 8) == 8 and F._recheck_choice(v, 1) == 4
    v[:] = np.nan
    assert F._recheck_choice(v, 6) == 6
    v[10] = 5.0
    assert F._recheck_choice(v, 6) == 11
    v[5] = 7.0
    assert F._recheck_choice(v, 6) == 11 and F._recheck_choice(v, 11) == 11


def test_best_prefit_pair_rules():
    """best_prefit_pair: the largest r over (HRF, grid point) pairs, NaN left out, the first of
    equal values in the order of the slabs (the lowest hrfIndex), then of the grid; NaN, the
    first grid point and HRF when every r is NaN; ``only`` restricts the choice to one HRF; the
    slabs' HRFs from hrfIndices; a prefit that is not grid points x HRFs x frames refused."""
    rng = np.random.default_rng(5)
    T = 40
    mr = rng.normal(size=(3, 6, T))
    mr /= np.linalg.norm(mr, axis=2, keepdims=True)
    ts = rng.normal(size=T)
    mr[2, 4] = ts - ts.mean()
    mr[2, 4] /= np.linalg.norm(mr[2, 4])
    mr[1, 5] = mr[2, 4]                                 # (an exact tie: the lower HRF wins)
    maxr, g, k, r = F.best_prefit_pair(mr, ts)
    assert (g, k) == (6, 2) and r.shape == (3, 6)
    maxr, g, k, _r = F.best_prefit_pair(mr, ts, hrf_indices=[4, 9, 17])
    assert (g, k) == (6, 9)
    assert F.best_prefit_pair(mr, ts, hrf_indices=[4, 9, 17], only=17)[1:3] == (5, 17)
    mr2 = mr.copy()
    mr2[1, 5] = np.nan
    assert F.best_prefit_pair(mr2, ts)[1:3] == (5, 3)
    mr2[:] = np.nan
    maxr, g, k, _r = F.best_prefit_pair(mr2, ts, hrf_indices=[3, 4, 5])
    assert np.isnan(maxr) and (g, k) == (1, 3)
    with pytest.raises(ValueError):
        F.best_prefit_pair(mr[0], ts)
    # the canonical best_prefit is unchanged by any of this
    assert F.best_prefit(mr[0], ts)[1] == int(np.argmax(mr[0] @ ((ts - ts.mean())
                                                                / np.sqrt(np.sum(ts ** 2))))) + 1


def test_float32_storage_and_near_ties():
    """Float32 storage: the choice is the double-precision best of the stored (float32)
    responses -- every pair within twice the float32 products' bound of the float32 maximum is
    computed again in double -- also among near-ties far below float32's resolution (rows that
    differ by one float32 ulp, r differing by ~1e-9) and among random rows; on noisy synthetic
    voxels the joint prefit stored as float32 chooses what the same prefit stored as float64
    chooses, or a pair whose r (float64 storage) is within 1e-7 of that choice's."""
    rng = np.random.default_rng(6)
    for trial in range(40):
        K, n, T = 20, 30, int(rng.integers(50, 400))
        base = rng.normal(size=(1, n, T))
        mr = np.repeat(base, K, axis=0) + rng.normal(size=(K, n, T)) * (
            10.0 ** -rng.integers(3, 8))
        # near-duplicates: rows a float32 ulp apart
        mr[rng.integers(K), rng.integers(n)] = np.nextafter(
            mr[0, 0].astype(np.float32), np.float32(np.inf)).astype(float)
        mr /= np.linalg.norm(mr, axis=2, keepdims=True)
        mr32 = mr.astype(np.float32)
        ts = base[0, 0] + rng.normal(size=T) * 1e-3
        maxr, g, k, _r = F.best_prefit_pair(mr32, ts)
        tn = (ts - ts.mean()) / np.sqrt(np.sum(ts ** 2))
        r64 = mr32.astype(float).reshape(K * n, T) @ tn
        # (the double-precision best of the stored rows, to double rounding: the dot products
        # of T terms, computed here in another blocking)
        assert r64[(k - 1) * n + (g - 1)] >= r64.max() - 1e-13, trial
        assert abs(maxr - r64.max()) <= 1e-13, trial
    # the joint prefit: float32 against float64 storage on noisy voxels
    stim, ci = _bars()
    op = _op(stim, NM)
    f0 = _first(op, ci, hrfType=LIB)
    fp, ctx = _lib_fp(op, ci)
    fp.prefit = f0.prefit
    mr64 = F.prefit_model_responses(fp, ctx, dtype=np.float64)
    np.testing.assert_array_equal(mr64.astype(np.float32), f0.prefit.modelResponse)
    same = 0
    for v in range(30):
        k = int(rng.integers(1, 21))
        P = [rng.uniform(-6, 6), rng.uniform(-6, 6), rng.uniform(0.7, 4)]
        m = _tc(P, fp, ctx, k)
        ts = 1000 + 10 * m / m.std() + rng.normal(0, 5, m.size)
        tsp = F.percent_tseries_linear(ts)
        a = F.best_prefit_pair(f0.prefit.modelResponse, tsp)
        b = F.best_prefit_pair(mr64, tsp)
        if a[1:3] == b[1:3]:
            same += 1
        else:
            # (the stored float32 rows move each r by at most u = 2^-24: the two choices' r
            # within 2u)
            tn = (tsp - tsp.mean()) / np.sqrt(np.sum(tsp ** 2))
            assert b[0] - mr64[a[2] - 1, a[1] - 1] @ tn <= 2.5 * 2.0 ** -24, (a, b)
    assert same >= 25, same


def test_prefit_only_returns_the_pair():
    """prefitOnly with the library: the joint prefit's pair -- the grid point's parameters,
    hrfIndex (float), bestFitVoxel, canonicalModel the library kernel at the frame period --, r2
    and r what the nonlinear fit reports at the pair's point (2026-12-08: getModelResidual's
    correlation of that HRF's model with the series, squared, and its per-run r), which on this
    single scan (its series made mean 0) is best_prefit_pair's maxr to the float32 rows'
    rounding; ``matlab=True`` gives MATLAB's maxr and maxr^2 themselves; the verbose line ends
    with the hrfIndex; a canonical prefitOnly fit has no hrfIndex."""
    stim, ci = _bars()
    op = _op(stim, NM)
    f0 = _first(op, ci, hrfType=LIB)
    fp, ctx = _lib_fp(op, ci, k=6)
    P = np.array([2.5, 2.5, 3.0])
    ts = 1000 + 10 * _tc(P, fp, ctx, 6) + np.random.default_rng(7).normal(0, 2, 108)
    said = []
    pf = _fit(f0, op, ci, ts, prefitOnly=1, hrfType=LIB, verbose=1, disp=said.append)
    pts = F.percent_tseries_linear(ts)
    maxr, g, k, _r = F.best_prefit_pair(f0.prefit.modelResponse, pts)
    assert pf.hrfIndex == float(k) and pf.bestFitVoxel == float(g)
    point = [np.ravel(f0.prefit.x)[g - 1], np.ravel(f0.prefit.y)[g - 1],
             np.ravel(f0.prefit.rfHalfWidth)[g - 1]]
    np.testing.assert_array_equal(np.ravel(pf.params), point)
    # (the model pRFFit fits with HRF k at the point -- single products, as nelder-mead's)
    m = F._model_time_courses(np.asarray(point, float), fp, ctx, double=False, hrf_index=k)[0][0]
    corr = np.corrcoef(m, pts)[0, 1]
    assert pf.r.shape == (1, 1) and pf.r[0, 0] == pytest.approx(corr, rel=1e-9)
    assert pf.r2 == pytest.approx(corr ** 2, rel=1e-9)
    assert pf.r2 == pytest.approx(maxr ** 2, rel=1e-5)
    mat = F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, prefit=f0.prefit,
                   fitTypeParams=ftp(prefitOnly=1, hrfType=LIB), tSeries=ts, framePeriod=1.5,
                   junkFrames=0.0, paramsInfo=f0.paramsInfo, disp=quiet, warn=quiet, matlab=True)
    assert mat.r == maxr and mat.r2 == maxr ** 2 and mat.hrfIndex == float(k)
    np.testing.assert_array_equal(mat.params, pf.params)
    np.testing.assert_array_equal(pf.canonicalModel.hrf, HL.library_hrf(1.5, k).hrf)
    assert pf.modelResponse is f0.prefit.modelResponse
    assert said[-1].endswith(" hrfIndex=%i" % k)
    f1 = _first(op, ci)
    assert "hrfIndex" not in _fit(f1, op, ci, ts, prefitOnly=1)


def test_forced_hrf_index():
    """hrfIndex given to a fit (a script's or the API's option: no application path passes one to
    a fit -- pRFPlot's fit now and Shift refit choose the HRF again --, only getModelResponse
    gets a stored voxel's d.hrfIndex): the fit uses that
    HRF throughout -- the prefit's choice among its grid points only, no re-check --; without a
    prefit's responses only that HRF's are computed (hrfIndices [[k]]), and a library prefit
    given without it gets them for the call."""
    stim, ci = _bars()
    op = _op(stim, NM)
    f0 = _first(op, ci, hrfType=LIB)
    fp, ctx = _lib_fp(op, ci, k=3)
    P = np.array([-1.2, 2.1, 1.5])
    ts = 1000 + 10 * _tc(P, fp, ctx, 3)
    tsp = F.percent_tseries_linear(ts)
    for k in (3, 15):
        info = {}
        fit = _fit(f0, op, ci, ts, info=info, hrf_index=k, hrfType=LIB, prefitOnly=1)
        _maxr, g, kk, _r = F.best_prefit_pair(f0.prefit.modelResponse, tsp, only=k)
        assert fit.hrfIndex == k == kk and fit.bestFitVoxel == g
        info = {}
        fit = _fit(f0, op, ci, ts, info=info, hrf_index=float(k), hrfType=LIB)
        assert fit.hrfIndex == k and info["hrfForced"] and info["hrfRecheckValues"] is None
        assert not info["hrfRefit"] and info["hrfIndexPrefit"] == k
    np.testing.assert_allclose(np.ravel(_fit(f0, op, ci, ts, hrf_index=3, hrfType=LIB).params),
                               P, atol=2e-3)
    one = F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci, concatInfoIsOwn=True,
                   fitTypeParams=ftp(hrfType=LIB), returnPrefit=True, framePeriod=1.5,
                   junkFrames=0.0, disp=quiet, warn=quiet, hrfIndex=12)
    assert one.prefit.modelResponse.shape[0] == 1
    np.testing.assert_array_equal(one.prefit.hrfIndices, [[12.0]])
    np.testing.assert_array_equal(one.prefit.modelResponse[0], f0.prefit.modelResponse[11])
    fit = _fit(one, op, ci, ts, hrf_index=5, hrfType=LIB, prefitOnly=1)
    assert fit.hrfIndex == 5


def test_refusals():
    """hrfType other than the two values, an hrfIndex that is not 1 to 20, an hrfIndex with
    hrfType 'canonical' (None and NaN are 'not given'), getModelResponse with the library and no
    hrfIndex, a prefit of the other HRF option, gaussian-hdr with the library (pRFFit and
    check_hrf_type): ValueError, saying what is wrong."""
    stim, ci = _bars()
    op = _op(stim, NM)
    f0 = _first(op, ci)
    flib = _first(op, ci, hrfType=LIB)
    ts = 1000 + np.random.default_rng(8).normal(size=108)
    with pytest.raises(ValueError, match="'canonical' or 'GLMsingle library'"):
        _fit(f0, op, ci, ts, hrfType="library")
    with pytest.raises(ValueError, match="hrfIndex must be"):
        _fit(flib, op, ci, ts, hrf_index=21, hrfType=LIB)
    with pytest.raises(ValueError, match="hrfIndex .* is for hrfType 'GLMsingle library'"):
        _fit(f0, op, ci, ts, hrf_index=2)
    _fit(f0, op, ci, ts, hrf_index=np.nan)
    with pytest.raises(ValueError, match="needs hrfIndex"):
        F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, getModelResponse=1,
                 params=np.array([[1.0, 1.0, 1.0]]), fitTypeParams=ftp(hrfType=LIB), tSeries=ts,
                 framePeriod=1.5, junkFrames=0.0, paramsInfo=f0.paramsInfo, disp=quiet,
                 warn=quiet)
    with pytest.raises(ValueError, match="computed with hrfType 'canonical'"):
        _fit(f0, op, ci, ts, hrfType=LIB)
    with pytest.raises(ValueError, match="computed with hrfType 'GLMsingle library'"):
        _fit(flib, op, ci, ts)
    with pytest.raises(ValueError, match="fits its own HRF"):
        _first(op, ci, "gaussian-hdr", hrfType=LIB)
    with pytest.raises(ValueError, match="fits its own HRF"):
        F.check_hrf_type(ftp(rfType="gaussian-hdr", hrfType=LIB))
    assert F.check_hrf_type(ftp(rfType="gaussian-hdr")) == HL.CANONICAL
    assert F.check_hrf_type(ftp(rfType="gaussian-DoG-CSS", hrfType=LIB)) == LIB
    with pytest.raises(ValueError, match="'canonical' or 'GLMsingle library'"):
        F.check_hrf_type({"hrfType": "spm"})


def test_interrogator_keeps_the_joint_prefit(headless_ui, tmp_path, monkeypatch):
    """The interrogator with the library: its first click computes the joint prefit, the next
    clicks reuse it -- also a click given hrfIndex (a script's: pRFPlot passes none to a fit),
    whose fit uses that HRF --; the canonical HRF's prefit is another (the key holds hrfType,
    also under MATLAB_INTERROGATOR_PREFIT); the live figure's title names the library HRF and its
    HRF panel shows that kernel at the frame period."""
    from _session_factory import make_session
    from mrpytools.analysis.prf import stimulus as S_
    stim, ci = _bars(np.float64)
    n = stim[0].im.shape[2]
    op = _op(stim, NM)
    fp, ctx = _lib_fp(op, ci, k=9)
    data = np.zeros((2, 1, 1, n))
    data[0, 0, 0] = 1000 + 10 * _tc([2.3, -1.4, 1.3], fp, ctx, 9)
    data[1, 0, 0] = 1000 + 10 * _tc([-3.0, 2.0, 2.0], fp, ctx, 4)
    v = make_session(str(tmp_path / "s"), [data], junk=0, monkeypatch=monkeypatch)
    monkeypatch.setattr(S_, "get_stim", lambda v_, scan, fp_, **k: [s.copy(deep=False)
                                                                     for s in stim])
    F.clear_interrogator_state()
    computed = []
    real = F.prefit_model_responses
    monkeypatch.setattr(F, "prefit_model_responses",
                        lambda *a, **k: computed.append(k.get("hrf_indices")) or real(*a, **k))
    params = ftp(hrfType=LIB)
    fit = F.pRFFit(v, 1, 1, 1, 1, 1, [], fitTypeParams=params, disp=quiet, warn=quiet)
    assert computed == [None] and fit.hrfIndex == 9
    fit = F.pRFFit(v, 1, 1, 2, 1, 1, [], fitTypeParams=params, disp=quiet, warn=quiet)
    assert computed == [None] and fit.hrfIndex == 4
    fit = F.pRFFit(v, 1, 1, 1, 1, 1, [], fitTypeParams=params, hrfIndex=12, disp=quiet,
                   warn=quiet)
    assert computed == [None] and fit.hrfIndex == 12
    F.pRFFit(v, 1, 1, 1, 1, 1, [], fitTypeParams=ftp(), disp=quiet, warn=quiet)
    assert computed == [None, None]
    keys = [F._interrogator_prefit_key(None, 1, MatStruct(**ftp(**e), initParams=np.zeros((1, 3))))
            for e in ({}, {"hrfType": "canonical"}, {"hrfType": LIB})]
    assert keys[0] == keys[1] != keys[2]
    assert F._key_model(keys[0]) != F._key_model(keys[2])
    # the live figure (dispModelFit) with the library
    ctx.has_view = True
    spec = F.disp_model_fit(np.array([2.3, -1.4, 1.3]), fp, np.zeros(n), np.zeros(n),
                            np.zeros((33, 33)), ctx=ctx, show=False, hrf_index=9)
    assert "GLMsingle library HRF 9" in spec.panels[0].title
    np.testing.assert_array_equal(spec.panels[2].traces[0].y, HL.library_hrf(1.5, 9).hrf[0])


def _interrogator_session(tmp_path, monkeypatch):
    """A session of two voxels made with library HRFs 9 and 4 on the bars (test_interrogator_
    keeps_the_joint_prefit's), the interrogator's state cleared."""
    from _session_factory import make_session
    from mrpytools.analysis.prf import stimulus as S_
    stim, ci = _bars(np.float64)
    n = stim[0].im.shape[2]
    op = _op(stim, NM)
    fp, ctx = _lib_fp(op, ci, k=9)
    data = np.zeros((2, 1, 1, n))
    data[0, 0, 0] = 1000 + 10 * _tc([2.3, -1.4, 1.3], fp, ctx, 9)
    data[1, 0, 0] = 1000 + 10 * _tc([-3.0, 2.0, 2.0], fp, ctx, 4)
    v = make_session(str(tmp_path / "s"), [data], junk=0, monkeypatch=monkeypatch)
    monkeypatch.setattr(S_, "get_stim", lambda v_, scan, fp_, **k: [s.copy(deep=False)
                                                                     for s in stim])
    F.clear_interrogator_state()
    return v


def test_interrogator_recheck_draws_nothing(headless_ui, tmp_path, monkeypatch):
    """The interrogator (dispFit: dispModelFit at every evaluation of the fit) with the library:
    the re-check's 20 evaluations at the fitted parameters draw nothing -- the window does not
    run through 'GLMsingle library HRF 1' .. 20 before the final figure --; the fit's own
    evaluations draw (with the HRF they use), and the last figure is the final HRF's."""
    v = _interrogator_session(tmp_path, monkeypatch)
    events = []
    real_draw, real_values = F.disp_model_fit, F._hrf_values

    def draw(*a, **k):
        events.append(("draw", k["ctx"].hrf_index if k.get("hrf_index") is None
                       else k["hrf_index"]))
        return real_draw(*a, **k)

    def values(*a, **k):
        events.append(("recheck",))
        out = real_values(*a, **k)
        events.append(("done",))
        return out

    monkeypatch.setattr(F, "disp_model_fit", draw)
    monkeypatch.setattr(F, "_hrf_values", values)
    info = {}
    fit = F.pRFFit(v, 1, 1, 1, 1, 1, [], fitTypeParams=ftp(hrfType=LIB), disp=quiet, warn=quiet,
                   optim_info=info)
    assert fit.hrfIndex == 9 and info["hrfRecheckValues"].size == 20
    start, end = events.index(("recheck",)), events.index(("done",))
    assert end == start + 1                             # (nothing drawn in between)
    before = [e[1] for e in events[:start] if e[0] == "draw"]
    assert len(before) > 10 and set(before) == {info["hrfIndexPrefit"]}
    assert [e for e in events if e[0] == "draw"][-1][1] == fit.hrfIndex


def test_interrogator_refuses_before_keeping(headless_ui, tmp_path, monkeypatch):
    """The interrogator's dialog (pRFFitParamsOnly: its first click, or Shift) answered with
    rfType 'gaussian-hdr' and hrfType 'GLMsingle library' -- which pRFFit refuses -- is refused
    right after the dialog (fit.LIBRARY_REFUSAL) and not kept: the next click asks again (and
    fits with the new answer) instead of raising the same error at every click; an answer
    pRFFit takes is kept for the next clicks, as before."""
    v = _interrogator_session(tmp_path, monkeypatch)
    answers = [ftp(rfType="gaussian-hdr", hrfType=LIB), ftp(hrfType=LIB)]
    asked = []
    monkeypatch.setattr(F, "_ask_fit_type_params",
                        lambda v_, **k: asked.append(1) or dict(answers[len(asked) - 1]))
    for shift in (True, False):
        F.clear_interrogator_state()
        asked.clear()
        with pytest.raises(ValueError, match="fits its own HRF") as err:
            F.pRFFit(v, 1, 1, 1, 1, 1, [], shift_down=shift, disp=quiet, warn=quiet)
        assert str(err.value) == F.LIBRARY_REFUSAL % "gaussian-hdr"
        assert F._state_get("fitTypeParams") is None and len(asked) == 1
        fit = F.pRFFit(v, 1, 1, 1, 1, 1, [], disp=quiet, warn=quiet)
        assert len(asked) == 2 and fit.hrfIndex == 9
        F.pRFFit(v, 1, 1, 2, 1, 1, [], disp=quiet, warn=quiet)
        assert len(asked) == 2                          # (kept: not asked again)


def _slower_stimulus():
    """The bars with each frame shown for two time steps of 0.75 s (216 frames) over the 108
    volumes of 1.5 s: a stimulus whose time step is not the frame period (pRFFit resamples the
    model to the volumes)."""
    stim, ci = _bars()
    s = stim[0]
    im = np.repeat(np.asarray(s.im), 2, axis=2)
    t = (np.arange(im.shape[2]) * 0.75).reshape(1, -1)        # (from 0: no NaN at volume 1)
    return [MatStruct(x=s.x, y=s.y, t=t, im=np.asfortranarray(im))], ci


def test_kernel_shown_at_the_frame_period():
    """A stimulus whose time step (0.75 s) is not the frame period (1.5 s): the fit convolves
    with the kernels at the time step -- getcanonicalhrflibrary(0.75, 0.75), each HRF's response
    to a stimulus lasting one time step --, and what is kept and shown -- the fit's and
    prefitOnly's canonicalModel, getModelResponse's canonical (pRFPlot's HRF panel, the driver's
    canonicalModel), dispModelFit's HRF panel -- is that response sampled at the frame period,
    getcanonicalhrflibrary(0.75, 1.5): as MATLAB's canonicalModel is the gamma the fit samples
    at the time step, sampled at the frame period. Not getcanonicalhrflibrary(1.5, 1.5) (the
    response to a 1.5-s stimulus) nor the fit's kernel itself."""
    stim, ci = _slower_stimulus()
    op = _op(stim, LM)
    f0 = _first(op, ci, alg=LM, hrfType=LIB)
    fp, ctx = _lib_fp(op, ci, alg=LM, k=6)
    dt = M.median(np.diff(np.ravel(fp.stimT)))
    assert dt == pytest.approx(0.75) and HL._boxcar(dt) == 8
    P = np.array([2.0, -1.5, 1.5])
    ts = 1000 + 10 * _tc(P, fp, ctx, 6) + np.random.default_rng(3).normal(0, 0.5, 108)
    fit = _fit(f0, op, ci, ts, alg=LM, hrfType=LIB)
    k = int(fit.hrfIndex)
    shown = HL.library_hrf(dt, k, 1.5)
    _same(fit.canonicalModel, shown, "canonicalModel")
    np.testing.assert_array_equal(shown.hrf[0], HL.getcanonicalhrflibrary(dt, 1.5)[k - 1])
    np.testing.assert_array_equal(shown.time[0], mcolon(0, 1.5, 50.7).ravel())
    # (the same response function as the fit's kernel, at every second sample of the time step)
    used = HL.prf_library(dt)[k - 1]
    np.testing.assert_allclose(shown.hrf[0] / shown.hrf[0].max(), used[::2] / used[::2].max(),
                               rtol=0, atol=1e-14)
    assert not np.allclose(shown.hrf[0], HL.getcanonicalhrflibrary(1.5, 1.5)[k - 1][:34])
    pf = _fit(f0, op, ci, ts, alg=LM, hrfType=LIB, prefitOnly=1)
    _same(pf.canonicalModel, HL.library_hrf(dt, int(pf.hrfIndex), 1.5), "prefitOnly")
    m = F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, getModelResponse=1,
                 params=fit.params, fitTypeParams=ftp(algorithm=LM, hrfType=LIB), tSeries=ts,
                 framePeriod=1.5, junkFrames=0.0, paramsInfo=f0.paramsInfo, hrfIndex=k,
                 disp=quiet, warn=quiet)
    _same(m.canonical, shown, "getModelResponse")
    ctx.has_view = True
    spec = F.disp_model_fit(fit.params, fp, np.zeros(108), np.zeros(108), np.zeros((33, 33)),
                            ctx=ctx, show=False, hrf_index=k)
    np.testing.assert_array_equal(spec.panels[2].traces[0].x, shown.time[0])
    np.testing.assert_array_equal(spec.panels[2].traces[0].y, shown.hrf[0])


# ----------------------------------------------------------------------------------------------
# 4. every rfType; where the kernel enters
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rf_type", RF_TYPES)
def test_every_rftype_fits_with_the_library(rf_type):
    """Every rfType but gaussian-hdr fits with the library, nelder-mead in single precision and
    levenberg-marquardt in double (tests/test_prf_lean.py's bars, a concatenation of two runs for
    the latter): a voxel made with library HRF 9 and noise comes back with an hrfIndex of 1 to
    20, a good r2, the re-check's 20 values; the verbose line ends with the hrfIndex."""
    rng = np.random.default_rng(RF_TYPES.index(rf_type))
    for alg, dtype, lay in ((NM, np.float32, "single"), (LM, np.float64, "concat")):
        fp, ctx = setup(rf_type, alg, dtype, lay, extra={"hrfType": LIB})
        ctx.hrf_type, ctx.hrf_index = LIB, 9
        stim = fp.stim
        op = ctx.stim_operator(fp)
        ci = fp.concatInfo
        f0 = F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci, concatInfoIsOwn=True,
                      fitTypeParams=ftp(rfType=rf_type, algorithm=alg, hrfType=LIB),
                      returnPrefit=True, framePeriod=1.5, junkFrames=0.0, disp=quiet,
                      warn=quiet)
        p0 = truth(fp, rng)
        m = F._model_time_courses(p0, fp, ctx, double=True)[0][0]
        ts = 1000 + 10 * m / m.std() + rng.normal(0, 1, m.size)
        if lay == "concat":
            ts = ts - 900                    # (a concatenation's series: no percent conversion)
        info, said = {}, []
        fit = F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, prefit=f0.prefit,
                       fitTypeParams=ftp(rfType=rf_type, algorithm=alg, hrfType=LIB,
                                         verbose=1),
                       tSeries=ts, framePeriod=1.5, junkFrames=0.0, paramsInfo=f0.paramsInfo,
                       optim_info=info, disp=said.append, warn=quiet)
        assert 1 <= fit.hrfIndex <= 20 and fit.hrfIndex == info["hrfIndex"]
        assert np.ravel(fit.params).size == np.size(f0.paramsInfo.initParams)
        assert np.isfinite(fit.r2) and fit.r2 > 0.6, (rf_type, alg, fit.r2)
        assert info["hrfRecheckValues"].shape == (20,)
        assert said[-1].endswith(" hrfIndex=%i" % fit.hrfIndex) and stim is op.stim


def _literal_course(op, fp, P, k, kernel_first):
    """Run 1's model time course written out: the centre's and the surround's Gaussians times
    the stimulus (double frames), the library kernel k convolved (numpy's convolve) with each
    drive before the model's formula (kernel_first) or with the formula's result after it, the
    junk frames dropped, the concatenation's filtering (applyConcatFiltering: a single scan's
    detrend) and the mean."""
    X, Y = np.asarray(fp.stimX), np.asarray(fp.stimY)
    S = op.matrix(1)
    name = M.model_from_params(fp.rfType, fp.paramNames, P.size)
    x, y, s = P[:3]

    def drive(sd):
        rf = np.exp(-(((X - x) ** 2) / (2 * sd ** 2) + ((Y - y) ** 2) / (2 * sd ** 2)))
        return rf.ravel(order="F") @ S

    h = HL.prf_library(1.5)[k - 1]
    n = S.shape[1]

    def conv(d):
        return np.convolve(d, h)[:n]

    if name == "pRF_DoG_CSS":
        a, b = drive(s), drive(P[3])
        if kernel_first:
            a, b = conv(a), conv(b)
        z = a * P[4] + b * P[5]
        out = np.sign(z) * np.abs(z) ** P[6]
    elif name == "pRF_divNorm":
        a, b = drive(s), drive(P[3])
        if kernel_first:
            a, b = conv(a), conv(b)
        out = (P[4] * a + P[6]) / (P[5] * b + P[7]) - P[6] / P[7]
    else:                                                   # pRF_css
        out = drive(s) ** P[3]
    if not kernel_first:
        out = conv(out)
    out = M.apply_concat_filtering(out, fp.concatInfo, 1)
    return out


def test_kernel_before_the_nonlinearity_where_the_model_says():
    """The library kernel enters exactly where the canonical HRF does: before the nonlinearity
    for pRF_DoG_CSS and pRF_divNorm (each drive convolved, then combined), after it for the others
    (pRF_css: the powered drive convolved) -- getModelResidual's time courses against literal
    computations, to 1e-12 of their scale; the other order differs."""
    for rf, P, first in (("gaussian-DoG-CSS", [1.2, -0.8, 1.1, 3.0, 1.0, -0.3, 0.6], True),
                         ("divNorm", [1.2, -0.8, 1.1, 3.0, 1.5, 0.8, 2.0, 5.0], True),
                         ("gaussian-css", [1.2, -0.8, 1.1, 0.6], False)):
        fp, ctx = setup(rf, LM, np.float64, extra={"hrfType": LIB})
        ctx.hrf_type = LIB
        op = ctx.stim_operator(fp)
        P = np.array(P, dtype=float)
        for k in (2, 13):
            got = F._model_time_courses(P, fp, ctx, double=True, hrf_index=k)[0][0]
            want = _literal_course(op, fp, P, k, first)
            other = _literal_course(op, fp, P, k, not first)
            scale = np.abs(want).max()
            assert np.abs(got - want).max() <= 1e-12 * scale, (rf, k)
            assert np.abs(other - want).max() > 1e-3 * scale, (rf, k)


# ----------------------------------------------------------------------------------------------
# 5. the lean objective with library HRFs, the cache
# ----------------------------------------------------------------------------------------------
def _lib_objective(fp, ctx, series, k):
    return F._LibraryObjectives(fp, ctx, str(fp.algorithm), series).get(k)[1]


@pytest.mark.parametrize("rf_type", RF_TYPES)
def test_lean_value_agrees_with_library_hrfs(rf_type, monkeypatch):
    """The lean objective with library HRFs (both algorithms and precisions, a single scan and a
    concatenation with junk frames, HRFs 1, 12 and 20): its value equals getModelResidual's with
    the same HRF to 1e-12 where both compute the products in double, and getModelResidual given
    the lean products equals it to 1e-12 in both precisions (test_prf_lean's criteria); an
    evaluation it leaves to getModelResidual returns that value, bit for bit."""
    rng = np.random.default_rng(20 + RF_TYPES.index(rf_type))
    worst = {"double": 0.0, "formula": 0.0}
    n_lean = n_eval = 0
    for alg in (NM, LM):
        for dtype in (np.float32, np.float64):
            for lay in ("single", "junk"):
                fp, ctx = setup(rf_type, alg, dtype, lay, extra={"hrfType": LIB})
                ctx.hrf_type = LIB
                model = M.model_by_name(F._model_name(fp, ctx))
                # (the junk-frame concatenation: every model drops the runs' junk frames by
                # default -- pRF_gaussian and pRF_elliptical too, which with matlab=True keep
                # pRF_gaussian.m's rule and are resampled there: no lean path)
                double = ctx.stim_operator(fp).matrix(1).dtype == np.float64
                for k in (1, 12, 20):
                    ctx.hrf_index = k
                    p0 = truth(fp, rng)
                    if model.name == "pRF_elliptical":
                        p0[3], p0[4] = 1.6, 0.4
                    series = series_for(fp, ctx, p0, rng)
                    obj = _lib_objective(fp, ctx, series, k)
                    assert obj is not None, (alg, lay, k)
                    for P in [p0] + around(p0, rng, 5):
                        P = P.reshape(1, -1)
                        want = F.get_model_residual(P, series, fp, ctx=ctx, hrf_index=k)[0]
                        got = obj.evaluate(P)
                        n_eval += 1
                        lab = (rf_type, alg, np.dtype(dtype).name, lay, k, P)
                        if got is None:
                            np.testing.assert_array_equal(obj(P, series, fp), want,
                                                          err_msg=str(lab))
                            continue
                        n_lean += 1
                        if double:
                            d = diff(got, want, alg)
                            worst["double"] = max(worst["double"], d)
                            assert d <= 1e-12, lab
                        with monkeypatch.context() as mp:
                            inject(mp, obj, P)
                            same = F.get_model_residual(P, series, fp, ctx=ctx, hrf_index=k)[0]
                        d = diff(got, same, alg)
                        worst["formula"] = max(worst["formula"], d)
                        assert d <= 1e-12, (lab, "formula")
    assert n_lean >= 0.7 * n_eval, (n_lean, n_eval)
    print("\n%s: %d/%d lean; largest differences %s" % (rf_type, n_lean, n_eval, worst))


def test_recheck_shares_the_stimulus_products():
    """The re-check's evaluation of the 20 HRFs at one point (lean.evaluate_hrfs: the stimulus
    products computed once) gives each objective's own value, bit for bit, None where it would
    leave the evaluation to getModelResidual; the fit's re-check values are the optimizer's own
    objective at the fitted parameters with each HRF."""
    rng = np.random.default_rng(9)
    for rf, alg, dtype in (("gaussian", NM, np.float32), ("gaussian-DoG-CSS", LM, np.float64),
                           ("gaussian-elliptical", NM, np.float32)):
        fp, ctx = setup(rf, alg, dtype, extra={"hrfType": LIB})
        ctx.hrf_type, ctx.hrf_index = LIB, 5
        p0 = truth(fp, rng)
        series = series_for(fp, ctx, p0, rng)
        objs = F._LibraryObjectives(fp, ctx, alg, series)
        lean_objs = [objs.get(k)[1] for k in range(1, 21)]
        for P in [p0] + around(p0, rng, 4):
            got = L.evaluate_hrfs(lean_objs, P.reshape(1, -1))
            for k, (o, g) in enumerate(zip(lean_objs, got), 1):
                want = o.evaluate(P.reshape(1, -1))
                if want is None:
                    assert g is None
                else:
                    np.testing.assert_array_equal(np.asarray(g), np.asarray(want))
            values = F._hrf_values(objs, P, series, fp, alg)
            for k in range(1, 21):
                assert values[k - 1] == F._objective_value(objs.get(k)[0], P, series, fp, alg)


def test_cache_keyed_by_hrf():
    """The lean constants of a fit's HRFs: each of the 20 library kernels its own entry within
    the fit's fingerprint -- none evicts another, the next voxel's objectives find them all
    again, the canonical HRF's sits beside them --, each the right HRF's (its value agrees with
    getModelResidual's with that HRF, not with a neighbour's); CACHE_ENTRIES fingerprints at
    most, an evicted fingerprint's HRFs with it; gaussian-hdr's constants are never built with a
    library kernel."""
    rng = np.random.default_rng(10)
    fp, ctx = setup("gaussian-css", NM, np.float64, "junk", extra={"hrfType": LIB})
    ctx.hrf_type, ctx.hrf_index = LIB, 1
    op = ctx.stim_operator(fp)
    p0 = truth(fp, rng)
    series = series_for(fp, ctx, p0, rng)
    objs = F._LibraryObjectives(fp, ctx, NM, series)
    made = [objs.get(k)[1] for k in range(1, 21)]
    consts = [o.const for o in made]
    assert len({id(c) for c in consts}) == 20
    fits = op._lean["fits"]
    assert len(fits) == 1
    entry = next(iter(fits.values()))
    assert len(entry) == 20 and all(key[:2] == (LIB, HL.TSV_SHA256) for key in entry)
    series2 = series_for(fp, ctx, p0, rng)
    objs2 = F._LibraryObjectives(fp, ctx, NM, series2)
    assert all(objs2.get(k)[1].const is consts[k - 1] for k in range(1, 21))
    model = M.model_by_name("pRF_css")
    ctx_c = F._Ctx(False, quiet, quiet, None)
    ctx_c.given_op = op
    canon = L.objective(fp, op, model, NM, series,
                        lambda prm, ts, fparams: F.get_model_residual(prm, ts, fparams,
                                                                      ctx=ctx_c)[0],
                        matlab=False, literal_power=False)
    assert canon is not None and len(entry) == 21 and entry[None] is canon.const
    P = p0.reshape(1, -1)
    for k in (1, 7, 20):
        ctx.hrf_index = k
        s_k = series_for(fp, ctx, p0, rng)               # (a series made with HRF k)
        o = F._LibraryObjectives(fp, ctx, NM, s_k).get(k)[1]
        assert o.const is consts[k - 1]
        got = o.evaluate(P)
        assert got is not None
        assert abs(got - F.get_model_residual(P, s_k, fp, ctx=ctx, hrf_index=k)[0]) <= 1e-12
        other = F.get_model_residual(P, s_k, fp, ctx=ctx, hrf_index=k % 20 + 1)[0]
        assert not abs(got - other) <= 1e-6              # (NaN: a negative slope, clipped)
    for tau in (0.61, 0.62, 0.63, 0.64):          # (other fingerprints: an HRF field changed)
        fp2 = fp.copy(deep=False)
        fp2.tau = tau
        _lib_objective(fp2, ctx, series, 3)
    assert len(fits) == L.CACHE_ENTRIES and entry not in [*fits.values()]
    fph, ctxh = setup("gaussian-hdr", NM, np.float64)
    h = HL.library_hrf(1.5, 1)
    assert L._build(fph, ctxh.stim_operator(fph), M.model_by_name("pRF_gaussianhdr"), False,
                    h) is None


# ----------------------------------------------------------------------------------------------
# 6. getModelResponse with hrfIndex
# ----------------------------------------------------------------------------------------------
def test_get_model_response_reproduces_the_fit():
    """getModelResponse with the fit's params and hrfIndex reproduces the fit's model at its
    parameters -- getModelResidual's modelResponse with that HRF, bit for bit, and with it the
    fit's r2 --; its canonical is the library kernel at the frame period, its hrfIndex the one
    given; another hrfIndex gives another model."""
    stim, ci = _bars()
    rng = np.random.default_rng(12)
    for rf, alg in (("gaussian", NM), ("gaussian-DoG-CSS", LM), ("gaussian-elliptical", NM)):
        op = _op(stim, alg)
        f0 = _first(op, ci, rf, alg, hrfType=LIB)
        fp, ctx = _lib_fp(op, ci, rf, alg, k=8)
        P = np.ravel(fp.initParams).copy()
        P[:3] = [1.1, 2.2, 1.8]
        if rf == "gaussian-elliptical":
            P[3:] = [1.7, 0.5]
        ts = 1000 + 10 * _tc(P, fp, ctx, 8) + rng.normal(0, 1, 108)
        tsp = F.percent_tseries_linear(ts)
        fit = _fit(f0, op, ci, ts, rf, alg, hrfType=LIB)
        k = int(fit.hrfIndex)
        m = F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, getModelResponse=1,
                     params=fit.params, fitTypeParams=ftp(rfType=rf, algorithm=alg,
                                                          hrfType=LIB),
                     tSeries=ts, framePeriod=1.5, junkFrames=0.0, paramsInfo=f0.paramsInfo,
                     hrfIndex=fit.hrfIndex, disp=quiet, warn=quiet)
        ctx.hrf_index = k
        ci2 = ci.copy(deep=False)
        ci2.isConcat = True                     # (pRFFit's own copy of a concatInfo passed in)
        fp.concatInfo = ci2
        res, model, _rf, _r = F.get_model_residual(fit.params, tsp, fp, ctx=ctx, hrf_index=k)
        np.testing.assert_array_equal(m.modelResponse, model.reshape(-1, 1))
        assert m.hrfIndex == fit.hrfIndex
        np.testing.assert_array_equal(m.canonical.hrf, HL.library_hrf(1.5, k).hrf)
        np.testing.assert_array_equal(fit.canonicalModel.hrf, HL.library_hrf(1.5, k).hrf)
        if alg == LM:
            r = tsp - m.modelResponse.ravel()
            r2 = float(1 - np.sum((r - r.mean()) ** 2) / np.sum((tsp - tsp.mean()) ** 2))
        else:
            r2 = M.corr(m.modelResponse.ravel(), tsp) ** 2
        assert r2 == fit.r2, (rf, r2, fit.r2)
        m2 = F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, getModelResponse=1,
                      params=fit.params, fitTypeParams=ftp(rfType=rf, algorithm=alg,
                                                           hrfType=LIB),
                      tSeries=ts, framePeriod=1.5, junkFrames=0.0, paramsInfo=f0.paramsInfo,
                      hrfIndex=k % 20 + 1, disp=quiet, warn=quiet)
        assert not np.array_equal(m2.modelResponse, m.modelResponse)
