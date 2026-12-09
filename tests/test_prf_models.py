"""Tests of analysis/prf/hrf.py and analysis/prf/models.py: pRFv2's HRFs and model files against
literal transcriptions of the MATLAB code (written here statement by statement, loops where
MATLAB loops), and their analytic properties. MATLAB's own numbers: tests/test_prf_fit_reference.py.
"""

import math

import numpy as np
import pytest

from mrpytools.analysis.prf import hrf as H
from mrpytools.analysis.prf import models as M
from mrpytools.io.matfile import MatStruct
from mrpytools.mlab import mcolon, mround

F32 = np.finfo(np.float32).eps


# ----------------------------------------------------------------------------------------------
# transcriptions
# ----------------------------------------------------------------------------------------------
def t_this_gamma(time, amplitude, timelag, offset, tau, exponent):
    """pRFFit.m thisGamma, element by element."""
    exponent = float(mround(exponent))
    out = np.zeros(len(time))
    for k, t in enumerate(time):
        d = t - timelag
        out[k] = ((d / tau) ** (exponent - 1) * math.exp(-d / tau)) / (tau * math.factorial(int(exponent - 1)))
        if d < 0:
            out[k] = 0
    mx, mn = max(out), min(out)
    if mx - mn != 0:
        out = np.array([(g - mn) / (mx - mn) for g in out])
    return amplitude * out + offset


def t_conv_cut(m, h):
    """conv(m, h) then (1:length(m))."""
    n = len(m)
    out = np.zeros(n)
    for k in range(n):
        s = 0.0
        for j in range(len(h)):
            if 0 <= k - j < n:
                s += m[k - j] * h[j]
        out[k] = s
    return out


def t_stim_response(rf, im, n_alloc=None):
    """convolveModelWithStimulus: modelResponse(frameNum) = sum(sum(rfModel.*im(:,:,frameNum)))."""
    n = im.shape[2]
    out = np.zeros(max(n, n_alloc or 0))
    for f in range(n):
        out[f] = np.sum(np.sum(rf * im[:, :, f], axis=0))
    return out


def t_gauss(X, Y, x, y, s):
    return np.exp(-(((X - x) ** 2) / (2 * (s ** 2)) + ((Y - y) ** 2) / (2 * (s ** 2))))


# ----------------------------------------------------------------------------------------------
# a synthetic stimulus: a bar sweeping right, then up (as validation/prffit_check.m's)
# ----------------------------------------------------------------------------------------------
def synth_stim(dtype=np.float64):
    x, y = np.meshgrid(np.arange(-10, 11.0), np.arange(-6, 7.0), indexing="ij")
    n = 30
    im = np.zeros((21, 13, n))
    for k in range(n):
        if k < 14:
            im[:, :, k] = np.abs(x - (-10 + k * 1.5)) <= 1.5
        elif k < 24:
            im[:, :, k] = np.abs(y - (-6 + (k - 14) * 1.3)) <= 1.2
    im2 = np.roll(im, 3, axis=2)
    t = np.arange(n) * 1.5 + 1 / 60
    st1 = MatStruct(x=x, y=y, t=t.reshape(1, -1), im=np.asfortranarray(im, dtype=dtype))
    st2 = MatStruct(x=x, y=y, t=t.reshape(1, -1), im=np.asfortranarray(im2, dtype=dtype))
    return [st1, st2]


def synth_fp(rf_type, dtype=np.float64, is_concat=True):
    stim = synth_stim(dtype)
    fp = MatStruct()
    fp.stim = stim
    fp.rfType = rf_type
    fp.stimX = stim[0].x
    fp.stimY = stim[0].y
    fp.stimT = stim[0].t
    fp.stimExtents = np.array([[-10.0, -6.0, 10.0, 6.0]])
    fp.timelag, fp.tau, fp.exponent = 1.0, 0.6, 6.0
    fp.diffOfGamma, fp.amplitudeRatio, fp.timelag2, fp.tau2, fp.exponent2 = 0.0, 0.3, 2.0, 1.2, 6.0
    fp.concatInfo = MatStruct(n=2.0, runTransition=np.array([[1.0, 30.0], [31.0, 60.0]]),
                              isConcat=is_concat, junkFrames=np.array([[1.0, 2.0]]),
                              totalJunkedFrames=np.array([[2.0, 1.0]]))
    fp.framePeriod = 1.5
    return fp


# ----------------------------------------------------------------------------------------------
# HRFs
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("args", [(0.5, 2, 0.1, 1.2, 4), (1, 1, 0, 0.6, 6), (2, 0, 0.5, 1, 1),
                                  (1, 30, 0, 1, 3), (1, 1, 0, 0.6, 5.6)])
def test_this_gamma_transcription(args):
    t = mcolon(0, 0.1, 25).ravel()
    got = H.this_gamma(t, *args)
    want = t_this_gamma(t, *args)
    np.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-15)


def test_this_gamma_properties():
    t = mcolon(0, 0.1, 25).ravel()
    g = H.this_gamma(t, 2.0, 1.5, 0.25, 0.8, 6)
    assert np.all(g[t < 1.5] == 0.25)                # zero before the lag (plus offset)
    assert g.max() == pytest.approx(2.25)              # scaled 0..1, times amplitude, plus offset
    # a constant (all zero) function is not normalised
    assert np.all(H.this_gamma(t, 1, 30, 0, 1, 3) == 0)


def test_get_canonical_hrf_gamma():
    p = MatStruct(type="gamma", lengthInSeconds=25.0, timelag=1.0, tau=0.6, exponent=6.0,
                  offset=0.0, diffOfGamma=0.0, amplitudeRatio=0.3, timelag2=2.0, tau2=1.2,
                  exponent2=6.0, offset2=0.0)
    for rate in (1.5, 1.4999695400001656, 0.1):
        h = H.get_canonical_hrf(p, rate)
        np.testing.assert_array_equal(h.time, mcolon(0, rate, 25))
        want = t_this_gamma(h.time.ravel(), 1, 1, 0, 0.6, 6) / 100
        want = want / want.max()
        np.testing.assert_allclose(h.hrf.ravel(), want, rtol=1e-14, atol=1e-16)
        assert h.hrf.max() == 1.0
    p.diffOfGamma = 1.0
    h = H.get_canonical_hrf(p, 1.5)
    t = h.time.ravel()
    want = t_this_gamma(t, 1, 1, 0, 0.6, 6) / 100 - t_this_gamma(t, 0.3, 2, 0, 1.2, 6) / 100
    np.testing.assert_allclose(h.hrf.ravel(), want / want.max(), rtol=1e-13, atol=1e-16)


def test_rm_hrf_twogammas():
    t = mcolon(0, 1.5, 25).ravel()
    for params in (None, [5, 5, 10, 7, 0.3], [5.4, 5.2, 10.8, 7.35, 0.35]):
        got = H.rm_hrf_twogammas(t, params)
        p = [5.4, 5.2, 10.8, 7.35, 0.35] if params is None else params
        want = np.zeros(t.size)
        for k, tt in enumerate(t):
            a1 = p[0] ** 2 / p[1] ** 2 * 8 * math.log(2)
            b1 = p[1] ** 2 / p[0] / 8 / math.log(2)
            a2 = p[2] ** 2 / p[3] ** 2 * 8 * math.log(2)
            b2 = p[3] ** 2 / p[2] / 8 / math.log(2)
            want[k] = (tt / p[0]) ** a1 * math.exp(-(tt - p[0]) / b1) - p[4] * (
                (tt / p[2]) ** a2 * math.exp(-(tt - p[2]) / b2))
        np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-16)
    # peak2 = 0: the second 'gamma' is the indicator of the time nearest to peak2
    got = H.rm_hrf_twogammas(mcolon(0, 0.5, 25).ravel(), [5, 5, 0, 0, 0.3])
    assert got[0] == pytest.approx(0 - 0.3)
    with pytest.raises(ValueError):
        H.rm_hrf_twogammas(t, [0, 5, 10, 7, 0.3])
    # getCanonicalHRF's 'rmHrfTwoGammas': not normalised
    p = MatStruct(lengthInSeconds=25.0, function="rmHrfTwoGammas", params=None)
    h = H.get_canonical_hrf(p, 1.5)
    np.testing.assert_allclose(h.hrf.ravel(), H.rm_hrf_twogammas(t), rtol=0)
    with pytest.raises(ValueError):
        H.get_canonical_hrf(MatStruct(lengthInSeconds=25.0, function="getGammaHrf"), 1.5)


# ----------------------------------------------------------------------------------------------
# MATLAB helpers
# ----------------------------------------------------------------------------------------------
def test_median_matlab():
    assert M.median([3, 1, 2]) == 2
    a, b = 0.1 * (1 + 2 ** -52), 0.3
    assert M.median([b, a]) == a + (b - a) / 2
    assert M.median([-1.0, 3.0]) == 1.0
    assert np.isnan(M.median([1.0, np.nan]))


def test_corr_scale_and_offset():
    rng = np.random.default_rng(1)
    a = rng.standard_normal(50)
    b = 0.4 * a + rng.standard_normal(50)
    assert M.corr(a, b) == pytest.approx(np.corrcoef(a, b)[0, 1], abs=1e-15)
    assert np.isnan(M.corr(a, np.full(50, 3.0)))
    t = rng.standard_normal(40)
    m = 0.7 * t + 2 + 0.1 * rng.standard_normal(40)
    got, res = M.scale_and_offset(m, t)
    design = np.column_stack([m, np.ones(40)])
    beta = np.linalg.pinv(design) @ t
    np.testing.assert_allclose(got, design @ beta, rtol=1e-12)
    np.testing.assert_allclose(res, t - design @ beta, rtol=1e-12, atol=1e-14)
    # a negative weight is clipped to 0: the model becomes the constant
    got, res = M.scale_and_offset(-m, t)
    beta = np.linalg.pinv(np.column_stack([-m, np.ones(40)])) @ t
    np.testing.assert_allclose(got, np.full(40, beta[1]), rtol=1e-12)
    # NaN or Inf: the model as it is, the residual the series
    bad = m.copy()
    bad[3] = np.nan
    got, res = M.scale_and_offset(bad, t)
    assert np.isnan(got[3]) and np.array_equal(res, t)


def test_pinv_matlab_tolerance():
    A = np.column_stack([np.zeros(10), np.ones(10)])
    np.testing.assert_allclose(M.pinv(A), np.linalg.pinv(A), atol=1e-15)
    assert M.pinv(np.zeros((3, 2))).shape == (2, 3)


def test_cart2pol_r2d_round_constraint():
    th, r = M.cart2pol(-1.0, 1.0)
    assert th == pytest.approx(3 * np.pi / 4) and r == pytest.approx(math.sqrt(2))
    assert M.r2d(np.pi) == pytest.approx(180)
    np.testing.assert_allclose(M.r2d(np.array([7.0, -7.0])), np.array([7, -7]) / (2 * np.pi) * 360 - [360, -360])
    np.testing.assert_array_equal(M.round_constraint([14.318, -8.1138, 0.05, np.inf]),
                                  [14.3, -8.1, 0.1, np.inf])


def test_event_related_detrend_transcription():
    rng = np.random.default_rng(2)
    for n in (40, 33, 168):
        d = rng.standard_normal((n, 3)) + np.linspace(0, 3, n)[:, None]
        A = np.column_stack([mcolon(0, 1 / (n - 1), 1).ravel(), np.ones(n)])
        reg = (np.linalg.inv(A.T @ A) @ A.T) @ d
        np.testing.assert_allclose(M.event_related_detrend(d), d - np.outer(A[:, 0], reg[0]),
                                   rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(M.event_related_detrend(d, True), d - A @ reg, atol=1e-13)
        # the same regression as signalproc's (computed another way)
        from mrpytools.analysis.signalproc import event_related_detrend as erd
        np.testing.assert_allclose(M.event_related_detrend(d), erd(d), atol=1e-12)


def test_apply_concat_filtering():
    rng = np.random.default_rng(3)
    n = 40
    ts = rng.standard_normal(n) + np.linspace(0, 2, n)
    f = 1 - np.exp(-((np.arange(n) / n * 10) ** 2))
    f[n - 1:n // 2:-1] = f[1:n // 2]
    f[0] = 1
    u = rng.standard_normal(n)
    u /= np.linalg.norm(u)
    # transcription: detrend, highpass, projection, mean removal
    d = M.event_related_detrend(ts[:, None])[:, 0]
    want = np.real(np.fft.ifft(np.fft.fft(d) * f))
    want = want - u * (u @ want)
    want = want - want.mean()
    filters = np.empty((1, 2), dtype=object)
    filters[0, 0] = f.reshape(1, -1)
    filters[0, 1] = f[:10].reshape(1, -1)
    ci = MatStruct(filterType="Detrend and highpass", hipassfilter=filters,
                   projection=[MatStruct(sourceMeanVector=u.reshape(1, -1)), None])
    np.testing.assert_allclose(M.apply_concat_filtering(ts, ci, 1), want, atol=1e-13)
    # batch rows equal the single series
    rows = np.stack([ts, 2 * ts + 1])
    out = M.apply_concat_filtering(rows, ci, 1)
    np.testing.assert_allclose(out[0], want, atol=1e-13)
    # no filterType: detrended (pRFFit's own concatInfo for a single scan) and demeaned
    got = M.apply_concat_filtering(ts, MatStruct(n=1.0), 1)
    np.testing.assert_allclose(got, d - d.mean(), atol=1e-13)
    # a filterType without 'detrend': not detrended; a mismatched filter: reported, skipped
    said = []
    got = M.apply_concat_filtering(ts, ci, 2, disp=said.append)
    assert said and "Mismatch dimensions" in said[0]
    got2 = M.apply_concat_filtering(ts, MatStruct(filterType="highpass"), 1)
    np.testing.assert_allclose(got2, ts - ts.mean(), atol=1e-13)


def test_runaway_models_are_quiet():
    """A model that ran off -- gaussian-css' exponent of hundreds (nelder-mead on a voxel without a
    response, found by tutorial 7) gives values whose sums of squares overflow, or Inf / NaN
    after the filter's FFT --: corr and applyConcatFiltering say no RuntimeWarning (2026-12-08)
    and give what they gave -- NaN where MATLAB's arithmetic gives NaN, a correlation limited to
    [-1, 1] --, which getModelResidual handles (scaleAndOffset leaves a model with Inf / NaN,
    corr's NaN is the objective)."""
    import warnings
    rng = np.random.default_rng(4)
    n = 40
    t = rng.standard_normal(n)
    huge = np.exp(rng.uniform(0, 1, n)) * 1e200          # finite; its squares overflow
    with_inf = huge.copy()
    with_inf[5] = np.inf
    f = 1 - np.exp(-((np.arange(n) / n * 10) ** 2))
    f[n - 1:n // 2:-1] = f[1:n // 2]
    f[0] = 1
    filters = np.empty((1, 1), dtype=object)
    filters[0, 0] = f.reshape(1, -1)
    ci = MatStruct(filterType="Detrend and highpass", hipassfilter=filters)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # (any warning raises)
        c1 = M.corr(huge, t)
        c2 = M.corr(with_inf, t)
        m1 = M.apply_concat_filtering(np.where(np.arange(n) % 2, 9e307, -9e307), ci, 1)
        m2 = M.apply_concat_filtering(with_inf, ci, 1)
        c3 = M.corr(m2, t)
    with np.errstate(all="ignore"):                     # (the same numbers, computed loudly)
        a = huge - np.sum(huge) / n
        want1 = float(a @ (t - t.sum() / n) / np.sqrt(a @ a) / np.sqrt((t - t.sum() / n) @
                                                                        (t - t.sum() / n)))
    assert c1 == want1 or (np.isnan(c1) and np.isnan(want1))
    assert np.isnan(c2) and np.isnan(c3)
    assert not np.all(np.isfinite(m1)) and np.all(np.isnan(m2))


def test_resample_timeseries():
    out = M.resample_timeseries(np.array([1.0, 2, 4, 8, 16]), np.arange(5) + 0.5,
                                np.arange(6.0))
    assert np.isnan(out[0]) and np.isnan(out[5])
    np.testing.assert_allclose(out[1:5], [1.5, 3, 6, 12])


# ----------------------------------------------------------------------------------------------
# the model files
# ----------------------------------------------------------------------------------------------
MODEL_PARAMS = {
    "pRF_gaussian": ("gaussian", [1.5, -2, 2.5]),
    "pRF_gaussianhdr": ("gaussian-hdr", [1.5, -2, 2.5, 1.2, 0.8]),
    "pRF_css": ("gaussian-css", [1.5, -2, 2.5, 0.7]),
    "pRF_diffGaussian": ("gaussian-diffs", [1.5, -2, 2.5, 2, 1, 0.4]),
    "pRF_divGaussian": ("gaussian-divs", [1.5, -2, 2.5, 2, 0.6]),
    "pRF_DoG_CSS": ("gaussian-DoG-CSS", [1.5, -2, 2.5, 2.6, 1, -0.05, 0.8]),
    "pRF_divNorm": ("divNorm", [1.5, -2, 2.5, 5, 1, 0.5, 10, 100]),
}


def test_prf_model_dispatch():
    """prfModel's switch, but 'gaussian-DoG-CSS' runs pRF_DoG_CSS.m (the user's decision of
    2026-12-02); MATLAB's catch-all (divNorm) with matlab=True or DOG_CSS_MODEL."""
    assert M.prf_model_name("gaussian") == "pRF_gaussian"
    assert M.prf_model_name("gaussian-css") == "pRF_css"
    assert M.prf_model_name("divNorm") == "pRF_divNorm"
    assert M.DOG_CSS_MODEL == "pRF_DoG_CSS"
    assert M.prf_model_name("gaussian-DoG-CSS") == "pRF_DoG_CSS"
    assert M.get_model("gaussian-DoG-CSS").name == "pRF_DoG_CSS"
    # MATLAB's prfModel 'otherwise': divNorm, also for gaussian-DoG-CSS
    assert M.prf_model_name("gaussian-DoG-CSS", matlab=True) == "pRF_divNorm"
    assert M.get_model("gaussian-DoG-CSS", matlab=True).name == "pRF_divNorm"
    assert M.prf_model_name("anything") == "pRF_divNorm"
    assert M.prf_model_name("gaussian", matlab=True) == "pRF_gaussian"
    old = M.DOG_CSS_MODEL
    try:
        M.DOG_CSS_MODEL = "pRF_divNorm"
        assert M.prf_model_name("gaussian-DoG-CSS") == "pRF_divNorm"
        assert M.prf_model_name("divNorm") == "pRF_divNorm"
        assert M.model_candidates("gaussian-DoG-CSS") == ("pRF_divNorm", "pRF_DoG_CSS")
    finally:
        M.DOG_CSS_MODEL = old
    assert M.model_candidates("gaussian-DoG-CSS") == ("pRF_DoG_CSS", "pRF_divNorm")
    assert M.model_candidates("gaussian-hdr") == ("pRF_gaussianhdr",)
    assert M.model_candidates("divNorm") == ("pRF_divNorm",)


def test_model_from_params():
    """The model of stored fits: the rfType's only model, or -- for 'gaussian-DoG-CSS' -- the one
    the parameter names (else their count) say; None when nothing tells."""
    dn = np.array(M.model_by_name("pRF_divNorm").param_names, dtype=object).reshape(1, -1)
    dog = list(M.model_by_name("pRF_DoG_CSS").param_names)
    assert M.model_from_params("gaussian-DoG-CSS", dn) == "pRF_divNorm"
    assert M.model_from_params("gaussian-DoG-CSS", dog) == "pRF_DoG_CSS"
    assert M.model_from_params("gaussian-DoG-CSS", None, 8) == "pRF_divNorm"
    assert M.model_from_params("gaussian-DoG-CSS", None, 7) == "pRF_DoG_CSS"
    assert M.model_from_params("gaussian-DoG-CSS", ["a", "b"], 8) == "pRF_divNorm"
    assert M.model_from_params("gaussian-DoG-CSS") is None
    assert M.model_from_params("gaussian-DoG-CSS", ["a"], 3) is None
    assert M.model_from_params("gaussian", None, 99) == "pRF_gaussian"
    # an analysis' d: paramsInfo's names, else the rows of params, else initParams' length
    d = MatStruct(paramsInfo=MatStruct(paramNames=dn), params=np.zeros((8, 3)))
    assert M.analysis_model("gaussian-DoG-CSS", d) == "pRF_divNorm"
    assert M.analysis_model("gaussian-DoG-CSS", MatStruct(params=np.zeros((7, 2)))) == "pRF_DoG_CSS"
    assert M.analysis_model("gaussian-DoG-CSS", MatStruct(
        paramsInfo=MatStruct(initParams=np.zeros((1, 8))))) == "pRF_divNorm"
    assert M.analysis_model("gaussian-DoG-CSS", MatStruct()) is None
    assert M.analysis_model("gaussian-DoG-CSS", None) is None
    assert M.analysis_model("gaussian-css", None) == "pRF_css"
    assert M.param_names(dn) == list(M.model_by_name("pRF_divNorm").param_names)
    assert M.param_names(None) == [] and M.param_names("x") == ["x"]


def test_set_params_literal_values():
    fp = synth_fp("gaussian")
    m = M.model_by_name("pRF_gaussian").set_params(fp.copy(deep=False))
    assert m.paramNames == ["x", "y", "rfWidth"]
    np.testing.assert_array_equal(m.minParams, [[-10, -6, 0]])
    np.testing.assert_array_equal(m.maxParams, [[10, 6, np.inf]])
    np.testing.assert_array_equal(m.initParams, [[0, 0, 4]])
    fp = synth_fp("gaussian-hdr")
    m = M.model_by_name("pRF_gaussianhdr").set_params(fp.copy(deep=False))
    np.testing.assert_array_equal(m.maxParams, [[10, 6, np.inf, 3, np.inf]])
    np.testing.assert_array_equal(m.initParams, [[0, 0, 4, 1, 0.6]])
    fp.diffOfGamma = 1.0
    m = M.model_by_name("pRF_gaussianhdr").set_params(fp.copy(deep=False))
    assert m.paramNames == ["x", "y", "rfWidth", "timelag", "tau", "amp2", "timelag2", "tau2"]
    np.testing.assert_array_equal(m.maxParams, [[10, 6, np.inf, 3, np.inf, np.inf, 6, np.inf]])
    np.testing.assert_array_equal(m.initParams, [[0, 0, 4, 1, 0.6, 0.3, 2, 1.2]])
    m = M.model_by_name("pRF_divGaussian").set_params(synth_fp("gaussian-divs"))
    np.testing.assert_array_equal(m.paramMax, [[np.inf, np.inf, np.inf, np.inf, -np.inf]])
    m = M.model_by_name("pRF_divNorm").set_params(synth_fp("divNorm"))
    assert "paramMin" not in m and "paramMax" not in m
    np.testing.assert_array_equal(m.initParams, [[0, 0, 4, 4, 1, 1, 10, 100]])
    m = M.model_by_name("pRF_DoG_CSS").set_params(synth_fp("gaussian-DoG-CSS"))
    np.testing.assert_array_equal(m.minParams, [[-10, -6, 0, 0, 0, -np.inf, -5]])
    m = M.model_by_name("pRF_css").set_params(synth_fp("gaussian-css"))
    np.testing.assert_array_equal(m.maxParams, [[10, 6, np.inf, 5]])
    m = M.model_by_name("pRF_diffGaussian").set_params(synth_fp("gaussian-diffs"))
    np.testing.assert_array_equal(m.minParams, [[-10, -6, 0, 1, 0, 0]])


def test_get_fit_params_fields():
    fp = synth_fp("gaussian")
    fp.canonicalFunction = "rmHrfTwoGammas"
    fp.canonicalParams = np.array([[5, 5, 10, 7, 0.3]])
    p = M.model_by_name("pRF_gaussian").get_fit_params(fp, [1, 2, 3])
    assert (p.x, p.y, p.std) == (1, 2, 3)
    assert p.canonical.function == "rmHrfTwoGammas" and p.canonical.lengthInSeconds == 25
    assert list(p.canonical.keys())[:2] == ["function", "params"]
    p = M.model_by_name("pRF_gaussianhdr").get_fit_params(synth_fp("gaussian-hdr"), [1, 2, 3, 1.1, 0.9])
    assert (p.canonical.timelag, p.canonical.tau) == (1.1, 0.9) and "amplitudeRatio" not in p.canonical
    p = M.model_by_name("pRF_divNorm").get_fit_params(synth_fp("divNorm"), [1, 2, 3, 4, 5, 6, 7, 8])
    assert (p.stdSurround, p.gainCenter, p.gainSurround, p.actConst, p.divConst) == (4, 5, 6, 7, 8)
    p = M.model_by_name("pRF_DoG_CSS").get_fit_params(synth_fp("gaussian-DoG-CSS"), range(1, 8))
    assert (p.std2, p.B1, p.B2, p.exp) == (4, 5, 6, 7)
    # a batch: fields of B values
    P = np.array([[1, 2, 3], [4, 5, 6.0]])
    p = M.model_by_name("pRF_gaussian").get_fit_params(fp, P)
    np.testing.assert_array_equal(p.x, [1, 4])


def _t_model_response(name, fp, params, i, matlab_alloc=True):
    """The model file's getModelResponse, transcribed (double precision, loops over frames).
    ``matlab_alloc`` (the port's matlab=True): the file's own frame count, power and junk frames
    -- pRF_gaussian drops none, pRF_css / pRF_diffGaussian / pRF_divGaussian junkFrames(i) of a
    concatenation, the others totalJunkedFrames(i); else the port's defaults -- every model
    drops totalJunkedFrames(i)."""
    X, Y = fp.stimX, fp.stimY
    p = params
    rf1 = t_gauss(X, Y, p[0], p[1], p[2])
    model = M.model_by_name(name)
    pp = model.get_fit_params(fp, params)
    h = H.get_canonical_hrf(pp.canonical, 1.5).hrf.ravel()
    im = np.asarray(fp.stim[i - 1].im, dtype=float)
    ci = fp.concatInfo
    is_concat = bool(ci.isConcat)
    junk = int(np.ravel(ci.junkFrames)[i - 1])
    tjunk = int(np.ravel(ci.totalJunkedFrames)[i - 1])
    rt = np.asarray(ci.runTransition).reshape(-1, 2)
    n_frames = int(rt[i - 1, 1]) if matlab_alloc else int(rt[i - 1, 1] - rt[i - 1, 0] + 1)
    if not matlab_alloc:
        # (the port's default: every model drops the run's totalJunkedFrames)
        is_concat, junk = True, tjunk
    if name == "pRF_gaussian":
        r = t_conv_cut(t_stim_response(rf1, im), h)
        if not matlab_alloc:
            r = r[tjunk:]
    elif name == "pRF_gaussianhdr":
        r = t_conv_cut(t_stim_response(rf1, im, n_frames), h)[tjunk:]
    elif name == "pRF_css":
        r = t_stim_response(rf1, im)
        if not np.any(np.isnan(r)):
            r = r ** p[3]
        r = t_conv_cut(r, h)
        if is_concat:
            r = r[junk:]
    elif name == "pRF_diffGaussian":
        rf2 = t_gauss(X, Y, p[0], p[1], p[2] * p[3])
        r = t_stim_response(rf1, im) * p[4] - t_stim_response(rf2, im) * p[5]
        r = t_conv_cut(r, h)
        if is_concat:
            r = r[junk:]
    elif name == "pRF_divGaussian":
        rf2 = t_gauss(X, Y, p[0], p[1], p[2] * p[3])
        r = t_stim_response(rf1, im) / (1 + p[4] * t_stim_response(rf2, im))
        r = t_conv_cut(r, h)
        if is_concat:
            r = r[junk:]
    elif name == "pRF_DoG_CSS":
        rf2 = t_gauss(X, Y, p[0], p[1], p[3])
        pp_ = t_conv_cut(t_stim_response(rf1, im, n_frames), h)
        pm = t_conv_cut(t_stim_response(rf2, im, n_frames), h)
        drive = pp_ * p[4] + pm * p[5]
        # (matlab: the file's power; the port's default keeps the sign: t_signed_power)
        with np.errstate(invalid="ignore"):
            r = (np.power(drive, p[6]) if matlab_alloc else t_signed_power(drive, p[6]))[tjunk:]
    else:
        rf2 = t_gauss(X, Y, p[0], p[1], p[3])
        pp_ = t_conv_cut(t_stim_response(rf1, im), h)
        pm = t_conv_cut(t_stim_response(rf2, im), h)
        r = ((p[4] * pp_ + p[6]) / (p[5] * pm + p[7]) - p[6] / p[7])[tjunk:]
    return r


@pytest.mark.parametrize("name", list(MODEL_PARAMS))
@pytest.mark.parametrize("is_concat", [True, False])
def test_model_response_transcription(name, is_concat):
    rf_type, params = MODEL_PARAMS[name]
    fp = synth_fp(rf_type, is_concat=is_concat)
    model = M.model_by_name(name)
    p = model.get_fit_params(fp, params)
    rf = M.make_rf_gaussian(p, fp)
    hrf = H.get_canonical_hrf(p.canonical, 1.5)
    op = M.StimOperator(fp.stim)
    for i in (1, 2):
        for matlab in (True, False):
            got = model.get_model_response(fp, rf, hrf, p, i, op, matlab=matlab)[0]
            want = _t_model_response(name, fp, params, i, matlab_alloc=matlab)
            assert got.shape == want.shape, (name, i, matlab)
            np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-13, err_msg=f"{name} run {i}")


def test_hdr_models_frames_of_a_concatenation():
    """pRF_gaussianhdr / pRF_DoG_CSS allocate runTransition(i,2) frames: run 2 of a concatenation
    gets 60 (its end) in MATLAB, 30 (its length) in the port's default."""
    fp = synth_fp("gaussian-hdr")
    model = M.model_by_name("pRF_gaussianhdr")
    p = model.get_fit_params(fp, [1.5, -2, 2.5, 1.2, 0.8])
    rf = M.make_rf_gaussian(p, fp)
    hrf = H.get_canonical_hrf(p.canonical, 1.5)
    op = M.StimOperator(fp.stim)
    assert model.get_model_response(fp, rf, hrf, p, 2, op, matlab=True).shape[1] == 60 - 1
    assert model.get_model_response(fp, rf, hrf, p, 2, op, matlab=False).shape[1] == 30 - 1


# ----------------------------------------------------------------------------------------------
# pRF_DoG_CSS.m: what 'gaussian-DoG-CSS' runs (the user's decision of 2026-12-02), with the
# sign-preserving power by default (his decision of 2026-12-02 too)
# ----------------------------------------------------------------------------------------------
def t_matlab_power(base, e):
    """MATLAB's ``power(base, e)`` of a real row: an integer exponent gives a real result (also
    for a negative base); otherwise a negative base gives the principal complex value,
    exp(e*log(x)) with log(x) = log|x| + i*pi, and the whole result is complex as soon as one
    element is (the nonnegative ones with imaginary part 0)."""
    e = float(e)
    if e.is_integer():
        return np.array([float(x) ** e for x in base])
    out = np.array([complex(x) ** e if x < 0 else complex(float(x) ** e) for x in base])
    return out if np.any(out.imag != 0) else out.real


def t_signed_power(base, e):
    """The sign-preserving power the port computes by default: ``sign(x)*|x|^e`` element by
    element -- for x >= 0 the file's x^e (a drive of exactly 0 to a negative exponent: Inf, as
    MATLAB's 0^e), for x < 0 minus |x|^e."""
    e = float(e)
    out = []
    for x in np.ravel(np.asarray(base, dtype=float)):
        if x == 0 and e < 0:
            out.append(np.inf)
        elif x < 0:
            out.append(-(abs(x) ** e))
        else:
            out.append(x ** e)
    return np.array(out)


def t_dog_css(fp, params, i, matlab_frames=True, power="matlab"):
    """models/pRF_DoG_CSS.m's getModelResponse, statement by statement (loops over frames):
    rfModel2 from p.std2, ``nFrames = fitParams.concatInfo.runTransition(i,2)``
    (``matlab_frames``; False: the run's own count, the port's fix), rPlus / rMinus =
    convolveModelWithStimulus (zeros(1,nFrames), frame k = sum(sum(rfModel.*im(:,:,k)))), pPlus /
    pMinus = conv with the HRF cut to n, ``power(pPlus*p.B1 + pMinus*p.B2, p.exp)`` -- the file's
    power (``power='matlab'``: complex for a negative drive to a non-integer exponent) or the
    port's default (``'signed'``) --, the totalJunkedFrames(i) first frames dropped. Returns
    (model, drive)."""
    p = list(params)
    X, Y = fp.stimX, fp.stimY
    model = M.model_by_name("pRF_DoG_CSS")
    pp = model.get_fit_params(fp, params)
    h = H.get_canonical_hrf(pp.canonical, 1.5).hrf.ravel()
    rf_model1 = t_gauss(X, Y, p[0], p[1], p[2])                    # makeRFGaussian
    rf_model2 = np.exp(-(((X - p[0]) ** 2) / (2 * (p[3] ** 2))
                         + ((Y - p[1]) ** 2) / (2 * (p[3] ** 2))))
    ci = fp.concatInfo
    rt = np.asarray(ci.runTransition, dtype=float).reshape(-1, 2)
    n_frames = int(rt[i - 1, 1]) if matlab_frames else int(rt[i - 1, 1] - rt[i - 1, 0] + 1)
    im = np.asarray(fp.stim[i - 1].im, dtype=float)
    r_plus = t_stim_response(rf_model1, im, n_frames)
    r_minus = t_stim_response(rf_model2, im, n_frames)
    p_plus = t_conv_cut(r_plus, h)
    p_minus = t_conv_cut(r_minus, h)
    drive = p_plus * p[4] + p_minus * p[5]
    out = t_matlab_power(drive, p[6]) if power == "matlab" else t_signed_power(drive, p[6])
    tjunk = int(np.ravel(ci.totalJunkedFrames)[i - 1])
    return out[tjunk:], drive[tjunk:]


def _dog_css(fp, params, i, matlab, **kw):
    model = M.model_by_name("pRF_DoG_CSS")
    p = model.get_fit_params(fp, params)
    rf = M.make_rf_gaussian(p, fp)
    hrf = H.get_canonical_hrf(p.canonical, 1.5)
    return model.get_model_response(fp, rf, hrf, p, i, M.StimOperator(fp.stim), matlab=matlab,
                                    **kw)[0]


#: parameter vectors whose drive is never negative where the exponent is no integer
DOG_CSS_REAL = ([1.5, -2, 2.5, 4.0, 1.0, 0.0, 0.7],       # no surround
                [0.0, 0.0, 4.0, 4.0, 1.0, 0.0, 1.0],       # the prefit's form
                [1.5, -2, 1.0, 4.0, 1.0, -0.6, 1.0],       # a negative drive, exponent 1
                [1.5, -2, 1.0, 4.0, 1.0, -0.6, 2.0])       # ... and 2: real in MATLAB too
#: a surround and a non-integer exponent: negative drives where the stimulus falls on the surround
#: rather than the centre -- complex in MATLAB. (Gaussians of unit height: a surround 3 times as
#: wide sums 9 times as much stimulus, so even a surround amplitude of -0.04 outweighs the centre
#: in about half the frames.)
DOG_CSS_NEGATIVE = [1.5, -2, 1.0, 3.0, 1.0, -0.04, 0.5]


def _close(got, want, msg=""):
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-13 * np.max(np.abs(want)),
                               err_msg=msg)


@pytest.mark.parametrize("params", DOG_CSS_REAL)
@pytest.mark.parametrize("is_concat", [True, False])
def test_dog_css_transcription(params, is_concat):
    """The port's pRF_DoG_CSS against the literal transcription of the file, both runs of a
    concatenation: MATLAB's frame count with matlab=True, the run's own with the default (the
    fix: below). MATLAB's results are real here (including negative drives to integer
    exponents): matlab=True and the literal power (DOG_CSS_LITERAL_POWER, literal_power=True)
    give them; the default's sign-preserving power gives them too, but for a negative drive to
    an even exponent (MATLAB's |drive|^2, the port's -|drive|^2)."""
    fp = synth_fp("gaussian-DoG-CSS", is_concat=is_concat)
    for i in (1, 2):
        for matlab in (True, False):
            want, drive = t_dog_css(fp, params, i, matlab_frames=matlab)
            assert not np.iscomplexobj(want)
            got = _dog_css(fp, params, i, matlab)
            assert got.shape == want.shape, (params, i, matlab)
            if matlab:
                _close(got, want, f"{params} run {i} matlab")
                continue
            signed, _ = t_dog_css(fp, params, i, matlab_frames=False, power="signed")
            _close(got, signed, f"{params} run {i} default")
            same = (drive >= 0) | (params[6] % 2 == 1)
            if same.any():
                _close(got[same], want[same], f"{params} run {i}: where the two powers agree")
            if params[6] == 2.0:
                neg = drive < 0
                assert neg.any()
                _close(got[neg], -want[neg])
            # the literal power: the file's real values
            _close(_dog_css(fp, params, i, False, literal_power=True), want,
                   f"{params} run {i} literal")
    # a negative drive appears in the third and fourth cases: their exponents are integers
    _, drive = t_dog_css(fp, params, 1)
    if params[5] < 0:
        assert np.any(drive < 0)


def test_dog_css_negative_drive_signed_by_default():
    """pRF_DoG_CSS.m's power of a negative drive to a non-integer exponent is complex in MATLAB
    (its principal value, of magnitude |drive|^exp). The port's default keeps the drive's sign,
    ``sign(drive)*|drive|^exp`` -- finite everywhere, minus that magnitude at exactly those
    frames, the transcription's real values elsewhere; the literal power (the module switch
    DOG_CSS_LITERAL_POWER, pRFFit's literal_power, or matlab=True) gives the file's formula: NaN
    at exactly those frames (the rest of pRFFit is real)."""
    fp = synth_fp("gaussian-DoG-CSS")
    for i in (1, 2):
        want, drive = t_dog_css(fp, DOG_CSS_NEGATIVE, i, matlab_frames=False)
        assert np.iscomplexobj(want)
        neg = drive < 0
        assert neg.any() and (~neg).any()
        assert np.array_equal(want.imag != 0, neg)           # complex exactly where drive < 0
        got = _dog_css(fp, DOG_CSS_NEGATIVE, i, False)
        assert np.all(np.isfinite(got)) and np.array_equal(got < 0, neg)
        _close(got[neg], -np.abs(want[neg]))                    # minus MATLAB's magnitude
        _close(got[~neg], want.real[~neg])
        signed, _ = t_dog_css(fp, DOG_CSS_NEGATIVE, i, matlab_frames=False, power="signed")
        _close(got, signed)
        # the literal power: NaN where MATLAB's is complex
        old = M.DOG_CSS_LITERAL_POWER
        try:
            M.DOG_CSS_LITERAL_POWER = True
            switched = _dog_css(fp, DOG_CSS_NEGATIVE, i, False)
            # (an explicit literal_power wins over the switch, as the driver's workers need)
            assert np.array_equal(_dog_css(fp, DOG_CSS_NEGATIVE, i, False, literal_power=False),
                                  got)
        finally:
            M.DOG_CSS_LITERAL_POWER = old
        for lit in (switched, _dog_css(fp, DOG_CSS_NEGATIVE, i, False, literal_power=True)):
            assert np.array_equal(np.isnan(lit), neg)
            _close(lit[~neg], want.real[~neg])
        lit = _dog_css(fp, DOG_CSS_NEGATIVE, i, True)          # (matlab: MATLAB's frame count)
        want_m, drive_m = t_dog_css(fp, DOG_CSS_NEGATIVE, i, matlab_frames=True)
        assert np.array_equal(np.isnan(lit), drive_m < 0)
        _close(lit[drive_m >= 0], want_m.real[drive_m >= 0])
    # the transcription's power is MATLAB's: power([-2 -0.5 0 0.5 2], 0.7) and (.., 3)
    z = t_matlab_power([-2.0, -0.5, 0.0, 0.5, 2.0], 0.7)
    assert np.iscomplexobj(z) and z.imag[2] == 0 and z.imag[3] == 0 and z.imag[0] != 0
    assert z[0] == pytest.approx(2 ** 0.7 * complex(np.cos(0.7 * np.pi), np.sin(0.7 * np.pi)))
    assert not np.iscomplexobj(t_matlab_power([-2.0, 0.5], 3.0))


def test_dog_css_power_function():
    """models.dog_css_power: sign(x)*|x|^e -- the file's power wherever MATLAB's is real with an
    odd integer exponent and wherever the drive is not negative (exponent 1 exactly; pow of a
    negative base to another odd integer is minus pow of its magnitude, to rounding at most),
    minus MATLAB's |x|^e for an even one; a drive of exactly 0 keeps the file's 0^e (1, Inf);
    NaN stays NaN; rows with their own exponents. ``literal``: numpy's power, NaN where
    MATLAB's is complex."""
    x = np.array([[-2.5, -0.3, 0.0, 0.4, 3.0, np.nan]])
    with np.errstate(divide="ignore", invalid="ignore"):
        for e in (1.0, -1.0, 3.0, 5.0, -3.0):
            got = M.dog_css_power(x, e)
            want = np.power(x, e)
            if abs(e) == 1:
                assert np.array_equal(got, want, equal_nan=True), e
            else:
                np.testing.assert_allclose(got, want, rtol=4e-16, atol=0, equal_nan=True)
        mag = np.power(np.abs(x), 2.0)
    got = M.dog_css_power(x, 2.0)
    assert np.array_equal(got, np.where(x < 0, -mag, mag), equal_nan=True)
    assert got[0, 0] == -6.25 and got[0, 4] == 9.0
    got = M.dog_css_power(x, 0.7)
    np.testing.assert_allclose(got[0, :5], t_signed_power(x[0, :5], 0.7), rtol=4e-16, atol=0)
    assert np.isnan(got[0, 5])
    assert M.dog_css_power(np.zeros((1, 1)), 0.0)[0, 0] == 1.0
    assert M.dog_css_power(np.zeros((1, 1)), -0.5)[0, 0] == np.inf
    lit = M.dog_css_power(x, 0.7, literal=True)
    assert np.array_equal(np.isnan(lit[0]), [True, True, False, False, False, True])
    # a batch: one exponent per row
    rows = M.dog_css_power(np.vstack([x[:, :5], x[:, :5]]), np.array([[0.5], [3.0]]))
    np.testing.assert_allclose(rows[0], t_signed_power(x[0, :5], 0.5), rtol=4e-16, atol=0)
    np.testing.assert_allclose(rows[1], np.power(x[0, :5], 3.0), rtol=4e-16, atol=0)


def test_dog_css_frames_of_a_concatenation():
    """The other fixed bug of pRF_DoG_CSS.m (the hdr model's too): ``nFrames =
    concatInfo.runTransition(i,2)`` -- for run 2 of a concatenation its END (60), not its length
    (30): the model then has 60 - 1 frames (zeros after the stimulus, convolved), not the run's
    30 - 1, and getModelResidual's resample indexes past the stimulus times -- MATLAB stops. The
    port's default gives the run its own frames; matlab=True keeps MATLAB's. One run (a Raw
    scan): the two are the same."""
    fp = synth_fp("gaussian-DoG-CSS")
    params = DOG_CSS_REAL[0]
    assert _dog_css(fp, params, 2, True).shape[0] == 60 - 1
    assert _dog_css(fp, params, 2, False).shape[0] == 30 - 1
    want_fixed, _ = t_dog_css(fp, params, 2, matlab_frames=False)
    np.testing.assert_allclose(_dog_css(fp, params, 2, False), want_fixed, rtol=1e-12,
                               atol=1e-13 * np.max(np.abs(want_fixed)))
    # run 1 (runTransition [1 30]): both rules give 30 frames, the same values
    np.testing.assert_array_equal(_dog_css(fp, params, 1, True), _dog_css(fp, params, 1, False))
    # MATLAB's longer model makes getModelResidual stop (an index error past stimT's end)
    from mrpytools.analysis.prf import fit as F
    fp2 = synth_fp("gaussian-DoG-CSS")
    fp2.concatInfo.junkFrames = np.zeros((1, 2))
    fp2.concatInfo.totalJunkedFrames = np.zeros((1, 2))
    fp2.algorithm = "nelder-mead"
    fp2.optimDisplay = "off"
    fp2.betaEachScan = 0.0
    fp2.verbose = 0.0
    F.set_fit_params(fp2, disp=lambda s: None)
    ctx = F._Ctx(True, lambda s: None, lambda s: None, None)
    with pytest.raises(IndexError):
        F.get_model_residual(np.asarray(params), None, fp2, True, ctx=ctx)
    m = F.get_model_residual(np.asarray(params), None, fp2, True)[1]
    assert m.size == 30 + 30 and np.all(np.isfinite(m))


@pytest.mark.parametrize("name", list(MODEL_PARAMS))
def test_model_response_batch_equals_single(name):
    rf_type, params = MODEL_PARAMS[name]
    fp = synth_fp(rf_type)
    model = M.model_by_name(name)
    P = np.array([params, np.array(params) + 0.3, np.array(params) - 0.2])
    P[:, 3:] = params[3:]                       # (the HRF parameters shared, as in the prefit)
    pb = model.get_fit_params(fp, P)
    rfb = M.make_rf_gaussian(pb, fp)
    hrf = H.get_canonical_hrf(model.get_fit_params(fp, P[0]).canonical, 1.5)
    op = M.StimOperator(fp.stim)
    batch = model.get_model_response(fp, rfb, hrf, pb, 1, op)
    for k in range(3):
        pk = model.get_fit_params(fp, P[k])
        rk = M.make_rf_gaussian(pk, fp)
        single = model.get_model_response(fp, rk, hrf, pk, 1, op)[0]
        np.testing.assert_allclose(batch[k], single, rtol=1e-13, atol=1e-14)


def test_single_precision_stimulus():
    """A single stim.im: the RF rounded to single, products and sums in single (MATLAB's
    double .* single), agreeing with the double computation to single-precision rounding; with
    ``double`` the products are double."""
    fp64 = synth_fp("gaussian")
    fp32 = synth_fp("gaussian", np.float32)
    model = M.model_by_name("pRF_gaussian")
    p = model.get_fit_params(fp64, [1.5, -2, 2.5])
    rf = M.make_rf_gaussian(p, fp64)
    r64 = M.StimOperator(fp64.stim).response(1, rf)[0]
    r32 = M.StimOperator(fp32.stim).response(1, rf)[0]
    # exactly the float32 RF summed in float32 (any order): within n*eps32 of the sum
    rf32 = rf.astype(np.float32).astype(float)
    im = fp64.stim[0].im
    exact = np.array([np.sum(rf32 * im[:, :, k]) for k in range(im.shape[2])])
    npix = im.shape[0] * im.shape[1]
    assert np.all(np.abs(r32 - exact) <= npix * F32 * np.abs(exact) + 1e-30)
    assert not np.array_equal(r32, r64)
    np.testing.assert_allclose(r32, r64, rtol=1e-5, atol=1e-6)
    rd = M.StimOperator(fp32.stim, double=True).response(1, rf)[0]
    np.testing.assert_allclose(rd, r64, rtol=1e-14, atol=1e-15)


def test_prepare_stim_layout():
    st = synth_stim(np.float32)
    st[0]["im"] = np.ascontiguousarray(st[0].im)
    op = M.prepare_stim(st)
    assert isinstance(op, M.StimOperator) and not op.double
    assert op.stim[0].im.flags.f_contiguous and op.stim[0].im.dtype == np.float32
    assert op.stim[1] is st[1]                   # already laid out: the same struct
    np.testing.assert_array_equal(op.stim[0].im, st[0].im)
    # single frames: the matrices are views of the images (no copy)
    assert np.shares_memory(op.matrix(2), st[1].im)
    # double: the copies made once, by prepare_stim
    od = M.prepare_stim(st, double=True)
    assert od.double and od._mats[0] is not None and od.matrix(1).dtype == np.float64
    assert not np.shares_memory(od.matrix(2), st[1].im)
    assert M.prepare_stim(od, double=True) is od and M.prepare_stim(op) is op
    assert od.matches(True) and not od.matches(False)
    # a double stimulus is double either way
    o64 = M.prepare_stim(synth_stim(np.float64))
    assert o64.matches(True) and o64.matches(False)
    assert np.shares_memory(M.prepare_stim(o64, double=True).matrix(1), o64.stim[0].im)


@pytest.mark.parametrize("double", [False, True])
def test_stim_operator_arrays_round_trip(tmp_path, double):
    """The operator as files for worker processes: arrays() saved with np.save, memory-mapped
    back (np.load mmap_mode='r') and rebuilt by from_arrays -- the same products, nothing
    copied. (Every pixel of this stimulus is stimulated in some frame: 'keep{i}' lists them
    all and there is no 'pmat{i}'; tests/test_prf_lean.py has an aperture that prunes.)"""
    st = synth_stim(np.float32)
    op = M.prepare_stim(st, double=double)
    d = op.arrays()
    want = {f"{k}{i}" for i in (1, 2) for k in ("x", "y", "t", "im", "keep")}
    assert set(d) == (want | {"mat1", "mat2"} if double else want)
    np.testing.assert_array_equal(d["keep1"], np.arange(21 * 13))
    maps = {}
    for k, a in d.items():
        np.save(str(tmp_path / f"{k}.npy"), a)
        maps[k] = np.load(str(tmp_path / f"{k}.npy"), mmap_mode="r")
    back = M.StimOperator.from_arrays(maps)
    assert back.double == double and len(back) == 2
    fp = synth_fp("gaussian")
    model = M.model_by_name("pRF_gaussian")
    p = model.get_fit_params(fp, [1.5, -2, 2.5])
    rf = M.make_rf_gaussian(p, fp)
    for i in (1, 2):
        np.testing.assert_array_equal(back.response(i, rf), op.response(i, rf))
        src = maps[f"mat{i}"] if double else maps[f"im{i}"]
        assert np.may_share_memory(back.matrix(i), src)          # a view of the mapped file
        np.testing.assert_array_equal(back.stim[i - 1].t, st[i - 1].t)
    assert back.n_frames(1) == 30
    with pytest.raises(ValueError):
        M.StimOperator.from_arrays({})


def test_no_process_wide_stimulus_cache():
    """The double copies of the stimulus belong to the operator that made them (prepare_stim's
    caller): no module-level cache keeps them (it had kept up to ~1.7 GB in the GUI process);
    clear_caches, which the driver calls when a job ends, has nothing to empty."""
    from mrpytools.core import memo
    fp = synth_fp("gaussian", np.float32)
    op = M.StimOperator(fp.stim, double=True)
    rf = M.make_rf_gaussian(M.model_by_name("pRF_gaussian").get_fit_params(fp, [1, 1, 2]), fp)
    op.response(1, rf)
    assert "pRF stimulus in double" not in memo.registered()
    assert op._mats[0].dtype == np.float64                   # (the operator's own copy)
    M.clear_caches()
    assert not hasattr(M, "_DOUBLE_CACHE") and not hasattr(M, "_double_matrix")


def test_canonical_keeps_empty_hrf_fields():
    """pRFGUI's defaults with diffOfGamma off leave amplitudeRatio, timelag2, tau2 and
    exponent2 [] (None): MATLAB's model files copy them into p.canonical and getGammaHRF never
    reads them; only a missing field is MATLAB's error."""
    for rf_type in ("gaussian", "gaussian-css", "divNorm"):
        fp = synth_fp(rf_type)
        fp.amplitudeRatio = fp.timelag2 = fp.tau2 = fp.exponent2 = None
        model = M.get_model(rf_type)
        p = model.get_fit_params(fp, MODEL_PARAMS[M.prf_model_name(rf_type)][1])
        assert p.canonical.amplitudeRatio is None and p.canonical.exponent2 is None
        h = H.get_canonical_hrf(p.canonical, 1.5)
        want = t_this_gamma(h.time.ravel(), 1, 1, 0, 0.6, 6) / 100
        np.testing.assert_allclose(h.hrf.ravel(), want / want.max(), rtol=1e-14, atol=1e-16)
        fp.rmfield("tau2")
        with pytest.raises(KeyError, match="tau2"):
            model.get_fit_params(fp, MODEL_PARAMS[M.prf_model_name(rf_type)][1])
    # gaussian-hdr: the HRF parameters are fitted; [] for diffOfGamma counts as off
    fp = synth_fp("gaussian-hdr")
    fp.diffOfGamma = None
    fp.amplitudeRatio = fp.timelag2 = fp.tau2 = fp.exponent2 = None
    hdr = M.model_by_name("pRF_gaussianhdr")
    sp = hdr.set_params(fp.copy(deep=False))
    assert sp.paramNames == ["x", "y", "rfWidth", "timelag", "tau"]
    p = hdr.get_fit_params(fp, [1, 2, 3, 1.1, 0.9])
    assert p.canonical.diffOfGamma is None and "amplitudeRatio" not in p.canonical
    H.get_canonical_hrf(p.canonical, 1.5)
    fp.rmfield("diffOfGamma")
    with pytest.raises(KeyError, match="diffOfGamma"):
        hdr.set_params(fp.copy(deep=False))
    # getGammaHRF: a missing diffOfGamma is MATLAB's error, [] is false
    c = MatStruct(lengthInSeconds=25.0, timelag=1.0, tau=0.6, exponent=6.0, offset=0.0)
    with pytest.raises(KeyError):
        H.get_canonical_hrf(c, 1.5)
    c.diffOfGamma = None
    H.get_canonical_hrf(c, 1.5)


def test_get_fit_params_row_column_vector():
    """MATLAB's params(k) indexes a row, a column (pRF.m passes rawParams(:,1)) or a vector the
    same way; a B x nParams matrix is the prefit's batch."""
    fp = synth_fp("gaussian")
    model = M.model_by_name("pRF_gaussian")
    for P in ([1.0, 2.0, 3.0], [[1.0, 2.0, 3.0]], [[1.0], [2.0], [3.0]]):
        p = model.get_fit_params(fp, P)
        assert (p.x, p.y, p.std) == (1.0, 2.0, 3.0)
    p = model.get_fit_params(fp, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    np.testing.assert_array_equal(p.std, [3.0, 6.0])
