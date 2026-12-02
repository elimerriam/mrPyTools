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
    assert M.prf_model_name("gaussian") == "pRF_gaussian"
    assert M.prf_model_name("gaussian-css") == "pRF_css"
    # MATLAB's prfModel 'otherwise': divNorm, also for gaussian-DoG-CSS (docs)
    assert M.prf_model_name("divNorm") == "pRF_divNorm"
    assert M.prf_model_name("gaussian-DoG-CSS") == "pRF_divNorm"
    assert M.prf_model_name("anything") == "pRF_divNorm"
    old = M.DOG_CSS_MODEL
    try:
        M.DOG_CSS_MODEL = "pRF_DoG_CSS"
        assert M.prf_model_name("gaussian-DoG-CSS") == "pRF_DoG_CSS"
        assert M.prf_model_name("divNorm") == "pRF_divNorm"
    finally:
        M.DOG_CSS_MODEL = old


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
    """The model file's getModelResponse, transcribed (double precision, loops over frames)."""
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
    if name == "pRF_gaussian":
        r = t_conv_cut(t_stim_response(rf1, im), h)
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
        with np.errstate(invalid="ignore"):
            r = np.power(pp_ * p[4] + pm * p[5], p[6])[tjunk:]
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
    copied."""
    st = synth_stim(np.float32)
    op = M.prepare_stim(st, double=double)
    d = op.arrays()
    want = {f"{k}{i}" for i in (1, 2) for k in ("x", "y", "t", "im")}
    assert set(d) == (want | {"mat1", "mat2"} if double else want)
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
