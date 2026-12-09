"""Tests of the port's own rfType 'gaussian-elliptical' (models.py's pRF_elliptical; no MATLAB
file) in pRFv2's fitting core: the registration and the Model hooks (whose defaults keep every
model file what it was: the differential check against the code before is in the report of
2026-12-03, these tests keep the defaults), elliptical_rf against a literal transcription of
AFNI's Conv_PRF_6 v1.2 definition and its symmetries, canonical_params and overlay_values, the
nesting ('gaussian-elliptical' at sigmaRatio 1, theta 0 IS 'gaussian', bit for bit), the default
constraints (rfWidth at least one stimulus pixel, unrounded; sigmaRatio at least 1), the shape
grid after the circular prefit, the lean objective's agreement with getModelResidual, noise-free
recovery on bars sweeping in eight directions -- circles come back as circles (Lerma-Usabiaga,
Winawer & Wandell 2021: AFNI's fits returned aspect ratios 2.5-3 for circular ground truth) --,
nelder-mead-bnd's start above sigmaRatio's bound, the constraints kept by every bounded fit,
what cardinal-only bars cannot tell apart, and whole pRFFit calls.

Tolerances. Bit for bit where the code computes the same thing (the nesting); rounding where it
computes it another way: elliptical_rf against AFNI's ``a*dx^2 + 2*b*dx*dy + c*dy^2`` within 16
eps of the exponent's terms (relative to the RF); the lean objective as tests/test_prf_lean.py
(1e-12 in double, the float32 products within the bound of two single sums). Recovery: the
optimizer's own tolerances -- the end's objective excess over the noise-free optimum (nelder-mead
-corr's -1, levenberg-marquardt's 0) within KAPPA*TolFun, and each parameter within what that
excess allows under the local quadratic model (the Hessian at the truth, Gauss-Newton from the
model's Jacobian) plus KAPPA*TolX (:func:`tolerances`); theta modulo 180 degrees.
"""

import itertools

import numpy as np
import pytest

from mrpytools.analysis.prf import fit as F
from mrpytools.analysis.prf import lean as L
from mrpytools.analysis.prf import models as M
from mrpytools.io.matfile import MatStruct
from mrpytools.mlab import mcolon
from test_prf_lean import U32, _agree, ftp, lean_objective, quiet, series_for, single_ci
from test_prf_lean import setup as lean_setup

ELL = "gaussian-elliptical"
EXISTING = {"gaussian": "pRF_gaussian", "gaussian-hdr": "pRF_gaussianhdr",
            "gaussian-css": "pRF_css", "gaussian-diffs": "pRF_diffGaussian",
            "gaussian-divs": "pRF_divGaussian", "gaussian-DoG-CSS": "pRF_DoG_CSS",
            "divNorm": "pRF_divNorm"}
EPS = float(np.finfo(float).eps)
KAPPA = 3.0
TOL = {"nelder-mead": (1e-4, 1e-4), "levenberg-marquardt": (1e-6, 1e-6)}   # (TolFun, TolX)
HALF_PI = np.pi / 2


def wrap_pi(a):
    """An angle difference modulo pi, in [-pi/2, pi/2)."""
    return (np.asarray(a, dtype=float) + HALF_PI) % np.pi - HALF_PI


# ----------------------------------------------------------------------------------------------
# stimuli: bars sweeping in given directions over a square field (optionally within a disc)
# ----------------------------------------------------------------------------------------------
EIGHT = tuple(range(0, 360, 45))          # cardinal and diagonal
CARDINAL = (0, 90, 180, 270)


def bars(directions=EIGHT, dtype=np.float64, disc=None, n_pos=12):
    """Bars 2.5 deg wide sweeping across a field of +-10 deg (33 x 33 pixels, symmetric about 0)
    in the given directions of motion (degrees; the bar perpendicular to it), ``n_pos``
    positions each from -11 to 11 deg, 3 blank frames after every second sweep; ``disc``:
    pixels outside that radius never stimulated (dropped by the lean objective). (The cardinal
    directions' cosines and sines are exact: cos(90 deg) = 6e-17 would tilt a bar by a hair and
    move the pixels on its edge.)"""
    xs = mcolon(-10, 0.625, 10).ravel()
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    frames = []
    for k, ang in enumerate(directions):
        c, s = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
        c, s = (0.0 if abs(c) < 1e-12 else c), (0.0 if abs(s) < 1e-12 else s)
        proj = X * c + Y * s
        for pos in np.linspace(-11, 11, n_pos):
            frames.append(np.abs(proj - pos) <= 1.25)
        if k % 2 == 1:
            frames += [np.zeros_like(X, bool)] * 3
    im = np.stack(frames, axis=2).astype(dtype)
    if disc is not None:
        im = im * ((X ** 2 + Y ** 2) <= disc ** 2)[:, :, None]
    t = (np.arange(im.shape[2]) * 1.5 + 1 / 60).reshape(1, -1)
    return [MatStruct(x=X, y=Y, t=t, im=np.asfortranarray(im))]


def make_fp(op, ci, rf_type, alg, matlab=False, **extra):
    """fitParams and a call context as pRFFit has them before its nonlinear fit, for the
    operator ``op``."""
    fp = MatStruct()
    for k, v in ftp(rfType=rf_type, algorithm=alg, **extra).items():
        fp[k] = v
    fp.stim = op.stim
    fp.concatInfo = ci.copy(deep=False)
    fp.framePeriod = 1.5
    fp.optimDisplay = "off"
    fp.dispFit = 0
    F.set_fit_params(fp, disp=quiet, matlab=matlab)
    ctx = F._Ctx(matlab, quiet, quiet, None)
    ctx.given_op = op
    ctx.double = op.double
    ctx.literal_power = False
    ctx.lean = True
    return fp, ctx


def model_tc(P, fp, ctx):
    return F._model_time_courses(np.asarray(P, dtype=float), fp, ctx, double=True)[0][0]


def first_call(op, ci, rf_type=ELL, alg="nelder-mead", matlab=False, **kw):
    return F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci, concatInfoIsOwn=True,
                    fitTypeParams=ftp(rfType=rf_type, algorithm=alg, **kw), returnPrefit=True,
                    framePeriod=1.5, junkFrames=0.0, disp=quiet, warn=quiet, matlab=matlab)


def voxel(fit0, op, ci, ts, rf_type=ELL, alg="nelder-mead", info=None, paramsInfo=None, **kw):
    return F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, prefit=fit0.prefit,
                    fitTypeParams=ftp(rfType=rf_type, algorithm=alg, **kw), tSeries=ts,
                    framePeriod=1.5, junkFrames=0.0,
                    paramsInfo=fit0.paramsInfo if paramsInfo is None else paramsInfo,
                    disp=quiet, warn=quiet, optim_info=info)


# ----------------------------------------------------------------------------------------------
# registration and the hooks' defaults
# ----------------------------------------------------------------------------------------------
def test_registration_and_set_params():
    """'gaussian-elliptical' is the first of the port's own rfTypes, after MATLAB's seven (the
    port's 'divNorm-neural' follows it: tests/test_prf_divnorm_neural.py), and runs
    pRF_elliptical (also with matlab: MATLAB has no such model); its setParams (paramNames,
    constraints -- rfWidth's minimum one stimulus pixel, 0.625 deg on these bars, sigmaRatio's 1;
    paramMin 0 and 1 --, initParams [0 0 4 1 0]) and getFitParams (pRF_gaussian's canonical, with
    canonicalFunction)."""
    n = len(EXISTING)
    assert M.RF_TYPES[n] == ELL and M.RF_TYPES[:n] == tuple(EXISTING)
    assert M.MODEL_FILES[ELL] == "pRF_elliptical"
    assert M.prf_model_name(ELL) == M.prf_model_name(ELL, matlab=True) == "pRF_elliptical"
    assert M.model_candidates(ELL) == ("pRF_elliptical",)
    assert M.model_from_params(ELL) == "pRF_elliptical"
    assert ELL in F._KNOWN_RF and ELL in L._KNOWN_RF
    m = M.model_by_name("pRF_elliptical")
    assert m.param_names == ("x", "y", "rfWidth", "sigmaRatio", "theta")
    assert m.separable_rf is False
    assert m.extra_overlays == ("sigmaRatio", "theta", "radialDeviation")
    stim = bars()
    op = M.prepare_stim(stim)
    fp, _ctx = make_fp(op, single_ci(stim[0].im.shape[2]), ELL, "levenberg-marquardt",
                       canonicalFunction="rmHrfTwoGammas",
                       canonicalParams=np.array([[5.0, 4.8, 11.5, 7.0, 0.3]]))
    assert list(fp.paramNames) == list(m.param_names) and len(fp.paramDescriptions) == 5
    np.testing.assert_array_equal(fp.minParams, [[-10, -10, 0.625, 1, -np.inf]])
    np.testing.assert_array_equal(fp.maxParams, [[10, 10, np.inf, np.inf, np.inf]])
    np.testing.assert_array_equal(fp.initParams, [[0, 0, 4, 1, 0]])
    np.testing.assert_array_equal(fp.paramMin, [[-np.inf, -np.inf, 0, 1, -np.inf]])
    for words, k in (("one stimulus pixel", 2), ("at least 1", 3),
                     ("Conv_PRF_6's theta, Silson et al. 2018, corrected", 4)):
        assert words in fp.paramDescriptions[k], words
    assert not any("AFNI" in d or "=" in d for d in fp.paramDescriptions)
    p = m.get_fit_params(fp, [1.0, 2.0, 3.0, 1.5, -0.2])
    assert (p.x, p.y, p.std, p.sigmaRatio, p.theta) == (1.0, 2.0, 3.0, 1.5, -0.2)
    pg = M.model_by_name("pRF_gaussian").get_fit_params(fp, [1.0, 2.0, 3.0])
    assert p.canonical.function == "rmHrfTwoGammas"
    assert list(p.canonical.keys()) == list(pg.canonical.keys())


def _his_grid(nx=192, ny=108, width=28.636367584359772, height=16.227594564792555):
    """A grid as pRFGetStimImageFromStimfile makes it (``ndgrid`` of MATLAB colons): by default
    the user's stimulus images, 192 x 108 pixels, x 0.149929 and y 0.151660 deg apart."""
    xs = mcolon(-width / 2, width / (nx - 1), width / 2).ravel()
    ys = mcolon(-height / 2, height / (ny - 1), height / 2).ravel()
    return np.meshgrid(xs, ys, indexing="ij")


def _grid_stim(X, Y, n=20):
    im = np.zeros(X.shape + (n,))
    for k in range(n):
        im[:, :, k] = np.abs(X - (k - n / 2)) <= 1.5
    t = (np.arange(n) * 1.5 + 1 / 60).reshape(1, -1)
    return MatStruct(x=X, y=Y, t=t, im=np.asfortranarray(im))


def test_rfwidth_floor_is_one_stimulus_pixel(headless_ui, monkeypatch):
    """rfWidth's default minimum (the user's decision of 2026-12-03) is one stimulus pixel,
    models.stimulus_pixel: the smallest spacing of x and y over every run (a concatenation's
    runs with another spacing: the smaller), an axis of one pixel left out, 0 without any; on
    the user's grid 0.149929 deg (x's). setFitParams rounds the constraints to 0.1 but not this
    one (0.149929 would be 0.1): x and y as pRF_gaussian's, rounded. prepare_fit_constraints
    prints it; the constraint dialog shows it with minmax [0 Inf] -- paramMin 0, so the user can
    lower it, to 0 --, and sigmaRatio's minimum 1 with minmax [1 Inf]."""
    X, Y = _his_grid()
    px = float(np.diff(X[:2, 0])[0])
    assert abs(px - 0.149929) < 1e-6 and abs(float(np.diff(Y[0, :2])[0]) - 0.151660) < 1e-6
    st = _grid_stim(X, Y)
    assert M.stimulus_pixel(MatStruct(stim=[st])) == float(np.min(np.abs(np.diff(X, axis=0))))
    assert M.stimulus_pixel(MatStruct(stim=[st])) == pytest.approx(px, rel=1e-12)
    X2, Y2 = _his_grid(width=19.25, height=13.375)          # (0.1007 and 0.1250 deg)
    two = MatStruct(stim=[st, _grid_stim(X2, Y2)])
    assert M.stimulus_pixel(two) == pytest.approx(19.25 / 191, rel=1e-12)
    assert M.stimulus_pixel(MatStruct(stim=[_grid_stim(Y.T, X.T)])) == pytest.approx(px)
    one_row = _grid_stim(X[:, :1], Y[:, :1])                 # (y: one pixel)
    assert M.stimulus_pixel(MatStruct(stim=[one_row])) == pytest.approx(px)
    assert M.stimulus_pixel(MatStruct(stim=[_grid_stim(X[:1, :1], Y[:1, :1])])) == 0.0
    assert M.stimulus_pixel(MatStruct(stimX=X, stimY=Y)) == pytest.approx(px)
    assert M.stimulus_pixel(MatStruct()) == 0.0
    # setFitParams: the floor unrounded, x and y rounded as pRF_gaussian's
    op = M.prepare_stim([st])
    ci = single_ci(20)
    fp, _ctx = make_fp(op, ci, ELL, "nelder-mead-bnd")
    fpg, _ctx = make_fp(op, ci, "gaussian", "nelder-mead-bnd")
    assert fp.minParams[0, 2] == M.stimulus_pixel(fp) == M.stimulus_pixel(MatStruct(stim=[st]))
    np.testing.assert_array_equal(fp.minParams[0, :2], fpg.minParams[0, :2])
    np.testing.assert_array_equal(fp.minParams[0, :2], [-14.3, -8.1])
    assert fp.minParams[0, 3] == 1.0
    # the printed constraints (prepare_fit_constraints, the driver's prepare stage)
    said = []
    info = F.prepare_fit_constraints(None, 1, ftp(rfType=ELL, algorithm="levenberg-marquardt"),
                                     [st], disp=said.append)
    assert info.minParams[0, 2] == fp.minParams[0, 2]
    line = [s for s in said if "Parameter rfWidth" in s][0]
    assert line.startswith("(pRFFit) Parameter rfWidth [min:0.149929 max:Inf] (3:RF width (std")
    assert "one stimulus pixel" in line
    line = [s for s in said if "Parameter sigmaRatio" in s][0]
    assert line.startswith("(pRFFit) Parameter sigmaRatio [min:1.000000 max:Inf]")
    # the constraint dialog: the floor, paramMin 0 -- the user lowers it to 0
    rows = {}

    def dialog(title, info, defaults=None, **kw):
        rows.update({r[0]: r for r in info})
        return {r[0]: (0.0 if r[0] == "minrfWidth" else r[1]) for r in info}
    monkeypatch.setattr(headless_ui, "params_dialog", dialog)
    fp = make_fp(op, ci, ELL, "nelder-mead-bnd", defaultConstraints=0)[0]
    assert rows["minrfWidth"][1] == pytest.approx(px)
    assert "minmax=[0.000000 Inf]" in rows["minrfWidth"]
    assert "one stimulus pixel" in rows["minrfWidth"][2]
    assert rows["minsigmaRatio"][1] == 1.0 and "minmax=[1.000000 Inf]" in rows["minsigmaRatio"]
    assert fp.minParams[0, 2] == 0.0 and fp.minParams[0, 3] == 1.0


def test_hook_defaults_of_the_model_files(monkeypatch):
    """The hooks' defaults, which keep every model file bit for bit what it was: rf is
    makeRFGaussian (the same call), separable_rf True, rf_widths [p.std], unround_constraints
    changes nothing (setFitParams' rounding stands), canonical_params returns its argument
    itself, start_candidates None (with or without the constraints), no extra overlays,
    overlay_values {'rfHalfWidth': params[2]} (fit.std, what pRF.m stores)."""
    stim = bars()
    op = M.prepare_stim(stim)
    ci = single_ci(stim[0].im.shape[2])
    for rf_type, name in EXISTING.items():
        m = M.model_by_name(name)
        assert M.get_model(rf_type) is m or rf_type == "gaussian-DoG-CSS"
        assert m.separable_rf is True and m.extra_overlays == ()
        fp, _ctx = make_fp(op, ci, rf_type, "nelder-mead")
        params = np.asarray(fp.initParams, dtype=float).copy()
        params[0, :3] = [1.5, -2.0, 2.5]
        assert m.canonical_params(params) is params
        assert m.start_candidates(params.ravel()) is None
        assert m.start_candidates(params.ravel(), fp.minParams) is None
        lo, hi = fp.minParams, fp.maxParams
        assert m.unround_constraints(fp, np.full_like(lo, 0.123), np.full_like(hi, 0.456)) is None
        assert fp.minParams is lo and fp.maxParams is hi
        assert m.overlay_values(params, 0.3) == {"rfHalfWidth": 2.5}
        p = m.get_fit_params(fp, params)
        assert m.rf_widths(p) == [p.std]
        np.testing.assert_array_equal(m.rf(fp, p), M.make_rf_gaussian(p, fp))
        sentinel = object()
        calls = []
        monkeypatch.setattr(M, "make_rf_gaussian",
                            lambda pp, ff: calls.append((pp, ff)) or sentinel)
        assert m.rf(fp, p) is sentinel and calls[0][0] is p and calls[0][1] is fp
        monkeypatch.undo()


# ----------------------------------------------------------------------------------------------
# the formula
# ----------------------------------------------------------------------------------------------
def grid():
    xs = mcolon(-10, 20 / 32, 10).ravel()
    ys = mcolon(-6.5, 13 / 20, 6.5).ravel()
    return np.meshgrid(xs, ys, indexing="ij")


def test_elliptical_rf_nests_gaussian_rf_bit_for_bit():
    """sigmaRatio 1 and theta 0: gaussian_rf's values bit for bit -- scalars and batches (also
    with ratio and theta given as scalars to a batch), and for non-finite parameters (an infinite
    centre gives 0, not the NaN of inf*0; NaN propagates; s = 0 is NaN at a pixel on the centre)."""
    X, Y = grid()
    rng = np.random.default_rng(1)
    for _ in range(200):
        x, y, s = rng.uniform(-9, 9), rng.uniform(-6, 6), np.exp(rng.uniform(-3, 2))
        np.testing.assert_array_equal(M.elliptical_rf(X, Y, x, y, s, 1.0, 0.0),
                                      M.gaussian_rf(X, Y, x, y, s))
    B = 64
    x, y, s = rng.uniform(-9, 9, B), rng.uniform(-6, 6, B), np.exp(rng.uniform(-3, 2, B))
    want = M.gaussian_rf(X, Y, x, y, s)
    np.testing.assert_array_equal(M.elliptical_rf(X, Y, x, y, s, np.ones(B), np.zeros(B)), want)
    np.testing.assert_array_equal(M.elliptical_rf(X, Y, x, y, s, 1.0, 0.0), want)
    odd = [(np.inf, 0.0, 2.0), (0.0, -np.inf, 2.0), (np.nan, 0.0, 2.0), (0.0, 0.0, 0.0),
           (0.0, 0.0, np.inf), (0.0, 0.0, np.nan), (0.0, 0.0, -2.0), (X[3, 4], Y[3, 4], 0.0)]
    for args in odd:
        got = M.elliptical_rf(X, Y, *args, 1.0, 0.0)
        np.testing.assert_array_equal(got, M.gaussian_rf(X, Y, *args), err_msg=str(args))
    xb, yb, sb = (np.array(v) for v in zip(*odd))
    np.testing.assert_array_equal(M.elliptical_rf(X, Y, xb, yb, sb, 1.0, 0.0),
                                  M.gaussian_rf(X, Y, xb, yb, sb))
    assert np.isnan(M.gaussian_rf(X, Y, X[3, 4], Y[3, 4], 0.0)).any()      # (the case exists)


def afni_v12(X, Y, x0, y0, sigma, sigrat, theta):
    """AFNI's Conv_PRF_6 version 1.2 (20 Jun 2018), transcribed from its documented definition:
    x0, y0 the centre, sigma the minor width (sigma_y), sigrat R = sigma_x/sigma_y >= 1, theta
    the counter-clockwise rotation of the major (x) axis from x+ -- so ``sigma_x = R*sigma``,
    ``sigma_y = sigma`` and the Gaussian ``exp(-(a*dx^2 + 2*b*dx*dy + c*dy^2))`` with
    ``a = cos^2/(2 sx^2) + sin^2/(2 sy^2)``, ``c = sin^2/(2 sx^2) + cos^2/(2 sy^2)`` and the b
    that makes theta a COUNTER-clockwise rotation (x right, y up). Its sign: the coordinates along
    the major and minor axes of an ellipse turned by theta counter-clockwise are
    ``u = dx*cos + dy*sin``, ``v = -dx*sin + dy*cos`` (the major axis is the direction (cos, sin),
    where v = 0), and ``u^2/(2 sx^2) + v^2/(2 sy^2)`` expands to a*dx^2 + 2*b*dx*dy + c*dy^2 with
    ``b = sin*cos*(1/(2 sx^2) - 1/(2 sy^2)) = sin(2 theta)/(4 sx^2) - sin(2 theta)/(4 sy^2)``.
    (Wikipedia's 2-D Gaussian has ``b = -sin(2 theta)/(4 sx^2) + sin(2 theta)/(4 sy^2)``: the
    opposite sign, a clockwise rotation for y up -- AFNI's "Previously y/x had it along the
    y-axis. Rotations are now CCW." of 2018.)"""
    sx, sy = sigrat * sigma, sigma
    c2, s2, sin2 = np.cos(theta) ** 2, np.sin(theta) ** 2, np.sin(2 * theta)
    a = c2 / (2 * sx ** 2) + s2 / (2 * sy ** 2)
    b = sin2 / (4 * sx ** 2) - sin2 / (4 * sy ** 2)
    c = s2 / (2 * sx ** 2) + c2 / (2 * sy ** 2)
    dx, dy = X - x0, Y - y0
    return np.exp(-(a * dx ** 2 + 2 * b * dx * dy + c * dy ** 2))


def _rounding_bound(X, Y, x, y, s):
    """16 eps of the exponent's terms (relative to the RF): each form of the exponent is a few
    roundings of terms no larger than (dx^2 + dy^2)/(2 s^2) (AFNI's with cancellation)."""
    return 16 * EPS * (1 + ((X - x) ** 2 + (Y - y) ** 2) / (2 * s ** 2))


def test_elliptical_rf_against_afni_v12():
    """elliptical_rf equals the transcription of AFNI v1.2's definition to rounding (~1e-15 of
    the RF near its centre, the exponent's rounding farther out), for random centres, minor
    widths, ratios and orientations -- the sign of theta included: the major axis turned
    counter-clockwise (a point up and to the right of the centre lies on it for theta = +45
    degrees, off it for -45)."""
    X, Y = grid()
    rng = np.random.default_rng(2)
    for _ in range(100):
        x, y, s = rng.uniform(-8, 8), rng.uniform(-5, 5), np.exp(rng.uniform(-1, 1.5))
        r, th = rng.uniform(1, 4), rng.uniform(-np.pi, np.pi)
        got = M.elliptical_rf(X, Y, x, y, s, r, th)
        want = afni_v12(X, Y, x, y, s, r, th)
        assert np.all(np.abs(got - want) <= _rounding_bound(X, Y, x, y, s) * want), (x, y, s, r, th)
    one = M.elliptical_rf(np.array([1.0]), np.array([1.0]), 0.0, 0.0, 1.0, 3.0, np.pi / 4)[0]
    other = M.elliptical_rf(np.array([1.0]), np.array([1.0]), 0.0, 0.0, 1.0, 3.0, -np.pi / 4)[0]
    assert one == pytest.approx(np.exp(-2 / 18)) and other == pytest.approx(np.exp(-1.0))


def test_elliptical_rf_symmetries_and_axes():
    """theta + pi is the same RF (rounding); (s, R, theta) is (s*R, 1/R, theta + pi/2)
    (rounding); along the major axis (cos theta, sin theta) at distance d the RF is
    exp(-d^2/(2 (R s)^2)), along the minor axis (-sin theta, cos theta) exp(-d^2/(2 s^2))."""
    X, Y = grid()
    rng = np.random.default_rng(3)
    d = np.linspace(-6, 6, 25)
    for _ in range(50):
        x, y, s = rng.uniform(-8, 8), rng.uniform(-5, 5), np.exp(rng.uniform(-1, 1.5))
        r, th = rng.uniform(1, 4), rng.uniform(-np.pi, np.pi)
        a = M.elliptical_rf(X, Y, x, y, s, r, th)
        bound = _rounding_bound(X, Y, x, y, s) * a
        assert np.all(np.abs(M.elliptical_rf(X, Y, x, y, s, r, th + np.pi) - a) <= bound)
        swapped = M.elliptical_rf(X, Y, x, y, s * r, 1 / r, th + np.pi / 2)
        assert np.all(np.abs(swapped - a) <= bound)
        c, sn = np.cos(th), np.sin(th)
        major = M.elliptical_rf(x + d * c, y + d * sn, x, y, s, r, th)
        minor = M.elliptical_rf(x - d * sn, y + d * c, x, y, s, r, th)
        np.testing.assert_allclose(major, np.exp(-d ** 2 / (2 * (r * s) ** 2)), rtol=1e-13)
        np.testing.assert_allclose(minor, np.exp(-d ** 2 / (2 * s ** 2)), rtol=1e-13)


def test_canonical_params():
    """canonical_params: rfWidth and sigmaRatio by their magnitude; 0 < sigmaRatio < 1 swapped
    (rfWidth*R, 1/R, theta + pi/2: the same ellipse); theta wrapped into [-pi/2, pi/2) -- also
    from far outside it --; sigmaRatio 1 left as it is (theta wrapped); NaN, Inf and 0 left as
    they are; one vector (1-D, a row, a column) or rows, the same shape, a copy; a canonical
    vector unchanged (idempotent); every canonical form the same RF as the original (rounding)."""
    m = M.model_by_name("pRF_elliptical")
    cp = m.canonical_params
    got = cp(np.array([1.0, 2.0, 2.0, 0.5, 0.3]))               # (0.3 + pi/2, wrapped)
    np.testing.assert_allclose(got, [1.0, 2.0, 1.0, 2.0, 0.3 - HALF_PI], rtol=0, atol=1e-15)
    got = cp(np.array([[1.0, 2.0, -2.0, -0.5, 1.2]]))           # (negative width and ratio)
    assert got.shape == (1, 5)
    np.testing.assert_allclose(got, [[1.0, 2.0, 1.0, 2.0, 1.2 + HALF_PI - np.pi]], atol=1e-15)
    for th in (7.3, -11.0, 1000.0, -HALF_PI, HALF_PI, np.pi, -1e-20):
        w = cp(np.array([0.0, 0.0, 1.0, 2.0, th]))[4]
        assert -HALF_PI <= w < HALF_PI and abs(wrap_pi(w - th)) < 1e-12, th
    assert cp(np.array([0.0, 0.0, 1.0, 2.0, -HALF_PI]))[4] == -HALF_PI
    assert cp(np.array([0.0, 0.0, 1.0, 2.0, HALF_PI]))[4] == -HALF_PI
    assert cp(np.array([0.0, 0.0, 1.0, 2.0, -1e-20]))[4] == -1e-20
    np.testing.assert_allclose(cp(np.array([0.0, 0.0, 1.5, 1.0, 2.0])),
                               [0.0, 0.0, 1.5, 1.0, 2.0 - np.pi], rtol=0, atol=1e-15)
    np.testing.assert_allclose(cp(np.array([0.0, 0.0, np.nan, 0.5, 0.1])),
                               [0.0, 0.0, np.nan, 2.0, 0.1 - HALF_PI], rtol=0, atol=1e-15)
    for odd in ([0.0, 0.0, 1.0, np.nan, 0.3], [0.0, 0.0, 1.0, 0.0, 0.3],
                [0.0, 0.0, 1.0, np.inf, 0.2], [0.0, 0.0, 1.0, 2.0, np.nan],
                [0.0, 0.0, 1.0, 2.0, np.inf], [0.0, 0.0, 1.0, 2.0, -np.inf]):
        np.testing.assert_array_equal(cp(np.array(odd)), odd)   # (left as they are)
    col = np.array([[1.0], [2.0], [3.0], [0.25], [0.0]])
    got = cp(col)
    assert got.shape == (5, 1) and got is not col
    np.testing.assert_allclose(got.ravel(), [1.0, 2.0, 0.75, 4.0, HALF_PI - np.pi], atol=1e-15)
    rows = np.array([[0.0, 0.0, 1.0, 0.5, 0.0], [0.0, 0.0, 1.0, 2.0, 4.0]])
    got = cp(rows)
    np.testing.assert_allclose(got, [[0.0, 0.0, 0.5, 2.0, HALF_PI - np.pi],
                                     [0.0, 0.0, 1.0, 2.0, 4.0 - np.pi]], atol=1e-15)
    rng = np.random.default_rng(4)
    X, Y = grid()
    for _ in range(100):
        P = np.array([rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-3, 3),
                      rng.uniform(-4, 4), rng.uniform(-50, 50)])
        C = cp(P)
        assert C[2] >= 0 and C[3] >= 1 and -HALF_PI <= C[4] < HALF_PI
        np.testing.assert_array_equal(cp(C), C)                 # (idempotent)
        a = M.elliptical_rf(X, Y, *P)
        b = M.elliptical_rf(X, Y, *C)
        assert np.all(np.abs(a - b) <= 1e3 * _rounding_bound(X, Y, P[0], P[1], C[2]) * b)


def test_overlay_values():
    """overlay_values: rfHalfWidth the equal-area SD rfWidth*sqrt(R), sigmaRatio, theta in
    degrees in [-90, 90), radialDeviation = theta minus the polar angle, in [-90, 90) (0: the
    major axis radial, +-90 tangential); theta and radialDeviation NaN for a circle (R exactly
    1), and for R 0 or NaN; computed from the canonical form."""
    m = M.model_by_name("pRF_elliptical")

    def same_axis(a, b):            # (two orientations in degrees, equal modulo 180)
        return abs((a - b + 90) % 180 - 90) < 1e-9

    v = m.overlay_values(np.array([[3.0, 3.0, 1.0, 4.0, np.pi / 4]]), np.pi / 4)
    assert v["rfHalfWidth"] == 2.0 and v["sigmaRatio"] == 4.0
    assert v["theta"] == pytest.approx(45.0)
    assert v["radialDeviation"] == pytest.approx(0.0, abs=1e-12)
    v = m.overlay_values([3.0, 3.0, 1.0, 4.0, -np.pi / 3], np.pi / 4)
    assert v["theta"] == pytest.approx(-60.0) and v["radialDeviation"] == pytest.approx(75.0)
    v = m.overlay_values([3.0, 3.0, 1.0, 4.0, -np.pi / 4], np.pi / 4)
    assert same_axis(v["radialDeviation"], 90.0)                # (tangential)
    v = m.overlay_values([-1.0, 0.0, 2.0, 0.5, 0.2], np.pi)     # (not canonical: R 0.5)
    assert v["sigmaRatio"] == 2.0 and v["rfHalfWidth"] == pytest.approx(np.sqrt(2.0))
    assert same_axis(v["theta"], np.degrees(0.2) + 90) and same_axis(v["radialDeviation"],
                                                                    np.degrees(0.2) + 90)
    v = m.overlay_values([0.0, -2.0, 1.0, 1.5, np.deg2rad(80)], -HALF_PI)
    assert v["theta"] == pytest.approx(80.0) and v["radialDeviation"] == pytest.approx(-10.0)
    rng = np.random.default_rng(14)
    for _ in range(200):
        P = [rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(0.1, 3), rng.uniform(0.2, 4),
             rng.uniform(-9, 9)]
        v = m.overlay_values(P, np.arctan2(P[1], P[0]))
        assert -90 <= v["theta"] < 90 and -90 <= v["radialDeviation"] < 90
        assert same_axis(v["radialDeviation"], v["theta"] - np.degrees(np.arctan2(P[1], P[0])))
    for r in (1.0, 0.0, np.nan):
        v = m.overlay_values([1.0, 1.0, 2.0, r, 0.4], 0.7)
        assert np.isnan(v["theta"]) and np.isnan(v["radialDeviation"]), r
    assert m.overlay_values([1.0, 1.0, 2.0, 1.0, 0.4], 0.7)["rfHalfWidth"] == 2.0
    assert set(m.overlay_values([1.0, 1.0, 2.0, 2.0, 0.4], 0.7)) == {"rfHalfWidth"} | set(
        m.extra_overlays)


# ----------------------------------------------------------------------------------------------
# nesting: 'gaussian-elliptical' at sigmaRatio 1, theta 0 is 'gaussian'
# ----------------------------------------------------------------------------------------------
NEST = list(itertools.product((np.float32, np.float64), ("single", "concat", "junk"),
                              (False, True)))


@pytest.mark.parametrize("dtype,lay,matlab", NEST,
                         ids=["%s-%s-%s" % (np.dtype(d).name, lay, m) for d, lay, m in NEST])
def test_nesting_bit_for_bit(dtype, lay, matlab):
    """At sigmaRatio 1 and theta 0 the elliptical model's responses (batches, as the prefit
    computes them), its prefit (pRFFit's first call) and getModelResidual's every output (both
    algorithms' residuals, the model, the RF, r) are np.array_equal to pRF_gaussian's with the same
    x, y, s -- single scan, concatenation (with junk frames: both drop them by default; with
    matlab both keep pRF_gaussian.m's rule, which drops none -- their models resampled there, NaN
    included), both precisions, matlab on and off."""
    rng = np.random.default_rng(5)
    for alg in ("nelder-mead", "levenberg-marquardt"):
        fpg, ctxg = lean_setup("gaussian", alg, dtype, lay, matlab=matlab)
        fpe, ctxe = lean_setup(ELL, alg, dtype, lay, matlab=matlab)
        xys = np.column_stack([rng.uniform(-6, 6, 5), rng.uniform(-4, 4, 5),
                               rng.uniform(0.5, 4, 5)])
        ell = np.column_stack([xys, np.ones(5), np.zeros(5)])
        mg, rfg, _p, _rt = F._model_time_courses(xys, fpg, ctxg)
        me, rfe, _p, _rt = F._model_time_courses(ell, fpe, ctxe)
        np.testing.assert_array_equal(me, mg)
        np.testing.assert_array_equal(rfe, rfg)
        series = 3.0 + np.nan_to_num(mg[0]) + rng.normal(0, 0.1, mg.shape[1])
        for k in range(5):
            got = F.get_model_residual(ell[k:k + 1], series, fpe, ctx=ctxe)
            want = F.get_model_residual(xys[k:k + 1], series, fpg, ctx=ctxg)
            for a, b in zip(got, want):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        stim = fpe.stim
        op = M.prepare_stim(stim, double=F.fit_in_double(ftp(algorithm=alg), matlab))
        try:
            pg = first_call(op, fpg.concatInfo, "gaussian", alg, matlab).prefit.modelResponse
        except IndexError:
            continue                    # (MATLAB's own error on this concatenation: both models')
        pe = first_call(op, fpe.concatInfo, ELL, alg, matlab).prefit.modelResponse
        np.testing.assert_array_equal(pe, pg)


def test_nesting_other_theta_to_rounding():
    """At sigmaRatio 1 and a theta other than 0 the model is the circle up to rounding: its RF
    within a few eps (u^2 + v^2 is dx^2 + dy^2 in another order), the double products to 1e-12
    of the model's scale, the single ones within the bound of the RF's rounding to single (one
    ulp of each term) and of two single sums."""
    rng = np.random.default_rng(6)
    for dtype, lay in itertools.product((np.float64, np.float32), ("single", "concat")):
        fpg, ctxg = lean_setup("gaussian", "nelder-mead", dtype, lay)
        fpe, ctxe = lean_setup(ELL, "nelder-mead", dtype, lay)
        op = ctxe.stim_operator(fpe)
        for _ in range(4):
            x, y = rng.uniform(-6, 6), rng.uniform(-4, 4)
            s, th = rng.uniform(0.5, 4), rng.uniform(-3, 3)
            mg, rfg, _p, _rt = F._model_time_courses(np.array([x, y, s]), fpg, ctxg)
            me, rfe, _p, _rt = F._model_time_courses(np.array([x, y, s, 1.0, th]), fpe, ctxe)
            assert np.all(np.abs(rfe - rfg) <= 8 * EPS * (1 + np.abs(np.log(rfg))) * rfg)
            if dtype == np.float64:
                np.testing.assert_allclose(me, mg, rtol=0, atol=1e-12 * np.max(np.abs(mg)))
                continue
            for i in range(1, len(op) + 1):
                S = np.abs(op.matrix(i).astype(float))
                K = S.shape[0]
                gamma = K * U32 / (1 - K * U32)
                terms = np.abs(rfg.ravel(order="F")) @ S
                bound = (2 * gamma + 4 * U32) * terms + 2 * K * 2.0 ** -149 * S.max()
                assert np.all(np.abs(op.response(i, rfe) - op.response(i, rfg)) <= bound)


# ----------------------------------------------------------------------------------------------
# the shape grid
# ----------------------------------------------------------------------------------------------
def test_start_candidates():
    """The shape grid from the prefit's start [x0 y0 s0 1 0]: the circle with theta pi/8, then
    sigmaRatio 1.5, 2, 3 at -67.5, -22.5, 22.5, 67.5 degrees, each with the prefit circle's area
    (minor SD times major SD = s0^2). For an algorithm with constraints (``lower``: minParams)
    rfWidth and sigmaRatio at least 1.1 times their positive minimum (START_MARGIN 0.1): the
    circle at sigmaRatio 1.1, an rfWidth below 1.1 times the floor raised to it; a minimum of 0
    or -Inf changes nothing."""
    m = M.model_by_name("pRF_elliptical")
    assert m.START_MARGIN == 0.1
    c = m.start_candidates(np.array([[1.0, -2.0, 3.0, 1.0, 0.0]]))
    assert c.shape == (13, 5)
    np.testing.assert_array_equal(c[0], [1.0, -2.0, 3.0, 1.0, np.pi / 8])
    np.testing.assert_array_equal(c[1:, 3], np.repeat([1.5, 2.0, 3.0], 4))
    np.testing.assert_allclose(np.degrees(c[1:, 4]), np.tile([-67.5, -22.5, 22.5, 67.5], 3),
                               rtol=1e-14)
    np.testing.assert_allclose(c[1:, 2] * (c[1:, 2] * c[1:, 3]), 9.0, rtol=1e-15)
    assert np.all(c[:, :2] == [1.0, -2.0])
    lower = np.array([[-10.0, -10.0, 0.625, 1.0, -np.inf]])
    b = m.start_candidates(np.array([1.0, -2.0, 3.0, 1.0, 0.0]), lower)
    np.testing.assert_array_equal(b[0], [1.0, -2.0, 3.0, 1.1, np.pi / 8])
    np.testing.assert_array_equal(b[1:], c[1:])                 # (all above 1.1 x the floor)
    b = m.start_candidates(np.array([1.0, -2.0, 1.0, 1.0, 0.0]), lower)
    want = m.start_candidates(np.array([1.0, -2.0, 1.0, 1.0, 0.0]))
    want[0, 3] = 1.1
    want[9:, 2] = 0.625 * 1.1                                  # (1/sqrt(3) < 0.6875)
    np.testing.assert_array_equal(b, want)
    lo0 = np.array([[-np.inf, -np.inf, 0.0, -np.inf, -np.inf]])
    np.testing.assert_array_equal(m.start_candidates(np.array([1.0, -2.0, 1.0, 1.0, 0.0]), lo0),
                                  m.start_candidates(np.array([1.0, -2.0, 1.0, 1.0, 0.0])))


def test_best_start_rules():
    """fit._best_start: the candidate with the lowest value of the objective given (for
    levenberg-marquardt the sum of squares of its residual vector); the first of equal values;
    NaN never; every value NaN: the prefit's start kept (index None); a candidate outside the
    constraints of a bounded algorithm not evaluated (NaN), the unbounded nelder-mead evaluates
    every one."""
    cands = np.arange(15.0).reshape(5, 3)
    fp = MatStruct(minParams=np.array([[0.0, 0.0, 0.0]]), maxParams=np.array([[100.0, 100, 100]]))
    fpb = MatStruct(minParams=np.array([[0.0, 0.0, 0.0]]), maxParams=np.array([[100.0, 100, 7]]))
    init = np.array([[9.0, 9.0, 9.0]])

    def fun_of(values):
        seen = []

        def fun(c, series, fparams):
            assert c.shape == (1, 3) and series == "ts" and (fparams is fp or fparams is fpb)
            seen.append(c.copy())
            return values[int(c[0, 0]) // 3]
        return fun, seen

    fun, seen = fun_of([0.3, -0.5, np.nan, -0.5, 0.1])
    start, k, vals = F._best_start(fun, cands, init, "ts", fp, "nelder-mead")
    assert k == 1 and np.array_equal(start, cands[1:2]) and len(seen) == 5
    np.testing.assert_array_equal(vals, [0.3, -0.5, np.nan, -0.5, 0.1])
    fun, _ = fun_of([np.nan, -0.1, -np.inf, np.nan, 2.0])
    assert F._best_start(fun, cands, init, "ts", fp, "nelder-mead-bnd")[1] == 2
    fun, _ = fun_of([np.nan] * 5)
    start, k, vals = F._best_start(fun, cands, init, "ts", fp, "nelder-mead")
    assert k is None and start is init and np.all(np.isnan(vals))
    fun, _ = fun_of([np.array([1.0, 1.0]), np.array([0.0, -1.5]), np.array([1.2, 0.0]),
                     np.array([np.nan, 0.0]), np.array([1.0, -1.0])])
    start, k, vals = F._best_start(fun, cands, init, "ts", fp, "levenberg-marquardt")
    np.testing.assert_array_equal(vals, [2.0, 2.25, 1.44, np.nan, 2.0])
    assert k == 2
    for alg, want in (("nelder-mead-bnd", 1), ("levenberg-marquardt", 1), ("nelder-mead", 4)):
        fun, seen = fun_of([0.0, -1.0, -2.0, -3.0, -4.0] if alg != "levenberg-marquardt" else
                           [np.array([1.0]), np.array([0.5]), np.array([0.4]), np.array([0.3]),
                            np.array([0.2])])
        start, k, vals = F._best_start(fun, cands, init, "ts", fpb, alg)
        if alg == "levenberg-marquardt":
            want = 1
        assert k == want and len(seen) == (2 if alg != "nelder-mead" else 5), alg
        assert np.isnan(vals[2:]).all() == (alg != "nelder-mead")


def _spied_optimizers(monkeypatch):
    """The x0 each optimizer is started with (the optimizers run as they are)."""
    starts = []
    for name in ("fminsearch", "fminsearchbnd", "lsqnonlin"):
        real = getattr(F, name)

        def spy(fun, x0, *a, real=real, **kw):
            starts.append(np.array(x0, dtype=float))
            return real(fun, x0, *a, **kw)
        monkeypatch.setattr(F, name, spy)
    return starts


@pytest.mark.parametrize("alg", ["nelder-mead", "nelder-mead-bnd", "levenberg-marquardt"])
def test_shape_grid_in_prffit(alg, monkeypatch):
    """pRFFit's nonlinear fit starts at the candidate whose objective value -- the optimizer's
    own: -corr on nelder-mead's scaled series, levenberg-marquardt's sum of squares, here
    recomputed with getModelResidual -- is the lowest (optim_info 'startCandidate', its values
    'startCandidateValues'), among the candidates for its algorithm (with constraints: the
    circle at sigmaRatio 1.1); the lean objective's counts are the optimizer's evaluations only
    (lean + fallbacks = funcCount); prefitOnly is the circular prefit (sigmaRatio 1, theta 0),
    without the shape grid, its x, y, rfWidth pRF_gaussian's."""
    stim = bars()
    ci = single_ci(stim[0].im.shape[2])
    op = M.prepare_stim(stim, double=F.fit_in_double(ftp(algorithm=alg)))
    fit0 = first_call(op, ci, ELL, alg)
    fp, ctx = make_fp(op, ci, ELL, alg)
    truth = np.array([2.0, -1.5, 1.2, 2.0, np.deg2rad(30)])
    ts = 1000 + 10 * model_tc(truth, fp, ctx) + np.random.default_rng(7).normal(0, 0.05, 108)
    starts = _spied_optimizers(monkeypatch)
    info = {}
    fit = voxel(fit0, op, ci, ts, alg=alg, info=info)
    pts = F.percent_tseries_linear(ts)
    _mx, best, _r = F.best_prefit(fit0.prefit.modelResponse, pts)
    init = np.array([fit0.prefit.x[best - 1, 0], fit0.prefit.y[best - 1, 0],
                     fit0.prefit.rfHalfWidth[best - 1, 0], 1.0, 0.0])
    cands = M.model_by_name("pRF_elliptical").start_candidates(
        init, None if alg == "nelder-mead" else fit0.paramsInfo.minParams)
    if alg != "nelder-mead":
        assert cands[0, 3] == 1.1                               # (the circle above the bound)
    series = pts if alg == "levenberg-marquardt" else F._nelder_mead_tseries(pts)
    ctx.lean = False
    vals = []
    for c in cands:
        v = F.get_model_residual(c.reshape(1, -1), series, fp, ctx=ctx)[0]
        vals.append(float(np.sum(np.asarray(v) ** 2)) if alg == "levenberg-marquardt" else float(v))
    np.testing.assert_allclose(info["startCandidateValues"], vals, rtol=1e-9, atol=1e-12)
    assert info["startCandidate"] == int(np.argmin(vals))
    np.testing.assert_array_equal(starts[-1], cands[info["startCandidate"]].reshape(1, -1))
    assert info["lean"]["evaluations"] + info["lean"]["fallbacks"] == info["output"]["funcCount"]
    assert fit.r2 > 0.99
    # prefitOnly: the circular prefit's point, no shape grid
    called = []
    monkeypatch.setattr(F, "_best_start", lambda *a: called.append(1))
    pre = voxel(fit0, op, ci, ts, alg=alg, prefitOnly=1)
    assert not called
    np.testing.assert_array_equal(pre.params, init.reshape(1, -1))
    assert pre.sigmaRatio == 1.0 and pre.theta == 0.0
    g0 = first_call(op, ci, "gaussian", alg)
    preg = voxel(g0, op, ci, ts, "gaussian", alg, prefitOnly=1)
    np.testing.assert_array_equal(pre.params[0, :3], preg.params[0])
    assert pre.r2 == preg.r2


def test_model_files_never_evaluate_candidates(monkeypatch):
    """The model files have no start candidates: pRFFit never evaluates any (fit._best_start is
    not called), the optimizer starts at the prefit's point, and their optim_info has no
    'startCandidate' -- every rfType but the elliptical, every algorithm (the optimizers stubbed:
    they return their start)."""
    called = []
    real = F._best_start
    monkeypatch.setattr(F, "_best_start", lambda *a: called.append(1) or real(*a))
    starts = []

    def stub(n_out):
        def opt(fun, x0, *a, **kw):
            starts.append(np.array(x0, dtype=float))
            out = [np.array(x0, dtype=float), 0.0, 1, {"funcCount": 0}]
            return tuple(out) if n_out == 4 else (out[0], 0.0, np.zeros(1), 1, out[3], None, None)
        return opt
    monkeypatch.setattr(F, "fminsearch", stub(4))
    monkeypatch.setattr(F, "fminsearchbnd", stub(4))
    monkeypatch.setattr(F, "lsqnonlin", stub(7))
    stim = bars(n_pos=8)
    ci = single_ci(stim[0].im.shape[2])
    rng = np.random.default_rng(8)
    for rf_type in EXISTING:
        for alg in ("nelder-mead", "nelder-mead-bnd", "levenberg-marquardt"):
            op = M.prepare_stim(stim, double=F.fit_in_double(ftp(algorithm=alg)))
            fit0 = first_call(op, ci, rf_type, alg)
            ts = 100 + rng.normal(0, 1, stim[0].im.shape[2])
            info = {}
            voxel(fit0, op, ci, ts, rf_type, alg, info=info)
            assert "startCandidate" not in info and not called, (rf_type, alg)
            pre = voxel(fit0, op, ci, ts, rf_type, alg, prefitOnly=1)
            np.testing.assert_array_equal(starts[-1], pre.params)
    op = M.prepare_stim(stim)
    voxel(first_call(op, ci), op, ci, 100 + rng.normal(0, 1, stim[0].im.shape[2]))
    assert called                                               # (the spy works)


# ----------------------------------------------------------------------------------------------
# the lean objective
# ----------------------------------------------------------------------------------------------
LEAN_CASES = list(itertools.product(("nelder-mead", "levenberg-marquardt"),
                                    (np.float32, np.float64), ("single", "concat", "junk"),
                                    (0, 1), (1, 0), (False, True)))


def _ell_truth(rng):
    return np.array([rng.uniform(-5, 5), rng.uniform(-3, 3), rng.uniform(0.8, 2.0),
                     rng.uniform(1.0, 3.0), rng.uniform(-HALF_PI, HALF_PI)])


def test_lean_value_agrees_elliptical(monkeypatch):
    """As tests/test_prf_lean.py's test_lean_value_agrees, for pRF_elliptical (its RF by
    elliptical_rf on the kept pixels): every algorithm, precision, layout (the junk-frame
    concatenation with matlab resampled -- pRF_gaussian.m's rule drops no junk frames --: no lean
    path, as pRF_gaussian), betaEachScan, applyFiltering and matlab -- the lean value equals getModelResidual's to 1e-12 where both compute the products
    in double, and getModelResidual given the lean products equals it to 1e-12 in both
    precisions; an evaluation left to getModelResidual returns its value, bit for bit; no
    fallback at the true parameters and nearly none around them."""
    rng = np.random.default_rng(9)
    worst = {"double": 0.0, "formula": 0.0}
    n_lean = n_eval = 0
    for alg, dtype, lay, beta, filtering, matlab in LEAN_CASES:
        fp, ctx = lean_setup(ELL, alg, dtype, lay, beta, filtering, matlab)
        p0 = _ell_truth(rng)
        if lay == "junk" and matlab:
            series = np.zeros(int(np.asarray(fp.concatInfo.runTransition)[-1, -1])) + 1.0
            assert lean_objective(fp, ctx, series) is None
            continue
        series = series_for(fp, ctx, p0, rng)
        label = (alg, np.dtype(dtype).name, lay, beta, filtering, matlab)
        obj, k, n = _agree(fp, ctx, p0, series, rng, monkeypatch, worst, label)
        assert obj.model.separable_rf is False and obj.info.kept_xy, label
        assert obj.evaluate(p0.reshape(1, -1)) is not None, label
        n_lean += k
        n_eval += n
    assert n_lean >= 0.9 * n_eval, (n_lean, n_eval)
    print(f"\nelliptical: {n_lean}/{n_eval} lean; largest differences {worst}")


def test_lean_single_precision_products_elliptical():
    """Single frames: the lean products (elliptical_rf on the kept pixels, rounded to single,
    times the pruned frames) and StimOperator.response's (the full RF and frames) are two
    single-precision sums of the same terms: within 2*gamma_K*sum|terms| (+ the RF's rounding to
    single and the subnormal spacing); on a full field (nothing dropped) bit for bit."""
    rng = np.random.default_rng(10)
    for lay in ("single", "concat"):
        fp, ctx = lean_setup(ELL, "nelder-mead", np.float32, lay)
        op = ctx.stim_operator(fp)
        p0 = _ell_truth(rng)
        obj = lean_objective(fp, ctx, series_for(fp, ctx, p0, rng))
        model = M.model_by_name("pRF_elliptical")
        for P in [p0] + [p0 + rng.normal(0, 0.3, 5) for _ in range(5)]:
            drives = L.lean_drives(obj, P)
            rf = model.rf(fp, model.get_fit_params(fp, P))
            for i in range(1, len(op) + 1):
                S = np.abs(op.matrix(i).astype(float))
                K = S.shape[0]
                gamma = K * U32 / (1 - K * U32)
                terms = np.abs(rf.ravel(order="F")) @ S
                bound = (2 * gamma + 2 * U32) * terms + 2 * K * 2.0 ** -149 * S.max()
                assert np.all(np.abs(drives[i - 1][0] - op.response(i, rf)[0]) <= bound), (lay, i)
    stim = bars(dtype=np.float32)
    op = M.prepare_stim(stim)
    assert op.pruned(1)[1] is op.matrix(1)
    fp, ctx = make_fp(op, single_ci(stim[0].im.shape[2]), ELL, "nelder-mead")
    p0 = np.array([1.0, -2.0, 1.5, 2.5, 0.7])
    obj = lean_objective(fp, ctx, series_for(fp, ctx, p0, rng))
    model = M.model_by_name("pRF_elliptical")
    for P in [p0] + [p0 + rng.normal(0, 0.3, 5) for _ in range(5)]:
        rf = model.rf(fp, model.get_fit_params(fp, P))
        np.testing.assert_array_equal(L.lean_drives(obj, P)[0][0], op.response(1, rf)[0])


def test_lean_widths_guard():
    """The lean RF is taken only where every width it divides by gives a positive, finite
    2*sd^2 (models.Model.rf_widths: the minor SD and the major, sigmaRatio*s): a sigmaRatio of 0
    or one that underflows the major's square leaves the evaluation to getModelResidual (an RF
    that could be NaN at a dropped pixel -- 0/0 on its minor axis -- where getModelResidual's
    products would be NaN), whose value the objective returns bit for bit."""
    rng = np.random.default_rng(11)
    for alg in ("nelder-mead", "levenberg-marquardt"):
        fp, ctx = lean_setup(ELL, alg, np.float32)
        p0 = _ell_truth(rng)
        series = series_for(fp, ctx, p0, rng)
        obj = lean_objective(fp, ctx, series)
        assert obj.evaluate(p0.reshape(1, -1)) is not None
        for r in (0.0, 1e-170, -1e-170):
            P = p0.copy()
            P[3] = r
            P = P.reshape(1, -1)
            assert obj.evaluate(P) is None, r
            np.testing.assert_array_equal(obj(P, series, fp),
                                          F.get_model_residual(P, series, fp, ctx=ctx)[0])


# ----------------------------------------------------------------------------------------------
# recovery, noise-free, on bars in eight directions
# ----------------------------------------------------------------------------------------------
def _unit(m):
    m = np.asarray(m, dtype=float) - np.mean(m)
    return m / np.linalg.norm(m)


def test_cardinal_bars_identify_only_the_two_marginal_sds():
    """With horizontal and vertical bars only, a sweep along x sees only the RF's marginal along
    x -- a Gaussian of variance (R s)^2 cos^2(theta) + s^2 sin^2(theta) -- and a sweep along y its
    marginal along y: only these two SDs are identified, the ratio and the orientation are not.
    theta and -theta give equal time courses (to rounding; the RF at the field's centre, where
    the pixel grid is symmetric), and so do an ellipse at 45 degrees and the circle of the same
    two marginal SDs, s*sqrt((R^2 + 1)/2) -- up to the scale, which the fit's regression takes
    out (the RFs' integrals differ by 2R/(R^2 + 1)), within 1e-8 of the unit time course (the
    field's truncation of the tails; the pixel sums equal the integrals far below that). With the
    diagonal bars of the eight directions neither pair does. (tools/prf_elliptical_recovery.py:
    noise-free R-2 ellipses at 35-55 degrees came back from cardinal bars with a median
    sigmaRatio of 1.27.)"""
    for directions, same in ((CARDINAL, True), (EIGHT, False)):
        stim = bars(directions)
        op = M.prepare_stim(stim)
        fp, ctx = make_fp(op, single_ci(stim[0].im.shape[2]), ELL, "nelder-mead")
        for s, r, th in ((1.0, 2.0, 0.5), (1.5, 3.0, 1.2), (0.8, 1.5, -0.3)):
            a = model_tc([0.0, 0.0, s, r, th], fp, ctx)
            b = model_tc([0.0, 0.0, s, r, -th], fp, ctx)
            if same:
                np.testing.assert_allclose(b, a, rtol=0, atol=1e-13 * np.max(np.abs(a)))
            else:
                assert np.max(np.abs(a - b)) > 1e-3 * np.max(np.abs(a)), (s, r, th)
        for s, r in ((1.0, 2.0), (0.8, 3.0), (1.2, 1.5)):
            a = model_tc([0.0, 0.0, s, r, np.pi / 4], fp, ctx)
            c = model_tc([0.0, 0.0, s * np.sqrt((r * r + 1) / 2), 1.0, 0.0], fp, ctx)
            gap = np.max(np.abs(_unit(a) - _unit(c)))
            if same:
                assert gap <= 1e-8, (s, r, gap)
                ratio = np.linalg.norm(a - a.mean()) / np.linalg.norm(c - c.mean())
                assert ratio == pytest.approx(2 * r / (r * r + 1), rel=1e-8)
            else:
                assert gap > 1e-2, (s, r, gap)


def gauss_newton(fp, ctx, p):
    """The local quadratic model of the fit at ``p``: J'(I - a a')J for the model time course's
    Jacobian J (central differences, centred) and a its centred, normalised time course -- the
    Hessian of -corr there is this over |m_c|^2, the sum of squares' (variable projection) the
    regression slope squared times it -- and |m_c|^2."""
    p = np.asarray(p, dtype=float)
    n = p.size
    h = 1e-5 * np.maximum(1.0, np.abs(p))
    J = np.column_stack([(model_tc(p + h[k] * np.eye(n)[k], fp, ctx)
                          - model_tc(p - h[k] * np.eye(n)[k], fp, ctx)) / (2 * h[k])
                         for k in range(n)])
    m = model_tc(p, fp, ctx)
    mc = m - m.mean()
    Jc = J - J.mean(axis=0)
    a = mc / np.linalg.norm(mc)
    return Jc.T @ Jc - np.outer(Jc.T @ a, Jc.T @ a), mc


def tolerances(fp, ctx, p, alg, excess, series):
    """Per-parameter tolerances of a noise-free fit's end around the optimum ``p``, from the
    optimizer's tolerances: the end's objective ``excess`` over the optimum (nelder-mead: 1 +
    fval, -corr's minimum being -1; levenberg-marquardt: resnorm, the sum of squares' minimum
    being 0) must be within KAPPA*TolFun -- then each parameter within what that excess allows
    under the local quadratic model (nelder-mead: 1/2 dp'H dp <= excess, H the Hessian of -corr;
    levenberg-marquardt: dp'Q dp <= excess, Q = slope^2 G), |dp_k| <= sqrt(KAPPA*c*excess*
    inv_kk), plus KAPPA*TolX (the simplex' size / the step at the end). A direction the model
    does not depend on (theta at sigmaRatio 1) is left out (pinv)."""
    tolfun, tolx = TOL["levenberg-marquardt" if alg == "levenberg-marquardt" else "nelder-mead"]
    assert excess <= KAPPA * tolfun, (excess, alg)
    G, mc = gauss_newton(fp, ctx, p)
    excess = max(float(excess), 0.0)
    if alg == "levenberg-marquardt":
        tc = series - series.mean()
        slope = (mc @ tc) / (mc @ mc)
        inv = np.diag(np.linalg.pinv(slope ** 2 * G))
        return np.sqrt(KAPPA * excess * inv) + KAPPA * tolx
    inv = np.diag(np.linalg.pinv(G / (mc @ mc)))
    return np.sqrt(2 * KAPPA * excess * inv) + KAPPA * tolx


CIRCLES = [[2.3, -1.4, 1.0], [-3.0, 2.0, 2.0], [0.5, 4.0, 1.5], [-1.5, -3.0, 1.2]]
ELLIPSES = [[2.3, -1.4, 1.2, r, th] for r in (1.5, 2.0, 3.0) for th in (-60, 0, 30, 75)] + [
    [-1.0, 3.0, 1.0, 2.0, 30], [4.0, 1.0, 2.0, 1.5, -60], [-2.5, -2.0, 1.6, 3.0, 75]]
#: RFs much smaller than the 2.5 deg bars, minor SDs 0.5-0.7 deg -- at or below one pixel of
#: these bars (0.625 deg): levenberg-marquardt with the floor lowered to 0, as the constraint
#: dialog allows (nelder-mead's quick prefit ends some in needles)
SMALL = [[1.0, 1.0, 0.5, 1.0, 0], [-1.0, -3.0, 0.7, 1.0, 0], [3.0, 3.0, 0.6, 1.0, 0],
         [1.0, 1.0, 0.7, 1.5, 70], [-2.0, 2.5, 0.5, 3.0, -20], [2.3, -1.4, 0.6, 2.0, 30]]


@pytest.mark.parametrize("alg", ["nelder-mead", "levenberg-marquardt"])
def test_recovery_noise_free(alg):
    """Noise-free series of known parameters (the stimulus: 2.5 deg bars sweeping in eight
    directions in steps of 0.96 deg within a disc of 10 deg -- the corners, never stimulated,
    dropped by the lean objective --; the model pRFFit fits, 1000 + 10 times it) fitted back from
    pRFFit's own start (the quick prefit, the shape grid): circles come back as circles --
    sigmaRatio within its derived tolerance of 1 (:func:`tolerances`, computed at the end's
    theta: the curvature in sigmaRatio at a circle depends on the direction it grows in) --,
    ellipses (sigmaRatio 1.5, 2, 3 at -60, 0, 30, 75 degrees, a few sizes) with every parameter
    within its derived tolerance, theta modulo 180 degrees; the results canonical, and those of
    levenberg-marquardt within its constraints (rfWidth at least one pixel, 0.625 deg, sigmaRatio
    at least 1). Lerma-Usabiaga, Winawer & Wandell (2021) found AFNI's corrected fits returned
    aspect ratios of 2.5-3 for noise-free circles.

    levenberg-marquardt also recovers RFs much smaller than the bars (minor SD 0.5-0.7 deg) with
    rfWidth's floor lowered to 0 (below one pixel: the default floor would hold them at 0.625).
    'nelder-mead' is tested on RFs of 1 deg and more: with this test's quick prefit on these
    coarse pixels its simplex can end smaller ones in a needle -- a minor SD far below a pixel,
    sigmaRatio from 3.6 to 51 --, from every start (on 84 random noise-free truths of 0.4-2 deg, 1
    deg steps: 10 failures, 9 of them needles, all at 0.8 deg or less, and one stall at 2 deg;
    with pRFGUI's default, the full prefit, none: docs/differences.md, "the port's own rfType
    'gaussian-elliptical'"). (This set, with double frames, also passes with the lean objective
    off and with the series perturbed by 1e-12: not a rounding-level accident.)"""
    stim = bars(disc=10.0, n_pos=24)
    ci = single_ci(stim[0].im.shape[2])
    op = M.prepare_stim(stim, double=F.fit_in_double(ftp(algorithm=alg)))
    fit0 = first_call(op, ci, ELL, alg)
    fp, ctx = make_fp(op, ci, ELL, alg)
    lo, hi = np.ravel(fit0.paramsInfo.minParams), np.ravel(fit0.paramsInfo.maxParams)
    assert lo[2] == 0.625 and lo[3] == 1.0
    info0 = fit0.paramsInfo.copy(deep=True)
    info0.minParams = info0.minParams.copy()
    info0.minParams[0, 2] = 0.0
    worst = 0.0
    lines = []
    truths = [c + [1.0, 0.0] for c in CIRCLES] + ELLIPSES
    if alg == "levenberg-marquardt":
        truths += SMALL
    for truth in truths:
        small = truth in SMALL
        truth = np.array(truth, dtype=float)
        circle = truth[3] == 1.0
        truth[4] = np.deg2rad(truth[4])
        ts = 1000 + 10 * model_tc(truth, fp, ctx)
        info = {}
        fit = voxel(fit0, op, ci, ts, alg=alg, info=info, paramsInfo=info0 if small else None)
        got = np.ravel(fit.params)
        assert got[3] >= 1 and -HALF_PI <= got[4] < HALF_PI
        if alg == "levenberg-marquardt":
            assert np.all(got >= (np.ravel(info0.minParams) if small else lo)) and np.all(got <= hi)
        at = truth.copy()
        if circle:
            at[4] = got[4]                  # (the curvature in sigmaRatio at the end's theta)
        excess = info["resnorm"] if alg == "levenberg-marquardt" else 1 + info["fval"]
        tol = tolerances(fp, ctx, at, alg, excess, F.percent_tseries_linear(ts))
        err = got - truth
        err[4] = wrap_pi(err[4])
        if circle:
            err[4] = 0.0                    # (theta has no meaning for a circle)
        ratio = np.abs(err) / tol
        worst = max(worst, float(ratio.max()))
        lines.append("s %.1f R %.1f th %5.1f: R-hat %.6f, theta error %.1e deg, x/y/s error "
                     "%.1e; error/tolerance %.3f" % (truth[2], truth[3], np.degrees(truth[4]),
                                                     got[3], np.degrees(err[4]),
                                                     np.max(np.abs(err[:3])), ratio.max()))
        assert np.all(ratio <= 1), (alg, truth, got, tol)
    print("\n" + alg + ":\n  " + "\n  ".join(lines) + "\n  worst error/tolerance %.3f" % worst)


#: the core tests' cases of nelder-mead-bnd's trap at sigmaRatio's bound (8-direction bars, 12
#: positions per sweep): the full prefit's and the quick prefit's (quickPrefit, truths)
TRAPPED = ((0, [[2.3, -1.4, 1.2, 1.5, th] for th in (0, 90, -80, 45)]),
           (1, [[2.3, -1.4, 1.2, 1.2, 0], [2.3, -1.4, 1.2, 1.2, 45], [2.3, -1.4, 1.2, 2.0, 0]]))


@pytest.mark.parametrize("quick,truths", TRAPPED, ids=["full-prefit", "quick-prefit"])
def test_nelder_mead_bnd_starts_above_sigma_ratio_1(quick, truths, monkeypatch):
    """sigmaRatio's minimum is 1 (AFNI's domain: models._Elliptical), where fminsearchbnd's
    transformation sigmaRatio = 1 + z^2 is flat -- z = 0 a stationary point, and fminsearch's
    initial simplex moves a zero coordinate by only 0.00025 --, so a start exactly at the bound
    usually stays a circle: with the circle candidate at sigmaRatio 1 (START_MARGIN 0) and no
    floor, as before 2026-12-03 under a minimum of 1, these elliptical truths came back as
    circles (sigmaRatio 1 to 1e-6, a lower r2) -- all but at most one of each set must show it
    here. With the default START_MARGIN (the circle at 1.1) and the default floor each is
    recovered: sigmaRatio within 1e-3, theta within 1e-2 rad, the minor SD within 1e-3 deg. (A
    simplex that comes down to sigmaRatio 1 from above can still stop there -- on this stimulus
    R 1.2 at -80 deg with the full prefit, at 10 deg with the quick one: docs/differences.md.)"""
    stim = bars()
    ci = single_ci(stim[0].im.shape[2])
    op = M.prepare_stim(stim)
    fit0 = first_call(op, ci, ELL, "nelder-mead-bnd", quickPrefit=quick)
    fp, ctx = make_fp(op, ci, ELL, "nelder-mead-bnd", quickPrefit=quick)
    no_floor = fit0.paramsInfo.copy(deep=True)
    no_floor.minParams = no_floor.minParams.copy()
    no_floor.minParams[0, 2] = 0.0
    trapped = 0
    for truth in truths:
        truth = np.array(truth, dtype=float)
        truth[4] = np.deg2rad(truth[4])
        ts = 1000 + 10 * model_tc(truth, fp, ctx)
        fit = voxel(fit0, op, ci, ts, alg="nelder-mead-bnd", quickPrefit=quick)
        assert abs(fit.sigmaRatio - truth[3]) < 1e-3, (truth, np.ravel(fit.params))
        assert abs(wrap_pi(fit.theta - truth[4])) < 1e-2 and abs(fit.std - truth[2]) < 1e-3
        monkeypatch.setattr(M._Elliptical, "START_MARGIN", 0.0)
        old = voxel(fit0, op, ci, ts, alg="nelder-mead-bnd", quickPrefit=quick,
                    paramsInfo=no_floor)
        monkeypatch.undo()
        if old.sigmaRatio - 1 < 1e-6:
            assert old.r2 < fit.r2
            trapped += 1
    assert trapped >= len(truths) - 1, trapped


def _with(info, mins=None, maxs=None):
    """A copy of paramsInfo with some constraints set ({index: value})."""
    out = info.copy(deep=True)
    out.minParams = out.minParams.copy()
    out.maxParams = out.maxParams.copy()
    for k, v in (mins or {}).items():
        out.minParams[0, k] = v
    for k, v in (maxs or {}).items():
        out.maxParams[0, k] = v
    return out


@pytest.mark.parametrize("alg", ["levenberg-marquardt", "nelder-mead-bnd"])
def test_bounded_fits_keep_their_constraints(alg):
    """levenberg-marquardt and nelder-mead-bnd report parameters within their constraints after
    the canonical form, noise-free and noisy, for circles and ellipses below, at and above one
    pixel (0.625 deg here): with the default constraints (rfWidth at least the pixel, sigmaRatio
    at least 1), with the user's own -- rfWidth >= 1 and sigmaRatio <= 1.5 (before 2026-12-03,
    with sigmaRatio's minimum 0, the canonical form's swap reported rfWidth*R below such a bound:
    a 0.6-deg circle came back with rfWidth 0.42-0.50) -- and with a range of theta, 0.3 to 2.8
    rad, out of which the canonical theta in [-pi/2, pi/2) would fall for an end above pi/2: then
    the end is reported as the optimizer returned it (the same ellipse; sigmaRatio >= 1 still).
    The reported r2 is getModelResidual's at the reported parameters either way."""
    stim = bars()
    ci = single_ci(stim[0].im.shape[2])
    op = M.prepare_stim(stim, double=F.fit_in_double(ftp(algorithm=alg)))
    fit0 = first_call(op, ci, ELL, alg)
    fp, ctx = make_fp(op, ci, ELL, alg)
    settings = {"default": fit0.paramsInfo, "user": _with(fit0.paramsInfo, {2: 1.0}, {3: 1.5}),
                "theta": _with(fit0.paramsInfo, {4: 0.3}, {4: 2.8})}
    truths = [[2.0, -1.0, 0.6, 1.0, 0.0], [2.3, -1.4, 0.3, 1.0, 0.0], [1.0, 1.0, 0.5, 2.0, 0.5],
              [-2.0, 2.5, 0.4, 3.0, -0.4], [2.3, -1.4, 1.2, 2.0, 0.6], [1.0, -2.0, 1.0, 2.0, 2.0]]
    rng = np.random.default_rng(15)
    raw_kept = 0
    ctx.lean = False
    for name, info in settings.items():
        lo, hi = np.ravel(info.minParams), np.ravel(info.maxParams)
        for truth in truths:
            m = model_tc(np.array(truth), fp, ctx)
            for noise in (0.0, 0.3, 1.0):
                ts = 1000 + 10 * m + noise * rng.normal(0, 1, m.size)
                fit = voxel(fit0, op, ci, ts, alg=alg, paramsInfo=info)
                P = np.ravel(fit.params)
                assert np.all(P >= lo) and np.all(P <= hi), (name, truth, noise, P)
                assert P[3] >= 1 and fit.std >= lo[2] and fit.sigmaRatio <= hi[3]
                if not -HALF_PI <= P[4] < HALF_PI:
                    assert name == "theta" and P[4] >= HALF_PI
                    raw_kept += 1
                pts = F.percent_tseries_linear(ts)
                res = F.get_model_residual(fit.params, pts, fp, ctx=ctx)[0]
                want = (1 - np.sum((res - res.mean()) ** 2) / np.sum((pts - pts.mean()) ** 2)
                        if alg == "levenberg-marquardt" else float(res) ** 2)
                assert fit.r2 == pytest.approx(float(want), abs=1e-12)
    assert raw_kept >= 1                                        # (the case occurs)


def test_reported_end_inside_a_theta_range(monkeypatch):
    """The rule itself, with the optimizers stubbed to return a given end within the bounds:
    theta 2.0 (sigmaRatio 2) is reported as theta 2.0 - pi with the default constraints and as
    2.0 when the user's range is 0.3 to 2.8 (where 2.0 - pi lies outside); an end with sigmaRatio
    below 1 (a user's minimum of 0.5, possible only through an API's paramsInfo -- the dialog's
    limit is 1) is swapped where that stays within the bounds and reported as it is where the
    swap's rfWidth*R would fall below rfWidth's minimum; plain nelder-mead (no constraints) is
    always reported canonical."""
    stim = bars()
    ci = single_ci(stim[0].im.shape[2])
    op = M.prepare_stim(stim)
    fit0 = first_call(op, ci, ELL, "nelder-mead-bnd")
    ts = 1000 + 10 * np.sin(np.arange(stim[0].im.shape[2]) / 5.0)
    end = []

    def stub(fun, x0, *a, **kw):
        return np.array(end[-1], dtype=float).reshape(1, -1), -0.5, 1, {"funcCount": 1}
    for name in ("fminsearch", "fminsearchbnd"):
        monkeypatch.setattr(F, name, stub)
    cases = [(fit0.paramsInfo, [1.0, -2.0, 1.2, 2.0, 2.0], [1.0, -2.0, 1.2, 2.0, 2.0 - np.pi]),
             (_with(fit0.paramsInfo, {4: 0.3}, {4: 2.8}), [1.0, -2.0, 1.2, 2.0, 2.0],
              [1.0, -2.0, 1.2, 2.0, 2.0]),
             (_with(fit0.paramsInfo, {3: 0.5}), [1.0, -2.0, 2.0, 0.5, 0.2],
              [1.0, -2.0, 1.0, 2.0, 0.2 + HALF_PI - np.pi]),
             (_with(fit0.paramsInfo, {3: 0.5}), [1.0, -2.0, 1.0, 0.5, 0.2],
              [1.0, -2.0, 1.0, 0.5, 0.2])]
    for info, given, want in cases:
        end.append(given)
        fit = voxel(fit0, op, ci, ts, alg="nelder-mead-bnd", paramsInfo=info)
        np.testing.assert_allclose(np.ravel(fit.params), want, rtol=0, atol=1e-15)
    end.append([1.0, -2.0, 1.0, 0.5, 0.2])
    fit = voxel(fit0, op, ci, ts, alg="nelder-mead", paramsInfo=cases[3][0])
    np.testing.assert_allclose(np.ravel(fit.params), [1.0, -2.0, 0.5, 2.0, 0.2 + HALF_PI - np.pi],
                               rtol=0, atol=1e-15)


def test_nelder_mead_ignores_the_floor():
    """pRFv2's plain nelder-mead ignores constraints (MATLAB's: its constraints-ignored message):
    a 0.3-deg circle, half a pixel of these bars, is fitted below the floor (rfWidth < 0.625),
    where levenberg-marquardt and nelder-mead-bnd stop at it."""
    stim = bars()
    ci = single_ci(stim[0].im.shape[2])
    truth = np.array([2.3, -1.4, 0.3, 1.0, 0.0])
    for alg in ("nelder-mead", "nelder-mead-bnd", "levenberg-marquardt"):
        op = M.prepare_stim(stim, double=F.fit_in_double(ftp(algorithm=alg)))
        fit0 = first_call(op, ci, ELL, alg)
        fp, ctx = make_fp(op, ci, ELL, alg)
        fit = voxel(fit0, op, ci, 1000 + 10 * model_tc(truth, fp, ctx), alg=alg)
        assert (fit.std < 0.625) == (alg == "nelder-mead"), (alg, np.ravel(fit.params))


# ----------------------------------------------------------------------------------------------
# whole pRFFit calls
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("alg", ["nelder-mead", "nelder-mead-bnd", "levenberg-marquardt"])
def test_whole_fit(alg):
    """pRFFit with rfType 'gaussian-elliptical' on a noisy synthetic voxel (single frames, a disc
    aperture): its params canonical (sigmaRatio >= 1, theta in [-pi/2, pi/2)), fit.sigmaRatio /
    fit.theta their values, r2 (and r) getModelResidual's at those parameters, polarAngle /
    eccentricity of the centre, rfType; the verbose line names sigmaRatio and theta (degrees);
    the shape roughly recovered (the noise's tolerance, not the optimizer's)."""
    stim = bars(disc=10.0, dtype=np.float32, n_pos=24)
    ci = single_ci(stim[0].im.shape[2])
    op = M.prepare_stim(stim, double=F.fit_in_double(ftp(algorithm=alg)))
    fit0 = first_call(op, ci, ELL, alg)
    fp, ctx = make_fp(op, ci, ELL, alg)
    truth = np.array([-2.0, 1.0, 1.5, 2.5, np.deg2rad(80)])
    rng = np.random.default_rng(12)
    ts = 1000 + 10 * model_tc(truth, fp, ctx) + rng.normal(0, 0.3, stim[0].im.shape[2])
    said = []
    info = {}
    fit = F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, prefit=fit0.prefit,
                   fitTypeParams=ftp(rfType=ELL, algorithm=alg, verbose=1), tSeries=ts,
                   framePeriod=1.5, junkFrames=0.0, paramsInfo=fit0.paramsInfo, disp=said.append,
                   warn=said.append, optim_info=info)
    P = np.ravel(fit.params)
    assert P[3] >= 1 and -HALF_PI <= P[4] < HALF_PI and P[2] >= 0
    assert (fit.x, fit.y, fit.std, fit.sigmaRatio, fit.theta) == tuple(P)
    assert fit.rfType == ELL and fit.polarAngle == np.arctan2(P[1], P[0])
    assert fit.eccentricity == np.hypot(P[0], P[1])
    pts = F.percent_tseries_linear(ts)
    ctx.lean = False
    res, _m, _rf, r = F.get_model_residual(fit.params, pts, fp, ctx=ctx)
    if alg == "levenberg-marquardt":
        want = 1 - np.sum((res - res.mean()) ** 2) / np.sum((pts - pts.mean()) ** 2)
        assert fit.r2 == float(want)
    else:
        assert fit.r2 == float(res) ** 2
    np.testing.assert_array_equal(fit.r, np.asarray(r).reshape(1, -1))
    assert fit.r2 > 0.95 and abs(fit.sigmaRatio - 2.5) < 0.5
    assert abs(wrap_pi(fit.theta - truth[4])) < 0.2
    line = said[-1]
    assert "sigmaRatio=" in line and "theta=" in line
    ov = M.model_by_name("pRF_elliptical").overlay_values(fit.params, fit.polarAngle)
    assert ("theta=%6.1f" % ov["theta"]) in line
    assert ("rfHalfWidth=%6.1f" % ov["rfHalfWidth"]) in line
    assert isinstance(info["startCandidate"], int) and len(info["startCandidateValues"]) == 13


@pytest.mark.parametrize("alg", ["nelder-mead", "levenberg-marquardt"])
def test_reported_numbers_belong_to_the_canonical_params(alg, monkeypatch):
    """An optimizer that returns a non-canonical form of its end (the axes swapped: rfWidth*R,
    1/R, theta + pi/2, and theta turned by 3 pi more): pRFFit reports the canonical form, and r2,
    r, the fields are computed at it -- equal (to rounding: the same ellipse) to a fit whose
    optimizer returned the canonical form itself."""
    stim = bars()
    ci = single_ci(stim[0].im.shape[2])
    op = M.prepare_stim(stim, double=F.fit_in_double(ftp(algorithm=alg)))
    fit0 = first_call(op, ci, ELL, alg)
    fp, ctx = make_fp(op, ci, ELL, alg)
    truth = np.array([1.0, 2.0, 1.1, 2.0, np.deg2rad(-40)])
    ts = 1000 + 10 * model_tc(truth, fp, ctx) + np.random.default_rng(13).normal(0, 0.2, 108)
    name = "lsqnonlin" if alg == "levenberg-marquardt" else "fminsearch"
    real = getattr(F, name)
    fits = []
    for swap in (False, True):
        def odd(*a, real=real, swap=swap, **kw):
            out = list(real(*a, **kw))
            x = np.array(out[0], dtype=float).ravel()
            x = M.model_by_name("pRF_elliptical").canonical_params(x)
            if swap:
                x = np.array([x[0], x[1], x[2] * x[3], 1 / x[3], x[4] + HALF_PI + 3 * np.pi])
            out[0] = x.reshape(1, -1)
            return tuple(out)
        monkeypatch.setattr(F, name, odd)
        fits.append(voxel(fit0, op, ci, ts, alg=alg))
    a, b = fits
    np.testing.assert_allclose(b.params, a.params, rtol=1e-12, atol=1e-12)
    assert b.sigmaRatio >= 1 and -HALF_PI <= b.theta < HALF_PI
    assert b.r2 == pytest.approx(a.r2, abs=1e-12) and np.allclose(b.r, a.r, atol=1e-12)
    ctx.lean = False
    res = F.get_model_residual(b.params, F.percent_tseries_linear(ts), fp, ctx=ctx)[0]
    want = float(res) ** 2 if alg != "levenberg-marquardt" else None
    if want is not None:
        assert b.r2 == want


def test_interrogator_figure_title():
    """dispModelFit's title for the elliptical model: rfHalfWidth the overlay's (equal-area SD)
    and the shape (sigmaRatio, theta, radialDeviation in degrees)."""
    stim = bars()
    ci = single_ci(stim[0].im.shape[2])
    op = M.prepare_stim(stim)
    fp, ctx = make_fp(op, ci, ELL, "nelder-mead")
    P = np.array([3.0, 3.0, 1.0, 4.0, np.pi / 4])
    _r, m, rf, _ = F.get_model_residual(P, None, fp, True, ctx=ctx)
    spec = F.disp_model_fit(P, fp, m, m, rf, ctx=ctx, show=False)
    title = spec.panels[0].title
    assert "rfHalfWidth: 2.0 " in title and "sigmaRatio: 4.0" in title and "theta: 45.0" in title
    assert "radialDeviation: 0.0" in title
