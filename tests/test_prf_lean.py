"""Tests of analysis/prf/lean.py (the lean objective of pRFFit's nonlinear fits) and of the
pruned stimulus frames (models.StimOperator.pruned): the lean value against getModelResidual's
for every model, algorithm, precision, single scan / concatenation (with junk frames),
betaEachScan, applyFiltering and matlab -- and for gaussian-hdr's second gamma, the
rmHrfTwoGammas canonical, a transposed and a non-separable grid, a blank run; the cases it
leaves to getModelResidual; giving up after fallbacks in a row; no floating-point warnings; the
pruned frames made only where the lean objective runs, and through arrays() / from_arrays()
(memory-mapped, as the driver's workers get them); the per-fit constants' cache and its
fingerprint (exact, also of the real session's concatInfo); pRFFit's switch and keyword; whole
fits against the existing objective.

Tolerances. In double the lean value equals getModelResidual's to rounding: <= 1e-12 (-corr
absolute; the residual vector relative to its norm). In single precision the stimulus products
are single-precision sums over the kept pixels (another blocking of the same dot products), so
the products are compared with the worst-case bound of two single-precision sums of the same terms
in different orders (``2*gamma_K*sum|terms|``, ``gamma_K = K*u/(1-K*u)``, ``u = 2^-24``, plus one
rounding of the RF to single and the subnormal spacing per term); everything after the
products is checked at 1e-12 by giving getModelResidual the lean products themselves.
"""

import itertools
import pickle
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from mrpytools.analysis.prf import fit as F
from mrpytools.analysis.prf import lean as L
from mrpytools.analysis.prf import models as M
from mrpytools.analysis.prf.hrf import get_canonical_hrf
from mrpytools.io.matfile import MatOpaque, MatStruct, MatStructArray
from mrpytools.mlab import mcolon

FTP = dict(rfType="gaussian", betaEachScan=0, algorithm="nelder-mead", defaultConstraints=1,
           prefitOnly=0, quickPrefit=1, verbose=0, yFlipStimulus=0, xFlipStimulus=0,
           timeShiftStimulus=0, timelag=1.0, tau=0.6, exponent=6.0, diffOfGamma=0,
           amplitudeRatio=0.3, timelag2=2.0, tau2=1.2, exponent2=6.0, saveStimImage=0,
           recomputeStimImage=0, applyFiltering=1, stimImageDiffTolerance=5)

RF_TYPES = ("gaussian", "gaussian-hdr", "gaussian-css", "gaussian-diffs", "gaussian-divs",
            "gaussian-DoG-CSS", "divNorm")
U32 = 2.0 ** -24


def ftp(**kw):
    d = dict(FTP)
    d.update(kw)
    return d


def quiet(_):
    pass


# ----------------------------------------------------------------------------------------------
# a synthetic retinotopy experiment with an elliptical aperture (pixels never stimulated)
# ----------------------------------------------------------------------------------------------
def bar_stim(n_runs=1, dtype=np.float64, extra=(0, 0, 0), aperture=True, blank=(), grid="ij"):
    """``blank``: the (0-based) runs whose stimulus is all zero; ``grid``: 'ij' (x along axis 0,
    y along axis 1), 'transposed' (x along axis 1: the images transposed) or 'rotated' (the
    pixels' coordinates turned by 20 degrees: x and y vary along both axes, not separable)."""
    xs = mcolon(-10, 20 / 32, 10).ravel()
    ys = mcolon(-6.5, 13 / 20, 6.5).ravel()
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    frames = []
    for c in np.linspace(9, -9, 14):
        frames.append(np.abs(X - c) <= 1.25)
    frames += [np.zeros_like(X, bool)] * 3
    for c in np.linspace(-6, 6, 11):
        frames.append(np.abs(Y - c) <= 1.0)
    frames += [np.zeros_like(X, bool)] * 3
    for c in np.linspace(-9, 9, 14):
        frames.append(np.abs(X - c) <= 1.25)
    for c in np.linspace(6, -6, 11):
        frames.append(np.abs(Y - c) <= 1.0)
    frames += [np.zeros_like(X, bool)] * 4
    im = np.stack(frames, axis=2).astype(float)
    if aperture:
        im = im * (((X / 10) ** 2 + (Y / 6.5) ** 2) <= 0.85)[:, :, None]
    if grid == "transposed":
        X, Y, im = X.T, Y.T, im.transpose(1, 0, 2)
    elif grid == "rotated":
        c, s = np.cos(np.pi / 9), np.sin(np.pi / 9)
        X, Y = c * X - s * Y, s * X + c * Y
    stim = []
    for r in range(n_runs):
        imr = np.roll(np.concatenate([im, im[:, :, :extra[r]]], axis=2), 5 * r, axis=2)
        if r in blank:
            imr = imr * 0
        n = imr.shape[2]
        t = (np.arange(n) * 1.5 + 1 / 60).reshape(1, -1)
        stim.append(MatStruct(x=X, y=Y, t=t, im=np.asfortranarray(imr, dtype=dtype)))
    return stim


def single_ci(n):
    return MatStruct(isConcat=False, n=1.0, whichScan=np.ones((1, n)),
                     whichVolume=np.arange(1, n + 1.0).reshape(1, -1),
                     runTransition=np.array([[1.0, float(n)]]), junkFrames=0.0,
                     totalJunkedFrames=0.0)


def concat_ci(lens, junk):
    """A concatenation's concatInfo: detrend and a hipass filter, a projection, junk frames."""
    ends = np.cumsum(lens)
    rt = np.column_stack([ends - np.array(lens) + 1, ends]).astype(float)
    rng = np.random.default_rng(5)
    filters = np.empty((1, len(lens)), dtype=object)
    proj = np.empty((1, len(lens)), dtype=object)
    for k, n in enumerate(lens):
        f = np.ones(n)
        f[0] = 0
        f[1:4] = [0.2, 0.5, 0.8]
        f[-3:] = [0.8, 0.5, 0.2]
        filters[0, k] = f.reshape(1, -1)
        v = rng.normal(size=n)
        proj[0, k] = MatStruct(sourceMeanVector=(v / np.linalg.norm(v)).reshape(1, -1))
    return MatStruct(n=float(len(lens)), runTransition=rt, filterType="Detrend and highpass",
                     hipassfilter=filters, projection=proj, isConcat=True,
                     junkFrames=np.asarray(junk, float).reshape(1, -1),
                     totalJunkedFrames=np.asarray(junk, float).reshape(1, -1),
                     whichScan=np.concatenate([np.full(n, k + 1.0)
                                               for k, n in enumerate(lens)])[None],
                     whichVolume=np.concatenate([np.arange(1, n + 1.0) for n in lens])[None])


def layout(name, dtype):
    """(stim, concatInfo): 'single' one run; 'concat' two runs; 'junk' two runs with junk frames
    (the stimulus as long as the run plus its junk frames); 'blank' two runs, the second's
    stimulus all zero (no pixel kept); 'transposed', 'rotated' one run on bar_stim's other
    grids."""
    if name in ("single", "transposed", "rotated"):
        stim = bar_stim(1, dtype, grid="ij" if name == "single" else name)
        return stim, single_ci(stim[0].im.shape[2])
    if name in ("concat", "blank"):
        stim = bar_stim(2, dtype, blank=(1,) if name == "blank" else ())
        return stim, concat_ci([s.im.shape[2] for s in stim], [0, 0])
    stim = bar_stim(2, dtype, extra=(2, 1))
    return stim, concat_ci([s.im.shape[2] - j for s, j in zip(stim, (2, 1))], [2, 1])


def setup(rf_type, alg, dtype, lay="single", beta=0, filtering=1, matlab=False, double=None,
          extra=None):
    """fitParams and a call context as pRFFit has them before its nonlinear fit, the operator
    the fit's evaluations use. ``extra``: more fitTypeParams (fitParams fields)."""
    stim, ci = layout(lay, dtype)
    if double is None:
        double = F.fit_in_double(ftp(algorithm=alg), matlab)
    op = M.prepare_stim(stim, double=double)
    fp = MatStruct()
    for k, v in ftp(rfType=rf_type, algorithm=alg, betaEachScan=beta,
                    applyFiltering=filtering, **(extra or {})).items():
        fp[k] = v
    fp.stim = op.stim
    fp.concatInfo = ci.copy(deep=False)
    fp.framePeriod = 1.5
    fp.optimDisplay = "off"
    fp.dispFit = 0
    F.set_fit_params(fp, disp=quiet, matlab=matlab)
    ctx = F._Ctx(matlab, quiet, quiet, None)
    ctx.double = bool(double)
    ctx.given_op = op
    ctx.literal_power = False
    ctx.lean = True
    return fp, ctx


def existing(ctx):
    return lambda prm, ts, fparams: F.get_model_residual(prm, ts, fparams, ctx=ctx)[0]


def lean_objective(fp, ctx, series):
    model = M.model_by_name(F._model_name(fp, ctx))
    return L.objective(fp, ctx.stim_operator(fp), model, str(fp.algorithm), series,
                       existing(ctx), matlab=ctx.matlab, literal_power=ctx.literal_power)


def truth(fp, rng):
    p = np.asarray(fp.initParams, float).ravel().copy()
    p[0], p[1], p[2] = rng.uniform(-5, 5), rng.uniform(-3, 3), rng.uniform(1, 3)
    name = M.model_from_params(fp.rfType, fp.paramNames, p.size)
    if name == "pRF_DoG_CSS":
        p[5], p[6] = -0.04, 0.8
    if name == "pRF_css":
        p[3] = 0.7
    if name == "pRF_gaussianhdr":
        p[3], p[4] = 1.2, 0.8
    return p


def series_for(fp, ctx, p, rng, noise=0.2):
    """A series the model fits: its time course at ``p`` plus noise (as the optimizer gets it:
    nelder-mead's scaled series)."""
    m = F._model_time_courses(p, fp, ctx, double=True)[0][0]
    ts = m / np.std(m) + rng.normal(0, noise, m.size)
    return F._nelder_mead_tseries(ts) if str(fp.algorithm) != "levenberg-marquardt" else ts + 3.0


def around(p, rng, n, spread=0.6):
    """Parameter vectors around ``p`` (the optimizer's neighbourhood) and further away."""
    out = []
    for k in range(n):
        q = p.copy()
        f = spread * (1 + 2 * (k % 3))
        q[0] += rng.normal(0, f)
        q[1] += rng.normal(0, f)
        q[2] = abs(q[2] * np.exp(rng.normal(0, 0.3)))
        for j in range(3, q.size):
            q[j] = q[j] * np.exp(rng.normal(0, 0.15)) + rng.normal(0, 0.02)
        out.append(q)
    return out


def diff(a, b, alg):
    """|lean - getModelResidual|: -corr absolute, the residual vector relative to its norm."""
    if alg == "levenberg-marquardt":
        a, b = np.asarray(a, float), np.asarray(b, float)
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))
    return abs(float(a) - float(b))


def inject(monkeypatch, obj, P):
    """getModelResidual given the lean evaluation's own stimulus products at ``P`` (in place of
    StimOperator.response's): what remains is the formula after the products."""
    drives = L.lean_drives(obj, P)
    calls = {}

    def fake(op, rf, i, n_frames=None):
        k = calls.get(i, 0)
        calls[i] = k + 1
        row = drives[i - 1][k][None, :]
        if n_frames is not None and int(n_frames) > row.shape[1]:
            row = np.concatenate([row, np.zeros((1, int(n_frames) - row.shape[1]))], axis=1)
        return row

    monkeypatch.setattr(M, "convolve_model_with_stimulus", fake)
    return calls


# ----------------------------------------------------------------------------------------------
# the lean value against getModelResidual's
# ----------------------------------------------------------------------------------------------
CASES = list(itertools.product(("nelder-mead", "levenberg-marquardt"), (np.float32, np.float64),
                               ("single", "concat", "junk"), (0, 1), (1, 0), (False, True)))


def _agree(fp, ctx, p0, series, rng, monkeypatch, worst, label, n_around=6):
    """The lean value at ``p0`` and around it against getModelResidual's: to 1e-12 where both
    compute the products in double, and against getModelResidual given the lean products to
    1e-12 in both precisions; an evaluation left to getModelResidual returns its value, bit for
    bit. Returns (the objective, lean evaluations, evaluations); ``worst`` is updated."""
    obj = lean_objective(fp, ctx, series)
    assert obj is not None, label
    alg = str(fp.algorithm)
    double = ctx.stim_operator(fp).matrix(1).dtype == np.float64
    n_lean = n_eval = 0
    for P in [p0] + around(p0, rng, n_around):
        P = P.reshape(1, -1)
        want = F.get_model_residual(P, series, fp, ctx=ctx)[0]
        got = obj.evaluate(P)
        n_eval += 1
        lab = label + (P,)
        if got is None:
            # left to getModelResidual: the objective returns its value itself
            np.testing.assert_array_equal(obj(P, series, fp), want, err_msg=str(lab))
            continue
        n_lean += 1
        if double:
            d = diff(got, want, alg)
            worst["double"] = max(worst["double"], d)
            assert d <= 1e-12, (lab, got, want)
        with monkeypatch.context() as mp:
            inject(mp, obj, P)
            want_same = F.get_model_residual(P, series, fp, ctx=ctx)[0]
        d = diff(got, want_same, alg)
        worst["formula"] = max(worst["formula"], d)
        assert d <= 1e-12, (lab, "formula", got, want_same)
    return obj, n_lean, n_eval


@pytest.mark.parametrize("rf_type", RF_TYPES)
def test_lean_value_agrees(rf_type, monkeypatch):
    """Every algorithm, precision, layout, betaEachScan, applyFiltering and matlab: the lean
    value of random parameter vectors (around a true one, and further) equals getModelResidual's
    to 1e-12 where both compute the products in double, and getModelResidual given the lean
    products equals the lean value to 1e-12 in both precisions; where lean.py has no path the
    objective is None (a resampled model), and where it leaves an evaluation to
    getModelResidual the objective returns exactly getModelResidual's value."""
    rng = np.random.default_rng(RF_TYPES.index(rf_type))
    worst = {"double": 0.0, "formula": 0.0}
    n_lean = n_eval = 0
    for alg, dtype, lay, beta, filtering, matlab in CASES:
        fp, ctx = setup(rf_type, alg, dtype, lay, beta, filtering, matlab)
        model = M.model_by_name(F._model_name(fp, ctx))
        p0 = truth(fp, rng)
        # (by default every model drops the runs' junk frames; with matlab pRF_gaussian.m drops
        # none -- its model longer than the run is resampled -- and pRF_gaussianhdr.m /
        # pRF_DoG_CSS.m allocate runTransition(2,2) frames for run 2 -- MATLAB stops)
        resampled = (lay == "junk" and model.name == "pRF_gaussian" and matlab) or (
            lay != "single" and matlab and model.n_alloc(fp, 2, None, True) is not None)
        if resampled:
            # getModelResidual resamples (or, matlab, stops): no lean path for the fit
            series = np.zeros(int(np.asarray(fp.concatInfo.runTransition)[-1, -1])) + 1.0
            assert lean_objective(fp, ctx, series) is None, (alg, lay, matlab)
            continue
        series = series_for(fp, ctx, p0, rng)
        _obj, k, n = _agree(fp, ctx, p0, series, rng, monkeypatch, worst,
                            (rf_type, alg, np.dtype(dtype).name, lay, beta, filtering, matlab))
        n_lean += k
        n_eval += n
    # the closed form is what most evaluations took
    assert n_lean >= 0.7 * n_eval, (n_lean, n_eval)
    print(f"\n{rf_type}: {n_lean}/{n_eval} lean; largest differences {worst}")


MORE = ("hdr-diffOfGamma", "rmHrfTwoGammas", "transposed", "rotated", "blank")


@pytest.mark.parametrize("case", MORE)
def test_lean_value_agrees_more_cases(case, monkeypatch):
    """As test_lean_value_agrees, both algorithms and precisions: gaussian-hdr with its second
    gamma (diffOfGamma: 8 parameters, the HRF built at each evaluation), pRF_gaussian with the
    rmHrfTwoGammas canonical (canonicalFunction / canonicalParams), a grid whose x varies along
    axis 1 (the separable RF's other orientation), a grid that is not separable (turned: the
    full RF formula on the kept pixels) and a concatenation with a blank run (no pixel kept:
    its products are 0) -- with betaEachScan that run's model is 0, which the closed form
    leaves to getModelResidual at every evaluation."""
    rng = np.random.default_rng(30 + MORE.index(case))
    worst = {"double": 0.0, "formula": 0.0}
    n_lean = n_eval = 0
    for alg, dtype, beta in itertools.product(("nelder-mead", "levenberg-marquardt"),
                                              (np.float32, np.float64), (0, 1)):
        if beta and case != "blank":
            continue
        rf_type, lay, extra = "gaussian", "single", None
        if case == "hdr-diffOfGamma":
            rf_type, extra = "gaussian-hdr", {"diffOfGamma": 1}
        elif case == "rmHrfTwoGammas":
            extra = {"canonicalFunction": "rmHrfTwoGammas",
                     "canonicalParams": np.array([[5.0, 4.8, 11.5, 7.0, 0.3]])}
        elif case == "blank":
            lay = "blank"
        else:
            lay = case
        for rf in ((rf_type, "gaussian-diffs") if case in ("transposed", "rotated", "blank")
                   else (rf_type,)):
            fp, ctx = setup(rf, alg, dtype, lay, beta, extra=extra)
            p0 = truth(fp, rng)
            series = series_for(fp, ctx, p0, rng)
            label = (case, rf, alg, np.dtype(dtype).name, beta)
            obj, k, n = _agree(fp, ctx, p0, series, rng, monkeypatch, worst, label)
            # (each case is what it says)
            if case == "hdr-diffOfGamma":
                assert obj.n_params == 8 and obj.model.hrf_fitted
            elif case == "rmHrfTwoGammas":
                c = obj.model.get_fit_params(fp, p0).canonical
                assert c.function == "rmHrfTwoGammas"
                want = get_canonical_hrf(c, obj.const.sample_rate).hrf.ravel()
                np.testing.assert_array_equal(obj.const.h, want)
            elif case == "transposed":
                assert obj.info.grid is not None and obj.info.grid[2] is False
            elif case == "rotated":
                assert obj.info.grid is None
            else:
                assert obj.info.runs[1].keep.size == 0 and obj.info.runs[0].keep.size > 0
            if case == "blank" and beta:
                assert k == 0, label                 # every evaluation left to getModelResidual
            else:
                assert k >= 0.7 * n, (label, k, n)
            n_lean += k
            n_eval += n
    print(f"\n{case}: {n_lean}/{n_eval} lean; largest differences {worst}")


@pytest.mark.parametrize("rf_type", RF_TYPES)
def test_single_precision_products_within_their_bound(rf_type):
    """A single operator: the lean products (the RF on the kept pixels rounded to single, times
    the pruned frames) and StimOperator.response's (the full frames) are two single-precision
    sums of the same terms in different orders: within 2*gamma_K*sum|terms| (+ the RF's own
    rounding to single and the subnormal spacing)."""
    rng = np.random.default_rng(10 + RF_TYPES.index(rf_type))
    for lay in ("single", "concat"):
        fp, ctx = setup(rf_type, "nelder-mead", np.float32, lay)
        op = ctx.stim_operator(fp)
        assert op.matrix(1).dtype == np.float32
        p0 = truth(fp, rng)
        obj = lean_objective(fp, ctx, series_for(fp, ctx, p0, rng))
        model = M.model_by_name(F._model_name(fp, ctx))
        for P in [p0] + around(p0, rng, 5):
            drives = L.lean_drives(obj, P)
            p = model.get_fit_params(fp, P)
            rfs = [M.make_rf_gaussian(p, fp)]
            if model.surround_std(p) is not None:
                rfs.append(M.gaussian_rf(fp.stimX, fp.stimY, p.x, p.y, model.surround_std(p)))
            for i in range(1, len(op) + 1):
                S = np.abs(op.matrix(i).astype(float))
                K = S.shape[0]
                gamma = K * U32 / (1 - K * U32)
                for k, rf in enumerate(rfs):
                    want = op.response(i, rf)[0]
                    terms = np.abs(rf.ravel(order="F")) @ S
                    bound = (2 * gamma + 2 * U32) * terms + 2 * K * 2.0 ** -149 * S.max()
                    assert np.all(np.abs(drives[i - 1][k] - want) <= bound), (rf_type, lay, i, k)


@pytest.mark.parametrize("rf_type", ["gaussian", "gaussian-diffs", "divNorm"])
def test_single_precision_products_without_pruning_are_response_s(rf_type):
    """Where no pixel is dropped (a full-field stimulus), the single-precision lean products are
    StimOperator.response's bit for bit -- the same matrix and call, one per RF, and the
    separable RF rounds to the same singles here (at a rare pixel whose double value lies next
    to a rounding boundary it may not). What follows the products still rounds differently
    (the closed-form scaleAndOffset and corr), so nelder-mead's path is not always the existing
    one: in the benchmark of 2026-12-03, 6 of 84 such ends differed (within the optimizer's
    tolerance)."""
    rng = np.random.default_rng(20)
    stim = bar_stim(1, np.float32, aperture=False)
    op = M.prepare_stim(stim)
    assert op.pruned(1)[1] is op.matrix(1)
    fp, ctx = setup(rf_type, "nelder-mead", np.float32)
    fp.stim = op.stim
    ctx.given_op = op
    p0 = truth(fp, rng)
    obj = lean_objective(fp, ctx, series_for(fp, ctx, p0, rng))
    model = M.model_by_name(F._model_name(fp, ctx))
    for P in [p0] + around(p0, rng, 5):
        drives = L.lean_drives(obj, P)
        p = model.get_fit_params(fp, P)
        rfs = [M.make_rf_gaussian(p, fp)]
        if model.surround_std(p) is not None:
            rfs.append(M.gaussian_rf(fp.stimX, fp.stimY, p.x, p.y, model.surround_std(p)))
        for k, rf in enumerate(rfs):
            np.testing.assert_array_equal(drives[0][k], op.response(1, rf)[0])


# ----------------------------------------------------------------------------------------------
# what lean.py leaves to getModelResidual
# ----------------------------------------------------------------------------------------------
def _fallback_equals_existing(obj, P, series, fp, ctx):
    assert obj.evaluate(P) is None
    got = obj(P, series, fp)
    want = F.get_model_residual(P, series, fp, ctx=ctx)[0]
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("alg", ["nelder-mead", "levenberg-marquardt"])
def test_degenerate_cases_take_get_model_residual(alg):
    """A slope that scaleAndOffset clips at 0 (a model anti-correlated with the series: the
    scaled model is constant, -corr 0/0 up to rounding), an RF so far off the stimulus that
    pinv's rank rule drops the model, non-finite parameters, a zero width: the objective returns
    getModelResidual's value, bit for bit. A model so large that pinv drops the constant: the
    same for a series that is not centred (levenberg-marquardt's, here with a mean of 3: the
    offset then lost), the closed form for a centred one (nelder-mead's scaled series: its offset
    is rounding either way) -- to 1e-12."""
    rng = np.random.default_rng(3)
    fp, ctx = setup("gaussian", alg, np.float64)
    p0 = truth(fp, rng)
    series = series_for(fp, ctx, p0, rng, noise=0.05)
    obj = lean_objective(fp, ctx, series)
    assert obj.evaluate(p0.reshape(1, -1)) is not None
    # anti-correlated: the series reversed in sign
    neg = -series if alg != "levenberg-marquardt" else 6.0 - series
    obj_neg = lean_objective(fp, ctx, neg)
    _fallback_equals_existing(obj_neg, p0.reshape(1, -1), neg, fp, ctx)
    for q in ([200.0, 0.0, 1.0], [0.0, 0.0, 0.0], [np.nan, 0.0, 2.0], [0.0, np.inf, 2.0],
              [0.0, 0.0, 1e-170]):
        _fallback_equals_existing(obj, np.asarray(q).reshape(1, -1), series, fp, ctx)
    # a huge model: frames of 1e110 (pinv's tolerance max(T,2)*eps(s_max) above sqrt(T))
    fp2, ctx2 = setup("gaussian", alg, np.float64)
    big = [st.copy(deep=False) for st in fp2.stim]
    for st in big:
        st["im"] = np.asfortranarray(st.im * 1e110)
    op = M.prepare_stim(big, double=True)
    fp2.stim = op.stim
    ctx2.given_op = op
    P = p0.reshape(1, -1)
    obj2 = lean_objective(fp2, ctx2, series)
    if alg == "levenberg-marquardt":
        _fallback_equals_existing(obj2, P, series, fp2, ctx2)
        centred = series - np.mean(series)
        obj3 = lean_objective(fp2, ctx2, centred)
        got = obj3.evaluate(P)
        assert got is not None
        assert diff(got, F.get_model_residual(P, centred, fp2, ctx=ctx2)[0], alg) <= 1e-12
    else:
        got = obj2.evaluate(P)
        assert got is not None
        assert diff(got, F.get_model_residual(P, series, fp2, ctx=ctx2)[0], alg) <= 1e-12


def test_beta_each_scan_clipped_runs():
    """betaEachScan: a run whose slope is clipped at 0 (its series anti-correlated) is computed
    in closed form (the constant offset of the unclipped regression, as scaleAndOffset keeps
    it) -- to 1e-12; every run clipped (a constant scaled model): getModelResidual."""
    rng = np.random.default_rng(4)
    for alg in ("nelder-mead", "levenberg-marquardt"):
        fp, ctx = setup("gaussian", alg, np.float64, "concat", beta=1)
        p0 = truth(fp, rng)
        series = series_for(fp, ctx, p0, rng, noise=0.05)
        n1 = int(np.asarray(fp.concatInfo.runTransition)[0, 1])
        one = series.copy()
        one[:n1] = -one[:n1] + (6.0 if alg == "levenberg-marquardt" else 0.0)
        obj = lean_objective(fp, ctx, one)
        P = p0.reshape(1, -1)
        got = obj.evaluate(P)
        assert got is not None
        assert diff(got, F.get_model_residual(P, one, fp, ctx=ctx)[0], alg) <= 1e-12
        both = -series + (6.0 if alg == "levenberg-marquardt" else 0.0)
        _fallback_equals_existing(lean_objective(fp, ctx, both), P, both, fp, ctx)


def test_corr_above_one_clipped_as_corr():
    """A series the model fits exactly: corr's |r| > 1 rounding excess is clipped as corr clips
    it -- the lean -corr is -1 or within rounding of it, as getModelResidual's."""
    fp, ctx = setup("gaussian", "nelder-mead", np.float64)
    p0 = np.array([1.0, -1.0, 2.0])
    m = F._model_time_courses(p0, fp, ctx, double=True)[0][0]
    series = F._nelder_mead_tseries(m)
    obj = lean_objective(fp, ctx, series)
    got = obj.evaluate(p0.reshape(1, -1))
    want = F.get_model_residual(p0.reshape(1, -1), series, fp, ctx=ctx)[0]
    assert got >= -1.0 and abs(got - want) <= 1e-14


def test_subnormal_products_only_where_they_cannot_matter():
    """Products under the subnormal threshold (a narrow RF, the bar a few RF widths away) carry
    rounding the two computations do not share: the lean value is used where zeroing them does
    not change the model beyond rounding (a linear model), getModelResidual where it does (css
    with an exponent of 0.05 lifts them to O(1))."""
    rng = np.random.default_rng(6)
    for rf_type, css, lean_expected in (("gaussian", None, True), ("gaussian-css", 0.05, False)):
        fp, ctx = setup(rf_type, "nelder-mead", np.float32, double=False)
        p = np.asarray(fp.initParams, float).ravel().copy()
        p[:3] = [0.3, 0.2, 0.12]
        if css is not None:
            p[3] = css
        obj = lean_objective(fp, ctx, series_for(fp, ctx, p, rng, noise=0.05))
        drives = L.lean_drives(obj, p)
        thr = obj.info.runs[0].thr
        assert np.any((np.abs(drives[0]) < thr) & (drives[0] != 0))      # (the case exists)
        got = obj.evaluate(p.reshape(1, -1))
        assert (got is not None) == lean_expected, rf_type


def test_gives_up_after_fallbacks_in_a_row(monkeypatch):
    """GIVE_UP_AFTER evaluations in a row left to getModelResidual: the rest of the fit calls it
    directly, without the lean evaluation first. A lean value in between starts the count again.
    Whole fits where every evaluation falls back (betaEachScan, run 2's stimulus blank: its
    model 0, which the closed form refuses) are bit for bit the existing objective's, and
    optim_info['lean'] says so: no lean evaluation, every one a fallback, given up after
    GIVE_UP_AFTER -- and only GIVE_UP_AFTER lean evaluations were tried (a fit with fewer
    evaluations, here levenberg-marquardt's, tried each and never gave up)."""
    K = L.GIVE_UP_AFTER
    rng = np.random.default_rng(15)
    fp, ctx = setup("gaussian", "nelder-mead", np.float32)
    p0 = truth(fp, rng)
    series = series_for(fp, ctx, p0, rng)
    obj = lean_objective(fp, ctx, series)
    P = p0.reshape(1, -1)
    script = iter([None] * (K - 1) + [-0.5] + [None] * K)
    tried = []
    obj.evaluate = lambda prm: tried.append(1) or next(script)
    want = F.get_model_residual(P, series, fp, ctx=ctx)[0]
    vals = [obj(P, series, fp) for _ in range(2 * K + 5)]
    assert vals[K - 1] == -0.5 and all(v == want for j, v in enumerate(vals) if j != K - 1)
    assert obj.gave_up == 2 * K and len(tried) == 2 * K
    assert obj.n_lean == 1 and obj.n_fallback == 2 * K + 4
    # whole fits: every evaluation falls back
    counted = []
    real_evaluate = L._Objective.evaluate
    monkeypatch.setattr(L._Objective, "evaluate",
                        lambda self, prm: counted.append(1) or real_evaluate(self, prm))
    for alg, dtype in (("nelder-mead", np.float32), ("levenberg-marquardt", np.float32)):
        stim, ci = layout("blank", dtype)
        op = M.prepare_stim(stim, double=F.fit_in_double(ftp(algorithm=alg)))
        params = ftp(algorithm=alg, betaEachScan=1)
        fit0 = F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci, concatInfoIsOwn=True,
                        fitTypeParams=params, returnPrefit=True, framePeriod=1.5,
                        junkFrames=0.0, disp=quiet, warn=quiet)
        fpb, ctxb = setup("gaussian", alg, dtype, "blank", beta=1)
        m = F._model_time_courses(np.array([2.0, -1.0, 1.5]), fpb, ctxb, double=True)[0][0]
        ts = m / m.std() + rng.normal(0, 0.3, m.size)
        fits, infos, tried = [], [], []
        for lean in (True, False):
            info = {}
            counted.clear()
            fits.append(F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, prefit=fit0.prefit,
                                 fitTypeParams=params, tSeries=ts, framePeriod=1.5,
                                 junkFrames=0.0, paramsInfo=fit0.paramsInfo, disp=quiet,
                                 warn=quiet, optim_info=info, lean=lean))
            infos.append(info)
            tried.append(len(counted))
        np.testing.assert_array_equal(fits[0].params, fits[1].params)
        assert fits[0].r2 == fits[1].r2
        np.testing.assert_array_equal(fits[0].r, fits[1].r)
        n = infos[0]["output"]["funcCount"]
        assert n == infos[1]["output"]["funcCount"]
        assert infos[0]["lean"] == {"evaluations": 0, "fallbacks": n,
                                    "gaveUpAfter": K if n >= K else None}, (alg, infos[0])
        assert tried == [min(n, K), 0], alg
        if alg == "nelder-mead":
            assert n > K                         # (this fit gave up: the switch is tested)


def _no_warnings(fn, *a):
    """``fn(*a)`` with every warning an error and numpy's floating-point warnings on."""
    with warnings.catch_warnings(), np.errstate(over="warn", invalid="warn", divide="warn"):
        warnings.simplefilter("error")
        return fn(*a)


def _warns(fn, *a):
    with warnings.catch_warnings(record=True) as w, \
            np.errstate(over="warn", invalid="warn", divide="warn"):
        warnings.simplefilter("always")
        fn(*a)
    return [x for x in w if issubclass(x.category, RuntimeWarning)]


def _not_finite_before_the_matrices(obj, P):
    """Whether the model's nonlinearity gives Inf or NaN at ``P`` (run 1), which the matrix
    products then multiply by zeros -- an invalid operation (a BLAS may or may not report it)."""
    with np.errstate(all="ignore"):
        Pv = np.asarray(P, dtype=float).ravel()
        p = obj.params(Pv)
        dr = obj.drives(Pv, p)[0]
        r = obj.const.runs[0]
        dr = np.concatenate([dr, np.zeros((dr.shape[0], r.n_eff - dr.shape[1]))], axis=1)
        if obj.model.hrf_first:
            dr = dr @ r.mats[0]
        v = obj.model.combine(obj.fp, [dr[k:k + 1] for k in range(dr.shape[0])], p, obj.matlab,
                              obj.literal_power)[0]
    return not np.all(np.isfinite(v))


def test_no_floating_point_warnings():
    """The lean evaluation's floating-point exceptions are quiet, as those of the existing
    functions doing the same (gaussian_rf, convolveModelResponseWithHRF): a very narrow RF (its
    separable factors' division overflows), an RF far off the stimulus (their squares overflow),
    a css or DoG exponent whose power overflows (Inf times the matrices' zeros: invalid) -- no
    RuntimeWarning, with warnings as errors (the cases exist: the factors' arithmetic warns
    without evaluate's quieting; the powers are not finite); the values are the existing ones
    (getModelResidual's, as the model is 0 or not finite)."""
    rng = np.random.default_rng(16)
    cases = (("gaussian", "nelder-mead", {2: 1e-160}), ("gaussian", "levenberg-marquardt",
                                                        {2: 1e-160}),
             ("gaussian", "nelder-mead", {0: 1e200}), ("gaussian-css", "nelder-mead",
                                                       {2: 4.0, 3: 400.0}),
             ("gaussian-DoG-CSS", "nelder-mead", {2: 4.0, 6: 400.0}))
    for rf_type, alg, change in cases:
        fp, ctx = setup(rf_type, alg, np.float32)
        p0 = truth(fp, rng)
        series = series_for(fp, ctx, p0, rng)
        obj = lean_objective(fp, ctx, series)
        P = p0.copy()
        for k, v in change.items():
            P[k] = v
        P = P.reshape(1, -1)
        label = (rf_type, alg, change)
        # (the cases exist)
        if rf_type == "gaussian":
            assert _warns(obj.model_time_course, P), label
        else:
            assert _not_finite_before_the_matrices(obj, P), label
        assert _no_warnings(obj.evaluate, P) is None, label
        _no_warnings(L.lean_drives, obj, P)
        np.testing.assert_array_equal(obj(P, series, fp),
                                      F.get_model_residual(P, series, fp, ctx=ctx)[0])


# ----------------------------------------------------------------------------------------------
# the pruned frames
# ----------------------------------------------------------------------------------------------
def test_pruned_frames():
    """StimOperator.pruned: the pixels exactly 0 in every frame dropped (a NaN pixel kept), the
    rest in MATLAB's pixel order, a copy (Fortran-ordered for single frames: each frame's sum a
    dot product, as StimOperator.response's; C-ordered for double); the full matrix itself when
    no pixel is dropped; in the operator's precision; not made by prepare_stim -- at the first
    call, then kept on the operator."""
    stim = bar_stim(1, np.float32)
    im = stim[0].im.copy(order="F")
    im[0, 0, 5] = np.nan                         # (a corner outside the aperture: NaN kept)
    stim[0]["im"] = im
    op = M.prepare_stim(stim)
    assert op._pruned == [None]                  # (not made by prepare_stim)
    keep, mat = op.pruned(1)
    assert op.pruned(1)[1] is mat                # (kept)
    full = op.matrix(1)
    want = np.flatnonzero(np.any(full != 0, axis=1))
    np.testing.assert_array_equal(keep, want)
    assert 0 in keep and keep.size < full.shape[0]
    assert mat.flags.f_contiguous and mat.dtype == np.float32
    np.testing.assert_array_equal(mat, full[keep])
    assert np.all(full[np.setdiff1d(np.arange(full.shape[0]), keep)] == 0)
    od = M.prepare_stim(stim, double=True)
    assert od.pruned(1)[1].dtype == np.float64 and od.pruned(1)[1].flags.c_contiguous
    # nothing to drop: the full matrix itself, no copy
    nop = M.prepare_stim(bar_stim(1, np.float32, aperture=False))
    k2, m2 = nop.pruned(1)
    assert m2 is nop.matrix(1) and k2.size == m2.shape[0]


def test_pruned_frames_made_only_for_the_lean_objective():
    """The pruned frames (memory: the kept part of the stimulus, per operator) are made only
    where the lean objective runs: not for the prefit (returnPrefit, prefitOnly), not with
    lean=False, not by arrays() (the driver's GUI process writes them for its workers without
    keeping them); a nonlinear fit with the lean objective makes them on the operator it was
    given, once (the next voxel's fit uses them)."""
    stim = bar_stim(2, np.float32)
    ci = concat_ci([s.im.shape[2] for s in stim], [0, 0])
    for alg in ("nelder-mead", "levenberg-marquardt"):
        op = M.prepare_stim(stim, double=F.fit_in_double(ftp(algorithm=alg)))
        fit0 = F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci, concatInfoIsOwn=True,
                        fitTypeParams=ftp(algorithm=alg), returnPrefit=True, framePeriod=1.5,
                        junkFrames=0.0, disp=quiet, warn=quiet)
        fp, ctx = setup("gaussian", alg, np.float32, "concat")
        ts = F._model_time_courses(np.array([2.0, -1.0, 1.5]), fp, ctx, double=True)[0][0]
        ts = ts / ts.std() + np.random.default_rng(1).normal(0, 0.3, ts.size)

        def voxel(**kw):
            info = {}
            F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, prefit=fit0.prefit,
                     tSeries=ts, framePeriod=1.5, junkFrames=0.0, paramsInfo=fit0.paramsInfo,
                     disp=quiet, warn=quiet, optim_info=info, **kw)
            return info

        voxel(fitTypeParams=ftp(algorithm=alg, prefitOnly=1))
        voxel(fitTypeParams=ftp(algorithm=alg), lean=False)
        d = op.arrays()
        assert {"keep1", "keep2", "pmat1", "pmat2"} <= set(d)
        assert op._pruned == [None, None] and "operator" not in op._lean, alg
        del d
        info = voxel(fitTypeParams=ftp(algorithm=alg), lean=True)
        assert info["lean"]["evaluations"] > 0
        made = [op._pruned[i][1] for i in (0, 1)]
        assert all(m is not None for m in made)
        voxel(fitTypeParams=ftp(algorithm=alg), lean=True)
        assert all(op._pruned[i][1] is made[i] for i in (0, 1))      # (once per operator)
        assert op.arrays()["pmat1"] is made[0]                       # (arrays: the kept ones)


@pytest.mark.parametrize("double", [False, True])
def test_pruned_frames_through_files(tmp_path, double):
    """arrays() / from_arrays() as the driver's workers get the operator: 'keep{i}' and
    'pmat{i}' saved with np.save and memory-mapped back without a copy (arrays() makes them
    without keeping them on the operator); a fit with the mapped operator equals the fit with
    the original, bit for bit; a dict without them (``arrays(pruned=False)``, or made before
    the pruned frames existed) gives an operator that makes them at the first use."""
    stim = bar_stim(2, np.float32)
    op = M.prepare_stim(stim, double=double)
    d = op.arrays()
    assert {"keep1", "keep2", "pmat1", "pmat2"} <= set(d)
    assert op._pruned == [None, None]
    lean_off = op.arrays(pruned=False)
    assert not any(k.startswith(("keep", "pmat")) for k in lean_off)
    assert set(d) - set(lean_off) == {"keep1", "keep2", "pmat1", "pmat2"}
    maps = {}
    for k, a in d.items():
        np.save(str(tmp_path / f"{k}.npy"), a)
        maps[k] = np.load(str(tmp_path / f"{k}.npy"), mmap_mode="r")
    back = M.StimOperator.from_arrays(maps)
    for i in (1, 2):
        keep, mat = back.pruned(i)
        assert np.may_share_memory(mat, maps[f"pmat{i}"])        # mapped, not copied
        np.testing.assert_array_equal(mat, op.pruned(i)[1])
        np.testing.assert_array_equal(keep, op.pruned(i)[0])
    old = M.StimOperator.from_arrays({k: v for k, v in maps.items()
                                      if not k.startswith(("keep", "pmat"))})
    assert old._pruned == [None, None]
    np.testing.assert_array_equal(old.pruned(1)[1], op.pruned(1)[1])
    # 'keep{i}' without 'pmat{i}': the pruned frames made from the kept pixels given
    part = M.StimOperator.from_arrays({k: v for k, v in maps.items() if not k.startswith("pmat")})
    np.testing.assert_array_equal(part.pruned(2)[1], op.pruned(2)[1])
    ci = concat_ci([s.im.shape[2] for s in stim], [0, 0])
    alg = "levenberg-marquardt" if double else "nelder-mead"
    fits = []
    for o in (op, back):
        fit0 = F.pRFFit(None, 1, None, None, None, stim=o, concatInfo=ci, concatInfoIsOwn=True,
                        fitTypeParams=ftp(algorithm=alg), returnPrefit=True, framePeriod=1.5,
                        junkFrames=0.0, disp=quiet, warn=quiet)
        rng = np.random.default_rng(2)
        fp, ctx = setup("gaussian", alg, np.float32, "concat", double=double)
        ts = F._model_time_courses(np.array([2.0, -1.0, 1.5]), fp, ctx, double=True)[0][0]
        ts = ts / ts.std() + rng.normal(0, 0.3, ts.size)
        info = {}
        fits.append(F.pRFFit(None, 1, 10, 20, 3, stim=o, concatInfo=ci, prefit=fit0.prefit,
                             fitTypeParams=ftp(algorithm=alg), tSeries=ts, framePeriod=1.5,
                             junkFrames=0.0, paramsInfo=fit0.paramsInfo, disp=quiet, warn=quiet,
                             optim_info=info))
        assert info["lean"]["evaluations"] > 0
    np.testing.assert_array_equal(fits[0].params, fits[1].params)
    assert fits[0].r2 == fits[1].r2


# ----------------------------------------------------------------------------------------------
# the per-fit constants
# ----------------------------------------------------------------------------------------------
def test_fit_constants_cached_by_fingerprint():
    """The constants of a fit are kept on the operator and found again by the next voxel's call;
    every input they depend on makes another entry -- found again by the next call with it, and
    that fit's own (an objective, whose lean value agrees with getModelResidual's): the hipass
    filter's bytes, the junk frames (a concatenation of the same stimulus with other junk
    frames: its runs one volume longer, their filters and its series with them),
    applyFiltering, an HRF field, betaEachScan, and through the cache too the algorithm, matlab
    and the power; at most CACHE_ENTRIES are kept; pickling the operator leaves them out."""
    rng = np.random.default_rng(8)
    fp, ctx = setup("gaussian-css", "nelder-mead", np.float32, "junk")
    op = ctx.stim_operator(fp)
    model = M.model_by_name("pRF_css")
    series = series_for(fp, ctx, truth(fp, rng), rng)
    a = lean_objective(fp, ctx, series)
    b = lean_objective(fp, ctx, series)
    assert a.const is b.const and len(op._lean["fits"]) == 1
    made = [a.const]

    def changed(**kw):
        fp2 = fp.copy(deep=False)
        fp2.concatInfo = fp.concatInfo.copy(deep=False)
        for k, v in kw.items():
            if k == "hipass":
                h = fp2.concatInfo.hipassfilter.copy()
                h[0, 1] = h[0, 1].copy()
                h[0, 1][0, 7] *= 0.5
                fp2.concatInfo.hipassfilter = h
            elif k == "junk":
                # junk frames (1, 0) where they were (2, 1): the model's lengths still the runs'
                fp2.concatInfo = concat_ci([s.im.shape[2] - j for s, j in zip(op.stim, (1, 0))],
                                           [1, 0])
            else:
                fp2[k] = v
        return fp2

    def check(fp2, label, matlab=False, literal=False):
        alg = str(fp2.algorithm)
        ctx2 = F._Ctx(matlab, quiet, quiet, None)
        ctx2.given_op = op
        ctx2.literal_power = literal
        p_true = truth(fp2, rng)
        s2 = series_for(fp2, ctx2, p_true, rng)

        def make():
            return L.objective(fp2, op, model, alg, s2, existing(ctx2), matlab=matlab,
                               literal_power=literal)

        obj = make()
        assert obj is not None, label
        assert all(obj.const is not c for c in made), label          # another entry
        assert make().const is obj.const, label                      # found again
        made.append(obj.const)
        # the new constants are this fit's: the lean value agrees with getModelResidual's
        P = p_true.reshape(1, -1)
        got = obj.evaluate(P)
        assert got is not None, label
        assert diff(got, F.get_model_residual(P, s2, fp2, ctx=ctx2)[0], alg) < 1e-5, label
        assert len(op._lean["fits"]) <= L.CACHE_ENTRIES

    for kw in ({"hipass": 1}, {"junk": 1}, {"applyFiltering": 0}, {"tau": 0.7},
               {"betaEachScan": 1}, {"algorithm": "levenberg-marquardt"}):
        check(changed(**kw), kw)
    check(changed(), "matlab", matlab=True)
    check(changed(), "power", literal=True)
    assert len(op._lean["fits"]) == L.CACHE_ENTRIES
    back = pickle.loads(pickle.dumps(op))
    assert back._lean == {} and back.pruned(1)[0].size == op.pruned(1)[0].size


class _Sub(np.ndarray):
    pass


def test_fingerprint_is_exact():
    """lean._key takes every value exactly: struct arrays, cells and structs element by element
    (two struct arrays that differ in one element -- their repr is the same -- and two cells
    holding arrays that differ in their middle -- which a repr leaves out -- give two keys),
    arrays and numpy scalars by type and bytes; a value of another type has no fingerprint, and
    the fit then has no lean path: pRFFit runs the existing objective (the fit lean=False
    gives)."""
    a = MatStructArray([MatStruct(v=np.arange(3.0), s="a"), MatStruct(v=np.arange(3.0), s="a")])
    b = MatStructArray([MatStruct(v=np.arange(3.0), s="a"),
                        MatStruct(v=np.array([0.0, 1.0, 5.0]), s="a")])
    assert repr(a) == repr(b) and L._key(a) != L._key(b)
    assert L._key(a) == L._key(a.copy())
    big = np.arange(5000.0)
    big2 = big.copy()
    big2[2500] = -1.0
    c1 = np.empty((1, 2), dtype=object)
    c1[0, 0], c1[0, 1] = big, "x"
    c2 = c1.copy()
    c2[0, 0] = big2
    assert repr(big) == repr(big2) and L._key(c1) != L._key(c2)
    assert len({L._key(x) for x in (0.5, np.float32(0.5), np.float64(0.5),
                                    np.array([0.5]), np.array([0.5], np.float32))}) == 5
    assert L._key(np.eye(2).view(_Sub)) != L._key(np.eye(2))       # (a subclass by its name)
    for odd in (MatOpaque("function_handle"), {1, 2}, object(),
                np.ma.MaskedArray([1.0, 2.0], mask=[0, 1])):
        with pytest.raises(L._NoFingerprint):
            L._key(odd)
    # a concatInfo holding a value of another type: no lean path
    rng = np.random.default_rng(17)
    fp, ctx = setup("gaussian", "nelder-mead", np.float32)
    series = series_for(fp, ctx, truth(fp, rng), rng)
    assert lean_objective(fp, ctx, series) is not None
    fp.concatInfo.handle = MatOpaque("function_handle")
    assert L._fingerprint(fp, M.model_by_name("pRF_gaussian"), "nelder-mead", False, False,
                          ctx.stim_operator(fp), 3) is None
    assert lean_objective(fp, ctx, series) is None
    stim = bar_stim(1, np.float32)
    ci = single_ci(stim[0].im.shape[2])
    op = M.prepare_stim(stim)
    fit0 = F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci, concatInfoIsOwn=True,
                    fitTypeParams=ftp(), returnPrefit=True, framePeriod=1.5, junkFrames=0.0,
                    disp=quiet, warn=quiet)
    ci.handle = MatOpaque("function_handle")
    ts = 100 + series / series.std() + rng.normal(0, 0.3, series.size)
    fits, infos = [], []
    for lean in (True, False):
        info = {}
        fits.append(_fit(fit0, op, ci, ts, "gaussian", "nelder-mead", lean=lean, info=info))
        infos.append(info)
    assert infos[0]["lean"] is None and infos[1]["lean"] is None
    np.testing.assert_array_equal(fits[0].params, fits[1].params)
    assert fits[0].r2 == fits[1].r2


def test_real_concat_info_keeps_the_lean_path(prf_session_dir):
    """On the real retinotopy session (read only), the Concatenation group's concatInfo as
    pRFFit gets it (driver.first_fit_concat_info: the scan's own, marked isConcat; then each
    voxel's call's shallow copy) -- its nifti headers a struct array, which the fingerprint
    took by its repr until 2026-12-03, its filenames and hipass filters cells -- has an exact
    fingerprint: no value of an unknown type, so its fits keep the lean path. A copy gives the
    same key, one header's field changed another."""
    from mrpytools.analysis.prf.driver import first_fit_concat_info
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.core.view import new_view, view_get
    open_session(prf_session_dir)
    try:
        v = new_view()
        g = view_get(v, "groupNum", "Concatenation")
        assert g is not None
        ci = first_fit_concat_info(v, 1, g)
    finally:
        close_session()
    assert isinstance(ci.get("nifti"), MatStructArray) and np.ravel(ci.n)[0] > 1
    assert ci.hipassfilter.dtype == object and ci.isConcat is True

    def key(c):
        fp = MatStruct(**ftp())
        fp.concatInfo = c.copy(deep=False)       # (each voxel's call: a shallow copy)
        fp.concatInfo.isConcat = True
        fp.stimT = np.arange(10.0)
        return L._fingerprint(fp, M.model_by_name("pRF_gaussian"), "nelder-mead", False,
                              False, SimpleNamespace(double=False), 3)

    k = key(ci)
    assert k is not None
    L._key(ci)                                   # (raises _NoFingerprint on an unknown type)
    ci2 = ci.copy(deep=True)
    assert key(ci2) == k
    ci2.nifti[3]["descrip"] = "another header"
    assert key(ci2) != k


# ----------------------------------------------------------------------------------------------
# pRFFit: the switch, the keyword, whole fits
# ----------------------------------------------------------------------------------------------
def _fit(fit0, op, ci, ts, rf_type, alg, lean=None, info=None):
    return F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, prefit=fit0.prefit,
                    fitTypeParams=ftp(rfType=rf_type, algorithm=alg), tSeries=ts,
                    framePeriod=1.5, junkFrames=0.0, paramsInfo=fit0.paramsInfo, disp=quiet,
                    warn=quiet, optim_info=info, lean=lean)


def test_switch_keyword_and_reported_numbers(monkeypatch):
    """LEAN_OBJECTIVE / pRFFit's ``lean``: optim_info['lean'] counts the lean evaluations (None
    without them); lean=False is the existing objective; whatever the objective, the numbers a
    fit reports are getModelResidual's at its parameters."""
    stim = bar_stim(1, np.float32)
    ci = single_ci(stim[0].im.shape[2])
    op = M.prepare_stim(stim)
    fit0 = F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci, concatInfoIsOwn=True,
                    fitTypeParams=ftp(), returnPrefit=True, framePeriod=1.5, junkFrames=0.0,
                    disp=quiet, warn=quiet)
    fp, ctx = setup("gaussian", "nelder-mead", np.float32)
    rng = np.random.default_rng(9)
    ts = F._model_time_courses(np.array([2.0, -1.0, 1.5]), fp, ctx, double=True)[0][0]
    ts = 100 + ts / ts.std() + rng.normal(0, 0.3, ts.size)       # (a baseline: percent signal)
    info = {}
    fit = _fit(fit0, op, ci, ts, "gaussian", "nelder-mead", info=info)
    assert F.LEAN_OBJECTIVE and info["lean"]["evaluations"] > 0
    assert info["lean"]["evaluations"] + info["lean"]["fallbacks"] == info["output"]["funcCount"]
    # (pRFFit converts a single scan's series to percent signal change; its r2 is -corr's square
    # with that series, getModelResidual's)
    tsp = F.percent_tseries_linear(ts)
    res, _m, _rf, r = F.get_model_residual(fit.params, tsp, fp, ctx=ctx)
    assert fit.r2 == float(res) ** 2
    np.testing.assert_array_equal(fit.r, np.asarray(r).reshape(1, -1))
    info = {}
    _fit(fit0, op, ci, ts, "gaussian", "nelder-mead", lean=False, info=info)
    assert info["lean"] is None
    monkeypatch.setattr(F, "LEAN_OBJECTIVE", False)
    info = {}
    _fit(fit0, op, ci, ts, "gaussian", "nelder-mead", info=info)
    assert info["lean"] is None
    info = {}
    _fit(fit0, op, ci, ts, "gaussian", "nelder-mead", lean=True, info=info)
    assert info["lean"]["evaluations"] > 0
    # the interrogator's live figure (dispFit with a view) keeps getModelResidual
    ctx.has_view = True
    fpd = fp.copy(deep=False)
    fpd.dispFit = 1
    assert F._lean_objective(existing(ctx), fpd, ctx, "nelder-mead", ts) is None


def _nm_objective(fp, ctx, series):
    return lambda P: F.get_model_residual(np.ravel(P), series, fp, ctx=ctx)[0]


KAPPA = 3.0
TOLFUN = 1e-4


def _hessian(f, p):
    """The objective's Hessian at ``p`` by central differences (tests/test_prf_fit_reference.py's,
    its negative curvature clipped)."""
    p = np.ravel(np.asarray(p, dtype=float))
    n = p.size
    h = 1e-3 * np.maximum(1.0, np.abs(p))
    H = np.zeros((n, n))
    f0 = f(p)
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h[i]
        H[i, i] = (f(p + ei) - 2 * f0 + f(p - ei)) / h[i] ** 2
        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = h[j]
            H[i, j] = H[j, i] = (f(p + ei + ej) - f(p + ei - ej) - f(p - ei + ej)
                                 + f(p - ei - ej)) / (4 * h[i] * h[j])
    H = np.where(np.isfinite(H), H, 0.0)
    w, V = np.linalg.eigh(0.5 * (H + H.T))
    return (V * np.clip(w, 0, None)) @ V.T


def _same_minimum(f, a, b, label):
    """Two ends of a fit where the objective's minimum is decided within the optimizer's
    tolerance (tests/test_prf_fit_reference.py's criterion, TolFun = 1e-4): the objective values
    within KAPPA*TolFun, and the ends within the ellipse 1/2 dp'H dp <= 4*KAPPA*TolFun of the
    Hessian at one end (flat directions allow any difference) or, where that quadratic model
    misleads (a curved valley), in one basin -- the objective along the segment between them
    within KAPPA*TolFun of the better end."""
    a, b = np.ravel(a), np.ravel(b)
    fa, fb = f(a), f(b)
    assert abs(fa - fb) <= KAPPA * TOLFUN, (label, fa, fb)
    d = a - b
    if 0.5 * d @ _hessian(f, b) @ d <= 4 * KAPPA * TOLFUN:
        return
    seg = [f(a + t * (b - a)) for t in np.linspace(0, 1, 9)]
    assert max(seg) - min(fa, fb) <= KAPPA * TOLFUN, (label, seg)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_whole_fits_against_the_existing_objective(dtype):
    """Whole fits of synthetic voxels with the lean objective and with the existing one, from the
    same prefit start: in double the nelder-mead(-bnd) ends are equal in most voxels; in single
    (the products in another order) they may part at a near tie. Ends that differ lie where the
    objective's minimum is decided within the optimizer's tolerance (:func:`_same_minimum`, on
    -corr with the products in double -- levenberg-marquardt's ends too, as the reference test
    compares them); a fit stopped by fminsearch's evaluation limit (exitflag 0) is no minimum:
    both ends no worse than the common start. (Where the series hardly determines some
    parameters -- divNorm's activation and divisive constants, a surround of little weight --
    fminsearch's stopping rule, the simplex' spread, does not fix the end to TolFun and a
    rounding-level change of the objective moves it along the flat directions: such models are
    compared evaluation by evaluation, test_lean_value_agrees.)"""
    same = n_nm = n_diff = 0
    for rf_type in ("gaussian", "gaussian-css", "gaussian-hdr"):
        for alg in ("nelder-mead", "nelder-mead-bnd", "levenberg-marquardt"):
            stim = bar_stim(1, dtype)
            ci = single_ci(stim[0].im.shape[2])
            op = M.prepare_stim(stim, double=F.fit_in_double(ftp(algorithm=alg)))
            fit0 = F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci,
                            concatInfoIsOwn=True, fitTypeParams=ftp(rfType=rf_type, algorithm=alg),
                            returnPrefit=True, framePeriod=1.5, junkFrames=0.0, disp=quiet,
                            warn=quiet)
            fp, ctx = setup(rf_type, alg, dtype)
            fpn, ctxn = setup(rf_type, "nelder-mead", np.float64, double=True)
            rng = np.random.default_rng(12)
            for v in range(3):
                p = truth(fp, rng)
                m = F._model_time_courses(p, fp, ctx, double=True)[0][0]
                ts = 100 + m / m.std() + rng.normal(0, (0.2, 0.4, 0.8)[v], m.size)
                info_l, info_e = {}, {}
                fl = _fit(fit0, op, ci, ts, rf_type, alg, lean=True, info=info_l)
                fe = _fit(fit0, op, ci, ts, rf_type, alg, lean=False, info=info_e)
                label = (rf_type, alg, np.dtype(dtype).name, v)
                nm = alg != "levenberg-marquardt"
                n_nm += nm
                if np.array_equal(fl.params, fe.params):
                    same += nm
                    continue
                n_diff += 1
                # (the series as pRFFit fits it: percent signal change; nelder-mead's scaling)
                f = _nm_objective(fpn, ctxn, F._nelder_mead_tseries(F.percent_tseries_linear(ts)))
                if min(info_l["exitflag"], info_e["exitflag"]) <= 0:
                    _mx, best, _r = F.best_prefit(fit0.prefit.modelResponse,
                                                  F.percent_tseries_linear(ts))
                    start = np.asarray(fit0.paramsInfo.initParams, float).ravel().copy()
                    start[:3] = [np.ravel(fit0.prefit[q])[best - 1]
                                 for q in ("x", "y", "rfHalfWidth")]
                    for end in (fl.params, fe.params):
                        assert f(end) <= f(start) + KAPPA * TOLFUN, label
                    continue
                _same_minimum(f, fl.params, fe.params, label)
    if dtype == np.float64:
        assert same >= n_nm // 2, (same, n_nm)          # most nelder-mead ends equal
    print(f"\n{np.dtype(dtype).name}: {same} of {n_nm} nelder-mead(-bnd) ends equal; "
          f"{n_diff} fits (of {3 * n_nm // 2}) with another end")
