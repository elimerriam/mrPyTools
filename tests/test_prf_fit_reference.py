"""Compare mrpytools' port of pRFv2's fitting core (analysis/prf/fit.py, models.py, hrf.py,
optim.py) with MATLAB: validation/prffit_check.m (suite 'prffit' of tests/_reference.py; the
tests skip while validation/reference_prffit.mat is missing or the suite is not registered).

Part A (synthetic, MATLAB's inputs in the reference): the HRFs, each model file's setParams /
getFitParams / getModelResponse, scaleAndOffset, applyConcatFiltering, getModelResidual end to
end, fminsearchbnd, lsqnonlin (which algorithm MATLAB ran, and its result), resample, corr,
median. Part B (the user's retinotopy session, read only; MATLAB's raw voxel time series are in
the reference, the stimulus is read from the stimfiles and checked against MATLAB's checksums):
the first call's prefit, then per voxel the normalised series, the prefit's correlations and
choice, the fits, the model response for fixed parameters, the objective at the prefit's start;
the seven rfTypes; models/pRF_DoG_CSS.m called directly on Raw scan 1's stimulus (MATLAB's
pRFFit never runs it: its 'gaussian-DoG-CSS' fits divNorm; the port's default runs it);
gaussian-hdr on the concatenation (MATLAB stops); the probe against the original pRFFit.

Tolerances, from where the two computations differ:

* double arithmetic in another order (conv, FFT, BLAS, libm's exp and pow): 1e-12 relative;
* the stimulus products: single precision in both (stim.im is single), summed in another
  order: model time courses to 1e-4 of their scale (the bound of a single sum of up to 20736
  terms is n*eps32 ~ 1.2e-3 of the terms' sum in any order; lambda*sqrt(n)*eps32 ~ 1e-4 for
  lambda ~ 12 by Higham & Mary's probabilistic bound), prefit correlations to the same 1e-4
  (the model's relative accuracy carried to the correlation: |dr| <= 2 |dm| |s| / |m|, of the
  order of the model's relative error) (so the port's correlation at MATLAB's chosen grid
  point is within 2e-4 of the port's maximum; measured: the sandbox's OpenBLAS within 2.6e-6 of
  MATLAB, the Mac's numpy 2.5 within 4e-5 -- one of 196 grid points of a divNorm voxel, where
  2e-5 had been set from the sandbox alone), the objective and the per-run correlations at
  MATLAB's parameters to 1e-5;
  the prefit's NaN rows (a model response that is exactly 0: 0/0) may differ only where every
  product of the row is a subnormal single (below 2^-126): a BLAS that flushes subnormals to
  zero (Apple's Accelerate may) makes those rows 0 -- the test counts such rows on the grid
  and allows exactly them to differ;
* fminsearch on such an objective parts from MATLAB's path at near ties, so a fit is compared
  where it converges: with TolFun = TolX = 1e-4, both ends lie where the objective is within
  about TolFun of its minimum -- the objective values within KAPPA*TolFun of each other, the
  parameter difference within the ellipse 1/2 dp'H dp <= 4*KAPPA*TolFun of the objective's
  Hessian at MATLAB's end (central differences, the model in double; flat directions allow any
  difference), or, where that quadratic model misleads (divNorm's eight parameters: a
  finite-difference eigenvalue of 3.7e5 the objective along dp does not show), the two ends in
  one basin -- the objective along the segment between them within KAPPA*TolFun of the better
  end --; r2 within 2*KAPPA*TolFun. A fit that fminsearch stopped by its evaluation limit
  (exitflag 0 on either side: 200 evaluations per parameter, which divNorm's eight parameters
  can exhaust) is no minimum, its end decided by the path: then each end must have improved on
  the common start, nothing more (_budget_stop). 'nelder-mead' is unconstrained and leaves the screen
  on some voxels (the ends are then compared by r2 only, see _check_nm_fit), so
  'nelder-mead-bnd' runs on every voxel too;
* -corr with a model that scaleAndOffset made constant (its slope 0: a model orthogonal to the
  series, or one so small -- an RF off the stimulus -- that pinv drops its column) is 0/0 up to
  rounding: NaN where the constant's mean comes out exact, of order 1e-17 where not, MATLAB's
  and numpy's rounding apart (ROUNDING_CORR);
* lsqnonlin: on clean double problems (part A) the solution to 1e-4 and the sum of squares to
  1e-6 relative; on the voxels the port's default (the model in double) reaches the
  constrained optimum: it is compared with MATLAB's nelder-mead-bnd end (the same bounds) as a
  nelder-mead fit is; MATLAB's single-precision finite-difference Jacobian is noise (docs), so
  MATLAB's fits and the port's with MATLAB_LM_SINGLE (MATLAB's numerics) are compared loosely:
  both no better than that optimum and no worse than their common start (the prefit's point).
"""

import os
import re

import numpy as np
import pytest

from _reference import active_suites, reference
from mrpytools import mlab
from mrpytools.analysis.prf import fit as F
from mrpytools.analysis.prf import hrf as H
from mrpytools.analysis.prf import models as M
from mrpytools.analysis.prf import optim as O
from mrpytools.io.matfile import MatStruct, MatStructArray, is_empty, loadmat

pytestmark = pytest.mark.matlab_reference("prffit")

KAPPA = 3.0
TOLFUN = 1e-4
F32 = float(np.finfo(np.float32).eps)
#: the prefit's correlations: single-precision products summed in another order -- the model
#: time courses' 1e-4 of their scale carried to the correlation (module docstring; 2e-5, set from
#: the sandbox's OpenBLAS alone, failed on the Mac by 4e-5 at one grid point, 2026-12-02)
PREFIT_R_ATOL = 1e-4
#: the objective (-corr) and the per-run correlations at the same parameters
OBJECTIVE_ATOL = 1e-5
#: -corr with a scaled model that is constant -- scaleAndOffset's slope 0 -- is 0/0 up to
#: rounding: NaN where the constant's mean comes out exact, a few 1e-17 where it does not.
#: Which one depends on how the mean rounds: getModelResidual's third synthetic parameters
#: (an RF only run 2's bar crosses, the series flat there) gave MATLAB 1.9e-17, numpy 2.2 8e-18,
#: the Mac's numpy 2.5 NaN; the prefit's start of Raw [67 28 31] (an RF of 0.36 deg off the
#: stimulus: its model ~1e-14, under pinv's tolerance) MATLAB 5.9e-18, the port NaN
ROUNDING_CORR = 1e-12


def _constant(x) -> bool:
    """A finite vector constant up to rounding: its spread within a few ulps of its size."""
    x = np.asarray(x, dtype=float).ravel()
    if x.size == 0 or not np.all(np.isfinite(x)):
        return False
    size = max(float(np.max(np.abs(x))), float(np.finfo(float).tiny))
    return float(np.ptp(x)) <= 8 * float(np.spacing(size))


def _rounding_corr(v) -> bool:
    """NaN, or a correlation (or -corr) within ROUNDING_CORR of 0."""
    v = float(np.asarray(v, dtype=float).ravel()[0])
    return bool(np.isnan(v) or abs(v) <= ROUNDING_CORR)


@pytest.fixture(scope="module")
def ref():
    if "prffit" not in active_suites():
        pytest.skip("suite 'prffit' not registered in tests/_reference.py yet")
    return reference("prffit")


@pytest.fixture(autouse=True)
def _matlab_stim_grid(monkeypatch):
    """MATLAB's stimulus grid -- x / y from edge to edge, as pRFGetStimImageFromStimfile.m makes
    them -- for part B's stimulus (stimulus.get_stim): since 2026-12-08 the port puts them at the
    centres of the drawn pixels by default (stimulus.MATLAB_STIM_COORDINATES; the user's
    decision), which moves every fitted position and size by (N-1)/N. The module switch, not
    ``matlab=True``: only the grid is MATLAB's. (Part A's synthetic stimuli carry MATLAB's own
    x / y; the junk frames of the models, which MATLAB's files drop by their own rules, are
    compared with ``matlab=True`` there -- part B's session has none: its concatInfo's junkFrames
    and totalJunkedFrames are 0.)"""
    from mrpytools.analysis.prf import stimulus
    monkeypatch.setattr(stimulus, "MATLAB_STIM_COORDINATES", True)


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def _items(x):
    """A MATLAB cell or struct array as a list (a scalar as a one-element list)."""
    if x is None:
        return []
    if isinstance(x, MatStructArray):
        return [x[i] for i in range(len(x))]
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def _f(x):
    return np.asarray(x, dtype=float)


def _r(x):
    return np.asarray(x, dtype=float).ravel()


def _part(ref, name, sub=None):
    p = ref.get(name) if sub is None else ref.get(name)
    if p is None:
        pytest.skip(f"prffit_check recorded no part {name!r}")
    if sub is not None:
        p = p.get(sub)
        if p is None:
            pytest.skip(f"prffit_check recorded no part {name}.{sub}")
    err = p.get("error")
    if not is_empty(err) and str(err):
        pytest.skip(f"MATLAB's part {name!r} failed: {err}")
    return p


def _err(c):
    e = c.get("error")
    return "" if is_empty(e) else str(e)


def _close(got, want, label, rtol=0.0, atol=0.0):
    got, want = _f(got), _f(want)
    assert got.size == want.size, f"{label}: {got.shape} vs MATLAB {want.shape}"
    got, want = got.ravel(), want.ravel()
    assert np.array_equal(np.isnan(got), np.isnan(want)), f"{label}: NaN pattern differs"
    np.testing.assert_allclose(got, want, rtol=rtol, atol=atol, err_msg=label)


def _text(s):
    return " ".join(str(s).split())


def _struct(s):
    """A MATLAB struct as a MatStruct (dict keys kept)."""
    out = MatStruct()
    for k, v in s.items():
        out[k] = v
    return out


def _scale(x):
    a = np.abs(_r(x))
    a = a[np.isfinite(a)]
    return float(a.max()) if a.size else 1.0


# ==============================================================================================
# A. synthetic
# ==============================================================================================
def test_environment(ref):
    """What MATLAB ran: pRFv2's pRFFit (not mrTools' Plugin/pRF), the probe made, and the
    toolboxes."""
    assert "pRFv2" in str(ref.which.pRFFit)
    assert int(_f(ref.probe.edits)) == 6
    assert int(_f(ref.statsToolbox)) == 1, "pRFFit needs the Statistics Toolbox (corr)"


def test_hrf(ref):
    p = _part(ref, "hrf")
    for k, c in enumerate(_items(p.cases)):
        label = f"getCanonicalHRF case {k + 1}"
        assert not _err(c), f"{label}: MATLAB failed: {_err(c)}"
        params = _struct(c.params)
        h = H.get_canonical_hrf(params, float(_f(c.sampleRate)))
        _close(h.time, c.time, label + " time", rtol=0, atol=0)        # MATLAB's colon, bit for bit
        _close(h.hrf, c.hrf, label, rtol=1e-12, atol=1e-15)
    t = _r(p.gammaTime)
    for k, args in enumerate(_f(p.gammaArgs)):
        _close(H.this_gamma(t, *args), _f(p.gamma)[k], f"thisGamma {args}", rtol=1e-12, atol=1e-15)
    base = MatStruct(type="gamma", lengthInSeconds=25.0, timelag=1.0, tau=0.6, exponent=6.0,
                     offset=0.0, diffOfGamma=1.0, amplitudeRatio=0.3, timelag2=2.0, tau2=1.2,
                     exponent2=6.0, offset2=0.0)
    _close(H.get_gamma_hrf(mlab.mcolon(0, 1.5, 25), base), p.gammaHRF, "getGammaHRF",
           rtol=1e-12, atol=1e-16)


def _synth_fp(ref, single, rf_type, is_concat=True):
    s = ref.synth
    if single:
        ims = [np.asfortranarray(np.asarray(s.imSingle, dtype=np.float32)),
               np.asfortranarray(np.asarray(s.im2Single, dtype=np.float32))]
    else:
        ims = [np.asfortranarray(_f(s.imDouble)), np.asfortranarray(_f(s.im2Double))]
    fp = MatStruct()
    fp.stim = [MatStruct(x=_f(s.x), y=_f(s.y), t=_f(s.t), im=im) for im in ims]
    fp.rfType = rf_type
    fp.stimX = _f(s.x)
    fp.stimY = _f(s.y)
    fp.stimT = _f(s.t)
    fp.stimExtents = np.array([[_f(s.x).min(), _f(s.y).min(), _f(s.x).max(), _f(s.y).max()]])
    fp.stimWidth = float(fp.stimExtents[0, 2] - fp.stimExtents[0, 0])
    fp.stimHeight = float(fp.stimExtents[0, 3] - fp.stimExtents[0, 1])
    fp.timelag, fp.tau, fp.exponent = 1.0, 0.6, 6.0
    fp.diffOfGamma, fp.amplitudeRatio, fp.timelag2, fp.tau2, fp.exponent2 = 0.0, 0.3, 2.0, 1.2, 6.0
    fp.concatInfo = MatStruct(n=2.0, runTransition=np.array([[1.0, 30.0], [31.0, 60.0]]),
                              isConcat=is_concat, junkFrames=np.array([[1.0, 2.0]]),
                              totalJunkedFrames=np.array([[2.0, 1.0]]))
    fp.framePeriod = 1.5
    return fp


def _compare_model_response(got, want, label, single):
    want = np.asarray(want).ravel()
    got = np.asarray(got, dtype=float).ravel()
    assert got.size == want.size, f"{label}: {got.size} frames vs MATLAB {want.size}"
    # (only pRF_DoG_CSS's power is complex in MATLAB: compared by _check_dog_css)
    assert not np.iscomplexobj(want), f"{label}: a complex MATLAB result"
    scale = _scale(want)
    if single:
        _close(got, want, label, atol=1e-4 * scale)
    else:
        _close(got, want, label, rtol=1e-12, atol=1e-12 * scale)


def _dog_css_drive(fp, rf, hrf, pp, i, matlab, rel):
    """pRF_DoG_CSS's drive for run ``i`` -- ``pPlus*B1 + pMinus*B2``, the junk frames dropped,
    MATLAB's frame count with ``matlab`` -- with the stimulus products in double: the reference
    for where the drive's sign is sure. Returns (drive, delta): ``delta`` = ``rel`` times the
    drive's terms' scale, the bound of the products' error (1e-4: single precision, as every
    model time course here; 1e-12: double)."""
    op_double = M.StimOperator(fp.stim, double=True)
    n = M._alloc_frames(fp, i, op_double, matlab)
    junk = M._ci_item(fp, "totalJunkedFrames", i)
    rf2 = M.gaussian_rf(fp.stimX, fp.stimY, pp.x, pp.y, pp.std2)
    p_plus = M.convolve_model_response_with_hrf(
        M.convolve_model_with_stimulus(op_double, rf, i, n), hrf)[0][junk:]
    p_minus = M.convolve_model_response_with_hrf(
        M.convolve_model_with_stimulus(op_double, rf2, i, n), hrf)[0][junk:]
    drive = p_plus * pp.B1 + p_minus * pp.B2
    delta = rel * (abs(pp.B1) * np.max(np.abs(p_plus)) + abs(pp.B2) * np.max(np.abs(p_minus)))
    return drive, delta


def _check_dog_css(got, want, drive, delta, exponent, label, literal):
    """The port's pRF_DoG_CSS model ``got`` against MATLAB's ``want`` (complex where MATLAB's
    power of a negative drive to a non-integer exponent is). Frames whose drive is within
    ``delta`` of 0 are 'unsure' for a non-integer exponent: the two may see the drive's sign
    differently there. ``literal`` (matlab=True, DOG_CSS_LITERAL_POWER: the file's formula): NaN
    exactly where MATLAB is complex, but on unsure frames, and MATLAB's real values elsewhere.
    The default (the sign-preserving power): ``sign(drive)`` times MATLAB's magnitude
    ``hypot(real, imag)`` on every sure frame -- MATLAB's value where it is real (but minus it
    for a negative drive to an even exponent), minus its principal value's magnitude where it is
    complex --, and that magnitude on unsure frames. Values within what moving the drive by
    ``delta`` moves ``|drive|^exponent`` (:func:`_matlab_power_mask_bound`)."""
    want = np.asarray(want).ravel()
    got = np.asarray(got, dtype=float).ravel()
    assert got.size == want.size == drive.size, \
        f"{label}: {got.size} frames vs MATLAB {want.size} (drive {drive.size})"
    w_re, w_im = np.real(want).astype(float), np.imag(want).astype(float)
    complex_frames = w_im != 0
    unsure = (np.abs(drive) <= delta) & (not float(exponent).is_integer())
    bound = _matlab_power_mask_bound(drive, float(exponent), delta)
    magnitude = np.hypot(w_re, w_im)
    scale = _scale(magnitude)
    if literal:
        nan = np.isnan(got)
        bad = (nan != complex_frames) & ~unsure
        assert not bad.any(), f"{label}: NaN where MATLAB is real or real where MATLAB is " \
                              f"complex at frames {np.flatnonzero(bad) + 1}"
        both = ~nan & ~complex_frames
        err = np.abs(got[both] - w_re[both])
        assert np.all(err <= bound[both] + 1e-12 * scale), \
            f"{label}: model off by up to {err.max():.3g} (bound {bound[both].max():.3g})"
        return
    assert not np.isnan(got).any(), f"{label}: the sign-preserving power gave NaN"
    expect = np.sign(drive) * magnitude
    err = np.where(unsure, np.abs(np.abs(got) - magnitude), np.abs(got - expect))
    bad = err > bound + 1e-12 * scale
    assert not bad.any(), f"{label}: the signed power off at frames {np.flatnonzero(bad) + 1} " \
                          f"(by up to {err[bad].max():.3g}, bound {bound[bad].max():.3g})"


def test_models(ref):
    p = _part(ref, "models")
    for c in _items(p.cases):
        name, rf_type = str(c.model), str(c.rfType)
        label = name
        assert not _err(c), f"{label}: MATLAB failed: {_err(c)}"
        model = M.model_by_name(name)
        params = _r(c.params)
        fp = _synth_fp(ref, False, rf_type)
        sp = model.set_params(fp.copy(deep=False))
        want = c.setParams
        assert [str(s) for s in _items(want.paramNames)] == list(sp.paramNames), label
        assert [str(s) for s in _items(want.paramDescriptions)] == list(sp.paramDescriptions), label
        for field in ("paramIncDec", "paramMin", "paramMax", "minParams", "maxParams", "initParams"):
            if field in want:
                _close(sp[field], want[field], f"{label} {field}")
            else:
                assert field not in sp, f"{label}: {field} set by the port only"
        if "setParamsDiffOfGamma" in c:
            fp2 = fp.copy(deep=False)
            fp2.diffOfGamma = 1.0
            sp2 = model.set_params(fp2)
            for field in ("minParams", "maxParams", "initParams", "paramMin", "paramMax"):
                _close(sp2[field], c.setParamsDiffOfGamma[field], f"{label} diffOfGamma {field}")
        pp = model.get_fit_params(fp, params)
        for k, v in c.p.items():
            if k == "canonical":
                for kk, vv in v.items():
                    gv = pp.canonical[kk]
                    if isinstance(vv, str):
                        assert gv == vv, (label, kk)
                    else:
                        _close(gv, vv, f"{label} p.canonical.{kk}")
            elif isinstance(v, str):
                assert pp[k] == v, (label, k)
            else:
                _close(pp[k], v, f"{label} p.{k}")
        rf = M.make_rf_gaussian(pp, fp)
        _close(rf, c.rfModel, f"{label} rfModel", rtol=1e-14, atol=1e-300)
        hrf = H.get_canonical_hrf(pp.canonical, 1.5)
        _close(hrf.hrf, c.hrf, f"{label} hrf", rtol=1e-12, atol=1e-15)
        for variant, single, is_concat in (("double", False, True), ("single", True, True),
                                           ("doubleNotConcat", False, False)):
            fpk = _synth_fp(ref, single, rf_type, is_concat)
            op = M.StimOperator(fpk.stim)
            for i in (1, 2):
                got = model.get_model_response(fpk, rf, hrf, pp, i, op, matlab=True)[0]
                want = c[variant][f"run{i}"]
                assert str(c[variant][f"class{i}"]) == "double", (label, variant, i)
                if name != "pRF_DoG_CSS":
                    _compare_model_response(got, want, f"{label} {variant} run {i}", single)
                    continue
                # pRF_DoG_CSS: complex in MATLAB where its drive is negative (a surround
                # amplitude of -0.3, exponent 0.8). matlab=True: the file's power, NaN there;
                # the default, sign-preserving, on run 1 (run 2's frame count is the port's own
                # there: test_dog_css_frames_of_a_concatenation in tests/test_prf_models.py)
                drive, delta = _dog_css_drive(fpk, rf, hrf, pp, i, True, 1e-4 if single else 1e-12)
                _check_dog_css(got, want, drive, delta, pp.exp, f"{label} {variant} run {i}",
                               literal=True)
                if i == 1:
                    got = model.get_model_response(fpk, rf, hrf, pp, 1, op)[0]
                    _check_dog_css(got, want, drive, delta, pp.exp,
                                   f"{label} {variant} run 1 (signed)", literal=False)


def test_scale_and_offset(ref):
    p = _part(ref, "scaleAndOffset")
    t = _r(p.tSeries)
    models = _f(p.models)
    for k in range(models.shape[1]):
        out, res = M.scale_and_offset(models[:, k], t)
        _close(out, _f(p.out)[:, k], f"scaleAndOffset model {k + 1}", rtol=1e-12, atol=1e-13)
        _close(res, _f(p.residual)[:, k], f"scaleAndOffset residual {k + 1}", rtol=1e-12,
               atol=1e-13)


def test_filtering(ref):
    p = _part(ref, "filtering")
    for k, c in enumerate(_items(p.cases)):
        label = f"applyConcatFiltering case {k + 1}"
        assert not _err(c), f"{label}: MATLAB failed: {_err(c)}"
        ci = _struct(c.concatInfo)
        for run, ts, want in ((1, p.tSeries1, c.out1), (2, p.tSeries2, c.out2)):
            got = M.apply_concat_filtering(_r(ts), ci, run, disp=lambda s: None)
            _close(got, want, f"{label} run {run}", atol=1e-12 * _scale(ts))


def _synth_residual_fp(ref, algorithm, beta_each_scan):
    fp = _synth_fp(ref, False, "gaussian")
    for k in ("stimX", "stimY", "stimT", "stimExtents", "stimWidth", "stimHeight"):
        fp.rmfield(k)
    fp.concatInfo = MatStruct(n=2.0, runTransition=np.array([[1.0, 30.0], [31.0, 60.0]]),
                              isConcat=True, junkFrames=np.zeros((1, 2)),
                              totalJunkedFrames=np.zeros((1, 2)))
    fp.applyFiltering = 1.0
    fp.optimDisplay = "off"
    fp.dispFit = 0.0
    fp.verbose = 0.0
    fp.algorithm = algorithm
    fp.betaEachScan = float(beta_each_scan)
    F.set_fit_params(fp, disp=lambda s: None)
    return fp


def test_residual(ref):
    p = _part(ref, "residual")
    ts = _r(p.tSeries)
    params = _f(p.params)
    for c in _items(p.cases):
        label = f"getModelResidual {c.algorithm} betaEachScan={c.betaEachScan}"
        assert not _err(c), f"{label}: MATLAB failed: {_err(c)}"
        fp = _synth_residual_fp(ref, str(c.algorithm), int(_f(c.betaEachScan)))
        for field in ("minParams", "maxParams", "initParams"):
            _close(fp[field], c[field], f"{label} {field}")
        for j in range(params.shape[0]):
            res, mr, rf, r = F.get_model_residual(params[j], ts, fp)
            want_res = _items(c.residual)[j]
            want_mr = _items(c.modelResponse)[j]
            if np.size(res) == 1 and (_constant(mr) or _constant(want_mr)):
                # -corr with a constant scaled model: 0/0 up to rounding (ROUNDING_CORR)
                assert _constant(mr) and _constant(want_mr), f"{label} model {j + 1} constant"
                assert _rounding_corr(res) and _rounding_corr(want_res), \
                    f"{label} residual {j + 1}: {res} vs MATLAB {want_res}"
            else:
                _close(res, want_res, f"{label} residual {j + 1}", rtol=1e-11,
                       atol=1e-12 * _scale(ts))
            _close(mr, want_mr, f"{label} model {j + 1}", rtol=1e-11, atol=1e-12 * _scale(ts))
            _close(r, _items(c.r)[j], f"{label} r {j + 1}", atol=1e-12)
            if j == 0:
                _close(rf, c.rfModel, f"{label} rfModel", rtol=1e-14, atol=1e-300)


def _lin(f):
    """MATLAB's x(1), x(2): linear indices, whatever the shape of x."""
    return lambda x: f(np.ravel(x, order="F"))


_FUNCTIONS = {
    "rosen": _lin(lambda x: 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2),
    "quad": _lin(lambda x: float(np.sum((x - np.array([3, -2, 0.5])) ** 2))),
}


def test_fminsearchbnd(ref):
    p = _part(ref, "fminsearchbnd")
    for c in _items(p.cases):
        kind = str(c.kind)
        label = f"fminsearchbnd {kind}"
        assert not _err(c), f"{label}: MATLAB failed: {_err(c)}"
        fun = _FUNCTIONS["rosen" if kind.startswith("rosen") else "quad"]
        lb = None if is_empty(c.get("LB")) else _r(c.LB)
        ub = None if is_empty(c.get("UB")) else _r(c.UB)
        x, fval, flag, out = O.fminsearchbnd(fun, _f(c.x0), lb, ub,
                                             {"MaxIter": np.inf, "Display": "off"},
                                             disp=lambda s: None)
        assert (out["iterations"], out["funcCount"]) == (int(_f(c.iterations)),
                                                         int(_f(c.funcCount))), label
        assert flag == int(_f(c.exitflag)), label
        _close(x, c.x, label, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(fval, float(_f(c.fval)), rtol=1e-10, atol=1e-300, err_msg=label)
        assert _text(out["message"]) == _text(c.message), label


_T = np.linspace(0, 5, 40)
_YEXP = 3 * np.exp(-0.7 * _T) + 0.5 + 0.01 * np.sin(7 * _T)
_LSQ = {
    "expFree": _lin(lambda p: p[0] * np.exp(-p[1] * _T) + p[2] - _YEXP),
    "expBounded": _lin(lambda p: p[0] * np.exp(-p[1] * _T) + p[2] - _YEXP),
    "rosenFree": _lin(lambda p: np.array([10 * (p[1] - p[0] ** 2), 1 - p[0]])),
    "rosenBounded": _lin(lambda p: np.array([10 * (p[1] - p[0] ** 2), 1 - p[0]])),
}


def test_lsqnonlin(ref):
    """What lsqnonlin ran with pRFFit's options (no 'Algorithm'), and the port's
    trust-region-reflective on the same problems: the solution and the sum of squares (the
    iteration and evaluation counts are compared only for the record). MATLAB's counts must
    show the Jacobian computed at every trial point -- funcCount = (n+1)*(iterations+1), as
    in lsqnonlin's documented examples --, which optim.py assumes (it sets when MaxFunEvals
    stops a fit). 'sevenArgs' is pRFFit's own calling form (the objective's extra arguments
    after the options), which R2023a+ could also read as linear constraints."""
    p = _part(ref, "lsqnonlin")
    counts = []
    for c in _items(p.cases):
        kind = str(c.kind)
        label = f"lsqnonlin {kind}"
        if kind == "sevenArgs":
            assert not _err(c), (f"{label}: MATLAB refuses pRFFit's seven-argument lsqnonlin "
                                 f"call -- its 'levenberg-marquardt' cannot run in this MATLAB: "
                                 f"{_err(c)}")
        assert not _err(c), f"{label}: MATLAB failed: {_err(c)}"
        assert str(c.algorithm) == O.LSQNONLIN_ALGORITHM, (label, str(c.algorithm))
        lb = None if is_empty(c.get("lb")) else _r(c.lb)
        ub = None if is_empty(c.get("ub")) else _r(c.ub)
        args = ()
        if kind == "prfSynthetic":
            fp = _synth_residual_fp(ref, "levenberg-marquardt", 0)
            ts = _r(c.tSeries)
            fun = lambda q: F.get_model_residual(q, ts, fp)[0]  # noqa: E731
        elif kind == "sevenArgs":
            fun = lambda q, t, y: (lambda v: v[0] * np.exp(-v[1] * t) + v[2] - y)(  # noqa: E731
                np.ravel(q, order="F"))
            args = (_T, _YEXP)
        else:
            fun = _LSQ[kind]
        x, resnorm, res, flag, out, lam, J = O.lsqnonlin(fun, _f(c.x0), lb, ub,
                                                         {"MaxIter": np.inf, "Display": "off"},
                                                         *args)
        assert flag in (1, 2, 3) and int(_f(c.exitflag)) in (1, 2, 3), (label, flag, c.exitflag)
        _close(x, c.x, label, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(resnorm, float(_f(c.resnorm)), rtol=1e-6,
                                   atol=1e-10 * max(1.0, float(_f(c.resnorm))), err_msg=label)
        n = _f(c.x0).size
        assert int(_f(c.funcCount)) == (n + 1) * (int(_f(c.iterations)) + 1), \
            (f"{label}: MATLAB's funcCount {int(_f(c.funcCount))} is not (n+1)*(iterations+1) "
             f"with {int(_f(c.iterations))} iterations: its Jacobian is not computed at every "
             "trial point in this release (optim.py assumes it is)")
        assert out["funcCount"] == (n + 1) * (out["iterations"] + 1), label
        counts.append((kind, out["iterations"], int(_f(c.iterations)), out["funcCount"],
                       int(_f(c.funcCount))))
    print("\n(lsqnonlin) iterations / funcCount, port vs MATLAB:", counts)


def test_misc(ref):
    p = _part(ref, "misc")
    if "resampleData" in p:
        got = M.resample_timeseries(np.array([1.0, 2, 4, 8, 16]), np.arange(5) + 0.5,
                                    np.arange(6.0))
        _close(got, p.resampleData, "resample(timeseries) (linear, NaN outside)", rtol=1e-15)
    if "resampleRowData" in p:
        # a row (the model files' output) resampled: the values, and the orientation -- a column,
        # which makes MATLAB's betaEachScan with applyFiltering off stop in scaleAndOffset (the
        # port fits; fit.py's docstring)
        rd = _f(p.resampleRowData)
        got = M.resample_timeseries(np.array([1.0, 2, 4, 8, 16]), np.arange(5) + 0.5,
                                    np.arange(4) * 1.5)
        _close(got, rd, "resample of a row", rtol=1e-15)
        assert rd.ndim == 2 and rd.shape[1] == 1, \
            (f"MATLAB's resample of a row model gives shape {rd.shape}, not a column: "
             "docs/differences.md ('pRF analysis (v2)'): its betaEachScan crash does not happen in this MATLAB")
    if "corr" in p:
        assert M.corr(_r(p.corrA), _r(p.corrB)) == pytest.approx(float(_f(p.corr)), abs=2e-16)
        assert np.isnan(float(_f(p.corrConstant))) and np.isnan(M.corr(_r(p.corrA), np.full(30, 3.0)))
    assert M.median(_r(p.medianInput)) == float(_f(p.median))
    _close(M.r2d(_r([-7, -0.5, 0, 3, 7, 400 * np.pi / 180])), p.r2d, "r2d", rtol=1e-15)


# ==============================================================================================
# B. the real voxels
# ==============================================================================================
@pytest.fixture(scope="module")
def session(ref, prf_session_dir):
    b = ref.get("b")
    if b is None or (not is_empty(b.get("error")) and str(b.error)):
        pytest.skip(f"MATLAB's part B failed or was not run: {None if b is None else b.error}")
    from mrpytools.core.mlr import open_session
    from mrpytools.core.view import new_view
    open_session(prf_session_dir)
    return {"dir": prf_session_dir, "v": new_view(), "b": b, "cache": {}}


def _stim(session, group, scan):
    """The scan's stim cell as pRFFit's getStim gives it: S's get_stim when it is there, else the
    stimfiles' saved pRFStimImage with each frame fliplr'ed (yFlip off)."""
    key = (group, scan)
    if key in session["cache"]:
        return session["cache"][key]
    from mrpytools.core.view import view_get, view_set
    v = session["v"]
    view_set(v, "curGroup", view_get(v, "groupNum", group))
    try:
        from mrpytools.analysis.prf import stimulus
        stimulus.clear_stim_cache()
        ci = view_get(v, "concatInfo", scan)
        if ci is not None:
            ci = ci.copy(deep=False)
            ci.isConcat = True
        fp = MatStruct(xFlipStimulus=0, yFlipStimulus=0, timeShiftStimulus=0, verbose=0,
                       saveStimImage=0, recomputeStimImage=0, stimImageDiffTolerance=5,
                       concatInfo=ci)
        stim = stimulus.get_stim(v, scan, fp)
    except ImportError:
        names = view_get(v, "stimFileName", scan)
        stim = []
        for n in (names if isinstance(names, list) else [names]):
            m = loadmat(n)
            st = m["pRFStimImage"].copy(deep=False)
            st["im"] = np.asfortranarray(st.im[:, ::-1, :])
            stim.append(st)
    stim = M.prepare_stim(stim).stim               # (the cell, its images laid out once)
    session["cache"][key] = stim
    return stim


def _stim_checks(stim):
    out = []
    for st in stim:
        im = np.asarray(st["im"])
        w = (np.arange(1, im.size + 1) % 9973).astype(float)
        out.append((im.shape, float(np.sum(im.astype(float))),
                    float(np.sum(im.ravel(order="F").astype(float) * w))))
    return out


def _ftp(rec):
    d = {}
    for k, v in rec.items():
        d[k] = v
    return d


def _first(session, part, group, scan):
    """The port's first call (pRF.m's, returnPrefit) on the view, with MATLAB's fitTypeParams
    -- and MATLAB's model: its dispatch (``matlab=True``'s), which fits divNorm for
    'gaussian-DoG-CSS' where the port's default fits pRF_DoG_CSS.m (test_dog_css_model_file)."""
    key = ("first", group, scan, str(part.fitTypeParams.rfType), int(_f(part.fitTypeParams.quickPrefit)))
    if key in session["cache"]:
        return session["cache"][key]
    from mrpytools.core.view import view_get, view_set
    v = session["v"]
    view_set(v, "curGroup", view_get(v, "groupNum", group))
    stim = _stim(session, group, scan)
    fit0 = F.pRFFit(v, scan, None, None, None, stim=stim, fitTypeParams=_ftp(part.fitTypeParams),
                    returnPrefit=True, disp=lambda s: None, warn=lambda s: None,
                    model=M.prf_model_name(str(part.fitTypeParams.rfType), matlab=True))
    session["cache"][key] = fit0
    return fit0


def _compare_first(fit0, want, label):
    sc = want.stimChecks
    got = _stim_checks(fit0.stim)
    assert len(got) == int(_f(sc.n)), label
    for i, (shape, s, w) in enumerate(got):
        assert list(shape) == [int(q) for q in _f(sc.sz)[i]], f"{label} stim {i + 1} size"
        assert s == _r(sc.sum)[i] and w == _r(sc.weighted)[i], f"{label} stim {i + 1} differs"
        assert str(_items(sc["class"])[i]) == "single"
    _close(fit0.stimX, want.stimX, label + " stimX")
    _close(fit0.stimT, want.stimT, label + " stimT")
    assert M.median(np.diff(_r(fit0.stimT))) == float(_f(want.stimDeltaT)), label
    for k in ("minParams", "maxParams", "initParams"):
        _close(fit0.paramsInfo[k], want.paramsInfo[k], f"{label} paramsInfo.{k}")
    ci, wci = fit0.concatInfo, want.concatInfo
    for k in ("n", "runTransition", "totalJunkedFrames", "isConcat"):
        _close(ci[k], wci[k], f"{label} concatInfo.{k}")
    pre, wpre = fit0.prefit, want.prefit
    for k in ("x", "y", "rfHalfWidth"):
        _close(pre[k], wpre[k], f"{label} prefit.{k}", rtol=1e-15)
    m = pre.modelResponse
    assert list(m.shape) == [int(q) for q in _r(wpre.modelResponseSize)], label
    # NaN rows (an all-zero response): equal, but for rows whose products are all subnormal
    # singles, which a BLAS flushing subnormals to zero makes 0 (module docstring)
    got_nan, want_nan = int(np.isnan(m).sum()), int(_f(wpre.modelResponseNaN))
    if got_nan != want_nan:
        risky = _subnormal_rows(fit0)
        assert abs(got_nan - want_nan) <= risky * m.shape[1], \
            f"{label}: {got_nan} NaN values vs MATLAB {want_nan} ({risky} subnormal-only rows)"
    rows = [int(r) - 1 for r in _r(wpre.rows)]
    _close(m[rows], wpre.modelResponseRows, f"{label} prefit rows", atol=1e-4 * _scale(m[rows]))
    _close(np.sqrt(np.sum(m ** 2, axis=1)), wpre.modelResponseRowNorms, f"{label} row norms",
           atol=2e-5)


def _subnormal_rows(fit0):
    """How many prefit grid points have stimulus products (``sum(sum(rf.*im(:,:,k)))`` of the
    single RF) that are not all 0 but all below the smallest normal single, 2^-126, in
    magnitude: the rows a BLAS that flushes subnormals to zero turns into 0 (NaN after the
    normalisation), and one that does not, into a finite row. Computed in double from the
    single RF (exact enough to tell), for the grid points whose nearest stimulated pixel is
    far enough for the RF to be below 1e-30 there (the others cannot be subnormal-only)."""
    tiny = float(np.finfo(np.float32).tiny)
    pre = fit0.prefit
    X = np.asarray(fit0.stimX, dtype=float)
    Y = np.asarray(fit0.stimY, dtype=float)
    ims = [np.asarray(st["im"]) for st in fit0.stim]
    lit = np.zeros(X.shape, dtype=bool)
    for im in ims:
        lit |= np.any(im != 0, axis=2) if im.ndim == 3 else (im != 0)
    if not lit.any():
        return 0
    lx, ly = X[lit], Y[lit]
    mats = [np.reshape(im, (im.shape[0] * im.shape[1], -1), order="F") for im in ims]
    px, py, pw = _r(pre.x), _r(pre.y), _r(pre.rfHalfWidth)
    count = 0
    for k in range(px.size):
        q = np.min(((lx - px[k]) ** 2 + (ly - py[k]) ** 2) / (2 * pw[k] ** 2))
        if q < 60.0:                                    # exp(-60) ~ 1e-26: normal products
            continue
        with np.errstate(under="ignore", over="ignore"):
            rf = np.exp(-(((X - px[k]) ** 2) / (2 * pw[k] ** 2)
                          + ((Y - py[k]) ** 2) / (2 * pw[k] ** 2))).astype(np.float32)
        flat = rf.ravel(order="F").astype(float)
        idx = np.flatnonzero(flat)
        biggest = 0.0
        for mat in mats:
            if idx.size:
                prod = np.asarray(mat[idx, :], dtype=float).T @ flat[idx]
                biggest = max(biggest, float(np.max(np.abs(prod))))
        if 0.0 < biggest < tiny:
            count += 1
    return count


def _scaled(ts):
    return F._nelder_mead_tseries(ts)


def _objective(fp, algorithm, double=True):
    """The port's objective with MATLAB's fitParams (the stimulus products in double for the
    derived tolerances, else single as MATLAB's)."""
    ctx = F._Ctx(False, lambda s: None, lambda s: None, None)
    ctx.double = double
    fpa = fp.copy(deep=False)
    fpa.algorithm = algorithm
    fpa.dispFit = 0.0
    return lambda p, ts: F.get_model_residual(np.ravel(p), ts, fpa, ctx=ctx)[0]


def _scaled_model(fp, params, ts, double=False):
    """getModelResidual's scaled model (after scaleAndOffset) at ``params``, nelder-mead's."""
    ctx = F._Ctx(False, lambda s: None, lambda s: None, None)
    ctx.double = double
    fpa = fp.copy(deep=False)
    fpa.algorithm = "nelder-mead"
    fpa.dispFit = 0.0
    return F.get_model_residual(np.ravel(params), ts, fpa, ctx=ctx)[1]


def _hessian(f, p, ts):
    p = np.ravel(np.asarray(p, dtype=float))
    n = p.size
    h = 1e-3 * np.maximum(1.0, np.abs(p))
    H_ = np.zeros((n, n))
    f0 = f(p, ts)
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h[i]
        H_[i, i] = (f(p + ei, ts) - 2 * f0 + f(p - ei, ts)) / h[i] ** 2
        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = h[j]
            H_[i, j] = H_[j, i] = (f(p + ei + ej, ts) - f(p + ei - ej, ts) - f(p - ei + ej, ts)
                                   + f(p - ei - ej, ts)) / (4 * h[i] * h[j])
    H_ = np.where(np.isfinite(H_), H_, 0.0)       # (an undefined objective nearby: no limit)
    w, V = np.linalg.eigh(0.5 * (H_ + H_.T))
    return (V * np.clip(w, 0, None)) @ V.T


def _fit_fp(fit0, matlab_fp, stim):
    fp = _struct(matlab_fp)
    fp.stim = stim
    fp.stimX = fit0.stimX
    fp.stimY = fit0.stimY
    fp.concatInfo = _struct(matlab_fp.concatInfo)
    return fp


def _segment_rise(f, a, b, ts, n=9):
    """How far the objective rises above the better end on the segment from ``a`` to ``b`` (n
    points): about 0 for two ends in one basin, the height of the barrier between two basins
    (inf where the objective is undefined on the way)."""
    a, b = np.ravel(a), np.ravel(b)
    vals = np.array([f(a + t * (b - a), ts) for t in np.linspace(0.0, 1.0, n)], dtype=float)
    if not np.all(np.isfinite(vals)):
        return float("inf")
    return float(vals.max() - min(vals[0], vals[-1]))


def _budget_stop(case, port_exitflag=None) -> bool:
    """fminsearch stopped by its evaluation or iteration limit -- exitflag 0 (pRFFit's MaxIter is
    inf, MaxFunEvals fminsearch's default 200 per parameter) -- on MATLAB's side
    (``case.optim.exitflag``) or the port's: that end is where the budget ran out, on a path
    that rounding decides, not a minimum (divNorm's eight parameters, Raw [60 26 15]: MATLAB's
    end at 1600 evaluations -0.93841, the Mac's -0.93199, the sandbox's -0.93843 converged; a
    restart from the Mac's end reaches -0.93841)."""
    o = case.get("optim")
    m = None
    if o is not None and "exitflag" in o:
        m = float(np.ravel(_f(o.exitflag))[0])
    return (m is not None and m <= 0) or (port_exitflag is not None and float(port_exitflag) <= 0)


def _check_nm_fit(label, got_params, got_r2, case, f, ts, f_single=None, port_exitflag=None):
    """A nelder-mead(-bnd) end against MATLAB's, with the derived tolerances (module doc). ``f``
    is the objective with the stimulus products in double (smooth, for the Hessian);
    ``f_single`` the single-precision one MATLAB minimised. Where the double objective is
    undefined at an end (an RF run so far off the screen that its scaled model is constant,
    -corr 0/0), the ends are compared by the single objective and r2 only: the surface there is
    flat and its parameters undetermined. Where the Hessian's quadratic model puts the ends
    apart but the objective does not rise between them (_segment_rise), they lie in one basin:
    the quadratic model misled (divNorm, 2026-12-02). Where either fit stopped by fminsearch's
    evaluation limit (_budget_stop; ``port_exitflag`` the port's), the ends are no minima: each
    must have improved on the common start (the prefit's point), nothing more."""
    pm = _r(case.params)
    pp = _r(got_params)
    if _budget_stop(case, port_exitflag):
        start = case.get("initAfterPrefit")
        g = f_single if f_single is not None else f
        fm, fpp = g(pm, ts), g(pp, ts)
        assert np.isfinite(fpp) or not np.isfinite(fm), f"{label}: the port's end {fpp}"
        if start is not None:
            f0 = g(_r(start), ts)
            if np.isfinite(f0):
                for who, fv in (("the port's", fpp), ("MATLAB's", fm)):
                    assert fv <= f0 + KAPPA * TOLFUN, \
                        f"{label}: {who} end {fv} worse than the start {f0} (a fit stopped by " \
                        f"fminsearch's evaluation limit)"
        return
    fm, fpp = f(pm, ts), f(pp, ts)
    if not (np.isfinite(fm) and np.isfinite(fpp)) and f_single is not None:
        fm, fpp = f_single(pm, ts), f_single(pp, ts)
        assert abs(fpp - fm) <= KAPPA * TOLFUN, f"{label}: objective {fpp} vs MATLAB's end {fm}"
    else:
        assert abs(fpp - fm) <= KAPPA * TOLFUN, f"{label}: objective {fpp} vs MATLAB's end {fm}"
        Hm = _hessian(f, pm, ts)
        d = pp - pm
        q = 0.5 * d @ Hm @ d
        if q > 4 * KAPPA * TOLFUN:
            rise = _segment_rise(f, pm, pp, ts)
            assert rise <= KAPPA * TOLFUN, \
                f"{label}: params {pp} vs MATLAB {pm} (1/2 dp'H dp = {q:.3g}; the objective " \
                f"rises {rise:.3g} between them)"
    r2m = float(_f(case.r2))
    if np.isnan(r2m) or np.isnan(got_r2) or got_r2 == 0.0:
        # r2 comes from the unscaled series, the fit from the scaled one: for an RF run far off
        # the screen the model is ~1e-14 and pinv drops it (MATLAB's rank rule), the sign of its
        # weight is then rounding noise and a negative one, clipped to 0, makes r2 NaN -- in
        # MATLAB as here, but not necessarily for the same voxel; and a constant scaled model
        # gives 0/0 up to rounding on either side (ROUNDING_CORR) -- which the port reports as 0
        # (fit._constant_scaled: exactly 0 only there)
        far = lambda p: float(np.hypot(p[0], p[1])) > 30.0  # noqa: E731
        rounding = all(np.isnan(v) or abs(v) <= ROUNDING_CORR ** 2 for v in (r2m, got_r2))
        assert rounding or (far(pm) and far(pp)), (label, got_r2, r2m)
    else:
        assert abs(got_r2 - r2m) <= 2 * KAPPA * TOLFUN, (label, got_r2, r2m)


#: voxels whose levenberg-marquardt fits are redone by default (all with MRPY_SLOW_TESTS=1): the
#: test file stays under a minute; nelder-mead and nelder-mead-bnd run on every voxel
#: (nelder-mead's unconstrained fits leave the screen on some voxels of Raw scan 1, where only
#: r2 can be compared: nelder-mead-bnd keeps every voxel's comparison complete)
OTHER_ALGORITHM_VOXELS = 6
EVERY_VOXEL_ALGORITHMS = ("nelder-mead", "nelder-mead-bnd")

#: 'levenberg-marquardt' (the port's default) is compared two-sided with MATLAB's
#: nelder-mead-bnd end where that fit has r2 >= this: on a voxel without signal the objective is
#: flat -- on the concatenation's [55 30 14] (r2 0.005) the best RF is narrower than a pixel --
#: and lsqnonlin's first-order test (TolFun on the scaled gradient) stops it where the simplex
#: goes on (5e-4 of -corr short of it; with TolFun 1e-10 it gets there)
LM_TWO_SIDED_R2 = 0.2


def _voxel_cases(part, algorithms):
    slow = os.environ.get("MRPY_SLOW_TESTS") == "1"
    for k, vc in enumerate(_items(part.voxels)):
        if _err(vc):
            pytest.fail(f"MATLAB failed on voxel [{vc.x} {vc.y} {vc.z}]: {_err(vc)}")
        for alg in algorithms:
            if alg not in EVERY_VOXEL_ALGORITHMS and k >= OTHER_ALGORITHM_VOXELS and not slow:
                continue
            c = vc.get(alg.replace("-", "_"))
            if c is not None:
                yield vc, alg, c


def _far(p) -> bool:
    """An RF centre so far off the screen (deg) that its model is ~1e-14 and the correlations
    are rounding noise (pinv's rank rule drops it: _check_nm_fit)."""
    p = _r(p)
    return float(np.hypot(p[0], p[1])) > 30.0


def _close_prefit_r(got, want, fit0, session, label):
    """The prefit's correlations against MATLAB's to PREFIT_R_ATOL; their NaN patterns equal
    but for at most the grid's subnormal-only rows (module docstring)."""
    got, want = _r(got), _r(want)
    assert got.size == want.size, f"{label}: {got.size} vs MATLAB {want.size}"
    nan_g, nan_w = np.isnan(got), np.isnan(want)
    differ = int(np.sum(nan_g != nan_w))
    if differ:
        key = ("subnormal rows", id(fit0))
        if key not in session["cache"]:
            session["cache"][key] = _subnormal_rows(fit0)
        assert differ <= session["cache"][key], \
            f"{label}: NaN pattern differs in {differ} rows ({session['cache'][key]} subnormal-only)"
    ok = ~(nan_g | nan_w)
    np.testing.assert_allclose(got[ok], want[ok], rtol=0, atol=PREFIT_R_ATOL, err_msg=label)


def _per_run_r(fp, algorithm, params, ts):
    """getModelResidual's per-run correlations at ``params`` with the stimulus products in
    single, as MATLAB's (``fit.r``: each run's part of the unscaled series against its model)."""
    ctx = F._Ctx(False, lambda s: None, lambda s: None, None)
    fpa = fp.copy(deep=False)
    fpa.algorithm = algorithm
    fpa.dispFit = 0.0
    return F.get_model_residual(np.ravel(params), ts, fpa, ctx=ctx)[3]


def _part_b(session, name, group, scan, slow_voxels=None):
    b = session["b"]
    part = b.get(name)
    if part is None or _err(part):
        pytest.skip(f"MATLAB's {name} part failed or missing: {None if part is None else _err(part)}")
    fit0 = _first(session, part, group, scan)
    _compare_first(fit0, part.first, f"{group} scan {scan} first call")
    algorithms = [str(a) for a in _items(b.algorithms)]
    stim = _stim(session, group, scan)
    lm_report = []
    for k, (vc, alg, c) in enumerate(_voxel_cases(part, algorithms)):
        label = f"{group} {scan} [{int(_f(vc.x))} {int(_f(vc.y))} {int(_f(vc.z))}] {alg}"
        assert not _err(c), f"{label}: MATLAB failed: {_err(c)}"
        raw = _r(vc.tSeriesRaw)
        # the normalised series (percentTSeries for a single scan; the concatenation as it is)
        ts = F.percent_tseries_linear(raw) if "hipassfilter" not in fit0.concatInfo else raw
        _close(ts, c.tSeries, f"{label} tSeries", rtol=1e-10, atol=1e-10 * _scale(ts))
        # the prefit's correlations and choice: where the port picks another grid point, its
        # correlation at MATLAB's is within 2 x PREFIT_R_ATOL of its maximum (both within
        # PREFIT_R_ATOL of MATLAB's, whose maximum is at its choice)
        maxr, best, r = F.best_prefit(fit0.prefit.modelResponse, ts)
        _close_prefit_r(r, c.prefitR, fit0, session, f"{label} prefit r")
        mb = int(_f(c.bestModel))
        both = ~np.isnan(r) & ~np.isnan(_r(c.prefitR))   # (not the subnormal-only rows)
        if both.any() and not np.isnan(r[mb - 1]):
            top = float(np.max(r[both]))
            assert top - r[mb - 1] <= 2 * PREFIT_R_ATOL, \
                f"{label}: prefit chose {best} (r {maxr}), MATLAB {mb} (the port's r there " \
                f"{r[mb - 1]}, its maximum {top})"
        fp = _fit_fp(fit0, c.fitParams, stim)
        # the per-run correlations at MATLAB's end (single products, as MATLAB's)
        if not _far(c.params):
            _close(_per_run_r(fp, alg, c.params, ts), c.r, f"{label} r per run at MATLAB's end",
                   atol=OBJECTIVE_ATOL)
        kwargs = dict(stim=stim, concatInfo=fit0.concatInfo, prefit=fit0.prefit,
                      fitTypeParams=_ftp(part.fitTypeParams) | {"algorithm": alg},
                      tSeries=raw, framePeriod=float(_f(part.info.framePeriod)),
                      junkFrames=float(_f(part.info.junkFrames)), paramsInfo=fit0.paramsInfo,
                      disp=lambda s: None)
        if alg == "levenberg-marquardt":
            info = {}
            fit = F.pRFFit(None, scan, int(_f(vc.x)), int(_f(vc.y)), int(_f(vc.z)),
                           optim_info=info, **kwargs)
            f = _objective(fp, "nelder-mead")
            fs = _objective(fp, "nelder-mead", double=False)
            sc = _scaled(ts)
            nmb = vc.get("nelder_mead_bnd")
            assert nmb is not None and not _err(nmb), f"{label}: no nelder-mead-bnd fit to compare"
            # the port's default (the model in double) reaches the constrained optimum: MATLAB's
            # nelder-mead-bnd end (the same bounds), compared as a nelder-mead fit -- on voxels
            # with signal (LM_TWO_SIDED_R2)
            if float(_f(nmb.r2)) >= LM_TWO_SIDED_R2:
                _check_nm_fit(label + " (double) vs MATLAB's nelder-mead-bnd", fit.params,
                              fit.r2, nmb, f, sc, fs, port_exitflag=info.get("exitflag"))
            # MATLAB's single-precision fits (a noise Jacobian) and the port's with
            # MATLAB_LM_SINGLE -- and on a voxel without signal the port's default too: no better
            # than the best end known and no worse than their common start (the prefit's point)
            old = F.MATLAB_LM_SINGLE
            try:
                F.MATLAB_LM_SINGLE = True
                info_s = {}
                fit_s = F.pRFFit(None, scan, int(_f(vc.x)), int(_f(vc.y)), int(_f(vc.z)),
                                 optim_info=info_s, **kwargs)
            finally:
                F.MATLAB_LM_SINGLE = old
            start = _r(c.initAfterPrefit) if "initAfterPrefit" in c else None
            if start is None:
                start = _r(c.fitParams.initParams).copy()
                start[:3] = [_r(fit0.prefit[q])[mb - 1] for q in ("x", "y", "rfHalfWidth")]
            f_start = f(start, sc)
            ends = (("the port (MATLAB_LM_SINGLE)", fit_s.params, fit_s.r2),
                    ("MATLAB", c.params, float(_f(c.r2))), ("the port (double)", fit.params, fit.r2))
            if np.isfinite(f_start):
                f_opt = float(np.nanmin([f(_r(fit.params), sc), f(_r(nmb.params), sc)]))
                for who, prm, _r2 in ends:
                    fv = f(_r(prm), sc)
                    assert f_opt - KAPPA * TOLFUN <= fv <= f_start + KAPPA * TOLFUN, \
                        f"{label}: {who}'s end {fv} outside [{f_opt}, {f_start}]"
            else:
                # the prefit's start is a model that scaleAndOffset makes constant (an RF off the
                # stimulus, under pinv's tolerance: -corr 0/0 there, ROUNDING_CORR), so the
                # objective tells nothing about the ends: LM's r2 (1 - SSres/SStot, 0 for a
                # constant model) lies between the start's 0 and the best end known (MATLAB's
                # nelder-mead-bnd). (Raw [67 28 31]: MATLAB's single-precision Jacobian -- noise
                # -- took its fit to the bounds' corner [-14.3 -8.1 0], the port's, exactly 0
                # there, stays at the start; r2 0 both)
                best = float(_f(nmb.r2))
                for who, _prm, r2 in ends:
                    assert -2 * KAPPA * TOLFUN <= r2 <= best + 2 * KAPPA * TOLFUN, \
                        f"{label}: {who}'s r2 {r2} outside [0, {best}] (a degenerate start)"
            lm_report.append((label, float(_f(c.r2)), fit_s.r2, fit.r2, float(_f(nmb.r2)),
                              int(_f(c.optim.output.funcCount)), info_s["output"]["funcCount"],
                              info["output"]["funcCount"]))
            continue
        f = _objective(fp, alg)
        # the objective at MATLAB's end: single products, as MATLAB's
        fs = _objective(fp, alg, double=False)
        np.testing.assert_allclose(fs(_r(c.params), _scaled(ts)), float(_f(c.optim.fval)),
                                   atol=OBJECTIVE_ATOL, err_msg=f"{label} fval")
        info = {}
        fit = F.pRFFit(None, scan, int(_f(vc.x)), int(_f(vc.y)), int(_f(vc.z)), optim_info=info,
                       **kwargs)
        _check_nm_fit(label, fit.params, fit.r2, c, f, _scaled(ts), fs,
                      port_exitflag=info.get("exitflag"))
        assert fit.polarAngle == pytest.approx(np.arctan2(fit.y, fit.x))
    return part, fit0, lm_report


def test_raw_scan(session):
    part, fit0, lm = _part_b(session, "raw", "Raw", 1)
    _model_response_and_start(session, part, fit0, "Raw", 1)
    if "dispText" in part:
        vc = _items(part.voxels)[0]
        lines = []
        F.pRFFit(None, 1, int(_f(vc.x)), int(_f(vc.y)), int(_f(vc.z)), stim=fit0.stim,
                 concatInfo=fit0.concatInfo, prefit=fit0.prefit,
                 fitTypeParams=_ftp(part.fitTypeParams) | {"verbose": 1}, dispIndex=1,
                 dispN=len(_items(part.voxels)), tSeries=_r(vc.tSeriesRaw),
                 framePeriod=float(_f(part.info.framePeriod)),
                 junkFrames=float(_f(part.info.junkFrames)), paramsInfo=fit0.paramsInfo,
                 disp=lines.append)
        want = [s for s in str(part.dispText).splitlines() if s.startswith("Voxel")]
        got = [s for s in lines if s.startswith("Voxel")]
        assert len(got) == len(want) == 1
        # the numbers may differ in the last digit printed: compare all but them
        assert re.sub(r"[-\d.]+", "#", got[0]) == re.sub(r"[-\d.]+", "#", want[0])
    print("\n(levenberg-marquardt) r2 MATLAB, port MATLAB_LM_SINGLE, port double, MATLAB "
          "nelder-mead-bnd; funcCount MATLAB, port single, port double:", lm)


def test_concatenation(session):
    part, fit0, lm = _part_b(session, "concat", "Concatenation", 1)
    _model_response_and_start(session, part, fit0, "Concatenation", 1)
    print("\n(levenberg-marquardt) r2 MATLAB, port MATLAB_LM_SINGLE, port double, MATLAB "
          "nelder-mead-bnd; funcCount MATLAB, port single, port double:", lm)


def _model_response_and_start(session, part, fit0, group, scan):
    stim = _stim(session, group, scan)
    for vc in _items(part.voxels):
        label = f"{group} {scan} [{int(_f(vc.x))} {int(_f(vc.y))} {int(_f(vc.z))}]"
        mr = vc.get("modelResponse")
        if mr is not None:
            out = F.pRFFit(None, scan, int(_f(vc.x)), int(_f(vc.y)), int(_f(vc.z)), stim=stim,
                           getModelResponse=1, params=_r(mr.params), concatInfo=fit0.concatInfo,
                           fitTypeParams=_ftp(part.fitTypeParams), paramsInfo=fit0.paramsInfo,
                           tSeries=_r(vc.tSeriesRaw), framePeriod=float(_f(part.info.framePeriod)),
                           junkFrames=float(_f(part.info.junkFrames)), disp=lambda s: None)
            _close(out.modelResponse, mr.modelResponse, f"{label} model response",
                   atol=1e-4 * _scale(mr.modelResponse))
            assert list(out.rfModel.shape) == [int(q) for q in _r(mr.rfModelSize)]
            np.testing.assert_allclose(out.rfModel.sum(), float(_f(mr.rfModelSum)), rtol=1e-12)
            _close(out.canonical.hrf, mr.canonicalHrf, f"{label} canonical", rtol=1e-12, atol=1e-15)
            _close(out.tSeries, mr.tSeries, f"{label} model's tSeries", rtol=1e-10,
                   atol=1e-10 * _scale(mr.tSeries))
        ir = vc.get("initResidual")
        nm = vc.get("nelder_mead")
        if ir is not None and nm is not None:
            fp = _fit_fp(fit0, nm.fitParams, stim)
            f = _objective(fp, "nelder-mead", double=False)
            got = f(_r(ir.params), _r(ir.scaledTSeries))
            want = float(_f(ir.residual))
            if np.isnan(got) or np.isnan(want):
                # 0/0 up to rounding: the scaled model is constant at the start (ROUNDING_CORR)
                scaled = _scaled_model(fp, _r(ir.params), _r(ir.scaledTSeries))
                assert _constant(scaled), f"{label} residual at the start: {got} vs MATLAB {want}"
                assert _rounding_corr(got) and _rounding_corr(want), \
                    f"{label} residual at the start: {got} vs MATLAB {want}"
            else:
                np.testing.assert_allclose(got, want, atol=1e-5,
                                           err_msg=f"{label} residual at the start")
            lm = _objective(fp, "levenberg-marquardt", double=False)
            want = _r(vc.initResidualLM.residual)
            _close(lm(_r(ir.params), _r(nm.tSeries)), want, f"{label} LM residual at the start",
                   atol=1e-4 * _scale(want))


def test_rf_types(session):
    """The seven rfTypes (quick prefit, nelder-mead) on Raw scan 1. MATLAB fits the divNorm
    model for gaussian-DoG-CSS (its parameter names are divNorm's): the port's calls here
    reproduce MATLAB's dispatch (_first; the voxels' calls follow the paramsInfo given), while
    its default fits pRF_DoG_CSS.m (test_dog_css_model_file)."""
    b = session["b"]
    part = b.get("rfTypes")
    if part is None or _err(part):
        pytest.skip("MATLAB's rfTypes part failed or missing")
    slow = os.environ.get("MRPY_SLOW_TESTS") == "1"
    stim = _stim(session, "Raw", 1)
    for c in _items(part.cases):
        rf_type = str(c.rfType)
        assert not _err(c), f"{rf_type}: MATLAB failed: {_err(c)}"
        fit0 = _first(session, c, "Raw", 1)
        _compare_first(fit0, c.first, f"Raw 1 {rf_type} first call")
        names = [str(s) for s in _items(c.first.paramsInfo.paramNames)]
        if rf_type == "gaussian-DoG-CSS":
            assert names == list(M.model_by_name("pRF_divNorm").param_names)
        voxels = _items(c.voxels) if slow else _items(c.voxels)[:2]
        for vc in voxels:
            label = f"Raw 1 {rf_type} [{int(_f(vc.x))} {int(_f(vc.y))} {int(_f(vc.z))}]"
            assert not _err(vc), f"{label}: MATLAB failed: {_err(vc)}"
            ts = F.percent_tseries_linear(_r(vc.tSeriesRaw))
            maxr, best, r = F.best_prefit(fit0.prefit.modelResponse, ts)
            _close_prefit_r(r, vc.prefitR, fit0, session, f"{label} prefit r")
            fp = _fit_fp(fit0, vc.fitParams, stim)
            info = {}
            fit = F.pRFFit(None, 1, int(_f(vc.x)), int(_f(vc.y)), int(_f(vc.z)), stim=stim,
                           concatInfo=fit0.concatInfo, prefit=fit0.prefit,
                           fitTypeParams=_ftp(c.fitTypeParams), tSeries=_r(vc.tSeriesRaw),
                           framePeriod=1.5, junkFrames=0.0, paramsInfo=fit0.paramsInfo,
                           disp=lambda s: None, optim_info=info)
            f = _objective(fp, "nelder-mead")
            _check_nm_fit(label, fit.params, fit.r2, vc, f, _scaled(ts),
                          _objective(fp, "nelder-mead", double=False),
                          port_exitflag=info.get("exitflag"))


def test_concatenation_hdr_and_css(session):
    """gaussian-hdr on the concatenation: MATLAB stops (an index error in getModelResidual's
    resample, the model of run 2 being as long as the run's end index); the port's matlab=True
    raises the same, its default fits. gaussian-css on two voxels."""
    b = session["b"]
    part = b.get("concatTypes")
    if part is None or _err(part):
        pytest.skip("MATLAB's concatTypes part failed or missing")
    for c in _items(part.cases):
        rf_type = str(c.rfType)
        if rf_type == "gaussian-hdr":
            assert "Index exceeds" in _err(c), f"MATLAB's gaussian-hdr on the concatenation: {_err(c)}"
            stim = _stim(session, "Concatenation", 1)
            from mrpytools.core.view import view_get, view_set
            v = session["v"]
            view_set(v, "curGroup", view_get(v, "groupNum", "Concatenation"))
            with pytest.raises(IndexError):
                F.pRFFit(v, 1, None, None, None, stim=stim, fitTypeParams=_ftp(c.fitTypeParams),
                         returnPrefit=True, disp=lambda s: None, matlab=True)
            continue
        assert not _err(c), f"{rf_type}: MATLAB failed: {_err(c)}"
        fit0 = _first(session, c, "Concatenation", 1)
        stim = _stim(session, "Concatenation", 1)
        for vc in _items(c.voxels):
            label = f"Concatenation {rf_type} [{int(_f(vc.x))} {int(_f(vc.y))} {int(_f(vc.z))}]"
            raw = _r(vc.tSeriesRaw)
            fp = _fit_fp(fit0, vc.fitParams, stim)
            info = {}
            fit = F.pRFFit(None, 1, int(_f(vc.x)), int(_f(vc.y)), int(_f(vc.z)), stim=stim,
                           concatInfo=fit0.concatInfo, prefit=fit0.prefit,
                           fitTypeParams=_ftp(c.fitTypeParams), tSeries=raw, framePeriod=1.5,
                           junkFrames=0.0, paramsInfo=fit0.paramsInfo, disp=lambda s: None,
                           optim_info=info)
            _check_nm_fit(label, fit.params, fit.r2, vc, _objective(fp, "nelder-mead"), _scaled(raw),
                          _objective(fp, "nelder-mead", double=False),
                          port_exitflag=info.get("exitflag"))


def test_probe_is_pRFFit(ref):
    """The probe (pRFFit.m with recorder lines) computed what the original pRFFit computes."""
    b = ref.get("b")
    if b is None or "original" not in b or _err(b.original):
        pytest.skip("no comparison of the probe with the original recorded")
    assert int(_f(b.original.prefitEqual)) == 1 and int(_f(b.original.fitEqual)) == 1


def _matlab_power_mask_bound(x, p, delta):
    """How far ``|x|**p`` can move when the drive x moves by up to ``delta``: |f(|x|+delta) -
    f(max(|x|-delta,0))| with f(t) = t**p (monotone for t >= 0)."""
    a = np.abs(x)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.abs((a + delta) ** p - np.maximum(a - delta, 0.0) ** p)


def test_dog_css_model_file(session):
    """models/pRF_DoG_CSS.m as MATLAB computes it, called directly (prffit_check's part B
    'dogCss': MATLAB's pRFFit never runs that file -- its 'gaussian-DoG-CSS' fits divNorm, which
    the paramsInfo of its first call recorded there confirms) on Raw scan 1's stimulus:
    setParams with the session's stimulus extents, getFitParams, the RF, the HRF, and
    getModelResponse for six parameter vectors. The products are single precision in both
    (stim.im is single), summed in another order: the drive (centre and surround responses
    weighted and summed) agrees to 1e-4 of its scale, as every model time course here, and the
    model -- the drive to the exponent -- within what that moves ``|drive|**exp``. Where MATLAB's
    power is complex (a negative drive, an exponent that is no integer) the port's default (the
    sign-preserving power, the user's decision of 2026-12-02) gives minus the magnitude of
    MATLAB's value, hypot(real, imag) = |drive|^exp, and the file's formula (matlab=True,
    literal_power=True) NaN -- but for frames whose drive is within that rounding of 0, whose
    sign the two may see differently (_check_dog_css). One run: the file's frame count
    (runTransition(1,2)) is right, so the port's default and matlab=True count alike."""
    b = session["b"]
    part = b.get("dogCss")
    if part is None or _err(part):
        pytest.skip("MATLAB's dogCss part failed or missing: "
                    f"{None if part is None else _err(part)}")
    assert "pRF_DoG_CSS" in str(part.which)
    names = [str(s) for s in _items(part.dispatchedParamNames)]
    assert names == list(M.model_by_name("pRF_divNorm").param_names), \
        "MATLAB's pRFFit was expected to run divNorm for 'gaussian-DoG-CSS'"
    # MATLAB's power as the literal transcription in tests/test_prf_models.py computes it
    base = _r(part.powerBase)
    z = np.array([complex(q) ** 0.7 if q < 0 else complex(q ** 0.7) for q in base])
    _close(z.real, part.powerReal, "power(base, 0.7) real", rtol=1e-14, atol=1e-15)
    _close(z.imag, part.powerImag, "power(base, 0.7) imaginary", rtol=1e-14, atol=1e-15)
    assert int(_f(part.power3IsReal)) == 1
    _close(base ** 3, part.power3Real, "power(base, 3)", rtol=1e-15)
    stim = _stim(session, "Raw", 1)
    sc = part.stimChecks
    for i, (shape, s, w) in enumerate(_stim_checks(stim)):
        assert list(shape) == [int(q) for q in _f(sc.sz)[i]], "Raw 1 stimulus size"
        assert s == _r(sc.sum)[i] and w == _r(sc.weighted)[i], "Raw 1 stimulus differs"
    fp = _struct(part.fitTypeParams)
    fp.rfType = "gaussian-DoG-CSS"
    fp.stim = stim
    fp.stimX, fp.stimY, fp.stimT = stim[0].x, stim[0].y, stim[0].t
    fp.stimExtents = _f(part.stimExtents).reshape(1, -1)
    fp.concatInfo = _struct(part.concatInfo)
    model = M.model_by_name("pRF_DoG_CSS")
    sp = model.set_params(fp.copy(deep=False))
    want = part.setParams
    assert [str(s) for s in _items(want.paramNames)] == list(sp.paramNames)
    assert [str(s) for s in _items(want.paramDescriptions)] == list(sp.paramDescriptions)
    for field in ("paramIncDec", "paramMin", "paramMax", "minParams", "maxParams", "initParams"):
        _close(sp[field], want[field], f"pRF_DoG_CSS setParams {field}")
    stim_dt = float(_f(part.stimDeltaT))
    assert M.median(np.diff(_r(fp.stimT))) == stim_dt
    op = M.StimOperator(stim)
    for c in _items(part.cases):
        prm = _r(c.params)
        label = f"pRF_DoG_CSS {prm}"
        assert not _err(c), f"{label}: MATLAB failed: {_err(c)}"
        pp = model.get_fit_params(fp, prm)
        for k, val in c.p.items():
            if k == "canonical":
                for kk, vv in val.items():
                    if isinstance(vv, str):
                        assert pp.canonical[kk] == vv, (label, kk)
                    elif not is_empty(vv):
                        _close(pp.canonical[kk], vv, f"{label} p.canonical.{kk}")
            elif isinstance(val, str):
                assert pp[k] == val, (label, k)
            else:
                _close(pp[k], val, f"{label} p.{k}")
        rf = M.make_rf_gaussian(pp, fp)
        np.testing.assert_allclose(rf.sum(), float(_f(c.rfModelSum)), rtol=1e-12, err_msg=label)
        hrf = H.get_canonical_hrf(pp.canonical, stim_dt)
        _close(hrf.hrf, c.hrf, f"{label} hrf", rtol=1e-12, atol=1e-15)
        # the drive, in double (the reference for where a sign can flip)
        drive, delta = _dog_css_drive(fp, rf, hrf, pp, 1, False, 1e-4)
        want = _r(c.real) + 1j * _r(c.imag)
        assert want.size == drive.size, f"{label}: {drive.size} frames vs MATLAB {want.size}"
        assert int(np.sum(_r(c.imag) != 0)) == int(_f(c.nComplex))
        for matlab in (False, True):
            got = model.get_model_response(fp, rf, hrf, pp, 1, op, matlab=matlab)[0]
            assert got.shape == drive.shape, (label, matlab)
            _check_dog_css(got, want, drive, delta, pp.exp, f"{label} matlab={matlab}",
                           literal=matlab)
        # the file's power by its switch alone (models.DOG_CSS_LITERAL_POWER, pRFFit's
        # literal_power): as matlab=True on one run
        got = model.get_model_response(fp, rf, hrf, pp, 1, op, literal_power=True)[0]
        _check_dog_css(got, want, drive, delta, pp.exp, f"{label} literal", literal=True)
