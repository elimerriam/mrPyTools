"""Tests of the port's own nested start (the option nestedStart; the user's decision of 2026-12-04,
notes/08: divNorm-neural's fits ended below the circular Gaussian they contain in up to 8 % of the
model-recovery simulation's folds): a model that contains the Gaussian as a special case is also
fitted from the Gaussian's fitted point, and the better end is kept.

1. The hook (models.nested_point, Model.nested_params): for every model that contains the
   Gaussian -- gaussian-hdr (the canonical HRF's timelag and tau), gaussian-css (exponent 1),
   gaussian-diffs and gaussian-divs (surround gain 0), gaussian-DoG-CSS (surround amplitude 0,
   exponent 1), divNorm and divNorm-neural (surround gain 0), gaussian-elliptical (a circle) --
   the model's time course at its nested point is pRF_gaussian's up to scale and offset, both
   through pRFFit's getModelResponse (scaled to one series): bit for bit for all but the two
   divNorms, whose ``(gc*p+ + ac)/dc - ac/dc`` rounds (within 1e-12 of the scale; measured
   3e-14 with a concatenation's filtering); a single scan and a concatenation, the canonical HRF
   and library kernels, single and double products. None for pRF_gaussian itself and wherever a
   model computes other frames than the Gaussian (with matlab=True the junk frames a model file
   drops and pRF_gaussian.m keeps; by default every model drops the same). The point lies inside
   the model's default constraints (on a bound for the surround gains, DoG-CSS's surround
   amplitude and the elliptical sigmaRatio: documented).
2. pRFFit (``nested``): a synthetic voxel whose usual start ends in a local optimum below the
   Gaussian (divNorm-neural with the GLMsingle library, levenberg-marquardt, quick prefit, bars
   in eight directions) is fixed by the nested start; the kept fit's r2 is at least the
   Gaussian's (rounding aside) for every model with a hook on noisy voxels; with the library
   each end is re-checked against the 20 HRFs before the two are compared (a voxel where that
   order decides; the kept fit never below the usual start's fit alone); ties keep the usual
   start's end (and the NaN rules); without ``nested`` nothing changes; nelder-mead from the
   nested point (documented: it leaves the bounds); the clipping flag only where the clipped
   point is no longer the Gaussian; the Gaussian fitted with the model's HRF (canonicalFunction);
   the elliptical's Gaussian started off its one-pixel floor.
3. The option: its values and 'auto' (on for divNorm-neural with levenberg-marquardt or
   nelder-mead-bnd only), pRFGUI's row, the driver (d.nestedStartWon, the notes and warnings,
   'auto' leaving MATLAB's models and 'gaussian-elliptical' as they were, the FitPool with two
   worker processes equal to the in-process fits, Continue -- prefit-only runs, an analysis whose
   view and file disagree -- and saveAnalysis' Merge), crossval (the Gaussian fitted once per fold
   for two models, from the training runs only; the worker-pool path; a shared Gaussian plan
   checked).

The driver-level differential checks against the source before this option and before its
review fixes (every MATLAB rfType and 'gaussian-elliptical' under 'auto', both hrfTypes, the three
algorithms) are scratch scripts of the sessions that made them (docs/differences.md, "the port's
own option nestedStart").
"""

import os

import numpy as np
import pytest

from mrpytools.analysis.prf import crossval as CV
from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import fit as F
from mrpytools.analysis.prf import gui as G
from mrpytools.analysis.prf import hrflibrary as HL
from mrpytools.analysis.prf import merge as MG
from mrpytools.analysis.prf import models as M
from mrpytools.analysis.prf import pool as P
from mrpytools.analysis.prf import stimulus as S
from mrpytools.core.mlr import close_session, mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.io.matfile import MatStruct, as_list, loadmat
from test_prf_driver import _add_roi, _continue_params, make_mini_session, quick_params
from test_prf_elliptical import bars
from test_prf_lean import ftp, layout, quiet, single_ci

LIB = HL.LIBRARY
NM, LM, NMB = "nelder-mead", "levenberg-marquardt", "nelder-mead-bnd"
DNN = "divNorm-neural"
#: every rfType whose model contains the Gaussian (all but 'gaussian')
NESTING = ("gaussian-hdr", "gaussian-css", "gaussian-diffs", "gaussian-divs", "gaussian-DoG-CSS",
           "divNorm", "gaussian-elliptical", DNN)


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def fit_params(rf, op, ci, alg, matlab=False, **extra):
    """fitParams as the voxels' pRFFit calls have them (the concatInfo passed in: isConcat)."""
    fp = MatStruct()
    for k, v in ftp(rfType=rf, algorithm=alg, **extra).items():
        fp[k] = v
    fp.stim = op.stim
    c = ci.copy(deep=False)
    c.isConcat = True
    fp.concatInfo = c
    fp.framePeriod = 1.5
    fp.optimDisplay = "off"
    fp.dispFit = 0
    F.set_fit_params(fp, disp=quiet, matlab=matlab)
    return fp


def response(rf, P, op, ci, ts, hrf, k, alg, matlab=False):
    """pRFFit's getModelResponse of ``rf`` at ``P``: the model scaled to the series ``ts``."""
    kw = {"hrfIndex": float(k)} if hrf == LIB else {}
    fit = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=ci, getModelResponse=1,
                   params=np.asarray(P, float).reshape(1, -1),
                   fitTypeParams=ftp(rfType=rf, algorithm=alg, hrfType=hrf),
                   tSeries=np.asarray(ts, float).reshape(-1, 1), framePeriod=1.5, junkFrames=0.0,
                   matlab=matlab, disp=quiet, warn=quiet, **kw)
    return np.ravel(fit.modelResponse)


def course(rf, P, op, ci, alg, hrf=None, k=None):
    """The unscaled model time course (getModelResidual's justGetModel) in double."""
    fp = fit_params(rf, op, ci, alg)
    ctx = F._Ctx(False, quiet, quiet, None)
    ctx.given_op = op
    if hrf == LIB:
        ctx.hrf_type, ctx.hrf_index = LIB, k
    return F._model_time_courses(np.asarray(P, float), fp, ctx, double=True)[0][0]


_CORE = {}


def core(rf, alg, hrf, quick=1):
    """Bars in eight directions (33 x 33 pixels of 0.625 deg, 108 frames, single precision):
    (op, ci, the model's fitTypeParams and first call, the Gaussian's fitTypeParams and first
    call -- fit.nested_fit_type_params, fit.nested_params_info -- as the driver makes them)."""
    key = (rf, alg, hrf, quick)
    if key not in _CORE:
        stim = bars(dtype=np.float32)
        ci = single_ci(stim[0].im.shape[2])
        op = M.prepare_stim(stim, double=F.fit_in_double(ftp(algorithm=alg)))
        mt = ftp(rfType=rf, algorithm=alg, hrfType=hrf, quickPrefit=quick)
        first = F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci, concatInfoIsOwn=True,
                         fitTypeParams=mt, returnPrefit=True, framePeriod=1.5, junkFrames=0.0,
                         disp=quiet, warn=quiet)
        gt = F.nested_fit_type_params(mt)
        gfirst = F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci,
                          concatInfoIsOwn=True, fitTypeParams=gt, returnPrefit=True,
                          framePeriod=1.5, junkFrames=0.0,
                          paramsInfo=F.nested_params_info(first.paramsInfo),
                          model=M.GAUSSIAN_MODEL, disp=quiet, warn=quiet)
        _CORE[key] = (op, ci, mt, first, gt, gfirst)
    return _CORE[key]


def gaussian_voxel(op, ci, alg, hrf, P, k, noise, seed):
    """A noisy voxel made with the circular Gaussian at ``P`` (library kernel ``k``)."""
    m = course("gaussian", P, op, ci, alg, hrf, k)
    return 100 + m / np.std(m) + np.random.default_rng(seed).normal(0, noise, m.size)


def fit_pair(rf, alg, hrf, ts, quick=1, **kw):
    """The voxel's Gaussian fit and the model's with it as the nested start (optim_info)."""
    op, ci, mt, first, gt, gfirst = core(rf, alg, hrf, quick)
    g = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=first.concatInfo,
                 prefit=gfirst.prefit, fitTypeParams=gt, tSeries=ts, framePeriod=1.5,
                 junkFrames=0.0, paramsInfo=gfirst.paramsInfo, model=M.GAUSSIAN_MODEL,
                 disp=quiet, warn=quiet)
    info = {}
    f = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=first.concatInfo,
                 prefit=first.prefit, fitTypeParams=mt, tSeries=ts, framePeriod=1.5,
                 junkFrames=0.0, paramsInfo=first.paramsInfo, disp=quiet, warn=quiet,
                 nested=g, optim_info=info, **kw)
    return g, f, info


def usual_r2(info, ts, alg):
    """The usual start's end's r2, from its objective (optim_info 'nestedValues': with the
    library after its re-check) and the series as pRFFit treats it (percentTSeries)."""
    f_u = info["nestedValues"][0]
    if alg == LM:
        return lm_r2(f_u, ts)
    return f_u ** 2


def lm_r2(f, ts):
    """levenberg-marquardt's r2 from its objective (the residual's sum of squares) and the
    voxel's series as pRFFit treats a single scan's (percentTSeries)."""
    t = F.percent_tseries_linear(np.ravel(ts))
    return 1 - f / np.sum((t - t.mean()) ** 2)


# ----------------------------------------------------------------------------------------------
# 1. the hook
# ----------------------------------------------------------------------------------------------
def test_which_models_nest_the_gaussian():
    """Every model but pRF_gaussian has a nested point (Model.nests_gaussian); the points: the
    start vector with the Gaussian's x, y and |width| and the model's own values (css 1; the
    surround gains 0; DoG-CSS's B2 0 and exponent 1; divNorm's gs 0; a circle). Non-finite
    Gaussian parameters, a non-positive start gain or divisive constant: None."""
    assert [r for r in M.RF_TYPES if M.get_model(r).nests_gaussian] == list(NESTING)
    assert not M.model_by_name(M.GAUSSIAN_MODEL).nests_gaussian
    assert M.get_model("gaussian-DoG-CSS", True).name == "pRF_divNorm"
    stim, ci = layout("single", np.float64)
    op = M.prepare_stim(stim)
    g = [1.5, -2.0, -1.25]                          # (a negative width: nelder-mead's, the same RF)
    want = {"gaussian-hdr": [1.5, -2.0, 1.25, 1.0, 0.6],
            "gaussian-css": [1.5, -2.0, 1.25, 1.0],
            "gaussian-diffs": [1.5, -2.0, 1.25, 2.0, 1.0, 0.0],
            "gaussian-divs": [1.5, -2.0, 1.25, 2.0, 0.0],
            "gaussian-DoG-CSS": [1.5, -2.0, 1.25, 4.0, 1.0, 0.0, 1.0],
            "divNorm": [1.5, -2.0, 1.25, 4.0, 1.0, 0.0, 10.0, 100.0],
            "gaussian-elliptical": [1.5, -2.0, 1.25, 1.0, 0.0],
            DNN: [1.5, -2.0, 1.25, 4.0, 1.0, 0.0, 10.0, 100.0]}
    for rf in NESTING:
        fp = fit_params(rf, op, ci, LM)
        np.testing.assert_array_equal(M.nested_point(M.get_model(rf), fp, g), want[rf], err_msg=rf)
        assert M.nested_point(M.get_model(rf), fp, [np.nan, 0, 1]) is None
        assert M.nested_point(M.get_model(rf), fp, [0, 1]) is None
    fp = fit_params("gaussian", op, ci, LM)
    assert M.nested_point(M.GAUSSIAN_MODEL, fp, g) is None
    for rf, k in (("divNorm", 4), (DNN, 4), (DNN, 7), ("gaussian-diffs", 4),
                  ("gaussian-DoG-CSS", 4)):
        fp = fit_params(rf, op, ci, LM)
        init = np.ravel(fp.initParams).copy()
        init[k] = 0.0
        assert M.nested_point(M.get_model(rf), fp, g, init) is None, (rf, k)


@pytest.mark.parametrize("lay", ["single", "concat"])
def test_nested_point_is_the_gaussian(lay):
    """At its nested point every model's time course is pRF_gaussian's up to scale and offset:
    pRFFit's getModelResponse (the model scaled to one series) of the two equal -- bit for bit
    but for the two divNorms (rounding of (gc*p+ + ac)/dc - ac/dc: within 1e-12 of the scale) --,
    for both precisions of the stimulus products (nelder-mead's single, levenberg-marquardt's
    double), the canonical HRF and library kernels (gaussian-hdr: the canonical only), and
    MATLAB's dispatch of 'gaussian-DoG-CSS' (pRF_divNorm); the point lies within the model's
    default constraints."""
    rng = np.random.default_rng(3)
    for alg in (NM, LM):
        stim, ci = layout(lay, np.float32)
        op = M.prepare_stim(stim, double=F.fit_in_double(ftp(algorithm=alg)))
        for rf, matlab in [(r, False) for r in NESTING] + [("gaussian-DoG-CSS", True)]:
            fp = fit_params(rf, op, ci, alg, matlab)
            model = M.get_model(rf, matlab)
            for hrf in ("canonical", LIB):
                if hrf == LIB and model.hrf_fitted:
                    continue
                g = np.array([rng.uniform(-5, 5), rng.uniform(-3, 3), rng.uniform(0.8, 3)])
                P = M.nested_point(model, fp, g, matlab=matlab)
                lo, hi = np.ravel(fp.minParams), np.ravel(fp.maxParams)
                assert np.all(P >= lo) and np.all(P <= hi), (rf, P, lo, hi)
                k = int(rng.integers(1, 21))
                m = course("gaussian", g, op, ci, alg, hrf, k)
                ts = 100 + m / np.std(m) + rng.normal(0, 0.5, m.size)
                a = response("gaussian", g, op, ci, ts, hrf, k, alg, matlab)
                b = response(rf, P, op, ci, ts, hrf, k, alg, matlab)
                if model.name in ("pRF_divNorm", "pRF_divNormNeural"):
                    scale = np.abs(a - a.mean()).max()
                    assert np.abs(a - b).max() <= 1e-12 * scale, (rf, alg, hrf, lay)
                else:
                    np.testing.assert_array_equal(a, b, err_msg=str((rf, alg, hrf, lay)))


def test_no_nested_point_where_frames_differ():
    """A concatenation whose stimulus has junk frames: by default every model drops the runs'
    totalJunkedFrames (models.Model.junk), pRF_gaussian too, so every model contains the Gaussian
    there -- a nested point for each, and fit.nested_start_applies says so for the voxels' calls
    (fit.voxel_concat_info: isConcat true; a scan's own junk frames added to totalJunkedFrames).
    With matlab=True each file's own rule (models.Model.file_junk): pRF_gaussian drops none, so
    every model that drops them (gaussian-css, -diffs, -divs: junkFrames; gaussian-hdr,
    -DoG-CSS, the divNorms: totalJunkedFrames) does not contain the Gaussian there -- no nested
    point --, 'gaussian-elliptical' (pRF_gaussian's rule: none) does."""
    stim, ci = layout("junk", np.float64)
    op = M.prepare_stim(stim)
    for rf in NESTING:
        fp = fit_params(rf, op, ci, LM)
        assert M.nested_point(M.get_model(rf), fp, [1.0, 1.0, 1.5]) is not None, rf
        assert F.nested_start_applies(ftp(rfType=rf, nestedStart="on"), M.prf_model_name(rf), op,
                                      ci)
        got = M.nested_point(M.get_model(rf), fp, [1.0, 1.0, 1.5], matlab=True)
        assert (got is not None) == (rf == "gaussian-elliptical"), rf
        assert F.nested_start_applies(ftp(rfType=rf, nestedStart="on"), M.prf_model_name(rf), op,
                                      ci, matlab=True) == (rf == "gaussian-elliptical")
    stim, ci = layout("single", np.float64)
    for rf in NESTING:
        for matlab in (False, True):
            assert F.nested_start_applies(ftp(rfType=rf, nestedStart="on"), M.prf_model_name(rf),
                                          stim, ci, matlab=matlab)
        # (a single scan's own junk frames, added to totalJunkedFrames: by default every model
        # drops them; with matlab=True only the files that drop totalJunkedFrames, which then
        # differ from pRF_gaussian.m's none)
        assert F.nested_start_applies(ftp(rfType=rf, nestedStart="on"), M.prf_model_name(rf),
                                      stim, ci, 2.0), rf
        drops_total = M.prf_model_name(rf) in ("pRF_gaussianhdr", "pRF_DoG_CSS", "pRF_divNorm",
                                               "pRF_divNormNeural")
        assert F.nested_start_applies(ftp(rfType=rf, nestedStart="on"), M.prf_model_name(rf),
                                      stim, ci, 2.0, matlab=True) == (not drops_total), rf
    vci = F.voxel_concat_info(ci, 2.0)
    assert vci.isConcat is True and float(np.ravel(vci.totalJunkedFrames)[0]) == 2.0
    assert not ci.get("totalJunkedFramesIncludesJunked")


# ----------------------------------------------------------------------------------------------
# 2. pRFFit
# ----------------------------------------------------------------------------------------------
def test_a_local_optimum_fixed():
    """divNorm-neural with the GLMsingle library (levenberg-marquardt, quick prefit) on a noisy
    Gaussian voxel (x -2.5, y 2.5, SD 1 deg, library HRF 3, noise 0.9 times the signal's SD,
    seed 12): its usual start ends 0.028 below the Gaussian's r2 (a local optimum: the same end
    with the lean objective on and off), and the plain fit -- that end and the library's
    re-check, which refits it with another HRF -- 0.020 below; from the nested start the model
    reaches the Gaussian's r2 or more, and that end is kept (nestedStartWon 1, optim_info's
    fields). The usual end compared is the plain fit's, re-check included."""
    op, ci, mt, first, gt, gfirst = core(DNN, LM, LIB)
    ts = gaussian_voxel(op, ci, LM, LIB, [-2.5, 2.5, 1.0], 3, 0.9, 12)
    g, f, info = fit_pair(DNN, LM, LIB, ts)
    r2u = usual_r2(info, ts, LM)
    assert r2u < g.r2 - 0.01, (r2u, g.r2)
    assert f.r2 >= g.r2 - 1e-12 and f.nestedStartWon == 1.0
    assert info["nestedStartWon"] is True and not info["nestedStartClipped"]
    assert info["gaussianR2"] == g.r2 and info["nestedHrfIndex"] == int(g.hrfIndex)
    P0 = info["nestedStart"]
    gp = np.ravel(g.params)
    assert list(P0[:3]) == [gp[0], gp[1], abs(gp[2])]
    assert P0[5] == 0.0 and P0[4] == 1.0 and P0[6] == 10.0 and P0[7] == 100.0
    assert info["nested"]["exitflag"] is not None and info["nested"]["lean"] is not None
    assert "hrfRecheckValues" in info["nested"] and info["hrfIndex"] == f.hrfIndex
    pinfo = {}
    plain = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=first.concatInfo,
                     prefit=first.prefit, fitTypeParams=mt, tSeries=ts, framePeriod=1.5,
                     junkFrames=0.0, paramsInfo=first.paramsInfo, disp=quiet, warn=quiet,
                     optim_info=pinfo)
    assert "nestedStartWon" not in plain and "nestedValues" not in pinfo
    # (the usual start's end is the plain fit's, its re-check included -- which refits it with
    # another HRF, still below the Gaussian --, bit for bit)
    assert pinfo["resnorm"] == info["resnorm"] and pinfo["hrfRefit"] and info["hrfRefit"]
    np.testing.assert_array_equal(info["hrfRecheckValues"], pinfo["hrfRecheckValues"])
    assert usual_r2(info, ts, LM) == pytest.approx(plain.r2, abs=1e-10)
    assert plain.r2 < g.r2 - 0.01 < f.r2
    _g, _f, info2 = fit_pair(DNN, LM, LIB, ts, lean=False)     # (the same optimum without it)
    assert usual_r2(info2, ts, LM) == pytest.approx(r2u, abs=1e-4)


#: (rfType, algorithm, hrfType) of the noisy-voxel check: every model with a nested point under
#: levenberg-marquardt, nelder-mead-bnd for the two of the comparison, and plain nelder-mead for
#: both of them (divNorm-neural's with the canonical HRF: its fits leave the bounds there, the
#: guarantee holds all the same -- test_nelder_mead_from_the_nested_point)
KEPT_CASES = [(rf, LM, LIB if rf != "gaussian-hdr" else "canonical") for rf in NESTING] + \
    [("gaussian-css", NM, "canonical"), (DNN, NM, "canonical"), (DNN, NMB, LIB),
     ("gaussian-css", NMB, LIB)]


@pytest.mark.parametrize("rf,alg,hrf", KEPT_CASES)
def test_kept_fit_never_below_the_gaussian(rf, alg, hrf):
    """On noisy Gaussian voxels (two per case) the kept fit's r2 is at least the Gaussian's
    (1e-9: rounding) -- every optimizer only accepts improvements of its start, and the nested
    point is the Gaussian's fit --, and nestedStartWon says which end was kept: 1 exactly where
    the nested end's objective is the lower."""
    op, ci, mt, first, gt, gfirst = core(rf, alg, hrf)
    for seed, (P, k) in enumerate((([1.5, -3.5, 2.0], 16), ([-4.0, 1.0, 1.25], 7))):
        ts = gaussian_voxel(op, ci, alg, hrf, P, k, 0.9, 100 + seed)
        g, f, info = fit_pair(rf, alg, hrf, ts)
        assert f.r2 >= g.r2 - 1e-9, (rf, alg, f.r2, g.r2)
        f_u, f_n = info["nestedValues"]
        assert f.nestedStartWon == (1.0 if f_n < f_u else 0.0)


def _seeded_gaussian_voxels(op, ci, alg, hrf, which, seed=7):
    """The voxels ``which`` (indices) of a seeded sequence of noisy Gaussian voxels: centres
    within +-7 deg, SD 0.6-3 deg, a random library HRF, noise 0.6-1.5 times the signal's SD."""
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(max(which) + 1):
        P = [rng.uniform(-7, 7), rng.uniform(-7, 7), rng.uniform(0.6, 3)]
        k = int(rng.integers(1, 21))
        noise = rng.uniform(0.6, 1.5)
        if i in which:
            out[i] = gaussian_voxel(op, ci, alg, hrf, P, k, noise, 1000 + i)
    return out


def test_nelder_mead_from_the_nested_point():
    """divNorm-neural with plain nelder-mead and the nested start (what 'on' gives; 'auto' leaves
    it off with nelder-mead: test_setting_and_auto, test_driver_messages): the kept fit is still
    at least the Gaussian's -- fminsearch only accepts improvements of its start -- but nelder-mead
    ignores the constraints, and the nested point puts the surround gain on its bound (0), so
    its fits leave them. Documented on four voxels of a seeded sequence (canonical HRF, quick
    prefit; the sandbox's numbers, 2026-12-04): the kept surround gains -2.2, -6e-7, -5e-3 and
    8.0, the two negative ones near 0 the nested start's ends (from the usual start +3e-6 and
    -5e-9); in 30 such voxels the kept fits had negative surround gains in 11 against 6 without
    the nested start (the reviewer's runs: 10-14 against 1-4), divisive constants of 0 or less
    in 2 against 1. levenberg-marquardt and nelder-mead-bnd keep both at 0 or more."""
    op, ci, mt, first, gt, gfirst = core(DNN, NM, "canonical")
    voxels = _seeded_gaussian_voxels(op, ci, NM, "canonical", (8, 9, 10, 11))
    gains, consts = [], []
    for i, ts in voxels.items():
        g, f, info = fit_pair(DNN, NM, "canonical", ts)
        assert f.r2 >= g.r2 - 1e-9, (i, f.r2, g.r2)
        f_u, f_n = info["nestedValues"]
        assert f.nestedStartWon == (1.0 if f_n < f_u else 0.0)
        P = np.ravel(f.params)
        gains.append(P[5])
        consts.append(P[7])
    assert min(gains) < 0 or min(consts) <= 0, (gains, consts)       # (outside the bounds)
    # levenberg-marquardt from the same point keeps the bounds
    op2, ci2, mt2, first2, gt2, gfirst2 = core(DNN, LM, "canonical")
    for i, ts in _seeded_gaussian_voxels(op2, ci2, LM, "canonical", (9, 10)).items():
        _g, f, _info = fit_pair(DNN, LM, "canonical", ts)
        P = np.ravel(f.params)
        assert P[5] >= 0 and P[7] >= 0, (i, P)


#: voxels of verify-order cases (seeded as below: parameters from default_rng(5000 + i), noise
#: from 9000 + i): divNorm-neural with the library, levenberg-marquardt, quick prefit, whose
#: nested end is the lower before the library's re-check and the higher after it -- the order
#: the ends were compared in before 2026-12-04's fix kept a fit below the plain fit (by 0.0034
#: and 0.0065 in r2); 2 of 60 such voxels, 0 since
ORDER_CASES = (4, 31)


def test_the_ends_compared_after_the_recheck():
    """With the GLMsingle library each end is re-checked against the 20 HRFs (at most one refit)
    before the two are compared: on voxels where the nested end is the better before the
    re-checks (its optimizer's resnorm below the usual start's) and the usual end after them
    (its re-check found a better HRF and refitted), the usual end is kept -- the fit is the plain
    fit's, bit for bit, above what comparing first would have kept (the nested end after its
    re-check: optim_info's 'nestedValues'). On every voxel tried the kept fit is never below the
    plain fit (the usual start alone, re-check included)."""
    op, ci, mt, first, gt, gfirst = core(DNN, LM, LIB)
    for i in ORDER_CASES + (0, 1):
        rng = np.random.default_rng(5000 + i)
        P = [rng.uniform(-7, 7), rng.uniform(-7, 7), rng.uniform(0.6, 3)]
        k = int(rng.integers(1, 21))
        ts = gaussian_voxel(op, ci, LM, LIB, P, k, rng.uniform(0.6, 1.5), 9000 + i)
        g, f, info = fit_pair(DNN, LM, LIB, ts)
        pinfo = {}
        plain = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=first.concatInfo,
                         prefit=first.prefit, fitTypeParams=mt, tSeries=ts, framePeriod=1.5,
                         junkFrames=0.0, paramsInfo=first.paramsInfo, disp=quiet, warn=quiet,
                         optim_info=pinfo)
        assert f.r2 >= plain.r2 - 1e-12 and f.r2 >= g.r2 - 1e-9, (i, f.r2, plain.r2, g.r2)
        assert info["resnorm"] == pinfo["resnorm"]          # (the usual end is the plain fit's)
        if i in ORDER_CASES:
            assert info["nested"]["resnorm"] < pinfo["resnorm"] - 0.1     # (before: nested)
            f_u, f_n = info["nestedValues"]
            assert f_u < f_n and f.nestedStartWon == 0.0                  # (after: the usual)
            assert pinfo["hrfRefitKept"]
            np.testing.assert_array_equal(f.params, plain.params)
            assert f.r2 == plain.r2 and f.hrfIndex == plain.hrfIndex
            assert f.r2 > lm_r2(f_n, ts) + 1e-3                            # (what came first)


def test_ties_keep_the_usual_fit(monkeypatch):
    """The two ends compared by the optimizer's objective as getModelResidual computes it: a tie
    keeps the usual start's end -- the fit is then the plain fit's, bit for bit (the re-check
    included) --, a NaN nested end too; a NaN usual end gives way to a finite nested one."""
    op, ci, mt, first, gt, gfirst = core(DNN, LM, LIB)
    ts = gaussian_voxel(op, ci, LM, LIB, [-2.5, 2.5, 1.0], 3, 0.9, 12)
    plain = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=first.concatInfo,
                     prefit=first.prefit, fitTypeParams=mt, tSeries=ts, framePeriod=1.5,
                     junkFrames=0.0, paramsInfo=first.paramsInfo, disp=quiet, warn=quiet)
    real = F._residual_value
    for values, won in (((0.5, 0.5), 0.0), ((0.5, np.nan), 0.0), ((np.nan, 0.5), 1.0)):
        calls = []

        def fake(P, series, fp, algorithm, ctx, hrf_index=None, _v=values):
            calls.append(1)
            return _v[len(calls) - 1] if len(calls) <= 2 else real(P, series, fp, algorithm,
                                                                    ctx, hrf_index)

        monkeypatch.setattr(F, "_residual_value", fake)
        _g, f, info = fit_pair(DNN, LM, LIB, ts)
        monkeypatch.setattr(F, "_residual_value", real)
        assert f.nestedStartWon == won, values
        if won == 0.0:
            np.testing.assert_array_equal(f.params, plain.params)
            assert f.r2 == plain.r2 and f.hrfIndex == plain.hrfIndex


def test_nested_parts_and_clipping():
    """``nested`` as a struct, a dict or a parameter vector; with the library the Gaussian's
    hrfIndex is required (ValueError); a nested point beyond a bound of an algorithm with
    constraints is moved onto it (recorded); prefitOnly and getModelResponse ignore it."""
    p, k, r2 = F.nested_parts(MatStruct(params=np.array([[1.0, 2.0, 3.0]]), hrfIndex=4.0,
                                        r2=0.5))
    assert list(p) == [1, 2, 3] and k == 4 and r2 == 0.5
    p, k, r2 = F.nested_parts({"params": [1.0, 2.0, 3.0], "hrfIndex": None})
    assert list(p) == [1, 2, 3] and k is None and r2 is None
    p, k, r2 = F.nested_parts([1.0, 2.0, 3.0])
    assert list(p) == [1, 2, 3] and k is None and r2 is None
    op, ci, mt, first, gt, gfirst = core(DNN, LM, LIB)
    ts = gaussian_voxel(op, ci, LM, LIB, [1.0, 1.0, 1.5], 9, 0.5, 1)
    with pytest.raises(ValueError, match="hrfIndex"):
        F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=first.concatInfo,
                 prefit=first.prefit, fitTypeParams=mt, tSeries=ts, framePeriod=1.5,
                 junkFrames=0.0, paramsInfo=first.paramsInfo, disp=quiet, warn=quiet,
                 nested=[1.0, 1.0, 1.5])
    op, ci, mt, first, gt, gfirst = core("gaussian-css", LM, "canonical")
    info = first.paramsInfo.copy(deep=False)
    lo = np.ravel(info.minParams).copy()
    lo[3] = 1.5                                     # (css >= 1.5: its nested 1 is outside)
    info.minParams = lo.reshape(1, -1)
    got = {}
    f = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=first.concatInfo,
                 prefit=first.prefit, fitTypeParams=mt, tSeries=ts, framePeriod=1.5,
                 junkFrames=0.0, paramsInfo=info, disp=quiet, warn=quiet,
                 nested=[1.0, 1.0, 1.5], optim_info=got)
    assert got["nestedStartClipped"] and got["nestedStart"][3] == 1.5
    assert np.ravel(f.params)[3] >= 1.5
    pre = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=first.concatInfo,
                   prefit=first.prefit, fitTypeParams=dict(mt, prefitOnly=1), tSeries=ts,
                   framePeriod=1.5, junkFrames=0.0, paramsInfo=first.paramsInfo, disp=quiet,
                   warn=quiet, nested=[1.0, 1.0, 1.5])
    assert "nestedStartWon" not in pre
    # a move that does not change the nested time course is no clipping of it: pRF_elliptical's
    # theta at sigmaRatio 1 (a range of theta that excludes 0), gaussian-divs' surround ratio at
    # surround gain 0 (a minimum of 3: its start value 2 excluded)
    for rf, k, lo_k, hi_k in (("gaussian-elliptical", 4, 0.5, 1.0),
                              ("gaussian-divs", 3, 3.0, None)):
        op, ci, mt, first, gt, gfirst = core(rf, LM, "canonical")
        info = first.paramsInfo.copy(deep=False)
        lo, hi = np.ravel(info.minParams).copy(), np.ravel(info.maxParams).copy()
        lo[k] = lo_k
        if hi_k is not None:
            hi[k] = hi_k
        info.minParams, info.maxParams = lo.reshape(1, -1), hi.reshape(1, -1)
        got = {}
        f = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=first.concatInfo,
                     prefit=first.prefit, fitTypeParams=mt, tSeries=ts, framePeriod=1.5,
                     junkFrames=0.0, paramsInfo=info, disp=quiet, warn=quiet,
                     nested=[1.0, 1.0, 1.5], optim_info=got)
        assert not got["nestedStartClipped"], rf
        assert lo_k <= np.ravel(f.params)[k] and (hi_k is None or np.ravel(f.params)[k] <= hi_k)


def _model_response(fit_type_params, P, op, ci, ts):
    """pRFFit's getModelResponse with ``fit_type_params`` at ``P`` (the model scaled to ``ts``)."""
    fit = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=ci, getModelResponse=1,
                   params=np.asarray(P, float).reshape(1, -1), fitTypeParams=fit_type_params,
                   tSeries=np.asarray(ts, float).reshape(-1, 1), framePeriod=1.5, junkFrames=0.0,
                   disp=quiet, warn=quiet)
    return np.ravel(fit.modelResponse)


def test_the_gaussian_takes_the_model_hrf():
    """fitParams' canonicalFunction / canonicalParams (a script's: MATLAB's mlrRunPRF.m sets
    'rmHrfTwoGammas'), which pRF_gaussian -- and the port's pRF_elliptical -- use and the other
    models ignore: the nested start's Gaussian (fit.nested_fit_type_params) drops them unless the
    model uses them, so that at the nested point the model's time course is that Gaussian's
    (gaussian-css bit for bit, divNorm-neural within 1e-12 of the scale, gaussian-elliptical --
    which keeps them -- bit for bit); kept as they were, the Gaussian's would differ by 39 % of
    the scale (the review's 37 %). A gaussian-css fit with the field set keeps a fit at least that
    Gaussian's."""
    extra = dict(canonicalFunction="rmHrfTwoGammas",
                 canonicalParams=np.array([[5.4, 5.2, 10.8, 7.35, 0.35]]))
    stim, ci = layout("single", np.float64)
    op = M.prepare_stim(stim, double=True)
    g = np.array([1.0, -1.5, 1.6])
    m = course("gaussian", g, op, ci, LM)
    ts = 100 + m / np.std(m) + np.random.default_rng(1).normal(0, 0.3, m.size)
    for rf, keeps in (("gaussian-css", False), (DNN, False), ("gaussian-elliptical", True)):
        mt = ftp(rfType=rf, algorithm=LM, **extra)
        gt = F.nested_fit_type_params(mt)
        assert gt.nestedGaussian == 1.0 and gt.rfType == "gaussian"
        assert ("canonicalFunction" in gt) == keeps and ("canonicalParams" in gt) == keeps, rf
        assert ("canonicalFunction" in F.nested_fit_type_params(mt, M.prf_model_name(rf))) == keeps
        a = _model_response(gt, g, op, ci, ts)
        P = M.nested_point(M.get_model(rf), fit_params(rf, op, ci, LM), g)
        b = _model_response(mt, P, op, ci, ts)
        scale = np.abs(a - a.mean()).max()
        if rf == DNN:
            assert np.abs(a - b).max() <= 1e-12 * scale
        else:
            np.testing.assert_array_equal(a, b, err_msg=rf)
        if not keeps:
            c = _model_response(dict(dict(gt.items()), **extra), g, op, ci, ts)
            assert np.abs(a - c).max() > 0.3 * scale, rf          # (what the Gaussian was)
    # the fit: the Gaussian with the model's HRF, the kept fit at least its r2
    mt = ftp(rfType="gaussian-css", algorithm=LM, quickPrefit=1, **extra)
    gt = F.nested_fit_type_params(mt)
    first = F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci, concatInfoIsOwn=True,
                     fitTypeParams=mt, returnPrefit=True, framePeriod=1.5, junkFrames=0.0,
                     disp=quiet, warn=quiet)
    gfirst = F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci, concatInfoIsOwn=True,
                      fitTypeParams=gt, returnPrefit=True, framePeriod=1.5, junkFrames=0.0,
                      paramsInfo=F.nested_params_info(first.paramsInfo), model=M.GAUSSIAN_MODEL,
                      disp=quiet, warn=quiet)
    gauss = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=first.concatInfo,
                     prefit=gfirst.prefit, fitTypeParams=gt, tSeries=ts, framePeriod=1.5,
                     junkFrames=0.0, paramsInfo=gfirst.paramsInfo, model=M.GAUSSIAN_MODEL,
                     disp=quiet, warn=quiet)
    f = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=first.concatInfo,
                 prefit=first.prefit, fitTypeParams=mt, tSeries=ts, framePeriod=1.5,
                 junkFrames=0.0, paramsInfo=first.paramsInfo, disp=quiet, warn=quiet,
                 nested=gauss)
    assert f.r2 >= gauss.r2 - 1e-9 and f.nestedStartWon in (0.0, 1.0)


def test_elliptical_gaussian_start_off_the_floor(monkeypatch):
    """pRF_elliptical's nested start: its Gaussian is fitted within the model's constraints on x,
    y and the width -- rfWidth at least one stimulus pixel (0.625 deg on the test bars) -- and,
    for an algorithm with constraints, started off that floor as the elliptical's own start
    candidates are (its width at least 1.1 pixel; fit.nested_fit_type_params' nestedGaussian):
    with the full prefit a small pRF's prefit width (0.5 deg) lies below the floor, which
    lsqnonlin would replace by the box's centre (the review: [0, 0, 1.125], 13-16 iterations
    instead of 4-11). The same fit without the flag -- what a 'gaussian' run with that floor
    does -- starts where MATLAB's would (the prefit's point); a floor of 0, every other model's,
    changes nothing."""
    starts = []
    real_lsq, real_bnd = F.lsqnonlin, F.fminsearchbnd

    def spy_lsq(fun, x0, *a, **k):
        starts.append(np.ravel(x0).copy())
        return real_lsq(fun, x0, *a, **k)

    def spy_bnd(fun, x0, *a, **k):
        starts.append(np.ravel(x0).copy())
        return real_bnd(fun, x0, *a, **k)

    monkeypatch.setattr(F, "lsqnonlin", spy_lsq)
    monkeypatch.setattr(F, "fminsearchbnd", spy_bnd)
    for alg in (LM, NMB):
        op, ci, mt, first, gt, gfirst = core("gaussian-elliptical", alg, "canonical", 0)
        floor = float(np.ravel(gfirst.paramsInfo.minParams)[2])
        assert floor == pytest.approx(0.625, abs=1e-3) and gt.nestedGaussian == 1.0
        ts = gaussian_voxel(op, ci, alg, "canonical", [1.0, 2.0, 0.45], 1, 0.3, 3)
        kw = dict(stim=op, concatInfo=first.concatInfo, prefit=gfirst.prefit, tSeries=ts,
                  framePeriod=1.5, junkFrames=0.0, paramsInfo=gfirst.paramsInfo,
                  model=M.GAUSSIAN_MODEL, disp=quiet, warn=quiet)
        pre = F.pRFFit(None, 1, 1.0, 1.0, 1.0, fitTypeParams=dict(gt.items(), prefitOnly=1),
                       **kw)
        p0 = np.ravel(pre.params)
        assert p0[2] < floor, p0                           # (the prefit's width below the floor)
        starts.clear()
        F.pRFFit(None, 1, 1.0, 1.0, 1.0, fitTypeParams=gt, **kw)
        np.testing.assert_array_equal(starts[0], [p0[0], p0[1], 1.1 * floor])
        starts.clear()
        plain = {k: v for k, v in gt.items() if k != "nestedGaussian"}
        F.pRFFit(None, 1, 1.0, 1.0, 1.0, fitTypeParams=plain, **kw)
        np.testing.assert_array_equal(starts[0], p0)
    # every other model's floor is 0: the Gaussian of a gaussian-css nested start as before
    op, ci, mt, first, gt, gfirst = core("gaussian-css", LM, "canonical")
    assert float(np.ravel(gfirst.paramsInfo.minParams)[2]) == 0.0
    ts = gaussian_voxel(op, ci, LM, "canonical", [1.0, 2.0, 0.45], 1, 0.3, 3)
    kw = dict(stim=op, concatInfo=first.concatInfo, prefit=gfirst.prefit, tSeries=ts,
              framePeriod=1.5, junkFrames=0.0, paramsInfo=gfirst.paramsInfo,
              model=M.GAUSSIAN_MODEL, disp=quiet, warn=quiet)
    a = F.pRFFit(None, 1, 1.0, 1.0, 1.0, fitTypeParams=gt, **kw)
    b = F.pRFFit(None, 1, 1.0, 1.0, 1.0,
                 fitTypeParams={k: v for k, v in gt.items() if k != "nestedGaussian"}, **kw)
    np.testing.assert_array_equal(a.params, b.params)
    assert a.r2 == b.r2


# ----------------------------------------------------------------------------------------------
# 3. the option
# ----------------------------------------------------------------------------------------------
def test_setting_and_auto():
    """nestedStart: 'auto' (missing, None, '' or [] too), 'on', 'off' -- anything else a
    ValueError naming the three; 'auto' is on for 'divNorm-neural' only, and only with an
    algorithm that honours the constraints (levenberg-marquardt, nelder-mead-bnd -- also the
    default for a missing algorithm --, not plain nelder-mead: fit.nested_auto_declined); 'on'
    with any algorithm; prefitOnly never. The Gaussian's fitTypeParams: rfType 'gaussian', quiet,
    no nested start of its own, nestedGaussian 1."""
    for v, want in ((None, "auto"), ("", "auto"), (np.zeros(0), "auto"), ("auto", "auto"),
                    ("ON", "on"), (" off ", "off")):
        assert F.nested_start_setting({} if v is None else {"nestedStart": v}) == want
    with pytest.raises(ValueError, match="'auto', 'on' or 'off'"):
        F.nested_start_setting({"nestedStart": "yes"})
    assert F.NESTED_AUTO_RF_TYPES == (DNN,)
    for rf in M.RF_TYPES:
        assert F.nested_start_wanted({"rfType": rf}) == (rf == DNN)
        assert F.nested_start_wanted({"rfType": rf, "nestedStart": "on"})
        assert not F.nested_start_wanted({"rfType": rf, "nestedStart": "off"})
        assert not F.nested_start_wanted({"rfType": rf, "nestedStart": "on", "prefitOnly": 1})
        assert not F.nested_auto_declined({"rfType": rf, "algorithm": LM})
    for alg, honours in ((NM, False), (LM, True), (NMB, True), ("Levenberg-Marquardt", True),
                         ("", True)):
        assert F.nested_start_wanted({"rfType": DNN, "algorithm": alg}) == honours, alg
        assert F.nested_auto_declined({"rfType": DNN, "algorithm": alg}) == (not honours), alg
        assert F.nested_start_wanted({"rfType": DNN, "algorithm": alg, "nestedStart": "on"})
        assert not F.nested_auto_declined({"rfType": DNN, "algorithm": alg, "nestedStart": "on"})
        assert not F.nested_start_wanted({"rfType": "gaussian-css", "algorithm": alg})
    assert not F.nested_auto_declined({"rfType": DNN, "algorithm": NM, "prefitOnly": 1})
    assert not F.nested_auto_declined({"rfType": "gaussian-css", "algorithm": NM})
    assert F.fit_algorithm({}) == NMB and F.fit_algorithm({"algorithm": "Nelder-Mead"}) == NM
    gt = F.nested_fit_type_params(ftp(rfType=DNN, algorithm=LM, hrfType=LIB, verbose=1))
    assert (gt.rfType, gt.verbose, gt.dispFit, gt.nestedStart, gt.algorithm, gt.hrfType,
            gt.nestedGaussian) == ("gaussian", 0.0, 0.0, "off", LM, LIB, 1.0)
    info = MatStruct(minParams=np.array([[-10.0, -7.0, 0.2, 0, 0]]),
                     maxParams=np.array([[10.0, 7.0, np.inf, 1, 2]]),
                     initParams=np.array([[0.0, 0.0, 4.0, 1, 0]]), paramNames=["a"] * 5)
    gi = F.nested_params_info(info)
    assert list(gi.paramNames) == ["x", "y", "rfWidth"]
    np.testing.assert_array_equal(gi.minParams, [[-10.0, -7.0, 0.2]])
    np.testing.assert_array_equal(gi.initParams, [[0.0, 0.0, 4.0]])


@pytest.fixture
def app():
    S.clear_stim_cache()
    yield
    S.clear_stim_cache()
    close_session()


def test_gui_row(tmp_path, prf_session_dir, monkeypatch, app):
    """pRFGUI's port-only row nestedStart: a popup of 'auto' (the default), 'on' and 'off' right
    after quickPrefit; its help (no '=') says what it does, its cost, why (notes/08) and that
    'auto' fits MATLAB's models as MATLAB does; it reaches params.pRFFit (kept with the analysis);
    pRFFitParamsOnly's dialog (pRFFit's interrogator) has no such row; the read-only display shows
    it in its place -- 'auto' for params without the field."""
    assert G.PORT_ONLY_FIT_ROWS[:2] == ("nestedStart", "hrfType")      # (and crossval's two)
    row = G.nested_start_row()
    assert row == ["nestedStart", ["auto", "on", "off"], G.NESTED_START_HELP]
    assert "=" not in G.NESTED_START_HELP and list(F.NESTED_START_VALUES) == row[1]
    for words in ("mrPyTools' own row", "divNorm and divNorm-neural at surround gain 0",
                  "gaussian-css at exponent 1", "local optimum", "the better fit is kept",
                  "d.nestedStartWon", "a gaussian fit and a second fit of the model per voxel",
                  "prefit once per scan", "0.76 GB", "notes/08", "auto (the default): on for "
                  "divNorm-neural with levenberg-marquardt or nelder-mead-bnd",
                  "off for it with nelder-mead", "with the model's HRF",
                  "both fits are checked against the 20 HRFs before they are compared",
                  "can walk into negative surround gains: the run then warns",
                  "so that MATLAB's models are fitted as MATLAB fits them",
                  "Not used by prefitOnly", "interrogator"):
        assert words in G.NESTED_START_HELP, words
    names = [r[0] for r in G.fit_params_info(None)]
    assert names.index("nestedStart") == names.index("quickPrefit") + 1
    assert names == [n for n in G.FIT_PARAM_NAMES if n not in ("dispStim", "dispStimScan")]
    assert "nestedStart" not in G.MATLAB_FIT_PARAM_NAMES
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    p = G.pRFGUI(v=v, defaultParams=1, scanList=[1])
    assert p.pRFFit.nestedStart == "auto" and "nestedStart" not in p
    keys = list(p.pRFFit.keys())
    assert keys.index("nestedStart") == keys.index("quickPrefit") + 1
    shown = [(r[0], r[1]) for r in G.disp_params_info(p)]
    old = p.copy(deep=False)
    old.pRFFit = p.pRFFit.copy(deep=False)
    old.pRFFit.rmfield("nestedStart")
    assert [(r[0], r[1]) for r in G.disp_params_info(old)] == shown
    assert ("nestedStart", "auto") in shown
    asked = []

    def dialog(title, info, defaults=None, **kw):
        asked.append([r[0] for r in info])
        return {}

    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    f = G.pRFGUI(v=v, pRFFitParamsOnly=1)
    assert "nestedStart" not in asked[-1] and "hrfType" in asked[-1] and f is not None


def _run(v, params, n_workers=1, save=False):
    said, warns = [], []
    mlr.disp, mlr.warn = said.append, warns.append
    try:
        d = D.pRF(v, params, n_workers=n_workers, save=save)
    finally:
        del mlr.disp, mlr.warn
    return d, said, warns


def at_voxels(d) -> dict:
    """{linear coordinate: r2} of a d install_prf returned (its r2 the overlay's volume)."""
    lin = np.ravel(d.linearCoords).astype(int)
    return dict(zip(lin, np.ravel(d.r2, order="F")[lin - 1]))


def test_driver(tmp_path, prf_session_dir, app):
    """The driver on four voxels of the mini session (levenberg-marquardt, quick prefit):
    'divNorm-neural' with 'auto' -- the note once at the end of prepare (its cost and memory),
    d.nestedStartWon (1 x voxels, 0 or 1), every voxel's r2 at least a 'gaussian' run's on the
    same voxels, the verbose line naming the kept end; 'off' -- d and the messages as without the
    option; 'auto' leaves gaussian-css as it was (no field, no note: d bit for bit as 'off');
    'on' for gaussian-css nests; 'on' for 'gaussian' says why it does nothing; an invalid value is
    refused before anything is computed."""
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    _add_roi(v, "four", [[1, 1, 1], [2, 1, 1], [3, 1, 1], [1, 2, 1]])

    def params(**kw):
        p = quick_params(v, [1], algorithm=LM, **kw)
        p.restrict = "ROI: four"
        return p

    gauss, _s, _w = _run(v, params(rfType="gaussian"))
    p = params(rfType=DNN, verbose=1.0)
    d, said, warns = _run(v, p)
    assert len(warns) == 1 and warns[0].startswith(
        "(pRF) Nested start (nestedStart 'auto': on for rfType 'divNorm-neural' with "
        "levenberg-marquardt): ")
    for words in ("surround gain 0", "d.nestedStartWon", "a Gaussian fit and a second fit of the "
                  "model", "0.3 MB (scan 1: 196 grid points x 168 frames, float64)"):
        assert words in warns[0], words
    # (one worker: no worker processes, no temporary folder; no library: no second re-check)
    assert D.NESTED_POOL_TEXT not in warns[0] and D.NESTED_LIBRARY_COST not in warns[0]
    assert warns[0].endswith("held in this process while the scan is fitted")
    won = np.ravel(d.nestedStartWon)
    assert d.nestedStartWon.shape == (1, 4) and set(won) <= {0.0, 1.0}
    r2g, r2d = at_voxels(gauss), at_voxels(d)
    assert set(r2g) == set(r2d) and len(r2d) == 4
    for lin, r2 in r2d.items():
        assert r2 >= r2g[lin] - 1e-9, (lin, r2, r2g[lin])
    lines = [s for s in said if s.startswith("Voxel ")]
    assert len(lines) == 4 and all(" nestedStartWon=" in s and "(Gaussian r2=" in s
                                   for s in lines)
    off, said_off, warns_off = _run(v, params(rfType=DNN, nestedStart="off"))
    assert "nestedStartWon" not in off and warns_off == []
    for rf in ("gaussian-css",):
        a, _s1, w1 = _run(v, params(rfType=rf))
        b, _s2, w2 = _run(v, params(rfType=rf, nestedStart="off"))
        assert w1 == w2 == [] and "nestedStartWon" not in a
        for key in ("params", "r", "linearCoords", "r2"):
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        c, _s3, w3 = _run(v, params(rfType=rf, nestedStart="on"))
        assert c.nestedStartWon.shape == (1, 4) and "exponent 1" in w3[0]
        rb, rc = at_voxels(b), at_voxels(c)
        assert all(rc[lin] >= rb[lin] - 1e-9 for lin in rb)     # (the usual end is b's fit)
    _d, _s, w = _run(v, params(rfType="gaussian", nestedStart="on"))
    assert w == ["(pRF) nestedStart 'on': scan 1's voxels are fitted from the usual start only "
                 "-- rfType 'gaussian' is the circular Gaussian itself"]
    assert "nestedStartWon" not in _d
    bad = params(rfType=DNN, nestedStart="maybe")
    got, _s, w = _run(v, bad)
    assert got is None and w == ["(pRF) nestedStart must be 'auto', 'on' or 'off', not 'maybe'. "
                                 "Nothing was computed."]


def test_driver_messages(tmp_path, prf_session_dir, app):
    """What prepare says of the nested start (nothing is computed): 'auto' with plain nelder-mead
    leaves it off for divNorm-neural and says why, once (driver.NESTED_AUTO_OFF_NOTE); 'on' with
    nelder-mead uses it and warns after the note where the nested point lies on a bound
    (NESTED_NELDER_MEAD_WARNING: the surround gains; not for gaussian-css's exponent 1); 'auto'
    with levenberg-marquardt and nelder-mead-bnd uses it and names the algorithm; the note's size
    with the GLMsingle library (20 HRFs, float32) and its second re-check; the copy in the worker
    processes' temporary folder only where worker processes fit (two workers and more than one
    task: the 12 voxels of the mini session, not 4)."""
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    _add_roi(v, "four", [[1, 1, 1], [2, 1, 1], [3, 1, 1], [1, 2, 1]])
    warns = []
    mlr.warn = warns.append

    def prepared(n_workers=1, restrict="ROI: four", **fit):
        warns.clear()
        p = quick_params(v, [1], **fit)
        p.restrict = restrict
        job = D.prepare_prf(v, p, save=False, n_workers=n_workers)
        assert job is not None
        return job.scans[0].nested, list(warns)

    try:
        used, w = prepared(rfType=DNN, algorithm=NM)
        assert not used and w == [D.NESTED_AUTO_OFF_NOTE % ("(pRF)", DNN,
                                                            "surround gain 0, its minimum")]
        for words in ("nestedStart 'auto' leaves the nested start off for rfType "
                      "'divNorm-neural' with nelder-mead", "ignores the bound the nested point",
                      "negative surround gains", "levenberg-marquardt or nelder-mead-bnd",
                      "as the rfType help recommends"):
            assert words in w[0], words
        used, w = prepared(rfType=DNN, algorithm=NM, nestedStart="on")
        assert used and len(w) == 2 and w[0].startswith("(pRF) Nested start (nestedStart 'on'): ")
        assert w[1] == D.NESTED_NELDER_MEAD_WARNING % ("(pRF)", "surround gain 0, its minimum")
        used, w = prepared(rfType="gaussian-css", algorithm=NM, nestedStart="on")
        assert used and len(w) == 1 and "exponent 1" in w[0]
        for alg in (LM, NMB):
            used, w = prepared(rfType=DNN, algorithm=alg)
            assert used and len(w) == 1 and w[0].startswith(
                "(pRF) Nested start (nestedStart 'auto': on for rfType 'divNorm-neural' with "
                "%s): " % alg), (alg, w)
        used, w = prepared(rfType=DNN, algorithm=LM, hrfType=LIB)
        assert used and len(w) == 1
        assert "2.6 MB (scan 1: 196 grid points x 20 HRFs x 168 frames, float32)" in w[0]
        assert D.NESTED_LIBRARY_COST in w[0] and D.NESTED_POOL_TEXT not in w[0]
        _u, w = prepared(n_workers=2, rfType=DNN, algorithm=LM)       # (4 voxels: one task)
        assert D.NESTED_POOL_TEXT not in w[0]
        _u, w = prepared(n_workers=2, restrict="None", rfType=DNN, algorithm=LM)
        assert w[0].endswith("held in this process while the scan is fitted"
                             + D.NESTED_POOL_TEXT) and D.NESTED_LIBRARY_COST not in w[0]
    finally:
        del mlr.warn


def _same(a, b, where="d"):
    """Two values -- MatStructs, dicts, lists, arrays, numbers, texts -- equal bit for bit (NaN
    equal to NaN), every field."""
    if isinstance(a, (MatStruct, dict)):
        assert isinstance(b, (MatStruct, dict)), where
        assert list(a.keys()) == list(b.keys()), (where, list(a.keys()), list(b.keys()))
        for k in a.keys():
            _same(a[k], b[k], "%s.%s" % (where, k))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, "%s[%i]" % (where, i))
    elif isinstance(a, np.ndarray) and a.dtype == object:
        assert a.shape == b.shape, where
        for i, (x, y) in enumerate(zip(a.ravel(), b.ravel())):
            _same(x, y, "%s[%i]" % (where, i))
    elif isinstance(a, (np.ndarray, float, int, np.floating, np.integer)) and \
            not isinstance(a, bool):
        np.testing.assert_array_equal(a, b, err_msg=where)
    else:
        assert a == b, where


def test_elliptical_auto_equals_off(tmp_path, prf_session_dir, app):
    """'gaussian-elliptical' under 'auto' (pRFGUI's default) fits as with 'off': no nested start
    (the elliptical model contains the Gaussian, but 'auto' is on for divNorm-neural only) -- d
    (every field), the overlays and the messages bit for bit (levenberg-marquardt, two voxels,
    the quick prefit)."""
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    _add_roi(v, "two", [[1, 1, 1], [2, 1, 1]])

    def params(**kw):
        p = quick_params(v, [1], rfType="gaussian-elliptical", algorithm=LM, **kw)
        p.restrict = "ROI: two"
        return p

    runs = []
    for p in (params(), params(nestedStart="off")):
        S.clear_stim_cache()                        # (each run computes its stimulus image)
        d, said, warns = _run(v, p)
        a = view_get(v, "analysis")
        # (the timings, and the first install's new-overlay line, are the run's own)
        runs.append((d, [o.data for o in as_list(a.overlays)],
                     [s for s in said if " took" not in s and not s.startswith("(viewSet:")],
                     warns))
    (da, oa, sa, wa), (db, ob, sb, wb) = runs
    assert "nestedStartWon" not in da and not [w for w in wa if "Nested start" in w]
    _same(da, db)
    _same(oa, ob, "overlays")
    assert sa == sb and wa == wb


def test_fit_pool_gives_the_in_process_numbers():
    """The FitPool (2 spawned worker processes) with a nested start in its static data
    (pool.FitStatic's nested: the Gaussian's fitTypeParams, prefit -- written to the pool's
    folder as its own .npy --, paramsInfo, concatInfo): the same results as pool.fit_task in
    this process, bit for bit -- each voxel's VoxelFit with its hrf_index and
    nested_start_won."""
    op, ci, mt, first, gt, gfirst = core(DNN, LM, LIB)
    rows = np.stack([gaussian_voxel(op, ci, LM, LIB, [-2.5, 2.5, 1.0], 3, 0.9, 12),
                     gaussian_voxel(op, ci, LM, LIB, [3.0, 1.0, 1.5], 8, 0.7, 2),
                     gaussian_voxel(op, ci, LM, LIB, [0.5, -4.0, 2.0], 14, 1.0, 3),
                     gaussian_voxel(op, ci, LM, LIB, [-1.0, 1.75, 1.25], 11, 0.9, 31)])
    static = P.FitStatic(stim=op, concat_info=first.concatInfo, prefit=first.prefit,
                         params_info=first.paramsInfo, fit_type_params=mt, frame_period=1.5,
                         junk_frames=0.0, scan=1, group_name="", n=4, matlab=False, model=None,
                         literal_power=False, double=True, lean=True,
                         nested=P.NestedGaussian(gt, gfirst.prefit, gfirst.paramsInfo,
                                                 gfirst.concatInfo, M.GAUSSIAN_MODEL))
    ones = np.ones(4)
    tasks = [(np.arange(4)[s], ones[s], ones[s], ones[s], rows[s])
             for s in (slice(0, 2), slice(2, 4))]
    with D.FitPool(static, 2, n_tasks_hint=2) as pool:
        assert pool.executor is not None
        assert os.path.isfile(os.path.join(pool.folder, "nestedPrefitModelResponse.npy"))
        done = pool.run(tasks, cancelled=lambda: False)
    won = []
    for task, (got, _msgs) in zip(tasks, done):
        want, _ = P.fit_task(static, task)
        for g, w in zip(got, want):
            assert g.hrf_index is not None and g.nested_start_won is not None
            for a, b in zip(g, w):
                np.testing.assert_array_equal(a, b)
            won.append(w.nested_start_won)
    assert won[0] == 1.0 and set(won) <= {0.0, 1.0}
    got = CV.fit_results(done)
    assert got[0][1] == done[0][0][0].hrf_index
    assert [len(one) for one in got] == [4] * 4 and [one[3] for one in got] == won
    # a warning the model's call gives for the voxel too (percentTSeries' negative mean) is
    # relayed once, not also for the voxel's Gaussian
    neg = -rows[:1]
    res, msgs = P.fit_task(static, (np.arange(1), ones[:1], ones[:1], ones[:1], neg))
    neg_warns = [m for kind, m in msgs if kind == "warn" and m.startswith("(percentTSeries)")]
    assert res[0] is not None and len(neg_warns) == 1, msgs


def test_continue_and_merge(tmp_path, prf_session_dir, app):
    """One analysis holds, per scan, the fits of one fitting procedure: a gaussian-css analysis
    fitted with nestedStart 'on', continued with params that set 'off', is refused before
    anything is computed (the file unchanged); with params without the field the run follows
    the analysis (said once: 'auto' would be off for gaussian-css); with its own params it fits
    the new voxels with the nested start too, and the merged d.nestedStartWon is joined as
    d.params; saveAnalysis' Merge refuses fits made without it into that file
    (merge.NestedStartMismatch)."""
    from mrpytools.edit.filesave import save_analysis
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    root = str(tmp_path / "s")
    v = make_mini_session(root, prf_session_dir, scans=(1,))
    _add_roi(v, "part", [[1, 1, 1], [2, 1, 1]])
    _add_roi(v, "more", [[3, 1, 1]])
    warns = []
    mlr.warn = warns.append
    try:
        p = quick_params(v, [1], rfType="gaussian-css", algorithm=LM, nestedStart="on")
        p.restrict = "ROI: part"
        d1 = D.pRF(v, p, n_workers=1)
        assert d1.nestedStartWon.shape == (1, 2)
        path = os.path.join(root, "Raw", "pRFAnal", "pRF.mat")
        before = open(path, "rb").read()
        cont = _continue_params(v, "ROI: more")
        cont.pRFFit = cont.pRFFit.copy(deep=False)
        cont.pRFFit.nestedStart = "off"
        warns.clear()
        assert D.pRF(v, cont, n_workers=1) is None
        assert len(warns) == 1 and "cannot be continued with these settings" in warns[0]
        assert "fitted with the nested start and these settings fit without it" in warns[0]
        assert open(path, "rb").read() == before
        cont.pRFFit.rmfield("nestedStart")             # (params without the field: follow)
        warns.clear()
        job = D.prepare_prf(v, cont, n_workers=1)
        assert job.scans[0].nested
        assert [w for w in warns if "so the new voxels are fitted with it too" in w]
        assert [w for w in warns if w.startswith(
            "(pRF) Nested start (as the analysis this run continues was fitted): ")]
        cont = _continue_params(v, "ROI: more")        # (its own params: 'on')
        warns.clear()
        d2 = D.pRF(v, cont, n_workers=1)
        merged = view_get(v, "analysis").d[0, 0]
        assert d2.nestedStartWon.shape == (1, 1) and merged.nestedStartWon.shape == (1, 3)
        assert merged.params.shape == (4, 3)
        np.testing.assert_array_equal(np.ravel(merged.nestedStartWon)[:1],
                                      np.ravel(d2.nestedStartWon))
        saved = loadmat(path)["pRF"]
        assert saved.d[0, 0].nestedStartWon.shape == (1, 3)
        assert saved.params.pRFFit.nestedStart == "on"
        # saveAnalysis' Merge of fits made without the nested start into this file
        before = open(path, "rb").read()
        q = quick_params(v, [1], rfType="gaussian-css", algorithm=LM, nestedStart="off")
        q.restrict = "ROI: part"
        D.pRF(v, q, n_workers=1, save=False)
        warns.clear()
        assert save_analysis(v, "pRF", method="Merge") is None
        assert len(warns) == 1 and warns[0].startswith("(pRFMergeParams) Not merged: for scan 1")
        assert "made with the nested start (nestedStart)" in warns[0]
        assert open(path, "rb").read() == before
    finally:
        del mlr.warn


def test_continue_prefit_only_and_disagreeing_analyses(tmp_path, prf_session_dir, app):
    """A prefit-only run has no nonlinear fit, so it never uses the nested start: continuing an
    analysis fitted with it with prefitOnly on -- params without a nestedStart of their own
    (nothing is claimed: no 'fitted with it too', no nested note) or with 'on' (said: not used by
    a prefit-only run; not refused) -- fits the new voxels from the prefit, and saveAnalysis'
    Merge joins them (merge.check_models: the new analysis' prefitOnly), their nestedStartWon
    NaN. An analysis whose view and file disagree (the view's fitted without the nested start,
    the file's with it) is refused before anything is computed (signature.Continuation.nested)."""
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    root = str(tmp_path / "s")
    v = make_mini_session(root, prf_session_dir, scans=(1,))
    _add_roi(v, "part", [[1, 1, 1], [2, 1, 1]])
    _add_roi(v, "more", [[3, 1, 1]])
    _add_roi(v, "last", [[1, 2, 1]])
    warns = []
    mlr.warn = warns.append
    try:
        p = quick_params(v, [1], rfType="gaussian-css", algorithm=LM, nestedStart="on")
        p.restrict = "ROI: part"
        D.pRF(v, p, n_workers=1)
        path = os.path.join(root, "Raw", "pRFAnal", "pRF.mat")
        cont = _continue_params(v, "ROI: more")
        cont.pRFFit = cont.pRFFit.copy(deep=False)
        cont.pRFFit.prefitOnly = 1.0
        cont.pRFFit.rmfield("nestedStart")
        warns.clear()
        job = D.prepare_prf(v, cont, n_workers=1)
        assert not job.scans[0].nested and warns == []
        cont.pRFFit.nestedStart = "on"
        warns.clear()
        d2 = D.pRF(v, cont, n_workers=1)
        assert d2 is not None and "nestedStartWon" not in d2
        assert warns == ["(pRF) nestedStart 'on' is not used by a prefit-only run (it has no "
                         "nonlinear fit)"]
        merged = loadmat(path)["pRF"].d[0, 0]
        won = np.ravel(merged.nestedStartWon)
        assert merged.params.shape == (4, 3) and won.size == 3
        assert np.isnan(won[0]) and set(won[1:]) <= {0.0, 1.0}
        # the view's analysis without the nested start, the file's with it: refused
        q = quick_params(v, [1], rfType="gaussian-css", algorithm=LM, nestedStart="off")
        q.restrict = "ROI: part"
        D.pRF(v, q, n_workers=1, save=False)
        before = open(path, "rb").read()
        cont = _continue_params(v, "ROI: last")
        warns.clear()
        assert D.pRF(v, cont, n_workers=1) is None
        assert len(warns) == 1 and "cannot be continued: its file" in warns[0], warns
        assert "holds fits of scan 1 made with the nested start, the analysis in the view holds " \
               "fits made without it" in warns[0] and "Nothing was computed" in warns[0]
        assert open(path, "rb").read() == before
    finally:
        del mlr.warn


def test_merge_unit():
    """pRFMergeParams: d.nestedStartWon joined as d.params (the new voxels, then the file's
    voxels the new run did not compute, sorted); fits with and without it for one scan refused."""
    def d(lin, won=None):
        out = MatStruct(linearCoords=np.array([lin], float),
                        params=np.ones((3, len(lin))), r=np.ones((len(lin), 1)),
                        paramsInfo=MatStruct(paramNames=["x", "y", "rfWidth"]))
        if won is not None:
            out.nestedStartWon = np.array([won], float)
        return out
    p = MatStruct(scanNum=np.array([[1.0]]), pRFFit=MatStruct(rfType="gaussian-css"),
                  tseriesFile=[None])
    _mp, md = MG.pRFMergeParams("Raw", p, p, [d([1, 2, 5], [1, 0, 1])], [d([2, 3], [0, 1])])
    np.testing.assert_array_equal(md[0, 0].nestedStartWon, [[0, 1, 1, 1]])
    np.testing.assert_array_equal(md[0, 0].linearCoords, [[2, 3, 1, 5]])
    with pytest.raises(MG.NestedStartMismatch, match="for scan 1"):
        MG.pRFMergeParams("Raw", p, p, [d([1, 2], [1, 0])], [d([3])])
    assert MG.nested_start_used(d([1], [1])) and not MG.nested_start_used(d([1]))
    assert MG.nested_start_used(MatStruct()) is None
    # a prefit-only run's fits (the new analysis' prefitOnly) join either kind, NaN for them
    pre = MatStruct(scanNum=np.array([[1.0]]),
                    pRFFit=MatStruct(rfType="gaussian-css", prefitOnly=1.0), tseriesFile=[None])
    _mp, md = MG.pRFMergeParams("Raw", p, pre, [d([1, 2], [1, 0])], [d([3])])
    np.testing.assert_array_equal(md[0, 0].nestedStartWon, [[np.nan, 1, 0]])
    # (a file's prefit-only fits cannot be told from fits without the nested start by its d: the
    # nested fits of a nonlinear run are refused there, as the driver's Continue refuses them)
    with pytest.raises(MG.NestedStartMismatch, match="for scan 1"):
        MG.pRFMergeParams("Raw", pre, p, [d([1, 2])], [d([3], [1])])


# ----------------------------------------------------------------------------------------------
# crossval
# ----------------------------------------------------------------------------------------------
def test_crossval_shares_the_gaussian_per_fold(monkeypatch):
    """Two models on the same voxels (gaussian-css with nestedStart 'on', divNorm-neural with
    'auto'; the library, levenberg-marquardt): one Gaussian plan, prepared once per fold (its
    prefit counted in both memory reports) and fitted once per fold for both models; each model's
    kept training r2 at least the Gaussian's; the Gaussian's fold fit sees the training runs only
    (a held-out run's data changed: the same Gaussian and model fits, bit for bit); a Gaussian fit
    of another fold is refused; release frees both prefits; a plan whose option is off has no
    Gaussian, and its fits are those of before."""
    import test_prf_crossval as T
    stim, ci, labels = T.experiment()
    common = dict(labels=labels, frame_period=T.TR, folds=[[1, 2, 5, 6], [3, 4, 7, 8]])
    css = CV.prepare_cv(stim, ci, T.ftp(rfType="gaussian-css", hrfType=LIB, algorithm=LM,
                                        nestedStart="on"), **common)
    dnn = CV.prepare_cv(stim, ci, T.ftp(rfType=DNN, hrfType=LIB, algorithm=LM), **common,
                        gaussian=css.gaussian)
    assert css.nested and dnn.nested and dnn.gaussian is css.gaussian
    assert css.gaussian.model == M.GAUSSIAN_MODEL and css.gaussian.gaussian is None
    off = CV.prepare_cv(stim, ci, T.ftp(rfType="gaussian-css", hrfType=LIB, algorithm=LM),
                        **common)
    assert not off.nested and off.gaussian is None
    rep = css.memory_report()
    assert rep["folds"][0]["nestedBytes"] == rep["folds"][0]["prefitBytes"] > 0
    assert "the nested start's Gaussian prefit" in rep["text"]
    gplan = css.gaussian
    fits = []
    real_fit = CV.CVFold.fit

    def counting(self, series, **kw):
        if self.plan is gplan:
            fits.append(self.index)
        return real_fit(self, series, **kw)

    monkeypatch.setattr(CV.CVFold, "fit", counting)
    y = T.voxel(css, [2.0, -3.0, 1.5, 0.6], 7, noise=0.4, seed=5)
    for fa, fb in zip(css.folds, dnn.folds):
        fa.prepare()
        first_g = fa.gaussian.first
        fb.prepare()
        assert fb.gaussian.first is first_g                # (prepared once)
        g = fa.gaussian_fit(y)
        a = fa.fit(y, nested=g)
        b = fb.fit(y, nested=g)
        assert a["gaussian"] is g and b["gaussian"] is g
        assert a["r2"] >= g["r2"] - 1e-9 and b["r2"] >= g["r2"] - 1e-9
        assert a["nestedStartWon"] in (0.0, 1.0) and b["nestedStartWon"] in (0.0, 1.0)
        # no leakage: a held-out run's data changed
        y2 = y.copy()
        held = np.concatenate([css.run_frames[r - 1] for r in fa.test_runs])
        y2[held] = np.random.default_rng(9).normal(size=held.size)
        g2 = fa.gaussian_fit(y2)
        np.testing.assert_array_equal(g2["params"], g["params"])
        assert g2["hrfIndex"] == g["hrfIndex"] and g2["r2"] == g["r2"]
        a2 = fa.fit(y2, nested=g2)
        np.testing.assert_array_equal(a2["params"], a["params"])
        other = css.folds[1 - (fa.index - 1)]
        with pytest.raises(ValueError, match="fitted on runs"):
            fa.fit(y, nested=dict(g, trainRuns=list(other.train_runs)))
        assert fa.memory()["actualBytes"] == 2 * fa.memory()["prefitBytes"]
        fa.release()
        fb.release()
        assert fa.gaussian.first is None and fa.first is None and fb.first is None
    assert fits == [1, 1, 2, 2]                     # (the fold's Gaussian: once per fit asked)
    # the plan's own: nested=None fits the fold's Gaussian here
    f0 = css.folds[0].prepare()
    got = f0.fit(y)
    assert "nestedStartWon" in got and got["gaussian"]["trainRuns"] == list(f0.train_runs)
    plain = off.folds[0].prepare().fit(y)
    assert "nestedStartWon" not in plain and "gaussian" not in plain
    f0.release()
    with pytest.raises(ValueError, match="holds out runs"):
        CV.prepare_cv(stim, ci, T.ftp(rfType=DNN, hrfType=LIB, algorithm=LM), labels=labels,
                      frame_period=T.TR, folds=[[1, 5], [2, 6], [3, 7], [4, 8]],
                      gaussian=css.gaussian)


def test_crossval_pool_path():
    """crossval through the FitPool (fold.static(): each worker fits the voxel's Gaussian
    on the fold's training runs, then the model from both starts) gives what fold.fit gives in
    this process, bit for bit; fit_results passes each voxel's nestedStartWon on as a fourth
    value, evaluate keeps it in the fold's result and combine_folds in its folds (a plan without
    the nested start: three values, no nestedStartWon)."""
    import test_prf_crossval as T
    stim, ci, labels = T.experiment()
    common = dict(labels=labels, frame_period=T.TR, folds=[[1, 2, 5, 6], [3, 4, 7, 8]])
    plan = CV.prepare_cv(stim, ci, T.ftp(rfType="gaussian-css", hrfType=LIB, algorithm=LM,
                                         nestedStart="on"), **common)
    ys = np.stack([T.voxel(plan, [2.0, -3.0, 1.5, 0.6], 7, noise=0.4, seed=5),
                   T.voxel(plan, [-1.0, 2.0, 2.0, 0.8], 12, noise=0.5, seed=6)])
    fold = plan.folds[0].prepare()
    with D.FitPool(fold.static(2), 2, n_tasks_hint=2) as pool:
        assert pool.executor is not None
        assert os.path.isfile(os.path.join(pool.folder, "nestedPrefitModelResponse.npy"))
        done = pool.run(fold.tasks(ys, chunk=1), cancelled=lambda: False)
    assert pool.static is None                      # (let go on close: pool.FitPool.close)
    got = CV.fit_results(done)
    for k, y in enumerate(ys):
        want = fold.fit(y)
        params, hrf, r2, won = got[k]
        np.testing.assert_array_equal(params, want["params"])
        assert hrf == want["hrfIndex"] and r2 == want["r2"] and won == want["nestedStartWon"]
        res = fold.evaluate(y, *got[k])
        assert res["nestedStartWon"] == won
        out = CV.combine_folds([res, plan.folds[1].failed()])
        assert out["folds"][0]["nestedStartWon"] == won and "nestedStartWon" not in out["folds"][1]
        assert fold.voxel(y)["nestedStartWon"] == won
    fold.release()
    off = CV.prepare_cv(stim, ci, T.ftp(rfType="gaussian-css", hrfType=LIB, algorithm=LM),
                        **common)
    f0 = off.folds[0].prepare()
    one = P.fit_task(f0.static(1), f0.tasks(ys[:1])[0])
    got = CV.fit_results([one])
    assert len(got[0]) == 3 and "nestedStartWon" not in f0.evaluate(ys[0], *got[0])
    f0.release()


def test_check_gaussian_plan_refusals():
    """A Gaussian plan shared with another plan (prepare_cv's ``gaussian``) must fit the Gaussian
    that plan's own would: refused -- before anything is computed, naming the difference -- for
    another frame period, the constraints on x, y and the width (an elliptical plan needs its
    one-pixel floor), HRF parameters (also canonicalFunction where the model uses it: the
    elliptical), applyFiltering, prefitOnly, MATLAB mode, precision or lean objective, and for a
    plan with the elliptical's floor whose fits do not start off it (no nestedGaussian); the same
    settings -- also for divNorm-neural, or a gaussian-css plan with a canonicalFunction it
    ignores -- accepted."""
    import test_prf_crossval as T
    stim, ci, labels = T.experiment()
    common = dict(labels=labels, frame_period=T.TR, folds=[[1, 2, 5, 6], [3, 4, 7, 8]])
    base = dict(rfType="gaussian-css", algorithm=LM, nestedStart="on")
    g = CV.prepare_cv(stim, ci, T.ftp(**base), **common).gaussian
    rmhrf = dict(canonicalFunction="rmHrfTwoGammas",
                 canonicalParams=np.array([[5.4, 5.2, 10.8, 7.35, 0.35]]))
    for ok in (dict(base, rfType=DNN), dict(base, **rmhrf)):
        assert CV.prepare_cv(stim, ci, T.ftp(**ok), **common, gaussian=g).gaussian is g
    for words, fit, kw in (
            ("frame period", base, dict(frame_period=2 * T.TR)),
            ("constraints minParams", dict(base, rfType="gaussian-elliptical"), {}),
            ("canonicalFunction", dict(base, rfType="gaussian-elliptical", **rmhrf), {}),
            ("timelag", dict(base, timelag=1.5), {}),
            ("applyFiltering", dict(base, applyFiltering=0), {}),
            ("matlab", base, dict(matlab=True)),
            ("double", base, dict(double=False)),
            ("lean", base, dict(lean=False))):
        args = dict(common, **kw)
        with pytest.raises(ValueError, match=words):
            CV.prepare_cv(stim, ci, T.ftp(**fit), **args, gaussian=g)
    pre = CV.prepare_cv(stim, ci, T.ftp(rfType="gaussian", algorithm=LM, prefitOnly=1),
                        model=M.GAUSSIAN_MODEL, **common)
    with pytest.raises(ValueError, match="prefitOnly"):
        CV.prepare_cv(stim, ci, T.ftp(**base), **common, gaussian=pre)
    # the elliptical's floor: its own Gaussian plan shares; one without nestedGaussian does not
    ell = CV.prepare_cv(stim, ci, T.ftp(**dict(base, rfType="gaussian-elliptical")), **common)
    assert ell.gaussian.fit_type_params.nestedGaussian == 1.0
    assert CV.prepare_cv(stim, ci, T.ftp(**dict(base, rfType="gaussian-elliptical")), **common,
                         gaussian=ell.gaussian).gaussian is ell.gaussian
    bare = CV.prepare_cv(stim, ci, T.ftp(rfType="gaussian", algorithm=LM),
                         params_info=F.nested_params_info(ell.params_info),
                         model=M.GAUSSIAN_MODEL, **common)
    with pytest.raises(ValueError, match="nestedGaussian"):
        CV.prepare_cv(stim, ci, T.ftp(**dict(base, rfType="gaussian-elliptical")), **common,
                      gaussian=bare)
