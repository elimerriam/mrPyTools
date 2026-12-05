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
   model computes other frames than the Gaussian (junk frames dropped). The point lies inside
   the model's default constraints (on a bound for the surround gains, DoG-CSS's surround
   amplitude and the elliptical sigmaRatio: documented).
2. pRFFit (``nested``): a synthetic voxel whose usual start ends in a local optimum below the
   Gaussian (divNorm-neural with the GLMsingle library, levenberg-marquardt, quick prefit, bars
   in eight directions) is fixed by the nested start; the kept fit's r2 is at least the
   Gaussian's (rounding aside) for every model with a hook on noisy voxels; ties keep the usual
   start's end (and the NaN rules); without ``nested`` nothing changes.
3. The option: its values and 'auto' (on for divNorm-neural only), pRFGUI's row, the driver
   (d.nestedStartWon, the note, 'auto' leaving MATLAB's models as they were, the FitPool with two
   worker processes equal to the in-process fits, Continue and saveAnalysis' Merge), crossval
   (the Gaussian fitted once per fold for two models, from the training runs only).

The driver-level differential check against the source before this option (every MATLAB rfType
and 'gaussian-elliptical' under 'auto', both hrfTypes, the three algorithms) is a scratch script
of the session that built it (docs/differences.md, "the port's own option nestedStart").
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
from mrpytools.analysis.prf import stimulus as S
from mrpytools.core.mlr import close_session, mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.io.matfile import MatStruct, loadmat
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
    """The usual start's end's r2, from its objective (optim_info 'nestedValues')."""
    f_u = info["nestedValues"][0]
    if alg == LM:
        t = np.asarray(ts, float).ravel()
        return 1 - f_u / np.sum((t - t.mean()) ** 2)
    return f_u ** 2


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
    """A concatenation whose stimulus has junk frames the models drop (pRF_gaussian drops none):
    every model that drops them (gaussian-css, -diffs, -divs: junkFrames; gaussian-hdr,
    -DoG-CSS, the divNorms: totalJunkedFrames) does not contain the Gaussian there -- no nested
    point --, 'gaussian-elliptical' (which drops none) does; fit.nested_start_applies says the
    same for the voxels' calls (fit.voxel_concat_info: isConcat true; a scan's own junk frames
    added to totalJunkedFrames)."""
    stim, ci = layout("junk", np.float64)
    op = M.prepare_stim(stim)
    for rf in NESTING:
        fp = fit_params(rf, op, ci, LM)
        got = M.nested_point(M.get_model(rf), fp, [1.0, 1.0, 1.5])
        assert (got is not None) == (rf == "gaussian-elliptical"), rf
        assert F.nested_start_applies(ftp(rfType=rf, nestedStart="on"), M.prf_model_name(rf), op,
                                      ci) == (rf == "gaussian-elliptical")
    stim, ci = layout("single", np.float64)
    for rf in NESTING:
        assert F.nested_start_applies(ftp(rfType=rf, nestedStart="on"), M.prf_model_name(rf),
                                      stim, ci)
        # (a single scan's own junk frames: totalJunkedFrames for the models that drop them)
        drops_total = M.prf_model_name(rf) in ("pRF_gaussianhdr", "pRF_DoG_CSS", "pRF_divNorm",
                                               "pRF_divNormNeural")
        assert F.nested_start_applies(ftp(rfType=rf, nestedStart="on"), M.prf_model_name(rf),
                                      stim, ci, 2.0) == (not drops_total), rf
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
    fields)."""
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
    pinfo = {}
    plain = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=first.concatInfo,
                     prefit=first.prefit, fitTypeParams=mt, tSeries=ts, framePeriod=1.5,
                     junkFrames=0.0, paramsInfo=first.paramsInfo, disp=quiet, warn=quiet,
                     optim_info=pinfo)
    assert "nestedStartWon" not in plain and "nestedValues" not in pinfo
    # (the usual start's end is the plain fit's before the library's re-check, bit for bit; the
    # re-check refits it with another HRF, still below the Gaussian)
    assert pinfo["resnorm"] == info["resnorm"]
    assert info["nestedValues"][0] == pytest.approx(pinfo["resnorm"], rel=1e-9)
    assert plain.r2 < g.r2 - 0.01 < f.r2
    _g, _f, info2 = fit_pair(DNN, LM, LIB, ts, lean=False)     # (the same optimum without it)
    assert usual_r2(info2, ts, LM) == pytest.approx(r2u, abs=1e-4)


#: (rfType, algorithm, hrfType) of the noisy-voxel check: every model with a nested point under
#: levenberg-marquardt, and nelder-mead / nelder-mead-bnd for the two of the comparison
KEPT_CASES = [(rf, LM, LIB if rf != "gaussian-hdr" else "canonical") for rf in NESTING] + \
    [("gaussian-css", NM, "canonical"), (DNN, NMB, LIB), ("gaussian-css", NMB, LIB)]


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


# ----------------------------------------------------------------------------------------------
# 3. the option
# ----------------------------------------------------------------------------------------------
def test_setting_and_auto():
    """nestedStart: 'auto' (missing, None, '' or [] too), 'on', 'off' -- anything else a
    ValueError naming the three; 'auto' is on for 'divNorm-neural' only; prefitOnly never."""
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
    gt = F.nested_fit_type_params(ftp(rfType=DNN, algorithm=LM, hrfType=LIB, verbose=1))
    assert (gt.rfType, gt.verbose, gt.dispFit, gt.nestedStart, gt.algorithm, gt.hrfType) == (
        "gaussian", 0.0, 0.0, "off", LM, LIB)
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
    assert G.PORT_ONLY_FIT_ROWS == ("nestedStart", "hrfType")
    row = G.nested_start_row()
    assert row == ["nestedStart", ["auto", "on", "off"], G.NESTED_START_HELP]
    assert "=" not in G.NESTED_START_HELP and list(F.NESTED_START_VALUES) == row[1]
    for words in ("mrPyTools' own row", "divNorm and divNorm-neural at surround gain 0",
                  "gaussian-css at exponent 1", "local optimum", "the better fit is kept",
                  "d.nestedStartWon", "a gaussian fit and a second fit of the model per voxel",
                  "prefit once per scan", "0.76 GB", "notes/08", "auto (the default): on for "
                  "divNorm-neural", "so that MATLAB's models are fitted as MATLAB fits them",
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
        "(pRF) Nested start (nestedStart 'auto': on for rfType 'divNorm-neural'): ")
    for words in ("surround gain 0", "d.nestedStartWon", "a Gaussian fit and a second fit of the "
                  "model", "0.3 MB (scan 1: 196 grid points x 168 frames, float64)",
                  "written once more to the worker processes' temporary folder"):
        assert words in warns[0], words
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


def test_fit_pool_gives_the_in_process_numbers():
    """The driver's FitPool (2 spawned worker processes) with a nested start in its static data
    (the Gaussian's fitTypeParams, prefit -- written to the pool's folder as its own .npy --,
    paramsInfo, concatInfo): the same results as driver._fit_voxels in this process, bit for bit
    -- eight values per voxel, hrfIndex seventh, nestedStartWon eighth."""
    op, ci, mt, first, gt, gfirst = core(DNN, LM, LIB)
    rows = np.stack([gaussian_voxel(op, ci, LM, LIB, [-2.5, 2.5, 1.0], 3, 0.9, 12),
                     gaussian_voxel(op, ci, LM, LIB, [3.0, 1.0, 1.5], 8, 0.7, 2),
                     gaussian_voxel(op, ci, LM, LIB, [0.5, -4.0, 2.0], 14, 1.0, 3),
                     gaussian_voxel(op, ci, LM, LIB, [-1.0, 1.75, 1.25], 11, 0.9, 31)])
    static = {"scan": 1, "groupName": "", "stim": op, "concatInfo": first.concatInfo,
              "prefit": first.prefit, "fitTypeParams": mt, "n": 4, "framePeriod": 1.5,
              "junkFrames": 0.0, "paramsInfo": first.paramsInfo, "matlab": False,
              "model": None, "literalPower": False, "double": True, "lean": True,
              "nested": {"fitTypeParams": gt, "prefit": gfirst.prefit,
                         "paramsInfo": gfirst.paramsInfo, "concatInfo": gfirst.concatInfo,
                         "model": M.GAUSSIAN_MODEL}}
    ones = np.ones(4)
    tasks = [(np.arange(4)[s], ones[s], ones[s], ones[s], rows[s])
             for s in (slice(0, 2), slice(2, 4))]
    with D.FitPool(static, 2, n_tasks_hint=2) as pool:
        assert pool.executor is not None
        assert os.path.isfile(os.path.join(pool.folder, "nestedPrefitModelResponse.npy"))
        done = pool.run(tasks, cancelled=lambda: False)
    won = []
    for task, (got, _msgs) in zip(tasks, done):
        want, _ = D._fit_voxels(static, task)
        for g, w in zip(got, want):
            assert len(g) == len(w) == 8
            for a, b in zip(g, w):
                np.testing.assert_array_equal(a, b)
            won.append(w[7])
    assert won[0] == 1.0 and set(won) <= {0.0, 1.0}
    assert CV.fit_results(done)[0][1] == done[0][0][0][6]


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
