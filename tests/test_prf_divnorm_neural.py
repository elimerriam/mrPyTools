"""Tests of the port's own rfType 'divNorm-neural' (analysis/prf/models.py _DivNormNeural, model
'pRF_divNormNeural'; the user's decision of 2026-12-04): pRF_divNorm.m's formula with the
division on the neural drives BEFORE the HRF -- Aqil, Knapen & Dumoulin (2021)'s order, prfpy's
Norm_Iso2DGaussianModel's -- in pRFv2's machinery:

1. the registry: the rfType list, the dispatch (also with matlab=True), divNorm's parameters,
   constraints and start exactly, the model never inferred from parameter names or counts (only
   the saved rfType names it), analysis_model, an explicit model checked against the rfType;
2. the model time course against a literal transcription of prfpy's order -- per run the
   centre's and the surround's unnormalised Gaussians times the stimulus summed over the pixels,
   ``(gc*p+ + ac)/(gs*p- + dc) - ac/dc`` of those raw drives, THEN convolved with the kernel
   (numpy's convolve, the first n samples), totalJunkedFrames dropped, filtered as pRFFit filters
   (applyConcatFiltering) -- for the canonical HRF and library kernels, single and double
   precision, a single scan and a concatenation with junk frames; divNorm's order differs;
3. with a unit-impulse HRF (and a delayed one) 'divNorm-neural' and 'divNorm' give the same time
   course, bit for bit: they differ only in where the HRF enters;
4. at surround gain 0 the model is the Gaussian's (rfType 'gaussian') times gc/dc;
5. the lean objective agrees with getModelResidual as tests/test_prf_lean.py requires (1e-12 in
   double; getModelResidual given the lean products to 1e-12 in both precisions; an evaluation
   left to getModelResidual returns its value), with the canonical HRF and with library kernels;
6. the finding behind the model, as a regression record: on a stimulus of 0.25-deg pixels (sums
   over pixels in the hundreds; the user's 0.15-deg pixels give thousands) at the prefit's start
   (surround gain 1, divisive constant 100), divNorm's denominator ``gs*conv(p-) + dc`` crosses 0
   with library kernels that undershoot (HRFs 1 and 6) -- never with the canonical gamma or HRFs
   18-20 --, whereas divNorm-neural's ``gs*p- + dc`` is at least dc for every kernel and its joint
   prefit's responses are all finite;
7. pRFFit end to end: a noise-free voxel made with divNorm-neural comes back (levenberg-marquardt,
   both HRF types) with r2 = 1 to rounding and the identified quantities -- x, y, the two widths,
   gs/dc and ac/gc -- of the truth; the verbose line is divNorm's; the FitPool (2 worker
   processes) gives the in-process fits' numbers, bit for bit.

Tolerances: bit for bit where the code computes the same numbers (3, the pool); 1e-12 of the
time course's scale where the transcription computes them in another order (2, 4); the lean
criteria of tests/test_prf_lean.py (5); a noise-free levenberg-marquardt fit's end within 1e-4 of
the truth in the six identified quantities (7: measured within 1e-7).

8. The application (on the mini session cut from the 7T retinotopy session in tmp_path; the
session itself only read; skipped without it): pRFGUI's list and help, driver.hrf_undershoot,
the run's messages (the save note; the poles' warning of pRFv2's divNorm with an undershooting
HRF), an analysis with the library and pRFPlot's curve of a stored voxel, Continue and
saveAnalysis' Merge between 'divNorm' and 'divNorm-neural', pRFMergeParams' check.
"""

import itertools
import os

import numpy as np
import pytest

from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import fit as F
from mrpytools.analysis.prf import gui as G
from mrpytools.analysis.prf import hrflibrary as HL
from mrpytools.analysis.prf import lean as L
from mrpytools.analysis.prf import merge as MG
from mrpytools.analysis.prf import models as M
from mrpytools.analysis.prf import pool as P
from mrpytools.analysis.prf import stimulus as S
from mrpytools.analysis.prf.hrf import get_canonical_hrf
from mrpytools.core.mlr import close_session, mlr
from mrpytools.core.view import view_get
from mrpytools.io.matfile import MatStruct, as_list, loadmat
from mrpytools.mlab import mcolon
from test_prf_driver import _add_roi, _continue_params, make_mini_session, quick_params
from test_prf_elliptical import bars
from test_prf_lean import (CASES, _agree, around, diff, ftp, inject, quiet, series_for, setup,
                           single_ci, truth)

DNN = "divNorm-neural"
NAME = "pRF_divNormNeural"
LIB = HL.LIBRARY
NM, LM = "nelder-mead", "levenberg-marquardt"
#: a divNorm-neural voxel whose normalisation shows on these stimuli (gs/dc 0.02 against surround
#: drives of up to ~60; ac/gc 5 against centre drives of ~10)
TRUTH = np.array([2.0, -1.0, 1.2, 4.0, 1.0, 2.0, 5.0, 100.0])


# ----------------------------------------------------------------------------------------------
# 1. the registry
# ----------------------------------------------------------------------------------------------
def test_registry_and_dispatch():
    """'divNorm-neural' is the last rfType (after MATLAB's seven and the port's
    'gaussian-elliptical'); it runs pRF_divNormNeural -- also with matlab=True (MATLAB's pRFv2
    does not know it) --, whose only difference from pRF_divNorm is ``hrf_first`` False; every
    other rfType's dispatch is unchanged."""
    assert M.RF_TYPES == ("gaussian", "gaussian-hdr", "gaussian-css", "gaussian-diffs",
                          "gaussian-divs", "gaussian-DoG-CSS", "divNorm", "gaussian-elliptical",
                          DNN)
    for matlab in (False, True):
        assert M.prf_model_name(DNN, matlab) == NAME
        assert M.get_model(DNN, matlab) is M.model_by_name(NAME)
    assert M.prf_model_name("divNorm") == "pRF_divNorm"
    assert M.prf_model_name("gaussian-DoG-CSS") == "pRF_DoG_CSS"
    assert M.prf_model_name("gaussian-DoG-CSS", True) == "pRF_divNorm"
    assert M.model_candidates(DNN) == (NAME,)
    dn, dnn = M.model_by_name("pRF_divNorm"), M.model_by_name(NAME)
    assert isinstance(dnn, type(dn)) and dn.hrf_first and not dnn.hrf_first
    for attr in ("param_names", "descriptions", "inc_dec", "param_min", "param_max",
                 "hrf_fitted", "separable_rf", "extra_overlays"):
        assert getattr(dnn, attr) == getattr(dn, attr), attr
    assert F._KNOWN_RF[-1] == DNN and L._KNOWN_RF[-1] == DNN


def test_parameters_are_divnorms():
    """setParams: pRF_divNorm.m's names, descriptions, inc/dec, constraints (x, y within the
    stimulus extents; widths, gains and constants >= 0, no maxima) and initParams [0 0 4 4 1 1 10
    100], no paramMin / paramMax (the file's lines are commented out); getFitParams: divNorm's
    fields and its canonical HRF fields."""
    stim, ci = bar_stim_and_ci()
    out = {}
    for rf in ("divNorm", DNN):
        fp = MatStruct()
        for k, v in ftp(rfType=rf, algorithm=LM).items():
            fp[k] = v
        fp.stim = stim
        fp.concatInfo = ci
        fp.optimDisplay = "off"
        F.set_fit_params(fp, disp=quiet)
        out[rf] = fp
    a, b = out["divNorm"], out[DNN]
    assert list(b.paramNames) == ["x", "y", "centerWidth", "surroundWidth", "centerAmplitude",
                                  "surroundAmplitude", "actConst", "divConst"]
    for f in ("paramNames", "paramDescriptions"):
        assert list(a[f]) == list(b[f]), f
    for f in ("paramIncDec", "minParams", "maxParams", "initParams", "nParams"):
        np.testing.assert_array_equal(a[f], b[f], err_msg=f)
    assert "paramMin" not in b and "paramMax" not in b
    ext = np.ravel(b.stimExtents)
    np.testing.assert_array_equal(np.ravel(b.minParams),
                                  M.round_constraint([ext[0], ext[1], 0, 0, 0, 0, 0, 0]))
    np.testing.assert_array_equal(np.ravel(b.maxParams),
                                  M.round_constraint([ext[2], ext[3]] + [np.inf] * 6))
    np.testing.assert_array_equal(np.ravel(b.initParams), [0, 0, 4, 4, 1, 1, 10, 100])
    pa = M.model_by_name("pRF_divNorm").get_fit_params(a, TRUTH)
    pb = M.model_by_name(NAME).get_fit_params(b, TRUTH)
    assert list(pa.keys()) == list(pb.keys())
    for k in pa.keys():
        if k == "rfType":
            assert (pa[k], pb[k]) == ("divNorm", DNN)
        elif k != "canonical":
            assert pa[k] == pb[k], k
    assert dict(pa.canonical) == dict(pb.canonical)


def test_model_never_inferred_from_names_or_counts():
    """Only the saved rfType names pRF_divNormNeural: its names are divNorm's eight, but no other
    rfType has it as a candidate, so neither names nor a count (an analysis without paramsInfo)
    give it -- 'gaussian-DoG-CSS' with eight parameters stays MATLAB's pRF_divNorm, 'divNorm'
    stays pRF_divNorm --; analysis_model goes by the rfType; an explicit model must be one the
    rfType runs; getModelResponse without paramsInfo (eight params) under 'divNorm-neural' runs
    pRF_divNormNeural."""
    names = list(M.model_by_name("pRF_divNorm").param_names)
    for rf in M.RF_TYPES:
        for nm in (None, names):
            for n in (None, 3, 5, 7, 8):
                got = M.model_from_params(rf, nm, n)
                assert (got == NAME) == (rf == DNN), (rf, nm, n, got)
    assert M.model_from_params("gaussian-DoG-CSS", None, 8) == "pRF_divNorm"
    assert M.model_from_params("gaussian-DoG-CSS", names, None) == "pRF_divNorm"
    d = MatStruct(params=np.zeros((8, 3)), paramsInfo=MatStruct(paramNames=np.array(
        names, dtype=object).reshape(1, -1)))
    assert M.analysis_model("divNorm", d) == "pRF_divNorm"
    assert M.analysis_model(DNN, d) == NAME
    assert M.analysis_model(DNN, MatStruct(params=np.zeros((8, 2)))) == NAME
    assert M.analysis_model(DNN, None) == NAME
    for rf, model in (("divNorm", NAME), (DNN, "pRF_divNorm"), ("gaussian-DoG-CSS", NAME)):
        fp = MatStruct(rfType=rf)
        with pytest.raises(ValueError, match="cannot run the model"):
            F._check_model(fp, model)
    F._check_model(MatStruct(rfType=DNN, initParams=np.zeros((1, 8)), paramNames=names), NAME)
    # getModelResponse with eight params and no paramsInfo: the rfType's model (pRFFit's scaled
    # model: getModelResidual's at those params, as pRFPlot asks for a stored voxel's)
    rng = np.random.default_rng(2)
    fp, ctx = setup(DNN, LM, np.float64)
    stim, ci = fp.stim, single_ci(fp.stim[0].im.shape[2])
    m0 = F._model_time_courses(TRUTH, fp, ctx, double=True)[0][0]
    ts = 1000 + 10 * m0 / m0.std() + rng.normal(0, 1, m0.size)
    out = {}
    for rf in ("divNorm", DNN):
        r = F.pRFFit(None, 1, 10, 20, 3, stim=stim, concatInfo=ci, getModelResponse=1,
                     params=TRUTH, fitTypeParams=ftp(rfType=rf, algorithm=LM), tSeries=ts,
                     framePeriod=1.5, junkFrames=0.0, disp=quiet, warn=quiet)
        out[rf] = np.ravel(r.modelResponse)
        assert r.p.rfType == rf
    ci2 = ci.copy(deep=False)
    ci2.isConcat = True                         # (pRFFit's own copy of a concatInfo passed in)
    fp.concatInfo = ci2
    want = F.get_model_residual(TRUTH, F.percent_tseries_linear(ts), fp, ctx=ctx)[1]
    np.testing.assert_array_equal(out[DNN], want)
    assert np.abs(out[DNN] - out["divNorm"]).max() > 1e-3 * np.abs(want).max()


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def bar_stim_and_ci(dtype=np.float32):
    """test_prf_elliptical's bars in eight directions (33 x 33 pixels of 0.625 deg, 108 frames)
    and a single scan's concatInfo."""
    stim = bars(dtype=dtype)
    return stim, single_ci(stim[0].im.shape[2])


def canonical_struct(fp):
    """pRF_divNorm.m's p.canonical, written out from the file (getFitParams)."""
    return MatStruct(type="gamma", lengthInSeconds=25.0, timelag=fp.timelag, tau=fp.tau,
                     exponent=fp.exponent, offset=0.0, diffOfGamma=fp.diffOfGamma,
                     amplitudeRatio=fp.amplitudeRatio, timelag2=fp.timelag2, tau2=fp.tau2,
                     exponent2=fp.exponent2, offset2=0.0)


def kernel(fp, k):
    """The HRF row pRFFit samples at the stimulus' time step: pRFv2's canonical gamma (k None)
    or the GLMsingle library's kernel k (hrflibrary, checked against GLMsingle elsewhere)."""
    dt = M.median(np.diff(np.ravel(fp.stimT)))
    if k is None:
        return np.ravel(get_canonical_hrf(canonical_struct(fp), dt).hrf)
    return np.ravel(HL.library_hrf(dt, k).hrf)


def literal(fp, P, h, *, neural_first=True):
    """The model time course of every run of fitParams' concatenation written out in prfpy's
    order (``neural_first``; False: pRF_divNorm.m's, each drive convolved first): the centre's
    and the surround's unnormalised Gaussians on the stimulus grid times each frame, summed over
    the pixels -- in double from double frames frame by frame (MATLAB's sum(sum(rf.*im))); for
    single frames the RF rounded to single and the sums in single precision, MATLAB's ``double
    .* single`` (the frames as the pixels x frames matrix, the same BLAS call as the port's, so
    that the drives are the same numbers: what is tested is everything after them) --, the
    division of the raw drives, the convolution with ``h`` (numpy's, the first n samples),
    totalJunkedFrames dropped, applyConcatFiltering (pRFFit's applyFiltering)."""
    X, Y = np.asarray(fp.stimX, float), np.asarray(fp.stimY, float)
    x, y, sc, ss, gc, gs, ac, dc = (float(v) for v in np.ravel(P))
    ci = fp.concatInfo
    pieces = []
    for i in range(1, int(np.ravel(ci.n)[0]) + 1):
        im = np.asarray(fp.stim[i - 1]["im"])

        def drive(sd):
            rf = np.exp(-(((X - x) ** 2) / (2 * sd ** 2) + ((Y - y) ** 2) / (2 * sd ** 2)))
            if im.dtype == np.float32:
                S = np.reshape(np.asfortranarray(im), (-1, im.shape[2]), order="F")
                flat = rf.ravel(order="F")[None, :].astype(np.float32)
                return np.asarray(flat @ S, dtype=float)[0]
            return np.array([np.sum(rf * im[:, :, f]) for f in range(im.shape[2])])

        p_plus, p_minus = drive(sc), drive(ss)
        n = p_plus.size

        def conv(v):
            return np.convolve(v, h)[:n]

        if neural_first:
            bold = conv((gc * p_plus + ac) / (gs * p_minus + dc) - ac / dc)
        else:
            bold = (gc * conv(p_plus) + ac) / (gs * conv(p_minus) + dc) - ac / dc
        junk = int(np.ravel(np.asarray(ci.totalJunkedFrames, float))[i - 1])
        pieces.append(M.apply_concat_filtering(bold[junk:], ci, i))
    return np.concatenate(pieces)


def course(fp, ctx, P, k=None, double=None):
    """pRFFit's model time course (getModelResidual's justGetModel): with library kernel k (None:
    fitParams' canonical HRF)."""
    ctx.hrf_type = HL.CANONICAL if k is None else LIB
    return F._model_time_courses(np.asarray(P, float), fp, ctx, double=double, hrf_index=k)[0][0]


# ----------------------------------------------------------------------------------------------
# 2. against prfpy's order, written out
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_time_course_is_prfpys_order(dtype):
    """getModelResidual's time course of 'divNorm-neural' equals the literal transcription of
    prfpy's order to 1e-12 of its scale -- the canonical HRF and library kernels 1 (the deepest
    undershoot) and 13, a single scan and a concatenation with junk frames (two runs, junk 2 and
    1, hipass filters, a projection), single precision (nelder-mead's products, MATLAB's) and
    double -- and differs from pRF_divNorm.m's order (each drive convolved first) by more than
    1e-3 of it; 'divNorm' itself equals the transcription of its own order (at the truth, whose
    denominators stay well above 0 here)."""
    rng = np.random.default_rng(1)
    for lay in ("single", "junk"):
        fp, ctx = setup(DNN, NM, dtype, lay)
        fpd, ctxd = setup("divNorm", NM, dtype, lay)
        for k in (None, 1, 13):
            h = kernel(fp, k)
            for j, P in enumerate([TRUTH] + around(TRUTH, rng, 3, spread=0.3)):
                got = course(fp, ctx, P, k)
                want = literal(fp, P, h)
                other = literal(fp, P, h, neural_first=False)
                scale = np.abs(want).max()
                lab = (np.dtype(dtype).name, lay, k, P)
                assert scale > 0 and np.abs(got - want).max() <= 1e-12 * scale, lab
                assert np.abs(other - want).max() > 1e-3 * scale, lab
                if j == 0:
                    got_dn = course(fpd, ctxd, P, k)
                    assert np.abs(got_dn - other).max() <= 1e-12 * np.abs(other).max(), lab


def test_drives_are_the_stimulus_through_unnormalised_gaussians():
    """The two drives the model divides are pRFv2's: the unnormalised Gaussians of centerWidth and
    surroundWidth at (x, y) times each frame, summed over the pixels (double frames: to 1e-12 of
    MATLAB's sum(sum(rf.*im)) frame by frame), as models.Model.drives computes them."""
    fp, ctx = setup(DNN, LM, np.float64)
    model = M.model_by_name(NAME)
    op = ctx.stim_operator(fp)
    p = model.get_fit_params(fp, TRUTH)
    got = model.drives(fp, model.rf(fp, p), p, 1, op)
    X, Y = np.asarray(fp.stimX), np.asarray(fp.stimY)
    im = np.asarray(fp.stim[0]["im"], float)
    for row, sd in zip(got, (TRUTH[2], TRUTH[3])):
        rf = np.exp(-(((X - TRUTH[0]) ** 2) + ((Y - TRUTH[1]) ** 2)) / (2 * sd ** 2))
        want = np.array([np.sum(rf * im[:, :, f]) for f in range(im.shape[2])])
        assert row.shape == (1, im.shape[2])
        assert np.abs(row[0] - want).max() <= 1e-12 * want.max()


# ----------------------------------------------------------------------------------------------
# 3. a unit-impulse HRF: the two divNorms are one model
# ----------------------------------------------------------------------------------------------
def test_unit_impulse_hrf_makes_both_divnorms_equal(monkeypatch):
    """With an HRF that is a unit impulse (or a delayed one: a pure shift) 'divNorm-neural' and
    'divNorm' give the same time course, bit for bit -- through getModelResidual's whole path
    (both precisions, a concatenation with junk frames) and get_model_response itself: they differ
    only in where the HRF enters. With the canonical HRF they differ."""
    rng = np.random.default_rng(3)
    for h in ([1.0], [0.0, 0.0, 1.0]):
        impulse = MatStruct(time=np.arange(len(h), dtype=float).reshape(1, -1) * 1.5,
                            hrf=np.array([h]))
        with monkeypatch.context() as mp:
            mp.setattr(F._Ctx, "model_hrf", lambda self, p, sr, k=None: impulse)
            for dtype, lay in itertools.product((np.float32, np.float64), ("single", "junk")):
                fpa, ctxa = setup("divNorm", NM, dtype, lay)
                fpb, ctxb = setup(DNN, NM, dtype, lay)
                for P in [TRUTH] + around(TRUTH, rng, 3, spread=0.5):
                    a = course(fpa, ctxa, P)
                    b = course(fpb, ctxb, P)
                    assert np.array_equal(a, b), (h, np.dtype(dtype).name, lay)
        fpa, ctxa = setup("divNorm", LM, np.float64, "junk")
        op = ctxa.stim_operator(fpa)
        ma, mb = M.model_by_name("pRF_divNorm"), M.model_by_name(NAME)
        P = np.vstack([TRUTH] + around(TRUTH, rng, 4))          # (a batch, as the prefit's)
        pa = ma.get_fit_params(fpa, P)
        for i in (1, 2):
            ra = ma.get_model_response(fpa, ma.rf(fpa, pa), impulse, pa, i, op)
            rb = mb.get_model_response(fpa, mb.rf(fpa, pa), impulse, pa, i, op)
            assert ra.shape == (P.shape[0], op.n_frames(i) - (2, 1)[i - 1])
            assert np.array_equal(ra, rb)
    fpa, ctxa = setup("divNorm", NM, np.float64)
    fpb, ctxb = setup(DNN, NM, np.float64)
    a, b = course(fpa, ctxa, TRUTH), course(fpb, ctxb, TRUTH)
    assert np.abs(a - b).max() > 1e-3 * np.abs(b).max()


# ----------------------------------------------------------------------------------------------
# 4. surround gain 0: the Gaussian
# ----------------------------------------------------------------------------------------------
def test_surround_gain_zero_is_the_gaussian():
    """At surround gain 0 the neural time course is (gc*p+ + ac)/dc - ac/dc = (gc/dc)*p+: the
    model is pRF_gaussian's time course (x, y, centerWidth) times gc/dc, to 1e-12 of its scale --
    both precisions, a single scan and a concatenation (no junk frames: pRF_gaussian drops none),
    the canonical HRF and library kernels."""
    rng = np.random.default_rng(4)
    for dtype, lay, k in itertools.product((np.float32, np.float64), ("single", "concat"),
                                           (None, 1, 20)):
        fpg, ctxg = setup("gaussian", NM, dtype, lay)
        fpn, ctxn = setup(DNN, NM, dtype, lay)
        for P in [TRUTH] + around(TRUTH, rng, 3, spread=0.4):
            P = P.copy()
            P[5] = 0.0
            g = course(fpg, ctxg, P[:3], k)
            n = course(fpn, ctxn, P, k)
            want = g * (P[4] / P[7])
            assert np.abs(n - want).max() <= 1e-12 * np.abs(want).max(), (dtype, lay, k)


# ----------------------------------------------------------------------------------------------
# 5. the lean objective
# ----------------------------------------------------------------------------------------------
def test_lean_value_agrees(monkeypatch):
    """As tests/test_prf_lean.py's test_lean_value_agrees, for 'divNorm-neural' (lean.py's path
    for the models that convolve after their nonlinearity -- one matrix filter o drop o conv --
    with the model's two drives): every algorithm, precision, layout (a single scan, a
    concatenation, one with junk frames), betaEachScan, applyFiltering and matlab -- the lean value
    equals getModelResidual's to 1e-12 where both compute the products in double, getModelResidual
    given the lean products equals it to 1e-12 in both precisions, an evaluation left to
    getModelResidual returns exactly its value; most evaluations lean."""
    rng = np.random.default_rng(5)
    worst = {"double": 0.0, "formula": 0.0}
    n_lean = n_eval = 0
    for alg, dtype, lay, beta, filtering, matlab in CASES:
        fp, ctx = setup(DNN, alg, dtype, lay, beta, filtering, matlab)
        p0 = truth(fp, rng)
        series = series_for(fp, ctx, p0, rng)
        obj, k, n = _agree(fp, ctx, p0, series, rng, monkeypatch, worst,
                           (DNN, alg, np.dtype(dtype).name, lay, beta, filtering, matlab))
        assert obj.const.runs[0].kind == "L" and len(obj.const.runs[0].mats) == 1
        n_lean += k
        n_eval += n
    assert n_lean >= 0.7 * n_eval, (n_lean, n_eval)
    print(f"\n{DNN}: {n_lean}/{n_eval} lean; largest differences {worst}")


def test_lean_value_agrees_with_library_hrfs(monkeypatch):
    """As tests/test_prf_hrflibrary.py's test_lean_value_agrees_with_library_hrfs, for
    'divNorm-neural': both algorithms and precisions, a single scan and a concatenation with junk
    frames, library HRFs 1, 12 and 20 -- 1e-12 against getModelResidual with the same HRF (double),
    and against getModelResidual given the lean products (both precisions)."""
    rng = np.random.default_rng(6)
    worst = {"double": 0.0, "formula": 0.0}
    n_lean = n_eval = 0
    for alg, dtype, lay in itertools.product((NM, LM), (np.float32, np.float64),
                                             ("single", "junk")):
        fp, ctx = setup(DNN, alg, dtype, lay, extra={"hrfType": LIB})
        ctx.hrf_type = LIB
        double = ctx.stim_operator(fp).matrix(1).dtype == np.float64
        for k in (1, 12, 20):
            ctx.hrf_index = k
            p0 = truth(fp, rng)
            series = series_for(fp, ctx, p0, rng)
            obj = F._LibraryObjectives(fp, ctx, alg, series).get(k)[1]
            assert obj is not None, (alg, lay, k)
            for P in [p0] + around(p0, rng, 5):
                P = P.reshape(1, -1)
                want = F.get_model_residual(P, series, fp, ctx=ctx, hrf_index=k)[0]
                got = obj.evaluate(P)
                n_eval += 1
                lab = (alg, np.dtype(dtype).name, lay, k, P)
                if got is None:
                    np.testing.assert_array_equal(obj(P, series, fp), want, err_msg=str(lab))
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
    print(f"\n{DNN} library: {n_lean}/{n_eval} lean; largest differences {worst}")


# ----------------------------------------------------------------------------------------------
# 6. the poles of divNorm with an undershooting HRF -- none here
# ----------------------------------------------------------------------------------------------
def fine_bars(pixel=0.25, dtype=np.float32):
    """test_prf_lean's bars (vertical and horizontal sweeps over +-10 x +-6.5 deg, blanks) on a
    grid of ``pixel``-deg pixels without an aperture (every prefit grid point is stimulated):
    0.25 deg gives 81 x 53 pixels -- surround drives at the prefit's start (SD 4 deg) up to ~360,
    sums over pixels as pRFv2's; the user's 0.15-deg pixels give ~1000."""
    xs = mcolon(-10, pixel, 10).ravel()
    ys = mcolon(-6.5, pixel, 6.5).ravel()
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
    im = np.stack(frames, axis=2).astype(dtype)
    t = (np.arange(im.shape[2]) * 1.5 + 1 / 60).reshape(1, -1)
    return [MatStruct(x=X, y=Y, t=t, im=np.asfortranarray(im))]


def test_denominator_with_undershooting_hrfs():
    """The finding behind the model (notes/08, "divNorm with the HRF library"), recorded: at the
    prefit's start (the quick grid's 196 points with initParams' surround SD 4, gains 1, constants
    10 and 100) on 0.25-deg pixels, pRF_divNorm.m's denominator gs*conv(p-) + dc crosses 0 with
    library HRFs 1 and 6 (deep undershoots: at every grid point with HRF 1, at most with HRF 6),
    and with the canonical difference of gammas (diffOfGamma), never with pRFv2's canonical gamma
    or with HRFs 18-20 (no undershoot worth the name); every kernel it crosses with undershoots.
    divNorm-neural's denominator gs*p- + dc is at least dc for every grid point and kernel (the
    raw drives are sums of non-negative products), and its joint prefit's 20 x 196 responses are
    all finite."""
    stim = fine_bars()
    op = M.prepare_stim(stim)
    ci = single_ci(stim[0].im.shape[2])
    dt = M.median(np.diff(np.ravel(stim[0].t)))
    crossing = {}
    for rf in ("divNorm", DNN):
        fp = MatStruct()
        for key, v in ftp(rfType=rf, algorithm=NM, quickPrefit=1, hrfType=LIB).items():
            fp[key] = v
        fp.stim = op.stim
        fp.concatInfo = ci
        fp.framePeriod = 1.5
        fp.optimDisplay = "off"
        fp.dispFit = 0
        F.set_fit_params(fp, disp=quiet)
        pre = F.prefit_grid(1)
        size = max(fp.stimWidth, fp.stimHeight)
        init = np.ravel(fp.initParams)
        P = np.column_stack([np.ravel(pre.x) * fp.stimWidth, np.ravel(pre.y) * fp.stimHeight,
                             np.ravel(pre.rfHalfWidth) * size]
                            + [np.full(int(pre.n), v) for v in init[3:]])
        model = M.model_by_name(M.prf_model_name(rf))
        p = model.get_fit_params(fp, P)
        p_minus = model.drives(fp, model.rf(fp, p), p, 1, op)[1]
        gs, dc = float(init[5]), float(init[7])
        assert np.all(p_minus >= 0) and p_minus.max() > 300
        kernels = [(k, HL.library_hrf(dt, k)) for k in range(1, HL.LIBRARY_SIZE + 1)]
        kernels.append(("canonical", get_canonical_hrf(canonical_struct(fp), dt)))
        dog = canonical_struct(fp)
        dog.diffOfGamma = 1.0
        kernels.append(("diffOfGamma", get_canonical_hrf(dog, dt)))
        for k, h in kernels:
            if model.hrf_first:
                den = gs * M.convolve_model_response_with_hrf(p_minus, h) + dc
            else:
                den = gs * p_minus + dc
            low = den.min(axis=1)
            if rf == DNN:
                assert np.all(low >= dc), k
            else:
                crossing[k] = int(np.sum(low < 0))
                if crossing[k]:
                    assert np.ravel(h.hrf).min() < 0, k          # (only an undershoot does it)
        if rf == DNN:
            ctx = F._Ctx(False, quiet, quiet, None)
            ctx.given_op = op
            ctx.hrf_type = LIB
            fp.prefit = pre.copy(deep=False)
            fp.prefit.x = np.asarray(pre.x) * fp.stimWidth
            fp.prefit.y = np.asarray(pre.y) * fp.stimHeight
            fp.prefit.rfHalfWidth = np.asarray(pre.rfHalfWidth) * size
            responses = F.prefit_model_responses(fp, ctx)
            assert responses.shape == (HL.LIBRARY_SIZE, int(pre.n), stim[0].im.shape[2])
            assert np.all(np.isfinite(responses))
    n = 196
    assert crossing[1] == n and crossing[6] > n // 2, crossing
    assert crossing["diffOfGamma"] > 0, crossing
    assert crossing["canonical"] == 0 and crossing[18] == crossing[19] == crossing[20] == 0, \
        crossing
    print("\ndivNorm's denominator below 0 at the start (grid points of %i): %s" % (n, crossing))


# ----------------------------------------------------------------------------------------------
# 7. pRFFit end to end; the driver's pool
# ----------------------------------------------------------------------------------------------
def first_call(op, ci, alg, hrf):
    return F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci, concatInfoIsOwn=True,
                    fitTypeParams=ftp(rfType=DNN, algorithm=alg, hrfType=hrf),
                    returnPrefit=True, framePeriod=1.5, junkFrames=0.0, disp=quiet, warn=quiet)


def voxel(op, ci, alg, hrf, P, k=9):
    """A noise-free series of the divNorm-neural model at ``P`` (library kernel ``k`` with the
    library), as a single scan's raw series (pRFFit converts it to percent signal)."""
    fp = MatStruct()
    for key, v in ftp(rfType=DNN, algorithm=alg, hrfType=hrf).items():
        fp[key] = v
    fp.stim = op.stim
    fp.concatInfo = ci.copy(deep=False)
    fp.framePeriod = 1.5
    fp.optimDisplay = "off"
    fp.dispFit = 0
    F.set_fit_params(fp, disp=quiet)
    ctx = F._Ctx(False, quiet, quiet, None)
    ctx.given_op = op
    if hrf == LIB:
        ctx.hrf_type, ctx.hrf_index = LIB, k
    m = F._model_time_courses(np.asarray(P, float), fp, ctx, double=True)[0][0]
    return 1000 + 10 * m / m.std()


@pytest.mark.parametrize("hrf", ["canonical", LIB])
def test_noise_free_fit_recovers_the_truth(hrf):
    """pRFFit (levenberg-marquardt, quick prefit, 8-direction bars) on a noise-free
    divNorm-neural voxel: r2 = 1 to 1e-9, x, y, centerWidth and surroundWidth within 1e-4 deg of
    the truth and the identified quantities gs/dc and ac/gc within 1e-4 of theirs (the raw gains
    and constants are not identified: scaling gc, ac -- or gc, gs, ac, dc -- together changes
    nothing pRFFit sees); with the library the voxel's HRF (9) is found; the verbose line is
    divNorm's (all eight parameters)."""
    stim, ci = bar_stim_and_ci()
    op = M.prepare_stim(stim, double=True)
    f0 = first_call(op, ci, LM, hrf)
    ts = voxel(op, ci, LM, hrf, TRUTH)
    said, info = [], {}
    fit = F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, prefit=f0.prefit,
                   fitTypeParams=ftp(rfType=DNN, algorithm=LM, hrfType=hrf, verbose=1),
                   tSeries=ts, framePeriod=1.5, junkFrames=0.0, paramsInfo=f0.paramsInfo,
                   disp=said.append, warn=quiet, optim_info=info)
    P = np.ravel(fit.params)
    assert fit.rfType == DNN and fit.r2 >= 1 - 1e-9, fit.r2
    np.testing.assert_allclose(P[:4], TRUTH[:4], rtol=0, atol=1e-4)
    assert abs(P[5] / P[7] - TRUTH[5] / TRUTH[7]) <= 1e-4 * TRUTH[5] / TRUTH[7]
    assert abs(P[6] / P[4] - TRUTH[6] / TRUTH[4]) <= 1e-4 * TRUTH[6] / TRUTH[4]
    assert (fit.stdSurround, fit.gainCenter, fit.gainSurround, fit.actConst, fit.divConst) == \
        tuple(float(v) for v in P[3:])
    if hrf == LIB:
        assert fit.hrfIndex == 9.0
    else:
        assert "hrfIndex" not in fit
    line = said[-1]
    assert "stdCenter=" in line and "gainSurround=" in line and "divC=" in line
    # the same voxel fitted as MATLAB's divNorm (the HRF first) does not reach r2 = 1
    fd = F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci, concatInfoIsOwn=True,
                  fitTypeParams=ftp(rfType="divNorm", algorithm=LM, hrfType=hrf),
                  returnPrefit=True, framePeriod=1.5, junkFrames=0.0, disp=quiet, warn=quiet)
    other = F.pRFFit(None, 1, 10, 20, 3, stim=op, concatInfo=ci, prefit=fd.prefit,
                     fitTypeParams=ftp(rfType="divNorm", algorithm=LM, hrfType=hrf),
                     tSeries=ts, framePeriod=1.5, junkFrames=0.0, paramsInfo=fd.paramsInfo,
                     disp=quiet, warn=quiet)
    assert other.r2 < 1 - 1e-6, other.r2


def test_fit_pool_gives_the_in_process_numbers():
    """The FitPool (2 spawned worker processes) fits divNorm-neural voxels with the library
    (levenberg-marquardt) from the scan's static data (pool.FitStatic) as pool.fit_task does in
    this process: the same r2, polar angle, eccentricity, std, params, r and hrfIndex, bit for
    bit; the static data's fitTypeParams name the rfType, which alone tells the workers the
    model."""
    stim, ci = bar_stim_and_ci()
    op = M.prepare_stim(stim, double=True)
    f0 = first_call(op, ci, LM, LIB)
    rng = np.random.default_rng(7)
    rows = [voxel(op, ci, LM, LIB, TRUTH, k=9) + rng.normal(0, 1.0, op.n_frames(1))
            for _ in range(2)]
    rows += [voxel(op, ci, LM, LIB, [-3.0, 2.0, 2.0, 5.0, 1.0, 1.0, 10.0, 100.0], k=14)
             + rng.normal(0, 1.0, op.n_frames(1)) for _ in range(2)]
    rows = np.stack(rows)
    static = P.FitStatic(stim=op, concat_info=f0.concatInfo, prefit=f0.prefit,
                         params_info=f0.paramsInfo,
                         fit_type_params=ftp(rfType=DNN, algorithm=LM, hrfType=LIB),
                         frame_period=1.5, junk_frames=0.0, scan=1, group_name="",
                         n=rows.shape[0], matlab=False, model=None, literal_power=False,
                         double=True, lean=True)
    ones = np.ones(rows.shape[0])
    tasks = [(np.arange(4)[s], ones[s], ones[s], ones[s], rows[s])
             for s in (slice(0, 2), slice(2, 4))]
    with D.FitPool(static, 2, n_tasks_hint=2) as pool:
        assert pool.executor is not None                     # (two processes, not this thread)
        done = pool.run(tasks, cancelled=lambda: False)
    for task, (got, _msgs) in zip(tasks, done):
        want, _ = P.fit_task(static, task)
        assert len(got) == len(want) == 2
        for g, w in zip(got, want):
            # (with the library's hrfIndex; no nested start)
            assert g.hrf_index is not None and g.nested_start_won is None
            for a, b in zip(g, w):
                np.testing.assert_array_equal(a, b)
            assert np.isfinite(w.r2) and w.r2 > 0.5 and 1 <= w.hrf_index <= 20


# ----------------------------------------------------------------------------------------------
# 8. the application: pRFGUI, the driver's messages and overlays, Continue / Merge, pRFPlot
#    (the mini session cut from the 7T retinotopy session in tmp_path; the session only read)
# ----------------------------------------------------------------------------------------------
DNN_SAVE_NOTE = D.DIVNORM_NEURAL_SAVE_NOTE % "(pRF)"
#: how the nested start's note of a 'divNorm-neural' run begins (nestedStart 'auto' is on for it
#: with levenberg-marquardt and nelder-mead-bnd; the algorithm follows)
NESTED_AUTO_NOTE = ("(pRF) Nested start (nestedStart 'auto': on for rfType 'divNorm-neural' "
                    "with ")
#: what a 'divNorm-neural' run with plain nelder-mead says instead ('auto' leaves it off then)
AUTO_OFF_NOTE = D.NESTED_AUTO_OFF_NOTE % ("(pRF)", "divNorm-neural",
                                          "surround gain 0, its minimum")


@pytest.fixture
def app():
    S.clear_stim_cache()
    yield
    S.clear_stim_cache()
    close_session()


def _run(v, params, n_workers=1, save=False):
    """pRF on the view: (d, the view's analysis, messages, warnings)."""
    said, warns = [], []
    mlr.disp, mlr.warn = said.append, warns.append
    try:
        d = D.pRF(v, params, n_workers=n_workers, save=save)
    finally:
        del mlr.disp, mlr.warn
    return d, view_get(v, "analysis"), said, warns


def _overlays(a) -> dict:
    return {o.name: np.asarray(o.data[0, 0], dtype=float) for o in as_list(a.overlays)}


def test_prf_gui_lists_the_rftype():
    """pRFGUI's rfType popup: MATLAB's seven, then the port's 'gaussian-elliptical' and
    'divNorm-neural' (models.RF_TYPES' order); the row's help says what 'divNorm-neural' is and
    why (the division before the HRF, Aqil et al. / prfpy, a denominator that stays positive),
    that divNorm's can cross zero with an undershooting HRF (the library, diffOfGamma), that
    MATLAB cannot use the analysis, and the algorithms for both divNorm types (nelder-mead drove
    their surround gain or divisive constant below zero: levenberg-marquardt or nelder-mead-bnd)
    -- with no '=' (the reference test compares the rows' 'key=value' options)."""
    assert G.PORT_ONLY_RF_TYPES == ("gaussian-elliptical", DNN)
    assert G.RF_TYPES == G.MATLAB_RF_TYPES + ["gaussian-elliptical", DNN] == list(M.RF_TYPES)
    row = [r for r in G.fit_params_info(None) if r[0] == "rfType"][0]
    assert row[1] == G.RF_TYPES and row[1][0] == "gaussian"
    assert row[2].endswith(" " + G.ELLIPTICAL_HELP + " " + G.DIVNORM_NEURAL_HELP)
    assert "=" not in row[2]
    for words in ("mrPyTools' own", "cannot use the analysis", "before the HRF",
                  "Aqil, Knapen and Dumoulin (2021) and prfpy", "stays positive with any HRF",
                  "while the surround gain is at least 0 and the divisive constant above 0",
                  "GLMsingle library", "diffOfGamma", "can cross zero",
                  "which follows from the undershoot", "measured with the GLMsingle library",
                  "levenberg-marquardt or nelder-mead-bnd"):
        assert words in G.DIVNORM_NEURAL_HELP, words


def test_hrf_undershoot():
    """What makes a run's HRF undershoot (the poles' warning names it): hrfType 'GLMsingle
    library'; the canonical HRF with diffOfGamma and amplitudeRatio > 0 (pRFGUI's second gamma:
    later and wider); nothing for pRFv2's single gamma, for amplitudeRatio <= 0, or for fields
    that cannot be read (pRFFit then says so itself)."""
    p = MatStruct(pRFFit=MatStruct(ftp(rfType="divNorm")))
    assert D.hrf_undershoot(p) == ""
    p.pRFFit.hrfType = LIB
    assert "GLMsingle library" in D.hrf_undershoot(p) and "17" in D.hrf_undershoot(p)
    p.pRFFit.hrfType = "canonical"
    p.pRFFit.diffOfGamma = 1.0
    text = D.hrf_undershoot(p)
    assert text.startswith("the canonical HRF with diffOfGamma") and "of its peak" in text
    h = np.ravel(get_canonical_hrf(canonical_struct(p.pRFFit), D.UNDERSHOOT_STEP).hrf)
    assert h.min() < -0.1                                    # (its undershoot, 0.3 / 100 x ...)
    for ratio in (0.0, -0.3):
        p.pRFFit.amplitudeRatio = ratio
        assert D.hrf_undershoot(p) == "", ratio
    p.pRFFit.amplitudeRatio = None                           # (MATLAB's [] where it is read)
    assert D.hrf_undershoot(p) == ""
    p.pRFFit = MatStruct({k: val for k, val in p.pRFFit.items() if k != "timelag2"})
    p.pRFFit.amplitudeRatio = 0.3
    assert D.hrf_undershoot(p) == ""


def test_messages(tmp_path, prf_session_dir, app):
    """Said once at the end of prepare (mlr.warn): a 'divNorm-neural' run that saves says the
    save note (MATLAB's pRFPlot and Continue cannot use the analysis: pRF_divNorm with no RF for an
    rfType MATLAB does not know) -- with the library too, without the library note --, nothing
    else, whatever the HRF; a run of pRFv2's divNorm whose HRF undershoots -- the library,
    diffOfGamma with amplitudeRatio > 0; prefit-only runs too; 'gaussian-DoG-CSS' run as
    MATLAB's divNorm (matlab=True) too -- says the poles' warning, last; with pRFv2's single
    gamma, or diffOfGamma with amplitudeRatio 0, nothing. (Since 2026-12-04 a 'divNorm-neural'
    run that fits says the nested start's note first -- nestedStart 'auto' is on for it with
    levenberg-marquardt and nelder-mead-bnd: tests/test_prf_nested_start.py --, with plain
    nelder-mead (pRFGUI's default algorithm) why 'auto' leaves it off; a prefit-only run says
    neither. The poles' warning names what is fitted: rfType 'divNorm', or for 'gaussian-DoG-CSS'
    pRFv2's pRF_divNorm as MATLAB fits it.)"""
    v = make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    _add_roi(v, "one", [[2, 1, 1]])
    warns = []
    mlr.warn = warns.append

    def prepared(save=True, matlab=False, **fit):
        warns.clear()
        p = quick_params(v, [1], **fit)
        p.restrict = "ROI: one"
        assert D.prepare_prf(v, p, save=save, n_workers=1, matlab=matlab) is not None
        return list(warns)

    def poles(rf="divNorm", **fit):
        return D.DIVNORM_UNDERSHOOT_WARNING % ("(pRF)", D.divnorm_model_text(rf),
                                               D.hrf_undershoot(quick_params(v, [1], **fit)))

    def nested(ws, alg=NM):
        """The warnings after the nested start's note (or, with nelder-mead, 'auto''s), first."""
        if alg == NM:
            assert ws and ws[0] == AUTO_OFF_NOTE, ws
        else:
            assert ws and ws[0].startswith(NESTED_AUTO_NOTE + alg + "): "), ws
        return ws[1:]

    try:
        for alg in (NM, LM, "nelder-mead-bnd"):
            assert nested(prepared(rfType=DNN, algorithm=alg), alg) == [DNN_SAVE_NOTE], alg
            assert nested(prepared(save=False, rfType=DNN, algorithm=alg), alg) == [], alg
        assert nested(prepared(rfType=DNN, hrfType=LIB)) == [DNN_SAVE_NOTE]
        assert nested(prepared(rfType=DNN, diffOfGamma=1.0)) == [DNN_SAVE_NOTE]
        assert prepared(save=False, rfType=DNN, hrfType=LIB, prefitOnly=1.0) == []
        lib = poles(hrfType=LIB)
        dog = poles(diffOfGamma=1.0)
        assert lib != dog and "GLMsingle library" in lib and "diffOfGamma" in dog
        assert prepared(save=False, rfType="divNorm") == []
        assert prepared(save=False, rfType="divNorm", hrfType=LIB) == [lib]
        assert prepared(rfType="divNorm", hrfType=LIB) == [D.LIBRARY_SAVE_NOTE % "(pRF)", lib]
        assert prepared(save=False, rfType="divNorm", hrfType=LIB, prefitOnly=1.0) == [lib]
        assert prepared(save=False, rfType="divNorm", diffOfGamma=1.0) == [dog]
        assert prepared(save=False, rfType="divNorm", diffOfGamma=1.0, amplitudeRatio=0.0) == []
        lib_dog = poles("gaussian-DoG-CSS", hrfType=LIB)
        assert prepared(save=False, matlab=True, rfType="gaussian-DoG-CSS",
                        hrfType=LIB) == [lib_dog]
        for rf in ("gaussian", "gaussian-css", "gaussian-diffs", "gaussian-divs",
                   "gaussian-DoG-CSS", "gaussian-elliptical"):     # (not pRF_divNorm's)
            assert not [w for w in prepared(save=False, rfType=rf, hrfType=LIB)
                        if "poles" in w], rf
    finally:
        del mlr.warn
    for words in ("(pRF) rfType 'divNorm' (pRFv2's pRF_divNorm) convolves the centre's and the "
                  "surround's drives with the HRF and then divides",
                  "(gc*conv(p+) + ac)/(gs*conv(p-) + dc) - ac/dc",
                  "the denominator can cross 0", "poles", "follows from the undershoot itself",
                  "measured with the GLMsingle library: of 200 V1 voxels of a 7T retinotopy "
                  "session 117 ended more than 0.005 below the nested Gaussian's r2",
                  "12 of them fitted again did in 7 with levenberg-marquardt and 8 with "
                  "nelder-mead", "divNorm-neural", "Aqil, Knapen & Dumoulin 2021", "prfpy",
                  "stays positive with any HRF while the surround gain is at least 0 and the "
                  "divisive constant above 0"):
        assert words in lib, words
    assert "measured with the GLMsingle library" in dog          # (its evidence the library's)
    assert lib_dog.startswith("(pRF) pRFv2's pRF_divNorm -- the model this run fits for rfType "
                              "'gaussian-DoG-CSS', as MATLAB's pRFv2 does -- convolves")
    assert "rfType 'divNorm'" not in lib_dog
    for words in ("mrPyTools' own model (pRF_divNormNeural", "MATLAB's pRFPlot (a voxel's "
                  "figure) and its Continue cannot use the analysis", "pRF_divNorm",
                  "MATLAB loads it and shows its overlays"):
        assert words in DNN_SAVE_NOTE, words


def test_analysis_and_prf_plot(tmp_path, prf_session_dir, app):
    """pRF with 'divNorm-neural' and the library (levenberg-marquardt, quick prefit) on 4 voxels
    of the mini session, saved into the copy: pRF.m's four overlays and hrfIndex -- rfHalfWidth
    the centre's width (params[2], as divNorm's), polarAngle and eccentricity cart2pol of the
    centre --; d.params 8 x 4 with divNorm's names, params.pRFFit.rfType 'divNorm-neural', each
    voxel's hrfIndex; the save note only; the file holds it. pRFPlot on a stored voxel computes
    the model through the registry -- pRF_divNormNeural, named by the analysis' rfType --: the r2
    of its curve against the voxel's series is the stored r2 (bit for bit), and pRFv2's divNorm
    at the same parameters draws another curve."""
    from mrpytools.plot import prfplot as PP
    root = str(tmp_path / "s")
    v = make_mini_session(root, prf_session_dir, scans=(1,))
    _add_roi(v, "four", [[1, 1, 1], [2, 1, 1], [3, 1, 1], [1, 2, 1]])
    params = quick_params(v, [1], rfType=DNN, algorithm=LM, hrfType=LIB)
    params.restrict = "ROI: four"
    d, a, _said, warns = _run(v, params, save=True)
    # (the nested start's note first: 'auto' is on for divNorm-neural, tests/test_prf_nested_start)
    assert warns[0].startswith(NESTED_AUTO_NOTE) and warns[1:] == [DNN_SAVE_NOTE]
    assert [o.name for o in as_list(a.overlays)] == list(D.OVERLAY_NAMES) + ["hrfIndex"]
    assert a.params.pRFFit.rfType == DNN and d.params.shape == (8, 4)
    assert [str(s) for s in M.param_names(d.paramsInfo.paramNames)] == list(
        M.model_by_name("pRF_divNorm").param_names)
    assert d.hrfIndex.shape == (1, 4) and np.all((d.hrfIndex >= 1) & (d.hrfIndex <= 20))
    ov = _overlays(a)
    lin = np.ravel(d.linearCoords).astype(int) - 1
    P = np.asarray(d.params, dtype=float)
    for k in range(4):
        pa, ecc = M.cart2pol(P[0, k], P[1, k])
        for name, want in (("polarAngle", pa), ("eccentricity", ecc), ("rfHalfWidth", P[2, k]),
                           ("hrfIndex", d.hrfIndex[0, k])):
            assert ov[name].ravel(order="F")[lin[k]] == want, (name, k)
    saved = loadmat(os.path.join(root, "Raw", "pRFAnal", "pRF.mat"))["pRF"]
    assert saved.params.pRFFit.rfType == DNN
    np.testing.assert_array_equal(saved.d[0, 0].params, d.params)
    # pRFPlot on the voxel with the best r2
    k = int(np.nanargmax(np.ravel(d.r2)[lin]))
    x, y, z = (int(c) + 1 for c in np.unravel_index(lin[k], (3, 2, 2), order="F"))
    spec = PP.prf_plot(v, 1, 1, x, y, z, [], show=False)
    trace = spec.panels[0].traces[2]
    m = np.ravel(trace.y)
    tsp = np.ravel(spec.panels[0].traces[1].y)
    res = tsp - m
    r2 = float(1 - np.sum((res - res.mean()) ** 2) / np.sum((tsp - tsp.mean()) ** 2))
    assert r2 == ov["r2"].ravel(order="F")[lin[k]] and r2 > 0
    other = F.pRFFit(v, 1, x, y, z, stim=d.stim, getModelResponse=1,
                     params=P[:, k].reshape(1, -1), concatInfo=d.concatInfo,
                     fitTypeParams=MatStruct(dict(a.params.pRFFit, rfType="divNorm")),
                     paramsInfo=d.paramsInfo, hrfIndex=float(d.hrfIndex[0, k]))
    assert np.abs(np.ravel(other.modelResponse) - m).max() > 1e-6 * np.abs(m).max()


def test_continue_and_merge_go_by_the_rftype(tmp_path, prf_session_dir, app):
    """divNorm-neural's parameters have divNorm's names, so only the saved rfType tells the two
    apart: continuing a 'divNorm' analysis with 'divNorm-neural' settings -- or the reverse -- is
    refused before anything is computed, saying why (the file unchanged); saveAnalysis' Merge of a
    'divNorm' analysis into a file of 'divNorm-neural' refuses (pRFMergeParams' ModelMismatch,
    saying that the two put the HRF in different places); Continue of a 'divNorm-neural' analysis
    with its own params fits the other voxels with pRF_divNormNeural and the merge joins them."""
    from mrpytools.edit.filesave import save_analysis
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    root = str(tmp_path / "s")
    v = make_mini_session(root, prf_session_dir, scans=(1,))
    _add_roi(v, "part", [[1, 1, 1], [2, 1, 1]])
    warns = []
    mlr.warn = warns.append
    try:
        dn = quick_params(v, [1], rfType="divNorm", prefitOnly=1.0)
        dn.restrict = "ROI: part"
        D.pRF(v, dn, n_workers=1)
        path = os.path.join(root, "Raw", "pRFAnal", "pRF.mat")
        before = open(path, "rb").read()
        cont = _continue_params(v)
        cont.pRFFit = cont.pRFFit.copy(deep=False)
        cont.pRFFit.rfType = DNN
        warns.clear()
        assert D.pRF(v, cont, n_workers=1) is None
        assert len(warns) == 1 and "cannot be continued with these settings" in warns[0]
        assert "pRF_divNorm.m (rfType 'divNorm')" in warns[0]
        assert "pRF_divNormNeural.m" in warns[0]
        assert open(path, "rb").read() == before
        # a 'divNorm-neural' analysis, continued with 'divNorm'
        dnn = quick_params(v, [1], rfType=DNN, prefitOnly=1.0)
        dnn.restrict = "ROI: part"
        dnn.saveName = "pRFdnn"
        warns.clear()
        d1 = D.pRF(v, dnn, n_workers=1)
        assert warns == [DNN_SAVE_NOTE] and d1.params.shape == (8, 2)
        dnn_path = os.path.join(root, "Raw", "pRFAnal", "pRFdnn.mat")
        dnn_before = open(dnn_path, "rb").read()
        cont = _continue_params(v)
        cont.pRFFit = cont.pRFFit.copy(deep=False)
        cont.pRFFit.rfType = "divNorm"
        warns.clear()
        assert D.pRF(v, cont, n_workers=1) is None
        assert len(warns) == 1 and "cannot be continued with these settings" in warns[0]
        assert "pRF_divNormNeural.m (rfType 'divNorm-neural')" in warns[0]
        # saveAnalysis' Merge of a 'divNorm' analysis 'pRFdnn' into the divNorm-neural file
        g = quick_params(v, [1], rfType="divNorm", prefitOnly=1.0)
        g.restrict = "ROI: part"
        g.saveName = "pRFdnn"
        D.pRF(v, g, n_workers=1, save=False)
        warns.clear()
        assert save_analysis(v, "pRFdnn", method="Merge") is None
        assert len(warns) == 1 and warns[0].startswith("(pRFMergeParams) Not merged")
        assert "pRF_divNormNeural.m" in warns[0] and "pRF_divNorm.m" in warns[0]
        assert "'divNorm' convolves the drives with the HRF before it divides them" in warns[0]
        assert open(dnn_path, "rb").read() == dnn_before and open(path, "rb").read() == before
        # the divNorm-neural analysis continued with its own params: the other 10 voxels
        a_file = loadmat(dnn_path)["pRFdnn"]
        from mrpytools.core.view import view_set
        view_set(v, "newAnalysis", a_file)
        warns.clear()
        job = D.prepare_prf(v, _continue_params(v), n_workers=1)
        assert warns == [DNN_SAVE_NOTE] and job.scans[0].model == NAME
        d2 = D.install_prf(v, D.compute_prf(job, lambda f=None, t=None: None, lambda: False))
        merged = view_get(v, "analysis").d[0, 0]
        assert d2.params.shape == (8, 10) and merged.params.shape == (8, 12)
        assert sorted(np.ravel(merged.linearCoords)) == list(range(1, 13))
        assert loadmat(dnn_path)["pRFdnn"].d[0, 0].params.shape == (8, 12)
    finally:
        del mlr.warn


def test_merge_check_names_the_two_divnorms():
    """pRFMergeParams' model check on analyses holding divNorm's eight parameter names: the
    rfTypes 'divNorm' and 'divNorm-neural' are two models (ModelMismatch, saying why); the same
    rfType merges."""
    names = np.array(list(M.model_by_name("pRF_divNorm").param_names), dtype=object)

    def analysis(rf):
        p = MatStruct(pRFFit=MatStruct(rfType=rf), scanList=np.array([[1.0]]))
        d = MatStruct(linearCoords=np.array([[1.0, 2.0]]), params=np.zeros((8, 2)),
                      r=np.zeros((2, 1)), paramsInfo=MatStruct(paramNames=names.reshape(1, -1)))
        cell = np.empty((1, 1), dtype=object)
        cell[0, 0] = d
        return p, cell

    (pa, da), (pb, db) = analysis("divNorm"), analysis(DNN)
    with pytest.raises(MG.ModelMismatch, match="convolves the drives with the HRF before"):
        MG.check_models(pa, pb, da, db)
    with pytest.raises(MG.ModelMismatch, match="pRF_divNormNeural.m"):
        MG.check_models(pb, pa, db, da)
    MG.check_models(pb, analysis(DNN)[0], db, analysis(DNN)[1])
