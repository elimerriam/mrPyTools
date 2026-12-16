"""analysis/prf/signature.py -- whether pRF fits can be joined (saveAnalysis' Merge, a continued
run) or compared as two models' fits: one test per key's policy, the symmetry of compare where
nothing is joined, the comparison of two models' fits, the order of a continued run's checks, the
messages; the provenance record's settings (signature.RECORDED_SETTINGS from a pool.FitStatic),
its MATLAB-displayable layout and its values across a MAT round trip (core/provenance.py) -- and
analysis/prf/fields.py, the one table of per-voxel fields (its consistency with the models, the
driver's overlay specs and the merge). Unit tests on synthetic params and d: no session."""

import itertools

import numpy as np
import pytest

from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import fields as F
from mrpytools.analysis.prf import fit as FIT
from mrpytools.analysis.prf import lean as LEAN
from mrpytools.analysis.prf import merge as MG
from mrpytools.analysis.prf import models as M
from mrpytools.analysis.prf import optim as OPT
from mrpytools.analysis.prf import pool as P
from mrpytools.analysis.prf import signature as SG
from mrpytools.analysis.prf import stimulus as S
from mrpytools.core import provenance as PV
from mrpytools.io.matfile import MatStruct, loadmat, savemat

GAUSS = ("x", "y", "rfWidth")
HDR5 = ("x", "y", "rfWidth", "timelag", "tau")
HDR8 = HDR5 + ("amp2", "timelag2", "tau2")
CSS = ("x", "y", "rfWidth", "exponent")
DIVNORM = ("x", "y", "centerWidth", "surroundWidth", "centerAmplitude", "surroundAmplitude",
           "actConst", "divConst")
DOG = ("x", "y", "rfWidth", "surroundWidth", "centerAmplitude", "surroundAmplitude", "exponent")
LIB = "GLMsingle library"
LM = "levenberg-marquardt"
#: a levenberg-marquardt fit's settings as the record keeps them (signature.RECORDED_SETTINGS)
LM_SETTINGS = {"fit_LEAN_OBJECTIVE": True, "lean_MARGIN": 1024.0, "lean_GIVE_UP_AFTER": 30.0,
               "fit_MATLAB_LM_SINGLE": False, "optim_MATLAB_QUAD1D": False,
               "fit_PREFIT_BATCH": 256.0}
RECORDS_TEXT = "d.mrpytoolsProvenance of each scan lists the runs that fitted its voxels and how"


def _record(matlab=False, **settings):
    """A record as a levenberg-marquardt run's (:data:`LM_SETTINGS`), some settings changed
    (``fit_LEAN_OBJECTIVE=False``) or left out (``=None``)."""
    base = dict(LM_SETTINGS)
    base.update(settings)
    return PV.provenance_record(matlab=matlab,
                                settings=[(k, v) for k, v in base.items() if v is not None])


def _params(rf="gaussian", *, hrf=None, nested=None, prefit=None, scans=(1,)):
    fit = MatStruct(rfType=rf)
    if hrf is not None:
        fit.hrfType = hrf
    if nested is not None:
        fit.nestedStart = nested
    if prefit is not None:
        fit.prefitOnly = prefit
    return MatStruct(scanNum=np.array([list(map(float, scans))]),
                     tseriesFile=np.array([["run%02d.nii" % s for s in scans]], dtype=object),
                     pRFFit=fit)


def _d(lin, names=GAUSS, *, grid=None, won=None, cv=None, info=True, records=None):
    """A scan's d: voxels ``lin``, fits of the parameters ``names``; ``grid``: the stimulus' (its
    stim struct says 'pixel centres', or nothing: MATLAB's); ``won``: nestedStartWon; ``cv``: a
    fold plan struct; ``records``: the runs' provenance records (the d's last field)."""
    n = len(lin)
    d = MatStruct(linearCoords=np.array([lin], float), params=np.ones((len(names), n)),
                  r=np.ones((n, 1)))
    if info:
        d.paramsInfo = MatStruct(paramNames=np.array(list(names), dtype=object)[None])
    if grid is not None:
        stim = MatStruct(x=np.zeros((2, 2)), y=np.zeros((2, 2)))
        if grid == S.PIXEL_CENTRES:
            stim[S.COORDINATES_FIELD] = S.PIXEL_CENTRES
        d.stim = [stim]
    if won is not None:
        d[SG.NESTED_WON] = np.array([won], float)
    if cv is not None:
        d[SG.CV_FIELD] = cv
    if records is not None:
        PV.with_records(d, records)
    return d


def _plan(folds, labels=None, version=1.0, full=True):
    c = np.empty((1, len(folds)), dtype=object)
    for i, f in enumerate(folds):
        c[0, i] = np.array([f], float)
    lab = np.array([labels or ["run%d" % k for k in range(1, 1 + sum(map(len, folds)))]],
                   dtype=object)
    plan = MatStruct(k=float(len(folds)), folds=c, labels=lab)
    if version is not None:
        plan.planVersion = float(version)
    if full is not None:
        plan.fullDataFit = bool(full)
    return plan


def sig(params, *ds, who="a"):
    return SG.fit_signature(params, list(ds), who=who)


def planned(rf="gaussian", *, matlab=False, hrf="canonical", nested="auto", given=False,
            prefit=False, record=None):
    return SG.planned_signature(
        rf_type=rf, hrf_type=hrf, model=M.prf_model_name(rf, matlab), nested_setting=nested,
        nested_given=given, nested_text="nestedStart '%s'" % nested, prefit_only=prefit,
        provenance=record)


def keys_of(diffs):
    return [(d.key, d.action) for d in diffs]


def _static(fit_type_params=None, **kw):
    """A pool.FitStatic without data (the record's own checks)."""
    base = dict(stim=None, concat_info=None, prefit=None, params_info=None,
                fit_type_params=MatStruct() if fit_type_params is None else fit_type_params,
                frame_period=1.5)
    base.update(kw)
    return P.FitStatic(**base)


# ----------------------------------------------------------------------------------------------
# one test per key's policy
# ----------------------------------------------------------------------------------------------
def test_model_policy():
    """'model': fits already made must name one model -- every pair of scans of both analyses,
    a scan whose d names none agreeing with any --; a run's settings follow the analysis' model
    where the rfType can fit it (models.model_candidates), else are refused."""
    dog = sig(_params("gaussian-DoG-CSS"), _d([1, 2], DOG))
    div = sig(_params("gaussian-DoG-CSS"), _d([3], DIVNORM))
    assert keys_of(SG.compare(div, dog)) == [("model", "refuse")]
    assert SG.compare(dog, dog) == []
    # (a scan that names neither its model nor its parameters agrees with any)
    vague = sig(_params("gaussian-DoG-CSS"), MatStruct(linearCoords=np.array([[4.0]]),
                                                        paramsInfo=MatStruct()))
    assert SG.compare(vague, dog) == [] and SG.compare(vague, div) == []
    # one analysis, one model: two scans of the new one disagree
    two = sig(_params("gaussian-DoG-CSS"), _d([1], DOG), _d([2], DIVNORM))
    assert keys_of(SG.compare(dog, two)) == [("model", "refuse")]
    # a run's settings: followed where the rfType can fit the analysis' model, said
    diffs = SG.compare(div, planned("gaussian-DoG-CSS"), keys=("model",))
    assert keys_of(diffs) == [("model", "follow")] and diffs[0].old[3][0] == "pRF_divNorm"
    assert SG.continue_text(diffs[0], "pRF") == (
        "(pRF) Continuing analysis 'pRF': its voxels were fitted with pRF_divNorm.m (MATLAB's "
        "pRFv2 fits the divNorm model for 'gaussian-DoG-CSS': its prfModel's catch-all), so the "
        "new voxels are fitted with it too -- one analysis holds the fits of one model (a new "
        "analysis with these settings would fit pRF_DoG_CSS.m)")
    assert SG.compare(div, planned("gaussian-DoG-CSS", matlab=True), keys=("model",)) == []
    # ... refused where it cannot
    gauss = sig(_params("gaussian"), _d([1], GAUSS))
    diffs = SG.compare(gauss, planned("gaussian-css"), keys=("model",))
    assert keys_of(diffs) == [("model", "refuse")]
    assert SG.continue_text(diffs[0], "pRF") == (
        "(pRF) Analysis 'pRF' cannot be continued with these settings: its voxels were fitted "
        "with pRF_gaussian.m (rfType 'gaussian') and rfType 'gaussian-css' fits pRF_css.m -- one "
        "analysis holds the fits of one model. Nothing was computed.")
    # the merge's message (and exception)
    with pytest.raises(MG.ModelMismatch, match="MATLAB's pRFv2 fits the divNorm model"):
        MG.check_models(_params("gaussian-DoG-CSS"), _params("gaussian-DoG-CSS"),
                        [_d([3], DIVNORM)], [_d([1, 2], DOG)])


def test_param_names_policy():
    """'paramNames': the parameter names -- else their count -- must be equal, every scan
    (gaussian-hdr with diffOfGamma switched: five against eight); a run's settings are refused
    before anything is computed, naming both."""
    five = sig(_params("gaussian-hdr"), _d([1, 2], HDR5), who="its file f.mat")
    eight = sig(_params("gaussian-hdr"), _d([3], HDR8))
    assert keys_of(SG.compare(five, eight)) == [("paramNames", "refuse")]
    # (no paramsInfo: the counts tell)
    assert keys_of(SG.compare(sig(_params("gaussian-hdr"), _d([1], HDR5, info=False)),
                              sig(_params("gaussian-hdr"), _d([2], HDR8, info=False)))) == \
        [("paramNames", "refuse")]
    new = ("these settings", 1, "gaussian-hdr", ("pRF_gaussianhdr", HDR8, 8))
    diffs = SG.compare(five, planned("gaussian-hdr").with_scan(1, fits=new), keys=("paramNames",))
    assert keys_of(diffs) == [("paramNames", "refuse")]
    assert SG.continue_text(diffs[0], "pRF") == (
        "(pRF) Analysis 'pRF' cannot be continued with these settings: its file f.mat holds fits "
        "of pRF_gaussianhdr.m (rfType 'gaussian-hdr', scan 1: x y rfWidth timelag tau), these "
        "settings would add fits of pRF_gaussianhdr.m (rfType 'gaussian-hdr', scan 1: x y rfWidth "
        "timelag tau amp2 timelag2 tau2) -- saveAnalysis' Merge would not join them (one "
        "analysis holds the fits of one model and parameter set). Nothing was computed.")
    same = ("these settings", 1, "gaussian-hdr", ("pRF_gaussianhdr", HDR5, 5))
    assert SG.compare(five, planned("gaussian-hdr").with_scan(1, fits=same),
                      keys=("paramNames",)) == []


def test_hrf_type_policy():
    """'hrfType': must be equal where both hold fits -- 'canonical' also without the field (as
    MATLAB makes analyses); a run's settings are refused."""
    can = sig(_params(hrf="canonical"), _d([1]), who="the analysis in the file")
    bare = sig(_params(), _d([2]))
    lib = sig(_params(hrf=LIB), _d([3]), who="this analysis")
    assert SG.compare(can, bare) == []
    diffs = SG.compare(can, lib)
    assert keys_of(diffs) == [("hrfType", "refuse")]
    assert SG.merge_text(diffs[0]) == (
        "(pRFMergeParams) Not merged: the analysis in the file holds fits made with hrfType "
        "'canonical', this analysis fits made with hrfType 'GLMsingle library' -- one analysis "
        "cannot hold the fits of two HRF settings. The file is unchanged; the new analysis stays "
        "in the view (File > Analysis > Save can save it under another name).")
    # no fits on one side: nothing to keep apart
    assert SG.compare(sig(_params(hrf=LIB)), can) == []
    diffs = SG.compare(lib, planned(hrf="canonical"), keys=("hrfType",))
    assert keys_of(diffs) == [("hrfType", "refuse")]
    assert "its voxels were fitted with hrfType 'GLMsingle library' and these settings have " \
           "hrfType 'canonical'" in SG.continue_text(diffs[0], "pRFlib")
    with pytest.raises(MG.HRFMismatch):
        MG.check_models(_params(hrf=LIB), _params(), [_d([1])], [_d([2])])


def test_stim_grid_policy():
    """'stimGrid' (per scan): fits already made must be on one grid -- prefit-only fits too --;
    a run's settings follow the analysis' grid (said); scans one side lacks, and d.stim that
    says nothing, are not compared."""
    mat = sig(_params(), _d([1], grid=S.MATLAB_GRID), who="the analysis in the file")
    cen = sig(_params(prefit=1.0), _d([2], grid=S.PIXEL_CENTRES), who="this analysis")
    diffs = SG.compare(mat, cen)
    assert keys_of(diffs) == [("stimGrid", "refuse")] and diffs[0].scan == 1
    assert SG.merge_text(diffs[0]).startswith(
        "(pRFMergeParams) Not merged: for scan 1 the analysis in the file holds fits made on "
        "MATLAB's stimulus grid (x / y from edge to edge: N/(N-1) stretched), this analysis fits "
        "made on the stimulus' pixel centres (mrPyTools' default) -- one analysis cannot hold "
        "fits on two grids")
    with pytest.raises(MG.StimGridMismatch, match="two grids"):
        MG.check_models(_params(), _params(prefit=1.0), [_d([1], grid=S.MATLAB_GRID)],
                        [_d([2], grid=S.PIXEL_CENTRES)])
    assert SG.compare(mat, sig(_params(), _d([2]))) == []            # (no stimulus: no grid)
    assert SG.compare(mat, sig(_params(), None, _d([2], grid=S.PIXEL_CENTRES))) == []
    diffs = SG.compare(mat, planned().with_scan(1, stim_grid=S.PIXEL_CENTRES),
                       keys=("stimGrid",), scans=(1,))
    assert keys_of(diffs) == [("stimGrid", "follow")] and diffs[0].old == S.MATLAB_GRID
    cont = SG.Continuation("gridtest", [mat], planned())
    got = cont.grid(1, True)
    assert not got.refused and got.value is False and got.messages == [
        "(pRF) Continuing analysis 'gridtest': the voxels of its scan 1 were fitted on MATLAB's "
        "stimulus grid (x / y from edge to edge: N/(N-1) stretched), so the new voxels are "
        "fitted on it too -- one analysis holds the fits of one stimulus grid (a new analysis "
        "with these settings would use the stimulus' pixel centres (mrPyTools' default))"]
    assert cont.grid(1, False).messages == [] and cont.grid(2, True).value is True


def test_nested_start_policy():
    """'nestedStart' (per scan): fits made with and without the nested start do not join --
    unless the new fits joined to them are prefit-only (a merge, ``joining``) --; a run's
    settings follow the analysis' where their params have no nestedStart of their own, else are
    refused; two models' fits compared (the model ignored) differ in it without a difference
    where both settings are 'auto'."""
    on = sig(_params("gaussian-css", nested="on"), _d([1], CSS, won=[1]),
             who="the analysis in the file")
    off = sig(_params("gaussian-css", nested="off"), _d([2], CSS), who="this analysis")
    diffs = SG.compare(on, off)
    assert keys_of(diffs) == [("nestedStart", "refuse")]
    assert SG.merge_text(diffs[0]).startswith(
        "(pRFMergeParams) Not merged: for scan 1 the analysis in the file holds fits made with "
        "the nested start (nestedStart), this analysis fits made without it -- one analysis "
        "cannot hold the fits of both.")
    # a merge: the new analysis' prefit-only fits join either kind (pRFMergeParams' rule) ...
    pre_new = sig(_params("gaussian-css", prefit=1.0), _d([2], CSS))
    assert SG.compare(on, pre_new, joining=True) == []
    MG.check_models(_params("gaussian-css", nested="on"), _params("gaussian-css", prefit=1.0),
                    [_d([1], CSS, won=[1])], [_d([2], CSS)])
    # ... (a file's prefit-only fits cannot be told from fits without it: those are refused)
    pre = sig(_params("gaussian-css", prefit=1.0), _d([1], CSS))
    assert keys_of(SG.compare(pre, on, joining=True)) == [("nestedStart", "refuse")]
    # ... and between analyses that are not joined the two are compared alike, whichever is
    # prefit-only
    assert keys_of(SG.compare(on, pre_new)) == [("nestedStart", "refuse")]
    assert keys_of(SG.compare(pre, on)) == [("nestedStart", "refuse")]
    # a run's settings: params without nestedStart follow, with one that differs refused
    follow = SG.compare(on, planned("gaussian-css").with_scan(1, nested_start=False),
                        keys=("nestedStart",), scans=(1,))
    assert keys_of(follow) == [("nestedStart", "follow")]
    refuse = SG.compare(on, planned("gaussian-css", nested="off", given=True).with_scan(
        1, nested_start=False), keys=("nestedStart",), scans=(1,))
    assert keys_of(refuse) == [("nestedStart", "refuse")]
    assert SG.continue_text(refuse[0], "pRFcss") == (
        "(pRF) Analysis 'pRFcss' cannot be continued with these settings: the voxels of its scan "
        "1 were fitted with the nested start and these settings fit without it (nestedStart "
        "'off') -- one analysis holds the fits of one fitting procedure. Nothing was computed.")
    got = SG.Continuation("pRFcss", [on], planned("gaussian-css")).nested(1, False)
    assert got.value is True and got.messages == [
        "(pRF) Continuing analysis 'pRFcss': the voxels of its scan 1 were fitted with the "
        "nested start, so the new voxels are fitted with it too (these settings have no "
        "nestedStart of their own)"]
    # two models' fits: 'auto' decides by the model -- no difference; set otherwise -- one
    css = sig(_params("gaussian-css"), _d([1], CSS))
    dnn = sig(_params("divNorm-neural"), _d([1], DIVNORM, won=[1]))
    assert SG.compare(css, dnn, ignore=("model", "paramNames")) == []
    assert keys_of(SG.compare(css, dnn, keys=("nestedStart",))) == [("nestedStart", "refuse")]
    css_off = sig(_params("gaussian-css", nested="off"), _d([1], CSS))
    assert keys_of(SG.compare(css_off, dnn, ignore=("model", "paramNames"))) == \
        [("nestedStart", "refuse")]


def test_view_and_file_disagree_whichever_is_prefit_only():
    """The regression of 2026-12-15 (signature.py's first form): a script's continued run (no
    nestedStart of its own, not prefit-only) of an analysis whose file holds nested-start fits
    while the view holds a prefit-only analysis of that name without them is refused, as before
    signature.py, naming both -- the view's analysis is not joined to the file, so its being
    prefit-only does not make it agree; a prefit-only file and a nested-start view alike."""
    file_a = sig(_params("gaussian-css", nested="on"), _d([1, 2], CSS, won=[1, 0]),
                 who="its file f.mat")
    view_a = sig(_params("gaussian-css", prefit=1.0), _d([3], CSS),
                 who="the analysis in the view")
    for olds in ([file_a, view_a], [view_a, file_a]):
        got = SG.Continuation("pRF", olds, planned("gaussian-css")).nested(1, False)
        a, b = olds[0].who, olds[1].who
        how_a = "with" if olds[0] is file_a else "without"
        how_b = "without" if olds[0] is file_a else "with"
        assert got.refused and got.messages == [
            "(pRF) Analysis 'pRF' cannot be continued: %s holds fits of scan 1 made %s the nested "
            "start, %s holds fits made %s it -- one analysis holds the fits of one fitting "
            "procedure. Nothing was computed." % (a, how_a, b, how_b) + SG.SAVE_HINT]
    assert SG.disagreement([file_a, view_a], "nestedStart", 1).action == "refuse"


def test_compare_is_symmetric_where_nothing_is_joined():
    """Between analyses that are not joined -- the view's and its file, two models' fits --
    every key but the provenance finds the same differences either way round
    (``compare(a, b)`` and ``compare(b, a)``); a merge (``joining``) differs only by its rule
    for the new analysis' prefit-only fits (nestedStart)."""
    def analysis(model, hrf, grid, nested, prefit, plan):
        names = CSS if model else GAUSS
        return sig(_params("gaussian-css" if model else "gaussian", hrf=LIB if hrf else None,
                           prefit=1.0 if prefit else None),
                   _d([1], names, grid=S.PIXEL_CENTRES if grid else S.MATLAB_GRID,
                      won=[1] if nested else None,
                      cv=_plan([[1], [2]]) if plan else None))
    cases = [analysis(*bits) for bits in itertools.product([0, 1], repeat=6)]
    asymmetric = 0
    for a, b in itertools.combinations(cases, 2):
        ab = sorted(keys_of(SG.compare(a, b)))
        assert ab == sorted(keys_of(SG.compare(b, a)))
        ab_join, ba_join = keys_of(SG.compare(a, b, joining=True)), \
            keys_of(SG.compare(b, a, joining=True))
        if sorted(ab_join) != sorted(ba_join):
            asymmetric += 1
            only = set(ab_join) ^ set(ba_join)
            assert only == {("nestedStart", "refuse")} and (a.prefit_only or b.prefit_only)
    assert asymmetric > 0


def test_cross_validation_policy():
    """'crossValidation' (per scan): a cross-validated scan's fold plan (d's CV_FIELD: k, folds,
    planVersion, fullDataFit) must be equal -- cross-validated and ordinary fits never join --,
    its run labels information only; a run's settings follow the analysis' plan where both are
    cross-validated (said) and are refused where one is and the other not."""
    plan = _plan([[1, 5], [2, 6], [3, 7], [4, 8]])
    cv = sig(_params(), _d([1], cv=plan), who="the analysis in the file")
    assert SG.cv_plan_of(_d([1], cv=plan)) == SG.CVPlan(
        4, ((1, 5), (2, 6), (3, 7), (4, 8)), tuple("run%d" % k for k in range(1, 9)), 1.0, True)
    assert SG.cv_plan_of(_d([1])) is None
    ordinary = sig(_params(), _d([2]), who="this analysis")
    diffs = SG.compare(cv, ordinary)
    assert keys_of(diffs) == [("crossValidation", "refuse")]
    same = _plan([[1, 5], [2, 6], [3, 7], [4, 8]])
    assert SG.compare(cv, sig(_params(), _d([2], cv=same))) == []
    # (the labels are information: a corrected label is the same plan)
    relabelled = _plan([[1, 5], [2, 6], [3, 7], [4, 8]], labels=["wedge"] * 4 + ["bars"] * 4)
    assert SG.compare(cv, sig(_params(), _d([2], cv=relabelled))) == []
    for other in (_plan([[1, 3, 5, 7], [2, 4, 6, 8]]), _plan([[1, 5], [2, 6], [3, 7], [4, 8]],
                                                              version=2.0),
                  _plan([[1, 5], [2, 6], [3, 7], [4, 8]], full=False)):
        assert keys_of(SG.compare(cv, sig(_params(), _d([2], cv=other)))) == \
            [("crossValidation", "refuse")]
    with pytest.raises(MG.CrossValidationMismatch, match="two fold plans") as err:
        MG.check_models(_params(), _params(), [_d([1], cv=plan)], [_d([2])])
    assert isinstance(err.value, MG.ModelMismatch)
    assert "cross-validated fits (4 folds holding out runs [1 5], [2 6], [3 7], [4 8]" in \
        str(err.value) and "fits without cross-validation" in str(err.value)
    # a continued run: an ordinary run of a cross-validated analysis, or the reverse, refused
    got = SG.Continuation("pRFcv", [cv], planned()).cross_validation(1, None)
    assert got.refused and got.messages[-1].startswith(
        "(pRF) Analysis 'pRFcv' cannot be continued with these settings: the voxels of its scan "
        "1 are cross-validated fits")
    assert not SG.Continuation("pRF", [ordinary], planned()).cross_validation(1, None).refused
    got = SG.Continuation("pRF", [ordinary], planned()).cross_validation(
        1, SG.cv_plan_of(_d([2], cv=plan)))
    assert got.refused and "fits without cross-validation and these settings would make " \
        "cross-validated fits" in got.messages[-1]
    # ... a cross-validated run follows the analysis' plan, said
    mine = SG.cv_plan_of(_d([1], cv=_plan([[1, 3, 5, 7], [2, 4, 6, 8]])))
    got = SG.Continuation("pRFcv", [cv], planned()).cross_validation(1, mine)
    assert not got.refused and got.value == SG.cv_plan_of(_d([1], cv=plan))
    assert got.messages == [
        "(pRF) Continuing analysis 'pRFcv': the voxels of its scan 1 are cross-validated fits (4 "
        "folds holding out runs [1 5], [2 6], [3 7], [4 8]; plan version 1; with the fit of all "
        "runs; run labels run1, run2, run3, run4, run5, run6, run7, run8), so the new voxels are "
        "fitted with that fold plan too -- one analysis holds the fits of one fold plan (a new "
        "analysis with these settings would make cross-validated fits (2 folds holding out runs "
        "[1 3 5 7], [2 4 6 8]; plan version 1; with the fit of all runs; run labels run1, run2, "
        "run3, run4, run5, run6, run7, run8))"]
    got = SG.Continuation("pRFcv", [cv], planned()).cross_validation(
        1, SG.cv_plan_of(_d([1], cv=relabelled)))
    assert not got.refused and got.messages == []


# ----------------------------------------------------------------------------------------------
# the provenance: warn only (decision B), per scan (decision A)
# ----------------------------------------------------------------------------------------------
def test_provenance_policy_warns_and_never_refuses(headless_ui):
    """'provenance' (per scan): the records of the runs that fitted a scan's voxels -- where the
    settings used (those both records have) or ``matlab`` differ, a 'warn' difference, never a
    refusal; the port's version and commit are notes (a difference of them alone: reported by
    compare, said by nobody); scans or analyses without records are compared with nothing."""
    now = _record()
    base = sig(_params(), _d([1], records=[now]), who="the analysis in the file")
    assert SG.compare(base, sig(_params(), _d([2], records=[_record()]))) == []
    for other in (_record(matlab=True), _record(fit_LEAN_OBJECTIVE=False),
                  _record(fit_MATLAB_LM_SINGLE=True), _record(optim_MATLAB_QUAD1D=True),
                  _record(lean_MARGIN=2.0), _record(fit_PREFIT_BATCH=64.0),
                  _record(models_DOG_CSS_LITERAL_POWER=True,
                          fit_LEAN_OBJECTIVE=False)):
        diffs = SG.compare(base, sig(_params(), _d([2], records=[other]), who="this analysis"))
        assert keys_of(diffs) == [("provenance", "warn")] and diffs[0].scan == 1
        assert diffs[0].detail.made and not diffs[0].detail.notes
    # a setting only one record has did not act on the other's fits: not compared
    pre = _record(fit_LEAN_OBJECTIVE=None, lean_MARGIN=None, lean_GIVE_UP_AFTER=None,
                  optim_MATLAB_QUAD1D=None)
    assert SG.compare(base, sig(_params(), _d([2], records=[pre]))) == []
    # a setting this version does not know (a newer record's) is compared all the same
    newer = PV.provenance_record(settings=list(LM_SETTINGS.items()) + [("fit_NEW_SWITCH", 1.0)])
    newest = PV.provenance_record(settings=list(LM_SETTINGS.items()) + [("fit_NEW_SWITCH", 2.0)])
    diffs = SG.compare(sig(_params(), _d([1], records=[newer])),
                       sig(_params(), _d([2], records=[newest])))
    assert keys_of(diffs) == [("provenance", "warn")]
    assert diffs[0].detail.made == (("fit_NEW_SWITCH", 1.0, 2.0),)
    # the commit alone: a 'warn' difference with a note, which no merge or Continue says
    changed = now.copy(deep=True)
    changed.commit = "0" * 40
    diffs = SG.compare(base, sig(_params(), _d([2], records=[changed]), who="this analysis"))
    assert keys_of(diffs) == [("provenance", "warn")]
    assert diffs[0].detail.made == () and diffs[0].detail.notes == (
        ("commit", now.commit, "0" * 40),)
    assert SG.provenance_text(diffs) is None and SG.provenance_text(diffs, "pRF") is None
    # no records on one side, or no fits: nothing
    assert SG.compare(base, sig(_params(), _d([2]))) == []
    assert SG.compare(base, sig(_params())) == []
    # the merge never refuses: it says the differences once, for every scan, with the notes
    later = now.copy(deep=True)
    later.version = "9.9"
    later.fit_LEAN_OBJECTIVE = False
    p2 = _params(scans=(1, 2))
    MG.check_models(p2, p2, [_d([1], records=[now]), _d([5], records=[now])],
                    [_d([2], records=[later]), _d([6], records=[later])])
    assert headless_ui.warnings == [
        "(pRFMergeParams) Merging fits made differently: for scans 1 and 2 the analysis in the "
        "file holds fits made with fit.LEAN_OBJECTIVE True, this analysis fits made with "
        "fit.LEAN_OBJECTIVE False. The merged analysis holds both (" + RECORDS_TEXT + ") (also "
        "different: version '%s' / '9.9')" % now.version]
    headless_ui.calls.clear()
    # a continued run's records (the new d lists every one of the file's): said by its run before
    # computing, not again by the merge
    MG.check_models(_params(), _params(), [_d([1], records=[now])],
                    [_d([2], records=[now, later])])
    assert headless_ui.warnings == []
    # the commit alone: nothing said
    MG.check_models(_params(), _params(), [_d([1], records=[now])], [_d([2], records=[changed])])
    assert headless_ui.warnings == []
    assert not hasattr(MG, "ProvenanceMismatch") and "provenance" not in MG.REFUSALS


def test_continued_run_says_the_provenance_once():
    """A continued run's provenance stage (after the model: Continuation.provenance) compares the
    record its fits will have with the records of the scans it fits, of the analysis it continues:
    one warning where the settings used or matlab differ (version and commit noted), never a
    refusal; nothing where they agree, or where only the commit differs."""
    now = _record()
    a = sig(_params(scans=(1, 2)), _d([1], records=[now]), _d([2], records=[now]),
            who="its file f.mat")
    cont = SG.Continuation("pRF", [a], planned())
    assert cont.provenance([1, 2], now).messages == []
    got = cont.provenance([1, 2], _record(matlab=True, fit_MATLAB_LM_SINGLE=True,
                                          optim_MATLAB_QUAD1D=True))
    assert not got.refused and got.messages == [
        "(pRF) Continuing analysis 'pRF': the voxels of its scans 1 and 2 were fitted with matlab "
        "False, fit.MATLAB_LM_SINGLE False, optim.MATLAB_QUAD1D False and this run fits with "
        "matlab True, fit.MATLAB_LM_SINGLE True, optim.MATLAB_QUAD1D True -- the analysis will "
        "hold fits made both ways (" + RECORDS_TEXT + ")"]
    # only the scans the run fits
    two = sig(_params(scans=(1, 2)), _d([1], records=[now]),
              _d([2], records=[_record(fit_LEAN_OBJECTIVE=False)]), who="its file f.mat")
    assert SG.Continuation("pRF", [two], planned()).provenance([1], now).messages == []
    assert len(SG.Continuation("pRF", [two], planned()).provenance([2], now).messages) == 1
    other = now.copy(deep=True)
    other.commit = "f" * 40
    assert cont.provenance([1, 2], other).messages == []
    # an analysis without records (MATLAB's, the port's before 2026-12-16): nothing
    bare = sig(_params(), _d([1]), who="its file f.mat")
    assert SG.Continuation("pRF", [bare], planned()).provenance([1], now).messages == []
    assert SG.Continuation("pRF", [bare], planned()).records([1]) == {}


def test_continued_run_compares_the_analysis_it_continues():
    """Mutants M2 / M6 of the review, adapted: the analyses a continued run concerns -- its file
    (which saveAnalysis' Merge joins the new voxels with), then the view's -- give each scan's
    records from the first that holds fits of the scan (signature.combine; finding 2: the records'
    source is the scans' others'): a run whose record equals the view's but not the file's is said;
    one that equals the file's is not; the records a continued run's d lists first are the
    file's."""
    a_rec = _record()
    b_rec = _record(fit_LEAN_OBJECTIVE=False)
    file_a = sig(_params(), _d([1], records=[a_rec]), who="its file f.mat")
    view_a = sig(_params(), _d([2], records=[b_rec]), who="the analysis in the view")
    cont = SG.Continuation("pRF", [file_a, view_a], planned())
    assert cont.old.scan(1).provenance == (PV.read_record(a_rec),)
    got = cont.provenance([1], b_rec)
    assert not got.refused and got.messages == [
        "(pRF) Continuing analysis 'pRF': the voxels of its scan 1 were fitted with "
        "fit.LEAN_OBJECTIVE True and this run fits with fit.LEAN_OBJECTIVE False -- the analysis "
        "will hold fits made both ways (" + RECORDS_TEXT + ")"]
    assert cont.provenance([1], a_rec).messages == []
    assert cont.records([1]) == {1: [a_rec]} and cont.records([2]) == {}
    # the view's analysis alone (a run that does not save): its records
    alone = SG.Continuation("pRF", [view_a], planned())
    assert alone.provenance([1], b_rec).messages == [] and alone.records([1]) == {1: [b_rec]}
    # combine: the HRF and the records from the analyses that hold fits (a file with none: the
    # view's)
    empty = sig(_params(hrf=LIB), who="its file f.mat")
    both = SG.combine([empty, view_a])
    assert both.hrf_type == "canonical" and both.scan(1).provenance == (PV.read_record(b_rec),)
    # (the provenance never refuses: no disagreement between the view and its file)
    assert SG.disagreement([file_a, view_a], "provenance") is None


def test_switch_policy_classes_every_fit_switch():
    """Mutant M1 of the review, adapted: every module switch a fit reads (pool.FIT_SWITCHES) is
    classed -- a new switch must be classed when it is added --, LSQNONLIN_ALGORITHM inert, the
    prefit's batch and the lean tunables rounding-level; the record keeps exactly the 'numbers'
    and 'rounding' switches (RECORDED_SETTINGS), each under its MATLAB field name."""
    names = {"%s.%s" % (m.lstrip("."), n) for m, n in P.FIT_SWITCHES}
    assert names == set(SG.SWITCH_POLICY)
    assert set(SG.SWITCH_POLICY.values()) == {"numbers", "rounding", "keyed", "inert"}
    assert {k for k, v in SG.SWITCH_POLICY.items() if v == "keyed"} == {
        "models.DOG_CSS_MODEL", "stimulus.MATLAB_STIM_COORDINATES"}
    assert {k for k, v in SG.SWITCH_POLICY.items() if v == "rounding"} == {
        "fit.PREFIT_BATCH", "lean.MARGIN", "lean.GIVE_UP_AFTER"}
    assert SG.SWITCH_POLICY["optim.LSQNONLIN_ALGORITHM"] == "inert"
    recorded = [s for s, _f, _w in SG.RECORDED_SETTINGS]
    assert len(recorded) == len(set(recorded))
    assert set(recorded) == {k for k, v in SG.SWITCH_POLICY.items()
                             if v in ("numbers", "rounding")}
    for switch, field, _what in SG.RECORDED_SETTINGS:
        assert field == switch.replace(".", "_", 1) and PV.is_field_name(field)


def test_lsqnonlin_algorithm_is_inert():
    """optim.LSQNONLIN_ALGORITHM changes no number: a lower-case value runs the one algorithm
    lsqnonlin ports (only its output's label differs), any other makes the call raise."""
    def residual(x):
        return np.array([x[0] - 1.0, 10 * (x[1] - x[0] ** 2), 0.3 * x[0] * x[1] - 0.2])
    lb, ub = np.array([-5.0, -5.0]), np.array([5.0, 5.0])
    ends = []
    for alg in ("trust-region-reflective", "levenberg-marquardt"):
        old = OPT.LSQNONLIN_ALGORITHM
        try:
            OPT.LSQNONLIN_ALGORITHM = alg
            x, rn, _r, _f, out = OPT.lsqnonlin(residual, np.array([-1.2, 1.0]), lb, ub,
                                               {"Display": "off"})[:5]
            ends.append((x.tolist(), rn))
            assert out["algorithm"] == alg
            OPT.LSQNONLIN_ALGORITHM = "Levenberg-Marquardt"
            with pytest.raises(NotImplementedError):
                OPT.lsqnonlin(residual, np.array([-1.2, 1.0]), lb, ub, {"Display": "off"})
        finally:
            OPT.LSQNONLIN_ALGORITHM = old
    assert ends[0] == ends[1]


# ----------------------------------------------------------------------------------------------
# the record: the settings used, from the FitStatic; plain fields; its values across a round trip
# ----------------------------------------------------------------------------------------------
def test_fit_settings_are_those_the_fits_used(monkeypatch):
    """signature.fit_settings / provenance_record from a pool.FitStatic: each setting only where
    it acts (the objective and the lean tunables for fits that are not prefit-only, the lean
    tunables with the lean objective only, levenberg-marquardt's precision -- also prefit-only:
    its r2 -- and quad1d -- not prefit-only --, pRF_DoG_CSS's power for that model only, the
    prefit's batch always), with the value in effect: ``matlab=True`` gives MATLAB's precision,
    quad1d and power whatever the switches; the switches as the FitStatic's snapshot holds them,
    not as the modules hold them when the record is made."""
    lm = MatStruct(rfType="gaussian", algorithm=LM)
    rec = SG.provenance_record(_static(lm, model="pRF_gaussian"))
    assert list(rec.keys()) == list(PV.FIXED_FIELDS) + list(LM_SETTINGS)
    assert PV.read_record(rec) == PV.read_record(_record())
    # matlab=True: MATLAB's single precision and quad1d (the switches say False)
    assert not FIT.MATLAB_LM_SINGLE and not OPT.MATLAB_QUAD1D
    got = dict(SG.fit_settings(_static(lm, matlab=True, model="pRF_gaussian")))
    assert got["fit_MATLAB_LM_SINGLE"] is True and got["optim_MATLAB_QUAD1D"] is True
    assert SG.provenance_record(_static(lm, matlab=True, model="pRF_gaussian")).matlab is True
    # prefit-only: no objective, no lean tunables, no quad1d; the precision (its r2) and batch
    pre = MatStruct(rfType="gaussian", algorithm=LM, prefitOnly=1.0)
    assert [k for k, _v in SG.fit_settings(_static(pre, model="pRF_gaussian"))] == [
        "fit_MATLAB_LM_SINGLE", "fit_PREFIT_BATCH"]
    # nelder-mead: no levenberg-marquardt field; the lean objective off: no lean tunables
    nm = MatStruct(rfType="gaussian", algorithm="nelder-mead")
    assert [k for k, _v in SG.fit_settings(_static(nm, lean=False, model="pRF_gaussian"))] == [
        "fit_LEAN_OBJECTIVE", "fit_PREFIT_BATCH"]
    # pRF_DoG_CSS: its power (matlab=True: literal); not for MATLAB's divNorm
    dog = MatStruct(rfType="gaussian-DoG-CSS", algorithm="nelder-mead")
    assert dict(SG.fit_settings(_static(dog, model="pRF_DoG_CSS")))[
        "models_DOG_CSS_LITERAL_POWER"] is False
    assert dict(SG.fit_settings(_static(dog, model="pRF_DoG_CSS", literal_power=True)))[
        "models_DOG_CSS_LITERAL_POWER"] is True
    assert dict(SG.fit_settings(_static(dog, model="pRF_DoG_CSS", matlab=True)))[
        "models_DOG_CSS_LITERAL_POWER"] is True
    assert "models_DOG_CSS_LITERAL_POWER" not in dict(SG.fit_settings(
        _static(dog, model="pRF_divNorm")))
    # (no model given: the one the rfType runs)
    assert "models_DOG_CSS_LITERAL_POWER" in dict(SG.fit_settings(_static(dog)))
    # every setting the record lists has its rule: a levenberg-marquardt fit of pRF_DoG_CSS has
    # them all, in RECORDED_SETTINGS' order
    every = MatStruct(rfType="gaussian-DoG-CSS", algorithm=LM)
    assert [k for k, _v in SG.fit_settings(_static(every, model="pRF_DoG_CSS"))] == \
        [f for _s, f, _w in SG.RECORDED_SETTINGS]
    # the snapshot's values, not the modules' at the time of asking (mutant M18's kind)
    monkeypatch.setattr(LEAN, "MARGIN", 4.0)
    monkeypatch.setattr(FIT, "PREFIT_BATCH", 7)
    monkeypatch.setattr(OPT, "MATLAB_QUAD1D", True)
    st = _static(lm, model="pRF_gaussian")
    monkeypatch.undo()
    got = dict(SG.fit_settings(st))
    assert got["lean_MARGIN"] == 4.0 and got["fit_PREFIT_BATCH"] == 7.0
    assert got["optim_MATLAB_QUAD1D"] is True
    # the resolved choices: an explicit double / lean / literal_power
    assert dict(SG.fit_settings(_static(lm, double=False, model="pRF_gaussian")))[
        "fit_MATLAB_LM_SINGLE"] is True


def test_record_fields_are_plain_and_matlab_displayable(tmp_path):
    """Every field of a record is a text, a double or a logical (no struct: MATLAB's mrParamsDisp
    stops at a struct whose fields are all structs); the d keeps the records as a 1 x n cell, its
    last field; a MAT round trip gives the same Provenance s; a setting that is no plain value, or
    no MATLAB field name, is refused when the record is made."""
    for static in (_static(MatStruct(rfType="gaussian", algorithm=LM), model="pRF_gaussian"),
                   _static(MatStruct(rfType="gaussian-DoG-CSS", prefitOnly=1.0),
                           model="pRF_DoG_CSS", matlab=True)):
        rec = SG.provenance_record(static)
        assert list(rec.keys())[:5] == list(PV.FIXED_FIELDS)
        for k in rec.keys():
            assert PV.is_field_name(k) and isinstance(rec[k], (str, float, bool)), (k, rec[k])
    d = _d([1, 2], records=[_record(), _record(matlab=True)])
    assert list(d.keys())[-1] == PV.PROVENANCE_FIELD
    cell = d[PV.PROVENANCE_FIELD]
    assert isinstance(cell, np.ndarray) and cell.dtype == object and cell.shape == (1, 2)
    path = str(tmp_path / "d.mat")
    savemat(path, {"d": d})
    back = loadmat(path)["d"]
    assert PV.records_of(back) == PV.records_of(d) == (PV.read_record(_record()),
                                                       PV.read_record(_record(matlab=True)))
    for bad in ([("struct", MatStruct(a=1.0))], [("1abc", 1.0)], [("matlab", True)],
                [("x" * 64, 1.0)], [("array", np.ones(3))]):
        with pytest.raises(ValueError):
            PV.provenance_record(settings=bad)


def test_record_values_compare_across_a_round_trip(tmp_path):
    """core/provenance.py's values compare as they came, after a MAT round trip too: a list and
    the cell it is saved as, a one-element list and its element, [] and nothing, NaN and NaN, ''
    and nothing, an integer and its double -- no false difference."""
    rec = MatStruct(recordVersion=2.0, software="mrPyTools", version="0.0.1", commit="",
                    matlab=False)
    rec.aList = [1.0, 2.0]
    rec.one = [5.0]
    rec.none = []
    rec.nan = float("nan")
    rec.text = ""
    rec.anInt = 3
    rec.flags = [True, False]
    rec.names = ["a", "b"]
    rec.nested = [[1, 2], [3, 4]]
    path = str(tmp_path / "rec.mat")
    savemat(path, {"rec": rec})
    back = loadmat(path)["rec"]
    assert PV.read_record(back) == PV.read_record(rec)
    got = PV.read_record(back).settings_dict()
    assert got["aList"] == (1.0, 2.0) and got["one"] == 5.0 and got["none"] is None
    assert got["text"] is None and got["anInt"] == 3.0 and got["flags"] == (True, False)
    assert np.isnan(got["nan"]) and got["nested"] == ((1.0, 2.0), (3.0, 4.0))
    assert PV.differences(PV.read_record(back), PV.read_record(rec)) == ([], [])
    assert PV._plain(np.array([[1.0, 2.0]])) == PV._plain([1.0, 2.0]) == (1.0, 2.0)
    assert PV._plain(np.float32(0.5)) == 0.5 and PV._plain(np.array(["ab"])) == "ab"


# ----------------------------------------------------------------------------------------------
# two models' fits; the order of a continued run's checks; the merge
# ----------------------------------------------------------------------------------------------
def test_compare_two_models_fits():
    """A comparison tool's call, ``compare(a, b, ignore=("model", "paramNames"))``: a different
    model is no difference, a different hrfType (or grid, fold plan, ...) refuses; the
    provenance warns, per scan."""
    rec = _record()
    css = sig(_params("gaussian-css"), _d([1, 2], CSS, grid=S.PIXEL_CENTRES, records=[rec]),
              who="the CSS analysis")
    dnn = sig(_params("divNorm-neural"),
              _d([1, 2], DIVNORM, grid=S.PIXEL_CENTRES, won=[1, 0], records=[rec]),
              who="the DNN analysis")
    assert keys_of(SG.compare(css, dnn)) == [("model", "refuse"), ("nestedStart", "refuse")]
    assert SG.compare(css, dnn, ignore=("model", "paramNames")) == []
    lib = sig(_params("divNorm-neural", hrf=LIB),
              _d([1, 2], DIVNORM, grid=S.PIXEL_CENTRES, won=[1, 0], records=[rec]),
              who="the DNN analysis")
    diffs = SG.compare(css, lib, ignore=("model", "paramNames"))
    assert keys_of(diffs) == [("hrfType", "refuse")]
    assert SG.difference_text(diffs[0]) == ("hrfType: the CSS analysis 'canonical', the DNN "
                                            "analysis 'GLMsingle library'")
    other = sig(_params("divNorm-neural"),
                _d([1, 2], DIVNORM, grid=S.PIXEL_CENTRES, won=[1, 0],
                   records=[_record(matlab=True)]), who="the DNN analysis")
    diffs = SG.compare(css, other, ignore=("model", "paramNames"))
    assert keys_of(diffs) == [("provenance", "warn")]
    assert SG.difference_text(diffs[0]) == ("the provenance of scan 1 (the CSS analysis / the "
                                            "DNN analysis): matlab False / True")


def test_compare_a_model_with_the_gaussian():
    """notes/08's comparison of each model with the circular Gaussian: a CSS fitted with the
    nested start ('on': its d has nestedStartWon) against the Gaussian (which has no nested point,
    so its d never has one, whatever its nestedStart) -- the model ignored -- is no difference,
    either way round; two models that both have a nested point still differ in it (CSS 'on'
    against CSS 'off'); without the model ignored, a merge refuses the pair as before (the model
    first, then the nested start), and a continued run's policy is unchanged."""
    css_on = sig(_params("gaussian-css", nested="on"), _d([1, 2], CSS, won=[1, 0]),
                 who="the CSS analysis")
    for nested in (None, "on", "off"):
        gauss = sig(_params("gaussian", nested=nested), _d([1, 2], GAUSS),
                    who="the Gaussian analysis")
        assert SG.compare(css_on, gauss, ignore=("model", "paramNames")) == []
        assert SG.compare(gauss, css_on, ignore=("model", "paramNames")) == []
        assert keys_of(SG.compare(css_on, gauss)) == [("model", "refuse"),
                                                      ("nestedStart", "refuse")]
        with pytest.raises(MG.ModelMismatch):
            MG.check_models(_params("gaussian-css", nested="on"), _params("gaussian"),
                            [_d([1], CSS, won=[1])], [_d([2], GAUSS)])
    css_off = sig(_params("gaussian-css", nested="off"), _d([1, 2], CSS), who="the CSS 'off'")
    assert keys_of(SG.compare(css_on, css_off, ignore=("model", "paramNames"))) == \
        [("nestedStart", "refuse")]
    # (a continued run of the CSS analysis whose settings have a nestedStart of their own that
    # differs: refused as before)
    got = SG.compare(css_on, planned("gaussian-css", nested="off", given=True).with_scan(
        1, nested_start=False), keys=("nestedStart",), scans=(1,))
    assert keys_of(got) == [("nestedStart", "refuse")]


def test_continuation_keeps_the_old_order():
    """A continued run's first stage checks as before 2026-12-15: the analyses' fits and HRF
    setting agree, these settings' HRF, then the model -- so settings that change both the
    rfType's model and the HRF are refused for the HRF, with no 'Continuing' line first; the
    view's analysis and its file disagreeing are refused before either; the provenance is its own
    stage after the model (mutant M8 of the review, adapted: its warning never comes before the
    model's refusal or message -- driver-level order: tests/test_prf_provenance_app.py)."""
    lib_div = sig(_params("gaussian-DoG-CSS", hrf=LIB), _d([1], DIVNORM, records=[_record()]),
                  who="its file f.mat")
    got = SG.Continuation("pRF", [lib_div], planned("gaussian-DoG-CSS")).analysis()
    assert got.refused and len(got.messages) == 1 and "hrfType 'GLMsingle library'" in \
        got.messages[0]
    view = sig(_params("gaussian-DoG-CSS", hrf=LIB), _d([1], DOG),
               who="the analysis in the view")
    got = SG.Continuation("pRF", [lib_div, view], planned("gaussian-DoG-CSS")).analysis()
    assert got.refused and got.messages == [
        "(pRF) Analysis 'pRF' cannot be continued: its file f.mat holds fits of pRF_divNorm.m "
        "(rfType 'gaussian-DoG-CSS', scan 1: x y centerWidth surroundWidth centerAmplitude "
        "surroundAmplitude actConst divConst), the analysis in the view holds fits of "
        "pRF_DoG_CSS.m (rfType 'gaussian-DoG-CSS', scan 1: x y rfWidth surroundWidth "
        "centerAmplitude surroundAmplitude exponent) -- one analysis holds the fits of one model "
        "and parameter set. Nothing was computed." + SG.SAVE_HINT]
    # the model stage says nothing of the provenance, whatever these settings' record
    differing = planned("gaussian-DoG-CSS", hrf=LIB, record=_record(matlab=True))
    ok = SG.Continuation("pRF", [lib_div], differing).analysis()
    assert not ok.refused and ok.value == "pRF_divNorm" and len(ok.messages) == 1 and \
        ok.messages[0].startswith("(pRF) Continuing analysis 'pRF': its voxels were fitted with "
                                  "pRF_divNorm.m")
    refused = SG.Continuation("pRF", [sig(_params(), _d([1], records=[_record()]))],
                              planned("gaussian-css", record=_record(matlab=True))).analysis()
    assert refused.refused and len(refused.messages) == 1 and \
        "cannot be continued with these settings" in refused.messages[0]


def test_merge_joins_the_port_rows_from_the_field_table():
    """pRFMergeParams joins the port's own per-voxel rows of the field table (hrfIndex,
    nestedStartWon) as the voxels are joined -- NaN for a d without the row -- and leaves every
    other field the new d's."""
    assert F.nan_joined_rows() == ("hrfIndex", "nestedStartWon")
    p = _params("gaussian-css", hrf=LIB, nested="on")
    old = _d([1, 2, 5], CSS, won=[1, 0, 1])
    old.hrfIndex = np.array([[3.0, 4.0, 5.0]])
    new = _d([2, 3], CSS, won=[0, 1])
    _mp, md = MG.pRFMergeParams("Raw", p, p, [old], [new])
    np.testing.assert_array_equal(md[0, 0].linearCoords, [[2, 3, 1, 5]])
    np.testing.assert_array_equal(md[0, 0].nestedStartWon, [[0, 1, 1, 1]])
    np.testing.assert_array_equal(md[0, 0].hrfIndex, [[np.nan, np.nan, 3, 5]])
    assert list(md[0, 0].keys())[-2:] == ["nestedStartWon", "hrfIndex"]


def test_merge_keeps_each_scans_records(headless_ui):
    """pRFMergeParams keeps the runs' records (decision A): a scan both analyses hold lists the
    file's records, then the new ones it lacks -- a continued run's d, which lists the file's
    first, adds its own only --, the d's last field; the new ones alone where none of the file's
    voxels is left; a scan only one analysis holds keeps its d's; d's without records stay
    without."""
    a, b, c = _record(), _record(fit_LEAN_OBJECTIVE=False), _record(matlab=True)
    p = _params(scans=(1, 2))
    q = _params(scans=(1,))
    old = [_d([1, 2], records=[a]), _d([7], records=[a, b])]
    # an independent run of scan 1: joined
    _mp, md = MG.pRFMergeParams("Raw", p, q, old, [_d([3], records=[c])])
    assert PV.record_list(md[0, 0]) == [a, c]
    assert list(md[0, 0].keys())[-1] == PV.PROVENANCE_FIELD
    assert PV.record_list(md[0, 1]) == [a, b]                 # (scan 2: the file's d)
    # a continued run (its d lists the file's records first): its own added once
    _mp, md = MG.pRFMergeParams("Raw", p, q, old, [_d([3], records=[a, c])])
    assert PV.record_list(md[0, 0]) == [a, c]
    # a run that computed every voxel of the file again: its records alone
    _mp, md = MG.pRFMergeParams("Raw", p, q, old, [_d([1, 2], records=[c])])
    assert PV.record_list(md[0, 0]) == [c]
    # an equal record is one entry
    _mp, md = MG.pRFMergeParams("Raw", p, q, old, [_d([3], records=[_record()])])
    assert len(PV.record_list(md[0, 0])) == 1
    # without records: none
    _mp, md = MG.pRFMergeParams("Raw", p, q, [_d([1, 2]), _d([7])], [_d([3])])
    assert PV.PROVENANCE_FIELD not in md[0, 0] and PV.PROVENANCE_FIELD not in md[0, 1]


# ----------------------------------------------------------------------------------------------
# the field table
# ----------------------------------------------------------------------------------------------
def test_field_table_is_consistent():
    """fields.py's table: pRF.m's overlays first, every model's own overlay a 'model' row (and
    every 'model' row some model's, with display settings in the driver), hrfIndex the
    library's overlay and d row, nestedStartWon the nested start's d row; overlay_fields in the
    driver's install order."""
    names = [f.name for f in F.PER_VOXEL_FIELDS]
    assert len(set(names)) == len(names)
    assert F.overlay_fields() == D.OVERLAY_NAMES
    own = set()
    for model_name in set(M.MODEL_FILES.values()) | {"pRF_divNorm", "pRF_DoG_CSS"}:
        model = M.model_by_name(model_name)
        own |= set(model.extra_overlays)
        assert F.overlay_fields(model.extra_overlays) == D.overlay_names(model)
        assert F.overlay_fields(model.extra_overlays, library=True) == \
            D.overlay_names(model, LIB)
    model_rows = {f.name for f in F.PER_VOXEL_FIELDS if f.which == "model"}
    assert model_rows == own and model_rows <= set(D.EXTRA_OVERLAY_SPECS)
    assert F.FIELDS["hrfIndex"].overlay and F.FIELDS["hrfIndex"].d == "row"
    assert F.FIELDS["nestedStartWon"].d == "row" and not F.FIELDS["nestedStartWon"].overlay
    assert D.HRF_INDEX_OVERLAY == "hrfIndex" and D.NESTED_WON_FIELD == "nestedStartWon"
    assert all(np.isnan(F.fill_value(n)) for n in names + ["notAField"])
    # (the merge joins per-voxel rows only: every row the table puts in d has a merge rule)
    assert all(f.merge for f in F.PER_VOXEL_FIELDS if f.d is not None)


def test_fit_values_as_the_driver_put_them_in():
    """fields.fit_values gives a voxel's values as the driver's _put_in did before the table:
    r2, polarAngle, eccentricity, hrfIndex and nestedStartWon the fit's (where it has them and
    the scan's values have the field), rfHalfWidth and the model's own overlays its
    overlay_values (without a model: the fit's std) -- the same objects."""
    one = P.VoxelFit(0.5, 0.25, 3.0, 1.25, np.array([1.0, 2.0, 1.5, 2.0, 0.3]), np.array([0.7]),
                     7.0, 1.0)
    vals = dict.fromkeys(D.overlay_names("pRF_elliptical", LIB) + (D.NESTED_WON_FIELD,))
    got = F.fit_values(one, M.model_by_name("pRF_elliptical"), vals)
    want = {"r2": 0.5, "polarAngle": 0.25, "eccentricity": 3.0, "hrfIndex": 7.0,
            "nestedStartWon": 1.0}
    want.update(M.model_by_name("pRF_elliptical").overlay_values(one.params, one.polar_angle))
    assert got == want and set(got) == set(vals)
    plain = dict.fromkeys(D.OVERLAY_NAMES)
    got = F.fit_values(one._replace(hrf_index=None, nested_start_won=None), None, plain)
    assert got == {"r2": 0.5, "polarAngle": 0.25, "eccentricity": 3.0, "rfHalfWidth": 1.25}
    assert F.fit_values(one, None, plain)["rfHalfWidth"] is one.std
