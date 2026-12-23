"""The cross-validated pRF analysis (analysis/prf/driver.py "Cross-validation"; pRFGUI's crossval
with the port's rows crossvalFolds and crossvalFullFit; notes/08_prf_model_comparison.md):

* end to end on a synthetic retinotopy concatenation (tests/_tutorial_data.py RetinotopySubject:
  four runs of 168 frames -- wedges clockwise and counter-clockwise, rings expanding and
  contracting -- with mglRetinotopy's stimfiles, so that the runs' labels come from the
  stimfiles; six voxels, one per row of a 1-D scan): the plan and its memory said in prepare,
  d.crossValidation's layout (the plan, the per-voxel arrays), the overlays cvR2 and cvr, the
  saved file; the fit of all runs equal to an ordinary run's, bit for bit -- numbers, d,
  overlays, messages;
* d.crossValidation equal to crossval.cross_validate's and cv_voxel's results for the same
  voxels, plan and settings, bit for bit: the canonical HRF, the nested start (CSS 'on',
  divNorm-neural 'auto'), the GLMsingle library; 1 and 2 workers;
* crossval.cv_store / cv_load: the loaded records equal to the results in every value a
  comparison of two analyses reads, bit for bit -- also through a MAT file, with failed folds and
  flagged runs --, voxels chosen;
* no leakage through the driver: a held-out run's data changed changes no parameter of the fold
  that held it out;
* Continue on another restriction (the analysis' plan followed, said; its voxels' results
  appended, equal to one run on every voxel), saveAnalysis' Merge (an equal plan joined, another
  refused), an ordinary run continuing a cross-validated analysis refused; the merge rule of
  d.crossValidation's arrays (merge.py, fields.py CV_VOXEL_FIELDS);
* the refusals in prepare (not a concatenation, more folds than runs, explicit folds that are no
  partition, prefitOnly, betaEachScan, bad crossvalFolds), explicit folds (kept as a matrix),
  crossvalFullFit off (d without a fit), Cancel mid-run (nothing installed, the folds released);
* pool.fit_voxels' hooks (``rows``, ``nested``) and pRFGUI's two rows.
"""

import multiprocessing
import os
import shutil

import numpy as np
import pytest

from _session_factory import make_session
from _tutorial_data import RET_JUNK, RET_RUNS, RET_STIMFILES, RET_TR, RetinotopySubject
from mrpytools.analysis.concat import concat_tseries
from mrpytools.analysis.prf import crossval as CV
from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import fields as FLD
from mrpytools.analysis.prf import gui as G
from mrpytools.analysis.prf import merge as MG
from mrpytools.analysis.prf import pool as P
from mrpytools.analysis.prf import signature as SG
from mrpytools.analysis.prf import stimulus as S
from mrpytools.core import provenance as PV
from mrpytools.core.jobs import Cancelled
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.ui import HeadlessUI, use_ui
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io.matfile import MatStruct, MatStructArray, loadmat, savemat

#: the subject's voxels used (indices into its 288: both hemifields, eccentricities 1.5 to 8.1)
VOXELS = (0, 40, 100, 150, 200, 287)
LM = "levenberg-marquardt"
LIB = "GLMsingle library"
LABELS = ["wedges(-1)", "wedges(+1)", "rings(+1)", "rings(-1)"]


def _quiet(*_a, **_k):
    pass


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The session, built once: Raw scans 1-4 the subject's runs at VOXELS (with noise), their
    stimfiles in Etc, and the concatenation of the four (concatTSeries' defaults)."""
    root = str(tmp_path_factory.mktemp("cvsession"))
    with use_ui(HeadlessUI()):
        subject = RetinotopySubject(stimfile_dir=os.path.join(root, "stimgen"))
        rows = [tuple(q) for q in subject.voxels[list(VOXELS)]]
        runs = [np.stack([r[k] for k in rows])[:, None, None, :].astype(np.float32)
                for r in subject.runs]
        home = os.path.join(root, "s")
        v = make_session(home, runs, junk=RET_JUNK, tr=RET_TR,
                         descriptions=[r[2] for r in RET_RUNS])
        etc = os.path.join(home, "Etc")
        os.makedirs(etc)
        subject.write_stimfiles(etc)
        for k, (name, _s, _e) in enumerate(RET_STIMFILES, 1):
            view_set(v, "stimFileName", name, k)
        concat_tseries(v, default_params=True, scan_list=[1, 2, 3, 4])
        close_session()
    yield {"root": root, "home": home}
    S.clear_stim_cache()


class Said:
    """mlr.warn / mlr.disp recorded, in order."""

    def __init__(self):
        self.items = []
        mlr.warn = lambda m: self.items.append(("warn", m))
        mlr.disp = lambda m: self.items.append(("disp", m))

    def clear(self):
        self.items.clear()

    @property
    def warnings(self):
        return [m for k, m in self.items if k == "warn"]

    @property
    def lines(self):
        return [m for _k, m in self.items]


def _open(home):
    open_session(home)
    v = new_view()
    view_set(v, "curGroup", "Concatenation")
    return v


@pytest.fixture
def session(built):
    """The built session open on its concatenation, messages recorded; closed afterwards."""
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    said = Said()
    v = _open(built["home"])
    yield v, said
    close_session()


@pytest.fixture
def own_session(built, tmp_path):
    """A copy of the session (the tests that save analyses or change its data)."""
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    home = str(tmp_path / "s")
    shutil.copytree(built["home"], home)
    said = Said()
    v = _open(home)
    yield v, said, home
    close_session()


def _params(v, group="Concatenation", **fit):
    """pRFGUI's defaults for scan 1 of ``group`` (quick prefit, levenberg-marquardt, quiet; the
    HRF rows MATLAB's dialog leaves [] while diffOfGamma is off filled in) with ``fit``."""
    view_set(v, "curGroup", group)
    p = G.pRFGUI(v=v, defaultParams=1, scanList=[1])
    p.pRFFit.quickPrefit = 1.0
    p.pRFFit.verbose = 0.0
    p.pRFFit.algorithm = LM
    for k, val in (("amplitudeRatio", 0.3), ("timelag2", 2.0), ("tau2", 1.2),
                   ("exponent2", 6.0)):
        if p.pRFFit[k] is None:
            p.pRFFit[k] = val
    for k, val in fit.items():
        p.pRFFit[k] = val
    return p


def _cv(v, k=2, full=True, **fit):
    return _params(v, crossval=True, crossvalFolds=k, crossvalFullFit=full, **fit)


def _run(v, params, n_workers=1, save=False, progress=None):
    """prepare, compute and install of the driver -- compute's messages said after it, as a
    script's run says them (core/jobs.py run_now) --: (job, result, returned d). ``progress``:
    compute's (default: none)."""
    job = D.prepare_prf(v, params, save=save, n_workers=n_workers)
    assert job is not None
    try:
        result = D.compute_prf(job, progress or _quiet, lambda: False)
    finally:
        job.messages.replay()
    return job, result, D.install_prf(v, result)


def _count_calls(monkeypatch, module, name):
    calls = []
    real = getattr(module, name)
    monkeypatch.setattr(module, name, lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


def _same(a, b, where=""):
    """Two values of a record equal: arrays bit for bit (NaN equal) with their dtypes, cells and
    lists entry by entry, structs field by field in order."""
    if isinstance(a, MatStruct):
        assert isinstance(b, MatStruct) and list(a.keys()) == list(b.keys()), where
        for k in a.keys():
            _same(a[k], b[k], where + "." + k)
        return
    if isinstance(a, MatStructArray):
        assert isinstance(b, MatStructArray) and list(a.fieldnames) == list(b.fieldnames), where
        a, b = list(a), list(b)
    if isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), where
        for i, (u, w) in enumerate(zip(a, b)):
            _same(u, w, "%s[%i]" % (where, i))
        return
    if isinstance(a, np.ndarray) and a.dtype == object:
        assert isinstance(b, np.ndarray) and a.shape == b.shape, where
        for i, (u, w) in enumerate(zip(a.ravel(), b.ravel())):
            _same(u, w, "%s{%i}" % (where, i))
        return
    if isinstance(a, np.ndarray):
        b = np.asarray(b)
        assert a.shape == b.shape and a.dtype == b.dtype, (where, a.shape, b.shape, a.dtype,
                                                           b.dtype)
        assert np.array_equal(a, b, equal_nan=True), where
        return
    if isinstance(a, float) and a != a:
        assert isinstance(b, float) and b != b, where
        return
    assert a == b and type(a) is type(b), (where, a, b)


def _library(job, sres, *, workers=1):
    """crossval's own run of the job's scan 1: the plan prepare_cv makes of the scan's stimulus,
    concatInfo, fitTypeParams, constraints, model, labels and folds, the voxels' series in d's
    order (read from the file), crossval.cross_validate (with the nested start its Gaussian plan a
    model of its own). Returns (plan, series, the model's combine_folds results)."""
    sj = job.scans[0]
    ftp = D._compute_fit_params(job.params)
    plan = CV.prepare_cv(sj.stim, sj.concat_info, ftp, sj.cv.folds, labels=sj.cv.labels,
                         frame_period=sj.frame_period, params_info=sj.params_info,
                         model=sj.model, scan=sj.scan)
    series = D.read_voxels(sj.tseries_path, sres["x"], sres["y"], sres["z"])
    plans, models = {"m": plan}, ["m"]
    if plan.gaussian is not None:
        plans["g"] = plan.gaussian
        models = ["g", "m"]
    out, _timings, _won = CV.cross_validate(plans, models, series, workers=workers)
    return plan, series, out["m"]


def _scan_d(a, scan=1):
    d = a.d
    return d[0, scan - 1] if isinstance(d, np.ndarray) else d


def _overlay(a, name, scan=1):
    k = [o.name for o in a.overlays].index(name)
    return np.asarray(a.overlays[k].data[0, scan - 1], dtype=float)


def _at_voxels(a, name, d):
    """An overlay's values at d's voxels, in d's order."""
    data = _overlay(a, name)
    lin = np.ravel(np.asarray(d.linearCoords, dtype=float)).astype(int) - 1
    return np.ravel(data, order="F")[lin]


# ----------------------------------------------------------------------------------------------
# end to end
# ----------------------------------------------------------------------------------------------
def test_cross_validated_run_end_to_end(session, monkeypatch):
    """A cross-validated run (2 folds, the fit of all runs, levenberg-marquardt): prepare says the
    plan -- the runs' labels from the stimfiles, the folds, balanced -- and each fold's prefit,
    then CV_NOTE; the fit of all runs is an ordinary run's bit for bit (d, the four overlays, the
    record, its messages in the same place), followed by the folds' lines; d.crossValidation has
    the plan's fields, then fields.py's per-voxel arrays with their shapes and types, cvR2 and cvr
    its overlays (cvR2 drawn as r2 -- its clip, colormap and type -- with the range [-1 1], cvr
    from -1 to 1); the saved file holds the same."""
    v, said = session
    ordinary = _params(v)
    S.clear_stim_cache()                    # (both runs draw the stimulus: the same messages)
    _job0, _res0, d0 = _run(v, ordinary)
    a0 = view_get(v, "analysis")
    ordinary_lines = said.lines[:]
    said.clear()
    p = _cv(v, k=2)
    p.saveName = "cvrun"
    S.clear_stim_cache()
    job, result, d = _run(v, p, save=True)
    sj = job.scans[0]
    assert [lab["source"] for lab in sj.cv.labels] == ["stimfile"] * 4
    assert [lab["key"] for lab in sj.cv.labels] == LABELS
    assert sj.cv.folds == [[1, 3], [2, 4]] and sj.cv.report["balanced"] and sj.cv.full_fit
    disp = [m for k, m in said.items if k == "disp"]
    plan_line = [m for m in disp if m.startswith("(pRF) Cross-validation of scan "
                                                 "Concatenation:1: ")]
    assert len(plan_line) == 1 and "fold 1 holds out runs 1, 3: wedges(-1); rings(+1)" in \
        plan_line[0] and "balanced: every label spread evenly" in plan_line[0]
    memory = [m for m in disp if m.startswith("(pRF) Cross-validation of scan Concatenation:1, "
                                              "prefit per fold")]
    assert len(memory) == 1 and "fold 1: 320 training frames, 0.5 MB" in memory[0]
    note = [w for w in said.warnings if w.startswith("(pRF) Cross-validation (crossval): ")]
    assert note == [D.CV_NOTE % (
        "(pRF)", "2 folds", "3 times -- once per fold and once on all runs (crossvalFullFit)",
        "0.5 MB", "scan Concatenation:1, fold 1: 320 training frames, 196 grid points, float64")]
    # the fit of all runs: an ordinary run's, bit for bit
    a = view_get(v, "analysis")
    for name in d0.keys():
        if name != PV.PROVENANCE_FIELD:
            _same(d0[name], d[name], name)
    assert PV.records_of(d) == PV.records_of(d0)
    for name in D.OVERLAY_NAMES:
        _same(_overlay(a0, name), _overlay(a, name), name)
    # ... its messages, in their places (the cross-validation's own lines left out, and the
    # prepare-time plan; times and headers aside)
    cv_own = ("(pRF) Cross-validation", "(pRF) Scan Concatenation:1 (restrict None): "
                                        "cross-validation", "(pRF) Computing gaussian fits using "
                                                            "levenberg-marquardt for 6 voxels in "
                                                            "each fold")

    def core(lines):
        return [D_timeless(m) for m in lines if not m.startswith(cv_own)
                and not set(m) <= {"="} and not m.startswith("Saving ")
                and not m.startswith("(viewSet:newOverlay) Installing overlays for ")]
    assert core(said.lines) == core(ordinary_lines)
    folds = [m for m in disp if m.startswith("(pRF) Cross-validation fold ")]
    assert folds[0] == "(pRF) Cross-validation fold 1 of 2 (held-out runs 1 3): fitting 6 voxels"
    assert folds[1].startswith("(pRF) Cross-validation fold 1 of 2 (held-out runs 1 3) took ")
    assert folds[2] == "(pRF) Cross-validation fold 2 of 2 (held-out runs 2 4): fitting 6 voxels"
    assert disp.index(folds[0]) > disp.index([m for m in disp if m.startswith(
        "(pRF) Fitting for Concatenation:1 took in total")][0])
    # d.crossValidation: the plan, then the per-voxel arrays (the returned d: r2 after them)
    dcv = d.crossValidation
    assert list(d.keys())[-3:] == [D.CV_FIELD, PV.PROVENANCE_FIELD, "r2"]
    assert D.CV_FIELD == SG.CV_FIELD
    assert list(dcv.keys()) == list(CV.CV_PLAN_FIELDS) + [f.name for f in FLD.CV_VOXEL_FIELDS]
    assert dcv.planVersion == 1.0 and dcv.k == 2.0 and dcv.fullDataFit is True
    assert [np.asarray(f).tolist() for f in dcv.folds.ravel()] == [[[1.0, 3.0]], [[2.0, 4.0]]]
    assert dcv.folds.shape == (1, 2) and dcv.labels.shape == (1, 4)
    assert list(dcv.labels.ravel()) == LABELS
    assert list(dcv.runType.ravel()) == ["wedges", "wedges", "rings", "rings"]
    np.testing.assert_array_equal(dcv.foldOfRun, [[1.0, 2.0, 1.0, 2.0]])
    shapes = {"row": (1, 6), "runs": (4, 6), "folds": (2, 6), "params": (3, 6, 2)}
    for f in FLD.CV_VOXEL_FIELDS:
        assert dcv[f.name].shape == shapes[f.shape], f.name
        assert dcv[f.name].dtype == (bool if f.name == "foldFailed" else np.float64)
    assert np.all(np.isfinite(dcv.cvR2)) and np.all(np.isnan(dcv.foldHrfIndex))
    assert np.all(np.isnan(dcv.foldNestedStartWon)) and not dcv.foldFailed.any()
    assert SG.cv_plan_of(d) == SG.CVPlan(2, ((1, 3), (2, 4)), tuple(LABELS), 1.0, True)
    # the overlays
    names = [o.name for o in a.overlays]
    assert names == list(D.OVERLAY_NAMES) + ["cvR2", "cvr"]
    r2, cvr2, cvr = (a.overlays[names.index(n)] for n in ("r2", "cvR2", "cvr"))
    _same(cvr2.colormap, r2.colormap)
    assert cvr2.colormapType == r2.colormapType == "setRangeToMax"
    # (cvR2 drawn as r2 by default -- r2's clip --, its range [-1 1], which mrLoadRet's clip
    # sliders run over: they can go below 0 and show voxels predicted worse than by their runs'
    # means)
    np.testing.assert_array_equal(cvr2.clip, r2.clip)
    np.testing.assert_array_equal(cvr2.range, [[-1.0, 1.0]])
    np.testing.assert_array_equal(r2.range, [[0.0, 1.0]])
    np.testing.assert_array_equal(cvr.range, [[-1.0, 1.0]])
    np.testing.assert_array_equal(cvr.clip, [[-1.0, 1.0]])
    from mrpytools import mlab
    _same(cvr.colormap, mlab.jet(256))
    assert cvr.colormapType == "normal" and cvr.interrogator == "pRFPlot" and \
        cvr.mergeFunction == "pRFMergeParams"
    _same(_at_voxels(a, "cvR2", d), np.ravel(dcv.cvR2))
    _same(_at_voxels(a, "cvr", d), np.ravel(dcv.cvr))
    # the saved file: the same record and overlays
    saved = loadmat(os.path.join(view_get(v, "homeDir"), "Concatenation", "pRFAnal",
                                 "cvrun.mat"))["cvrun"]
    sd = _scan_d(saved)
    for f in FLD.CV_VOXEL_FIELDS:
        _same(np.asarray(dcv[f.name]), np.asarray(sd.crossValidation[f.name]), f.name)
    assert SG.cv_plan_of(sd) == SG.cv_plan_of(d)
    assert saved.params.pRFFit.crossval and saved.params.pRFFit.crossvalFolds == 2.0
    _same(np.ravel(_overlay(saved, "cvR2")), np.ravel(_overlay(a, "cvR2")))


def D_timeless(s):
    """A message with its elapsed times as '<t>' (test_prf_driver's _timeless, one line)."""
    import re
    return re.sub(r"(\d+ hours )?(\d+ min )?(\d+ sec )?\d+ ms", "<t>", s)


# ----------------------------------------------------------------------------------------------
# the driver computes what crossval computes
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fit,k", [
    ({}, 4),
    ({"rfType": "gaussian-css", "nestedStart": "on"}, 2),
    ({"algorithm": "nelder-mead", "hrfType": LIB}, 2),
])
def test_record_equals_crossval(session, fit, k):
    """d.crossValidation is crossval.cv_store of crossval.cross_validate's results for the same
    voxels (d's order), plan and settings, bit for bit -- and per voxel of cv_voxel's: the
    canonical HRF in 4 folds (one run held out each), CSS with the nested start (its Gaussian's
    fold fits carried to the model's fits), the GLMsingle library with nelder-mead (each fold
    chooses its HRFs on its training runs)."""
    v, _said = session
    job, result, d = _run(v, _cv(v, k=k, **fit))
    sres = result.scans[1]
    plan, series, lib = _library(job, sres)
    assert plan.nested == job.scans[0].nested == (fit.get("nestedStart") == "on")
    _same(CV.cv_store(lib, plan, full_data_fit=True), d.crossValidation)
    dcv = d.crossValidation
    if plan.nested:
        assert set(np.unique(dcv.foldNestedStartWon)) <= {0.0, 1.0}
    if fit.get("hrfType") == LIB:
        assert np.all((dcv.foldHrfIndex >= 1) & (dcv.foldHrfIndex <= 20))
    for j in (0, 5):
        one = CV.cv_voxel(plan, series[j], release=True)
        st = CV.cv_store([one], plan, full_data_fit=True)
        for f in FLD.CV_VOXEL_FIELDS:
            _same(np.take(np.asarray(dcv[f.name]), [j], axis=1), st[f.name], f.name)


def test_two_workers_and_the_nested_start(session):
    """divNorm-neural with levenberg-marquardt (nestedStart 'auto': on) and no fit of all runs:
    two worker processes give one worker's numbers, both crossval.cross_validate's in two
    processes -- the tasks carry the Gaussian's fold fits to the processes. Progress runs over
    every pass (each fold's Gaussian and model passes) up to 1, never back."""
    v, said = session
    p = _cv(v, k=2, full=False, rfType="divNorm-neural")
    fractions = []
    job1, res1, d1 = _run(v, p, n_workers=1,
                          progress=lambda f=None, t=None: f is None or fractions.append(f))
    assert job1.scans[0].nested and D._cv_passes(job1.scans[0]) == 4
    assert fractions == sorted(fractions) and fractions[-1] == 1.0
    assert sum(f == 0.25 for f in fractions) == 1      # (the first pass of four ends there)
    said.clear()
    job2, res2, d2 = _run(v, p, n_workers=2)
    assert any("fitting with up to 2 processes" in m for m in said.lines)
    _same(d1, d2)
    plan, _series, lib = _library(job2, res2.scans[1], workers=2)
    _same(CV.cv_store(lib, plan, full_data_fit=False), d2.crossValidation)
    assert multiprocessing.active_children() == []


# ----------------------------------------------------------------------------------------------
# the record: cv_store / cv_load
# ----------------------------------------------------------------------------------------------
def _same_number(a, b):
    return a == b or (a != a and b != b)


def _same_record(x, y):
    """Two voxels' cross-validation results (combine_folds' or cv_load's) equal in every value a
    comparison of two analyses reads -- each held-out run's SSres, SStot, R2, r, fold, type, label
    and flag, cvR2, cvr, the cvR2 per stimulus type and label, the failed folds, the flagged,
    non-finite and extreme runs --, bit for bit (NaN equal to NaN)."""
    assert [r["run"] for r in x["runs"]] == [r["run"] for r in y["runs"]]
    for r, s in zip(x["runs"], y["runs"]):
        for key in ("fold", "type", "label", "flag"):
            assert r[key] == s[key], (r["run"], key)
        for key in ("SSres", "SStot", "R2", "r"):
            assert _same_number(r[key], s[key]), (r["run"], key)
    for key in ("cvR2", "cvr"):
        assert _same_number(x[key], y[key]), key
    for key in ("byType", "byLabel"):
        assert list(x[key]) == list(y[key]), key
        for lab in x[key]:
            assert _same_number(x[key][lab]["cvR2"], y[key][lab]["cvR2"]), (key, lab)
    for key in ("failedFolds", "flaggedRuns", "nonFiniteRuns", "extremeRuns"):
        assert x[key] == y[key], key


def test_store_load_round_trip(tmp_path, monkeypatch):
    """crossval.cv_store / cv_load: two models' loaded records -- also through a MAT file --
    equal their combine_folds results, bit for bit, in every value a comparison of two analyses
    reads (_same_record: each run's sums, fold, type, label and flag, cvR2, cvr, per type and
    label, the failed folds and the flags -- a voxel whose series has a NaN in one run fails the
    folds that train on it; a run flagged 'extreme' -- EXTREME_FACTOR made small --, one made
    'nonfinite'); cv_load gives each run's scores, the folds' fits (None where a fold failed),
    the voxels chosen (indices or a mask)."""
    import test_prf_crossval as T
    monkeypatch.setattr(CV, "EXTREME_FACTOR", 0.9)
    g = T.plan_for("gaussian", "canonical", T.LM)
    css = T.plan_for("gaussian-css", "canonical", T.LM)
    series = np.stack([T.voxel(g, [1.0, -2.0, 1.5], noise=0.3, seed=s) for s in range(3)]
                      + [T.voxel(g, [-3.0, 2.0, 2.0], noise=0.3, seed=9)])
    series[3, g.run_frames[2][5]] = np.nan                  # (run 3: the folds training on it fail)
    res = {}
    for name, plan in (("g", g), ("css", css)):
        res[name] = [CV.cv_voxel(plan, s, release=True) for s in series]
    # (a held-out prediction that is not finite: one fold's run made so before the folds are
    # pooled, so that the result is combine_folds' of it)
    folds = []
    for fold in css.folds:
        fold.prepare()
        folds.append(fold.voxel(series[1]))
        fold.release()
    folds[0]["runs"][0].update(SSres=float("inf"), R2=float("-inf"), flag="nonfinite")
    res["css"][1] = CV.combine_folds(folds)
    assert res["css"][1]["nonFiniteRuns"] == [folds[0]["runs"][0]["run"]]
    assert res["g"][3]["failedFolds"] and any(r["flag"] == "extreme" for r in res["g"][0]["runs"])
    stores = {name: CV.cv_store(res[name], plan) for name, plan in (("g", g), ("css", css))}
    path = str(tmp_path / "cv.mat")
    savemat(path, {"g": stores["g"], "css": stores["css"]})
    back = loadmat(path)
    for loaded in ({n: CV.cv_load(stores[n]) for n in stores},
                   {n: CV.cv_load(back[n]) for n in stores}):
        for j in range(series.shape[0]):
            for name in ("g", "css"):
                _same_record(loaded[name][j], res[name][j])
            one, orig = loaded["g"][j], res["g"][j]
            assert one["voxel"] == j and one["failedFolds"] == orig["failedFolds"]
            assert one["flaggedRuns"] == orig["flaggedRuns"]
            assert one["extremeRuns"] == orig["extremeRuns"]
            for f, fo in zip(one["folds"], orig["folds"]):
                assert f["fold"] == fo["fold"] and f["testRuns"] == fo["testRuns"]
                assert f["trainRuns"] == fo["trainRuns"] and f["failed"] == fo["failed"]
                assert (f["params"] is None) == (fo["params"] is None)
                if fo["params"] is not None:
                    _same(np.asarray(fo["params"], dtype=float), f["params"])
                    assert f["beta"] == fo["beta"] and f["trainR2"] == fo["trainR2"]
            for r, ro in zip(one["runs"], orig["runs"]):
                assert r["run"] == ro["run"] and r["fold"] == ro["fold"]
                assert r["type"] == ro["type"] and r["label"] == ro["label"]
                assert r["flag"] == ro["flag"]
                for key in ("SSres", "SStot", "R2", "r"):
                    assert r[key] == ro[key] or (r[key] != r[key] and ro[key] != ro[key])
        assert loaded["css"][1]["nonFiniteRuns"] == res["css"][1]["nonFiniteRuns"]
    sub = CV.cv_load(stores["g"], [2, 0])
    assert [s["voxel"] for s in sub] == [2, 0] and sub[1]["cvR2"] == res["g"][0]["cvR2"]
    mask = CV.cv_load(stores["g"], np.array([False, True, False, True]))
    assert [s["voxel"] for s in mask] == [1, 3]
    plan = CV.cv_plan_fields(back["g"])
    assert plan["k"] == 4 and plan["folds"] == [[1, 5], [2, 6], [3, 7], [4, 8]]
    assert plan["fullDataFit"] is False and plan["planVersion"] == 1.0
    # a result of another plan, or with other parameters, refused
    with pytest.raises(ValueError, match="holds out runs"):
        CV.cv_store(res["g"], T.plan_for("gaussian", "canonical", T.LM, folds=[[1, 2, 3, 4],
                                                                              [5, 6, 7, 8]]))


# ----------------------------------------------------------------------------------------------
# no leakage
# ----------------------------------------------------------------------------------------------
def test_no_leakage_through_the_driver(own_session):
    """4 folds, each holding out one run: run 3's frames of the concatenation changed (noise added
    in the file) change nothing of the fold that holds run 3 out -- its parameters, amplitude,
    offset, training r2, bit for bit --, while run 3's held-out scores and the other folds'
    fits (which train on it) change."""
    v, _said, _home = own_session
    _job, _res, d1 = _run(v, _cv(v, k=4))
    g = view_get(v, "groupNum", "Concatenation")
    ci = view_get(v, "concatInfo", 1, g)
    rt = np.asarray(ci.runTransition, dtype=float).reshape(-1, 2).astype(int)
    from mrpytools.io.nifti import _numpy_dtype, read_header
    hdr = read_header(view_get(v, "tseriesPathStr", 1, g))
    dim = np.asarray(hdr.dim, dtype=float).ravel().astype(int)
    shape = tuple(int(n) for n in dim[1:5])
    mm = np.memmap(hdr.img_name, dtype=_numpy_dtype(hdr),
                   offset=int(hdr.vox_offset) if hdr.single_file else 0, mode="r+", shape=shape,
                   order="F")
    run3 = slice(rt[2, 0] - 1, rt[2, 1])
    mm[:, :, :, run3] += np.random.default_rng(1).normal(scale=0.01, size=mm[:, :, :, run3].shape)
    mm.flush()
    del mm
    _job, _res, d2 = _run(v, _cv(v, k=4))
    c1, c2 = d1.crossValidation, d2.crossValidation
    f = 2                                   # (fold 3 holds out run 3: 0-based 2)
    assert int(c1.foldOfRun[0, 2]) == 3
    for name in ("foldBeta", "foldOffset", "foldTrainR2", "foldFailed"):
        _same(c1[name][f], c2[name][f], name)
    _same(c1.foldParams[:, :, f], c2.foldParams[:, :, f])
    assert not np.array_equal(c1.R2[2], c2.R2[2])
    assert not np.array_equal(c1.foldParams[:, :, 0], c2.foldParams[:, :, 0])


# ----------------------------------------------------------------------------------------------
# Continue and Merge
# ----------------------------------------------------------------------------------------------
def _roi(v, name, rows):
    roi = MatStruct()
    roi.name = name
    roi.voxelSize = view_get(v, "scanVoxelSize", 1)
    roi.xform = view_get(v, "scanSform", 1)
    roi.coords = np.vstack([np.array([[r, 1, 1] for r in rows], float).T,
                            np.ones((1, len(rows)))])
    roi.color = "yellow"
    view_set(v, "newROI", roi)


def _continue_params(v, restrict, name):
    """What pRFGUI's 'Continue existing analysis?' returns for the view's analysis ``name``."""
    a = view_get(v, "analysis", view_get(v, "analysisNum", name))
    cont = a.params.copy(deep=False)
    cont.restrict = restrict
    cont.mergeAnalysis = True
    cell = np.empty((1, 1), dtype=object)
    cell[0, 0] = a.d[0, 0].linearCoords
    cont.computedVoxels = cell
    return cont


def test_continue_follows_the_plan_and_merge(own_session, monkeypatch):
    """A cross-validated analysis of three voxels (2 folds): an ordinary run continuing it is
    refused; continued on the other three with settings of 4 folds, its new voxels are fitted
    with the analysis' plan, said once before anything is computed, and the params say that plan
    (crossvalFolds 2, crossvalFullFit on -- not the run's 4); the merged analysis -- in the view
    and its file -- holds every voxel's results (d.crossValidation joined along the voxels, the
    plan the same), equal per voxel to a run on all six, its cvR2 overlay complete (the file's
    voxels filled in on this one-slice scan: merge.py compares MATLAB's sizes), one provenance
    record. A merge of fits of another plan is refused (the file unchanged), one of the same plan
    joined."""
    from mrpytools.edit.filesave import save_analysis
    v, said, home = own_session
    _roi(v, "first", [1, 2, 3])
    _roi(v, "rest", [4, 5, 6])
    p = _cv(v, k=2)
    p.restrict = "ROI: first"
    p.saveName = "cv"
    D.pRF(v, p, n_workers=1)
    # an ordinary run continuing it: refused
    ordinary = _continue_params(v, "ROI: rest", "cv")
    ordinary.pRFFit = ordinary.pRFFit.copy(deep=False)
    ordinary.pRFFit.crossval = False
    said.clear()
    assert D.pRF(v, ordinary, n_workers=1) is None
    assert said.warnings[-1].startswith("(pRF) Analysis 'cv' cannot be continued with these "
                                        "settings: the voxels of its scan 1 are cross-validated "
                                        "fits (2 folds")
    # continued with settings of 4 folds: the analysis' plan followed
    cont = _continue_params(v, "ROI: rest", "cv")
    cont.pRFFit = cont.pRFFit.copy(deep=False)
    cont.pRFFit.crossvalFolds = 4.0
    said.clear()
    pools = []
    real = D.FitPool

    def counting(*a, **k):
        pools.append(said.lines[:])
        return real(*a, **k)
    monkeypatch.setattr(D, "FitPool", counting)
    assert D.pRF(v, cont, n_workers=1) is not None
    follow = [w for w in said.warnings if w.startswith("(pRF) Continuing analysis 'cv'")]
    assert len(follow) == 1 and "cross-validated fits (2 folds holding out runs [1 3], [2 4]" in \
        follow[0] and "(4 folds holding out runs [1], [2], [3], [4]" in follow[0]
    assert follow[0] in pools[0]                 # (said before the first pool)
    path = os.path.join(home, "Concatenation", "pRFAnal", "cv.mat")
    merged = _scan_d(view_get(v, "analysis"))
    saved_an = loadmat(path)["cv"]
    saved = _scan_d(saved_an)
    # (the params say the plan the run followed, not its own settings' 4 folds)
    for prm in (view_get(v, "analysis").params, saved_an.params):
        assert float(prm.pRFFit.crossvalFolds) == 2.0 and bool(prm.pRFFit.crossvalFullFit)
    allp = _cv(v, k=2)
    allp.saveName = "all"
    d_all = D.pRF(v, allp, n_workers=1, save=False)
    order_all = np.argsort(np.ravel(d_all.linearCoords))
    for d in (merged, saved):
        assert sorted(np.ravel(d.linearCoords)) == [1, 2, 3, 4, 5, 6]
        assert SG.cv_plan_of(d) == SG.cv_plan_of(d_all)
        order = np.argsort(np.ravel(d.linearCoords))
        for f in FLD.CV_VOXEL_FIELDS:
            _same(np.take(np.asarray(d_all.crossValidation[f.name]), order_all, axis=1),
                  np.take(np.asarray(d.crossValidation[f.name]), order, axis=1), f.name)
        assert len(PV.records_of(d)) == 1
    # (the merged overlays hold every voxel's values -- the new run's and the file's, whose copy
    # a MAT file gives back as 6 x 1 against the new analysis' 6 x 1 x 1: pRFMergeParams compares
    # MATLAB's sizes since 2026-12-16 -- in the view and in the file)
    a = view_get(v, "analysis", view_get(v, "analysisNum", "cv"))
    for an, d in ((a, merged), (saved_an, saved)):
        lin = np.ravel(d.linearCoords).astype(int) - 1
        _same(np.ravel(_overlay(an, "cvR2"), order="F")[lin], np.ravel(d.crossValidation.cvR2))
        assert np.all(np.isfinite(np.ravel(_overlay(an, "r2"))))
    # a merge of another plan: refused, the file unchanged; of the same plan: joined
    stamp = os.path.getmtime(path)
    other = _cv(v, k=4)
    other.restrict = "ROI: first"
    other.saveName = "cv"
    D.pRF(v, other, n_workers=1, save=False)
    said.clear()
    assert save_analysis(v, "cv", method="Merge") is None
    assert said.warnings[-1].startswith("(pRFMergeParams) Not merged: for scan 1 the analysis in "
                                        "the file holds cross-validated fits (2 folds")
    assert os.path.getmtime(path) == stamp
    same = _cv(v, k=2)
    same.restrict = "ROI: first"
    same.saveName = "cv"
    D.pRF(v, same, n_workers=1, save=False)
    assert save_analysis(v, "cv", method="Merge") == path
    assert sorted(np.ravel(_scan_d(loadmat(path)["cv"]).linearCoords)) == [1, 2, 3, 4, 5, 6]


def _record_of(lin, k=2, n_runs=4, n_params=3, seed=0, full=True, drop=()):
    """A synthetic d with a cross-validated record of the voxels ``lin`` (values from ``seed``;
    ``drop``: arrays left out of the record)."""
    rng = np.random.default_rng(seed)
    n = len(lin)
    dcv = MatStruct(planVersion=1.0, k=float(k), labels=np.array([LABELS[:n_runs]], dtype=object),
                    runType=np.array([[CV.label_type(lab) for lab in LABELS[:n_runs]]],
                                     dtype=object),
                    foldOfRun=np.array([[float(r % k + 1) for r in range(n_runs)]]),
                    fullDataFit=full)
    folds = np.empty((1, k), dtype=object)
    for f in range(k):
        folds[0, f] = np.arange(f + 1.0, n_runs + 1.0, k).reshape(1, -1)
    dcv.folds = folds
    shapes = {"row": (1, n), "runs": (n_runs, n), "folds": (k, n), "params": (n_params, n, k)}
    for f in FLD.CV_VOXEL_FIELDS:
        if f.name in drop:
            continue
        dcv[f.name] = (rng.random(shapes[f.shape]) > 0.5) if f.name == "foldFailed" else \
            rng.normal(size=shapes[f.shape])
    d = MatStruct(linearCoords=np.array([lin], float), params=rng.normal(size=(n_params, n)),
                  r=rng.normal(size=(n, n_runs)))
    d.crossValidation = dcv
    return d


def test_merge_joins_the_record_along_the_voxels(tmp_path):
    """pRFMergeParams joins d.crossValidation's per-voxel arrays (fields.py CV_VOXEL_FIELDS) as
    it joins the voxels -- the new d's, then the file's voxels the new run did not compute --,
    1 x n, runs x n, folds x n and the 3-D foldParams alike (foldFailed stays logical); its plan
    is the new d's; an array one record lacks is its fill for its voxels; a record read back
    from a MAT file -- a one-voxel record's cvR2 a number -- joins the same."""
    p = MatStruct(scanNum=np.array([[1.0]]), tseriesFile=np.array([["a"]], dtype=object),
                  pRFFit=MatStruct(rfType="gaussian", crossval=True))
    old = _record_of([1, 2, 5], seed=1)
    new = _record_of([2, 3], seed=2, drop=("foldTrainR2",))
    _mp, md = MG.pRFMergeParams("Concatenation", p, p, [old], [new])
    m = md[0, 0]
    np.testing.assert_array_equal(m.linearCoords, [[2, 3, 1, 5]])
    for f in FLD.CV_VOXEL_FIELDS:
        got = m.crossValidation[f.name]
        if f.name == "foldTrainR2":
            want = np.concatenate([np.full((2, 2), np.nan), old.crossValidation[f.name][:, [0, 2]]],
                                  axis=1)
        else:
            want = np.concatenate([new.crossValidation[f.name],
                                   np.take(old.crossValidation[f.name], [0, 2], axis=1)], axis=1)
        _same(want, got, f.name)
    assert m.crossValidation.foldFailed.dtype == bool
    assert m.crossValidation.folds is new.crossValidation.folds
    assert list(m.crossValidation.keys())[:7] == ["planVersion", "k", "labels", "runType",
                                                  "foldOfRun", "fullDataFit", "folds"]
    # through a MAT file: a one-voxel record
    one = _record_of([7], seed=3)
    path = str(tmp_path / "d.mat")
    savemat(path, {"d": one})
    back = loadmat(path)["d"]
    assert not isinstance(back.crossValidation.cvR2, np.ndarray) or back.crossValidation.cvR2.size == 1
    _mp, md = MG.pRFMergeParams("Concatenation", p, p, [back], [new])
    m = md[0, 0]
    np.testing.assert_array_equal(m.linearCoords, [[2, 3, 7]])
    _same(m.crossValidation.cvR2, np.concatenate([new.crossValidation.cvR2,
                                                   one.crossValidation.cvR2], axis=1))
    _same(m.crossValidation.foldParams, np.concatenate([new.crossValidation.foldParams,
                                                         one.crossValidation.foldParams], axis=1))
    loaded = CV.cv_load(back.crossValidation)
    assert len(loaded) == 1 and loaded[0]["cvR2"] == float(one.crossValidation.cvR2[0, 0])


# ----------------------------------------------------------------------------------------------
# prepare: refusals, explicit folds; crossvalFullFit off; Cancel
# ----------------------------------------------------------------------------------------------
def test_refusals_before_anything_is_computed(session, monkeypatch):
    """prepare refuses, saying why, before any first call or pool: a scan that is not a
    concatenation (Raw scan 1), more folds than runs, explicit folds that are no partition of
    the runs, crossvalFolds that are no number of folds, prefitOnly, betaEachScan."""
    v, said = session
    firsts = _count_calls(monkeypatch, D, "first_call")
    pools = _count_calls(monkeypatch, D, "FitPool")
    raw = _params(v, "Raw", crossval=True)
    cases = [
        (raw, "(pRF) crossval: scan Raw:1 is not a concatenation of runs -- the cross-validation "
              "holds out whole runs of a concatenation (Analysis > Concatenate Time Series). "
              "Nothing was computed."),
        (_cv(v, k=5), "(pRF) crossval: scan Concatenation:1 concatenates 4 runs, fewer than the 5 "
                      "folds crossvalFolds asks for -- each fold holds out at least one run. "
                      "Nothing was computed."),
        (_cv(v, k=[[1, 2], [2, 3, 4]]), "(pRF) crossval, scan Concatenation:1: the folds are no "
                                        "partition of runs 1-4 (repeated: [2], missing: [], out "
                                        "of range: []). Nothing was computed."),
        (_cv(v, k=[[1], [2], [3]]), "(pRF) crossval, scan Concatenation:1: the folds are no "
                                    "partition of runs 1-4 (repeated: [], missing: [4], out of "
                                    "range: []). Nothing was computed."),
        (_cv(v, k=1), "(pRF) crossval: crossvalFolds must be a whole number of folds, at least 2, "
                      "or the folds themselves (a list of the runs each fold holds out, or a "
                      "matrix whose rows are the folds), not 1. Nothing was computed."),
        (_cv(v, k=2.5), None),
        (_cv(v, k="4"), None),
        (_cv(v, prefitOnly=1.0), "(pRF) crossval and prefitOnly cannot be combined: the "
                                 "cross-validation of a prefit-only run (each fold's prefit "
                                 "scored on the runs it holds out) is not built yet. Nothing was "
                                 "computed."),
        (_cv(v, betaEachScan=1.0), "(pRF) crossval and betaEachScan cannot be combined: each fold "
                                   "predicts the runs it holds out with the one amplitude it "
                                   "fitted across its training runs, and betaEachScan fits one "
                                   "per run. Nothing was computed."),
    ]
    for params, message in cases:
        said.clear()
        assert D.prepare_prf(v, params, save=False, n_workers=1) is None
        if message is None:
            assert said.warnings[-1].startswith("(pRF) crossval: crossvalFolds must be a whole "
                                                "number of folds")
        else:
            assert said.warnings[-1] == message
    assert firsts == [] and pools == []


def test_explicit_folds_and_their_balance(session):
    """Explicit folds (a script's crossvalFolds: a list of the runs each fold holds out) make the
    plan as given -- balanced or not: folds that hold out both wedge runs together are said to
    be unbalanced -- and the analysis keeps them as a NaN-padded matrix, which cv_folds_of reads
    back; folds of unequal sizes too. Explicit folds must be unambiguous: a list of lists, a
    cell, a matrix of at least 2 rows; a flat list or a row of numbers is refused, saying how to
    write either reading."""
    v, said = session
    job = D.prepare_prf(v, _cv(v, k=[[1, 4], [2, 3]]), save=False, n_workers=1)
    assert job.scans[0].cv.folds == [[1, 4], [2, 3]] and job.scans[0].cv.report["balanced"]
    kept = job.params.pRFFit.crossvalFolds
    np.testing.assert_array_equal(kept, [[1.0, 4.0], [2.0, 3.0]])
    assert D.cv_folds_of(kept) == (2, [[1.0, 4.0], [2.0, 3.0]])
    assert not [w for w in said.warnings if "not balanced" in w]
    said.clear()
    job = D.prepare_prf(v, _cv(v, k=[[1, 2], [3, 4]]), save=False, n_workers=1)
    assert job.scans[0].cv.folds == [[1, 2], [3, 4]]
    unbalanced = [w for w in said.warnings if w.startswith("(pRF) Cross-validation of scan "
                                                           "Concatenation:1: the folds given")]
    assert len(unbalanced) == 1 and "a stimulus type with two runs or more missing from a " \
        "training set" in unbalanced[0]
    job = D.prepare_prf(v, _cv(v, k=[[3], [1, 2, 4]]), save=False, n_workers=1)
    assert job.scans[0].cv.folds == [[3], [1, 2, 4]]
    np.testing.assert_array_equal(job.params.pRFFit.crossvalFolds,
                                  [[3.0, np.nan, np.nan], [1.0, 2.0, 4.0]])
    assert D.cv_folds_of(job.params.pRFFit.crossvalFolds) == (2, [[3.0], [1.0, 2.0, 4.0]])
    assert D.cv_folds_of(None) == (4, None) and D.cv_folds_of(np.zeros((0, 0))) == (4, None)
    assert D.cv_folds_of(3.0) == (3, None) and D.cv_folds_of(np.array([[4.0]])) == (4, None)
    for bad in ([[1, "a"], [2]], True, "4"):
        with pytest.raises(ValueError, match="crossvalFolds must be a whole number of folds"):
            D.cv_folds_of(bad)
    # explicit folds are unambiguous: a list of lists, a cell (each element a fold), a matrix of
    # at least 2 rows -- one run a fold as a column, as a MAT file gives the saved matrix back;
    # a flat list or a row of numbers (four folds of one run, or one fold of four runs?) refused
    loo = (4, [[1.0], [2.0], [3.0], [4.0]])
    cell = np.empty((1, 4), dtype=object)
    cell[0, :] = [1.0, 2.0, 3.0, 4.0]
    for given in ([[1], [2], [3], [4]], cell, np.array([[1.0], [2.0], [3.0], [4.0]]),
                  D.folds_matrix([[1], [2], [3], [4]])):
        assert D.cv_folds_of(given) == loo
    for flat in ([1, 2, 3, 4], [4], (1.0, 2.0), np.array([1.0, 2.0, 3.0]),
                 np.array([[1.0, 2.0, 3.0, 4.0]])):
        with pytest.raises(ValueError, match=r"a flat list or a row of numbers is ambiguous -- "
                                             r"\[1, 2, 3, 4\] could mean 4 folds of one run each, "
                                             r"written \[\[1\], \[2\], \[3\], \[4\]\]"):
            D.cv_folds_of(flat)
    said.clear()
    assert D.prepare_prf(v, _cv(v, k=[1, 2, 3, 4]), save=False, n_workers=1) is None
    assert said.warnings[-1].startswith("(pRF) crossval: crossvalFolds must be a whole number of "
                                        "folds") and "is ambiguous" in said.warnings[-1]


def test_fold_messages():
    """The folds' messages: warnings only, each once per text after the fold's name (its run
    numbers are its training runs'), pRFFit's scan-length warning dropped where the fit of all
    runs said it; their other lines not said."""
    from mrpytools.analysis.prf.fit import SCAN_LENGTH_WARNING
    from mrpytools.core.jobs import Messages

    class Fold:
        index, train_runs = 2, (1, 3, 4)
    for fit_said in (True, False):
        msgs = Messages()
        relay = D._FoldMessages(msgs, fit_said)
        relay.begin(Fold, 4)
        relay.disp("(pRFFit) Computing prefit model response 1/196")
        length = SCAN_LENGTH_WARNING + "160 for scan 1 (concatNum:2) does not match stimfile 168"
        for _ in range(2):
            relay.warn("(pRFFit) a warning")
            relay.warn(length)
        prefix = "(pRF) Cross-validation fold 2 of 4 (training runs 1 3 4): "
        assert msgs.items == [("warn", prefix + "(pRFFit) a warning")] + \
            ([] if fit_said else [("warn", prefix + length)])


def test_memory_report_before_the_plan():
    """crossval.memory_report -- what prepare says before any plan or stimulus operator is made --
    gives a plan's memory_report: canonical and library, with and without the nested start."""
    import test_prf_crossval as T
    for rf, hrf, kw in (("gaussian", "canonical", {}), ("gaussian-css", T.LIB, {}),
                        ("divNorm-neural", "canonical", {"nestedStart": "on"})):
        plan = T.plan_for(rf, hrf, T.LM, **kw)
        got = CV.memory_report(plan.concat_info, [f.test_runs for f in plan.folds],
                               plan.fit_type_params, nested=plan.nested)
        assert got == plan.memory_report()
        assert plan.nested == (rf == "divNorm-neural")


def test_without_the_fit_of_all_runs(session):
    """crossvalFullFit off: the folds only -- d holds no fit (params and r NaN), pRF.m's fields
    as the fit's first call gives them (stim, stimX, stimY, stimT, concatInfo, paramsInfo: equal
    to a run with the fit's), the ordinary overlays NaN at the voxels; d.crossValidation the same
    as with the fit of all runs but its fullDataFit; the record the same; said: 2 fits."""
    v, said = session
    _job, _res, d_full = _run(v, _cv(v, k=2))
    said.clear()
    _job, _res, d = _run(v, _cv(v, k=2, full=False))
    a = view_get(v, "analysis")
    assert np.all(np.isnan(d.params)) and d.params.shape == (3, 6)
    assert np.all(np.isnan(d.r)) and d.r.shape == (6, 4)
    for name in ("stim", "stimX", "stimY", "stimT", "concatInfo", "paramsInfo", "linearCoords",
                 "ver"):
        _same(d_full[name], d[name], name)
    assert d.canonicalModel is None
    for name in D.OVERLAY_NAMES:
        assert np.all(np.isnan(_at_voxels(a, name, d))), name
    assert np.all(np.isfinite(_at_voxels(a, "cvR2", d)))
    c, cf = d.crossValidation, d_full.crossValidation
    assert c.fullDataFit is False and cf.fullDataFit is True
    for key in c.keys():
        if key != "fullDataFit":
            _same(cf[key], c[key], key)
    assert PV.records_of(d) == PV.records_of(d_full)
    assert any(w.startswith("(pRF) Cross-validation (crossval): 2 folds") and
               "fitted 2 times -- once per fold;" in w for w in said.warnings)
    assert not [m for m in said.lines if m.startswith("(pRF) Scan Concatenation:1 (restrict None) "
                                                      "running on")]


def test_cancel_mid_run_installs_nothing(session, monkeypatch):
    """Cancel once fold 2's prefit has started: compute raises Cancelled at the next check (before
    fold 2's pool), the folds are released (their prefits let go), nothing is installed or saved;
    with two workers a Cancel while the fold's processes fit ends them."""
    v, _said = session
    plans = []
    real = CV.prepare_cv

    def keep(*a, **k):
        plans.append(real(*a, **k))
        return plans[-1]
    monkeypatch.setattr(CV, "prepare_cv", keep)
    p = _cv(v, k=2, rfType="gaussian-css", nestedStart="on")
    p.saveName = "cancelled"
    job = D.prepare_prf(v, p, save=True, n_workers=1)
    texts = []

    def progress(fraction=None, text=None):
        texts.append(str(text))
    with pytest.raises(Cancelled):
        D.compute_prf(job, progress, lambda: any("fold 2 of 2" in t for t in texts))
    assert any("fold 1 of 2" in t for t in texts)
    plan = plans[-1]
    assert not any(f.prepared for f in plan.folds + plan.gaussian.folds)
    assert "cancelled" not in (view_get(v, "analysisNames") or [])
    assert not os.path.exists(os.path.join(view_get(v, "homeDir"), "Concatenation", "pRFAnal",
                                           "cancelled.mat"))
    job = D.prepare_prf(v, p, save=False, n_workers=2)
    with pytest.raises(Cancelled):
        D.compute_prf(job, progress, lambda: len(multiprocessing.active_children()) > 0
                      and any("Cross-validation fold" in t for t in texts[-1:]))
    assert multiprocessing.active_children() == []
    assert not any(f.prepared for f in plans[-1].folds + plans[-1].gaussian.folds)


def test_colormaps_checked_in_prepare(session, monkeypatch):
    """The overlays cvR2 and cvr have their colormaps made in prepare, before anything is
    computed: a misspelled one stops there."""
    v, _said = session
    pools = _count_calls(monkeypatch, D, "FitPool")
    specs = dict(D.CV_OVERLAY_SPECS)
    specs["cvr"] = ((-1.0, 1.0), (-1.0, 1.0), "jett")
    monkeypatch.setattr(D, "CV_OVERLAY_SPECS", specs)
    with pytest.raises(ValueError, match="'jett'"):
        D.prepare_prf(v, _cv(v), save=False, n_workers=1)
    assert pools == []


# ----------------------------------------------------------------------------------------------
# pool.fit_voxels' hooks; pRFGUI's rows
# ----------------------------------------------------------------------------------------------
def test_fit_voxels_rows_and_nested_hooks():
    """pool.fit_voxels' ``rows`` gives the workers each voxel's training frames while the block's
    ``series`` keeps every frame; ``nested`` gives each task the voxels' Gaussian fits as its
    sixth entry, which fit_task uses: each task's results are fit_task's of that task, in this
    thread and in two processes."""
    import test_prf_crossval as T
    plan = T.plan_for("gaussian-css", nestedStart="on", alg=T.LM)
    fold = plan.folds[0].prepare()
    try:
        series = np.stack([T.voxel(plan, [1.0, -2.0, 2.0, 0.5], noise=0.2, seed=s)
                           for s in range(5)])
        gauss = [fold.gaussian_fit(s) for s in series]
        static = fold.static(5).replace(nested=None)
        for n_workers in (1, 2):
            seen = []

            def on_results(blk, res, seen=seen):
                seen.append((blk, res))
            x, y, z = np.arange(1.0, 6.0), np.ones(5), np.ones(5)
            with P.FitPool(static, n_workers, 2) as pool:
                P.fit_voxels(pool, x, y, z, lambda bx, by, bz: series[(bx - 1).astype(int)],
                             cancelled=lambda: False, block_size=3, chunk=2,
                             rows=fold.train_series,
                             nested=lambda idx: [gauss[int(i)] for i in idx],
                             on_results=on_results)
            assert [blk.start for blk, _res in seen] == [0, 3]
            for blk, res in seen:
                assert blk.series.shape == (blk.end - blk.start, plan.n_frames)
                for task, got in zip(blk.tasks, res):
                    assert task[4].shape == (len(task[0]), fold.train.n_frames)
                    _same(task[4], fold.train_series(blk.series[task[0] - blk.start]))
                    assert len(task) == 6 and all(
                        a is b for a, b in zip(task[5], [gauss[int(i)] for i in task[0]]))
                    want = P.fit_task(static, task)
                    assert got[1] == want[1]
                    for u, w in zip(got[0], want[0]):
                        _same(u.params, w.params)
                        _same(np.float64(u.nested_start_won), np.float64(w.nested_start_won))
                        assert u.nested_start_won is not None
    finally:
        fold.release()


def test_dialog_rows(session, monkeypatch):
    """pRFGUI: crossval's help says what the port does; crossvalFolds (4, a whole number from 2)
    and crossvalFullFit (on) right after it, contingent on it -- [] in the defaults while crossval
    is unticked --, kept in params.pRFFit; pRFFitParamsOnly's dialog (one voxel) has neither;
    the read-only display shows them."""
    v, _said = session
    rows = G.fit_params_info(v)
    names = [r[0] for r in rows]
    assert names[-3:] == ["crossval", "crossvalFolds", "crossvalFullFit"]
    assert rows[-3] == ["crossval", False, "type=checkbox", G.CROSSVAL_HELP]
    folds, full = rows[-2:]
    assert folds[:5] == ["crossvalFolds", 4, "minmax=[2 inf]", "incdec=[-1 1]", "round=1"]
    assert full[:3] == ["crossvalFullFit", True, "type=checkbox"]
    assert "contingent=crossval" in folds and "contingent=crossval" in full
    for text in (G.CROSSVAL_HELP, G.CROSSVAL_FOLDS_HELP, G.CROSSVAL_FULL_FIT_HELP):
        assert "=" not in text
    assert G.PORT_ONLY_FIT_ROWS[-2:] == ("crossvalFolds", "crossvalFullFit")
    p = G.pRFGUI(v=v, defaultParams=1, scanList=[1])
    assert not p.pRFFit.crossval
    assert p.pRFFit.crossvalFolds is None and p.pRFFit.crossvalFullFit is None
    shown = [r[0] for r in G.disp_params_info(p)]
    assert shown[-3:] == ["crossval", "crossvalFolds", "crossvalFullFit"]
    seen = []

    def dialog(title, info, defaults=None, **kw):
        seen.append([r[0] for r in info])
        return None
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    G.pRFGUI(v=v, pRFFitParamsOnly=1)
    assert seen and "crossval" in seen[0] and "crossvalFolds" not in seen[0] and \
        "crossvalFullFit" not in seen[0] and "nestedStart" not in seen[0]
