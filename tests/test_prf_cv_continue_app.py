"""The cross-validated pRF analysis (analysis/prf/driver.py "Cross-validation") -- its review's
findings of 2026-12-16, each with its test, on tests/test_prf_cv_app.py's synthetic retinotopy
concatenation (four runs, six voxels in a 6 x 1 x 1 scan -- one slice):

* pRFGUI's crossval box ignored, as MATLAB's pRF ignores it, with the port's warning from before
  its cross-validated mode: with ``matlab=True`` (any run: a single scan, prefitOnly -- nothing
  refused, the numbers an ordinary ``matlab=True`` run's) and for a continued run whose params
  have no crossvalFolds (MATLAB's, the port's before) where the analysis holds ordinary fits (a
  concatenation and a single scan); such params continuing a cross-validated analysis follow its
  plan; the port's own params (crossvalFolds set) continuing ordinary fits -- a port analysis
  after MATLAB's Continue, which drops d.crossValidation -- stay refused;
* those refusals before the stimulus is read: nothing drawn, nothing written into the stimfiles
  (saveStimImage);
* a Continue that follows the analysis' fold plan writes that plan into the params (explicit
  folds as their matrix; k: tests/test_prf_cv_app.py); a Continue that follows the analysis'
  nested start;
* blocks of 4 voxels, tasks of 1, a shuffled restriction, with and without the fit of all runs,
  the nested start, 1 and 2 workers: d.linearCoords in the blocks' order, d.crossValidation equal
  to crossval.cross_validate's, bit for bit; one prefit in memory at a time (the Gaussian's fold
  released before the model's is prepared, each fold released after its pass) and no per-voxel
  results kept (crossval.CVStore); pRFPlot on an analysis without the fit of all runs says so;
* a one-voxel analysis through a MAT file (cv_load, the merge of a continued run);
* an ordinary Continue on this one-slice scan: the merged overlays hold the file's voxels too
  (merge.py compares MATLAB's sizes), and the merge rule itself on arrays of both shapes.
"""

import hashlib
import multiprocessing
import os
import weakref

import numpy as np
import pytest

import test_prf_cv_app as A
from test_prf_cv_app import built, own_session, session  # noqa: F401  (the fixtures)
from mrpytools.analysis.prf import crossval as CV
from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import fields as FLD
from mrpytools.analysis.prf import merge as MG
from mrpytools.analysis.prf import pool as P
from mrpytools.analysis.prf import signature as SG
from mrpytools.analysis.prf import stimulus as S
from mrpytools.core.view import view_get, view_set
from mrpytools.io.matfile import MatStruct, loadmat, savemat

#: the port's warning before its cross-validated mode (review21/wave2's driver.py), word for word
WAVE2_TEXT = ("(pRF) crossval is ignored: leave-one-run-out cross-validation is done only by "
              "pRFv2's cluster split runner (pRFSplit / pRFRunSplits), which mrPyTools does "
              "not port; MATLAB's pRF ignores the box too and fits all runs together")


def _hashes(folder):
    out = {}
    for name in sorted(os.listdir(folder)):
        with open(os.path.join(folder, name), "rb") as f:
            out[name] = hashlib.sha256(f.read()).hexdigest()
    return out


def _legacy(params):
    """``params`` as MATLAB's pRFGUI (or the port's before its cross-validated mode) saves them
    with crossval ticked: no crossvalFolds, no crossvalFullFit."""
    params = params.copy(deep=False)
    fit = params.pRFFit.copy(deep=False)
    fit.crossval = True
    fit.rmfield("crossvalFolds")
    fit.rmfield("crossvalFullFit")
    params.pRFFit = fit
    return params


def _saved(home, group, name):
    an = loadmat(os.path.join(home, group, "pRFAnal", name + ".mat"))[name]
    return an, A._scan_d(an)


# ----------------------------------------------------------------------------------------------
# crossval ignored: continuing an analysis made without the port's cross-validation; matlab=True
# ----------------------------------------------------------------------------------------------
def test_continuing_ordinary_fits(own_session, monkeypatch):
    """An ordinary analysis of three voxels: (1) a script's cross-validated run continuing it
    (crossvalFolds of its own, saveStimImage on) is refused before the stimulus is read -- no
    stimulus drawn, the stimfiles unchanged, no first call; (2) continued with MATLAB-made params
    (crossval ticked, no crossvalFolds) the box is ignored, said once with the port's old warning
    and why, the new voxels fitted as an ordinary run's and merged (the file's voxels in every
    overlay: this scan has one slice); (3) the same on a single scan (Raw:1), which the
    cross-validated mode would refuse as no concatenation."""
    v, said, home = own_session
    A._roi(v, "first", [1, 2, 3])
    A._roi(v, "rest", [4, 5, 6])
    p = A._params(v)
    p.restrict = "ROI: first"
    p.saveName = "old"
    assert D.pRF(v, p, n_workers=1) is not None
    # (1) a cross-validated run continuing ordinary fits: refused before the stimulus is read
    cv = A._continue_params(v, "ROI: rest", "old")
    cv.pRFFit = cv.pRFFit.copy(deep=False)
    cv.pRFFit.crossval = True
    cv.pRFFit.crossvalFolds = 2.0
    cv.pRFFit.crossvalFullFit = True
    cv.pRFFit.saveStimImage = 1.0
    etc = os.path.join(home, "Etc")
    before = _hashes(etc)
    S.clear_stim_cache()                 # (a cold cache: get_stim would draw, and write them)
    stims = A._count_calls(monkeypatch, S, "get_stim")
    firsts = A._count_calls(monkeypatch, D, "first_call")
    said.clear()
    assert D.pRF(v, cv, n_workers=1) is None
    assert said.warnings[-1] == (
        "(pRF) Analysis 'old' cannot be continued with these settings: the voxels of its scan 1 "
        "are fits without cross-validation and these settings would make cross-validated fits (2 "
        "folds; plan version 1; with the fit of all runs) -- one analysis holds the fits of one "
        "fold plan. Nothing was computed.")
    assert stims == [] and firsts == [] and _hashes(etc) == before
    # (2) MATLAB-made params (crossval ticked, no crossvalFolds): ignored, the run ordinary
    said.clear()
    d = D.pRF(v, _legacy(A._continue_params(v, "ROI: rest", "old")), n_workers=1)
    assert d is not None and D.CV_FIELD not in d
    ignored = [w for w in said.warnings if w.startswith("(pRF) crossval is ignored")]
    assert ignored == [D.CROSSVAL_IGNORED_CONTINUE % "old"]
    assert D.CROSSVAL_IGNORED == WAVE2_TEXT and ignored[0].startswith(WAVE2_TEXT + " -- analysis "
                                                                      "'old', which this run")
    a = view_get(v, "analysis", view_get(v, "analysisNum", "old"))
    an, sd = _saved(home, "Concatenation", "old")
    for x in (a, an):
        assert [o.name for o in x.overlays] == list(D.OVERLAY_NAMES)
        for name in D.OVERLAY_NAMES:
            assert np.all(np.isfinite(A._overlay(x, name))), name    # (all six: both runs')
    assert sorted(np.ravel(sd.linearCoords)) == [1, 2, 3, 4, 5, 6] and D.CV_FIELD not in sd
    assert an.params.pRFFit.crossval and "crossvalFolds" not in an.params.pRFFit
    # (3) a single scan: ignored too -- the cross-validated mode's refusal never reached
    view_set(v, "curGroup", "Raw")
    p = A._params(v, "Raw")
    p.restrict = "ROI: first"
    p.saveName = "rawold"
    assert D.pRF(v, p, n_workers=1) is not None
    said.clear()
    d = D.pRF(v, _legacy(A._continue_params(v, "ROI: rest", "rawold")), n_workers=1)
    assert d is not None and D.CV_FIELD not in d
    assert [w for w in said.warnings if "crossval" in w] == [D.CROSSVAL_IGNORED_CONTINUE % "rawold"]
    assert sorted(np.ravel(_saved(home, "Raw", "rawold")[1].linearCoords)) == [1, 2, 3, 4, 5, 6]


def test_matlab_ignores_crossval(session, monkeypatch):
    """``matlab=True``: crossval ignored as MATLAB's pRF ignores it -- the port's old warning,
    before the run's header line, where it was said --, on a single scan, with prefitOnly and
    betaEachScan (which the cross-validated mode refuses), the run an ordinary one: d, overlays
    and numbers those of the same run without the box, bit for bit. (The stimulus drawn as the
    port draws it: MATLAB cannot draw today's mglRetinotopy wedges, stimulus.py.)"""
    v, said = session
    real = S.get_stim
    monkeypatch.setattr(S, "get_stim", lambda *a, matlab=False, **k: real(*a, matlab=False, **k))
    plain = A._params(v, "Raw")
    plain.restrict = "None"
    ticked = A._params(v, "Raw", crossval=True, crossvalFolds=2.0, crossvalFullFit=True)
    ticked.restrict = "None"
    job0 = D.prepare_prf(v, plain, save=False, n_workers=1, matlab=True)
    res0 = D.compute_prf(job0, A._quiet, lambda: False)
    d0 = D.install_prf(v, res0)
    a0 = view_get(v, "analysis")
    said.clear()
    job = D.prepare_prf(v, ticked, save=False, n_workers=1, matlab=True)
    assert job is not None and not job.cross_validation and job.scans[0].cv is None
    lines = said.lines
    assert said.warnings.count(WAVE2_TEXT) == 1
    head = [i for i, m in enumerate(lines) if m.startswith("(pRF) Running on scans")]
    assert lines.index(WAVE2_TEXT) < head[0]
    d = D.install_prf(v, D.compute_prf(job, A._quiet, lambda: False))
    a = view_get(v, "analysis")
    assert [o.name for o in a.overlays] == list(D.OVERLAY_NAMES) and D.CV_FIELD not in d
    for name in d0.keys():
        if name != "mrpytoolsProvenance":
            A._same(d0[name], d[name], name)
    for name in D.OVERLAY_NAMES:
        A._same(A._overlay(a0, name), A._overlay(a, name), name)
    for extra in ({"prefitOnly": 1.0}, {"betaEachScan": 1.0}):
        p = A._params(v, "Raw", crossval=True, crossvalFolds=2.0, **extra)
        said.clear()
        assert D.prepare_prf(v, p, save=False, n_workers=1, matlab=True) is not None, extra
        assert said.warnings.count(WAVE2_TEXT) == 1 and not [
            w for w in said.warnings if "Nothing was computed" in w]


def test_legacy_params_and_matlab_continue(own_session, monkeypatch):
    """Params without crossvalFolds continuing a cross-validated analysis follow its plan (the
    cross-validated mode, its plan written into the params); a port analysis after MATLAB's
    Continue -- whose merge keeps MATLAB's d, without d.crossValidation, and the params with
    crossvalFolds -- holds ordinary fits: continued with those params it stays refused, before
    the stimulus is read."""
    v, said, home = own_session
    A._roi(v, "first", [1, 2, 3])
    A._roi(v, "rest", [4, 5])
    A._roi(v, "last", [6])
    p = A._cv(v, k=2)
    p.restrict = "ROI: first"
    p.saveName = "cv"
    assert D.pRF(v, p, n_workers=1) is not None
    said.clear()
    d = D.pRF(v, _legacy(A._continue_params(v, "ROI: rest", "cv")), n_workers=1)
    assert d is not None and SG.cv_plan_of(d).folds == ((1, 3), (2, 4))
    assert not [w for w in said.warnings if w.startswith("(pRF) crossval is ignored")]
    # (no folds of their own: the analysis' number of folds taken, not the default 4 -- the plan
    # its own, nothing to say --, and the plan written into the params)
    assert not [w for w in said.warnings if "with that fold plan too" in w]
    an, sd = _saved(home, "Concatenation", "cv")
    assert sorted(np.ravel(sd.linearCoords)) == [1, 2, 3, 4, 5]
    assert np.ravel(sd.crossValidation.cvR2).size == 5
    assert float(an.params.pRFFit.crossvalFolds) == 2.0 and an.params.pRFFit.crossvalFullFit
    # MATLAB's Continue: its merged d keeps MATLAB's fields only (no d.crossValidation)
    sd.rmfield(D.CV_FIELD)
    savemat(os.path.join(home, "Concatenation", "pRFAnal", "cv.mat"), {"cv": an})
    view_set(v, "deleteAnalysis", view_get(v, "analysisNum", "cv"))
    cont = an.params.copy(deep=False)
    cont.restrict = "ROI: last"
    cont.mergeAnalysis = True
    stims = A._count_calls(monkeypatch, S, "get_stim")
    said.clear()
    assert D.pRF(v, cont, n_workers=1) is None
    assert said.warnings[-1].startswith(
        "(pRF) Analysis 'cv' cannot be continued with these settings: the voxels of its scan 1 "
        "are fits without cross-validation and these settings would make cross-validated fits "
        "(2 folds; plan version 1; with the fit of all runs)")
    assert stims == []


# ----------------------------------------------------------------------------------------------
# a Continue that follows the analysis: its fold plan into the params; its nested start
# ----------------------------------------------------------------------------------------------
def test_followed_explicit_folds_into_the_params(own_session):
    """An analysis of explicit folds ([1 4], [2 3]: not the stratified ones) without the fit of
    all runs, continued with settings of 2 stratified folds and the fit of all runs: the plan
    followed, and the params -- the job's, the view's, the file's -- say it: crossvalFolds the
    folds' matrix, crossvalFullFit off."""
    v, said, home = own_session
    A._roi(v, "first", [1, 2])
    A._roi(v, "rest", [3])
    p = A._cv(v, k=[[1, 4], [2, 3]], full=False)
    p.restrict = "ROI: first"
    p.saveName = "explicit"
    assert D.pRF(v, p, n_workers=1) is not None
    cont = A._continue_params(v, "ROI: rest", "explicit")
    cont.pRFFit = cont.pRFFit.copy(deep=False)
    cont.pRFFit.crossvalFolds = 2.0
    cont.pRFFit.crossvalFullFit = True
    job = D.prepare_prf(v, cont, save=True, n_workers=1)
    assert job.scans[0].cv.followed and job.scans[0].cv.folds == [[1, 4], [2, 3]]
    assert not job.scans[0].cv.full_fit
    np.testing.assert_array_equal(job.params.pRFFit.crossvalFolds, [[1.0, 4.0], [2.0, 3.0]])
    assert job.params.pRFFit.crossvalFullFit is False
    D.install_prf(v, D.compute_prf(job, A._quiet, lambda: False))
    an, sd = _saved(home, "Concatenation", "explicit")
    for prm in (view_get(v, "analysis").params, an.params):
        np.testing.assert_array_equal(prm.pRFFit.crossvalFolds, [[1.0, 4.0], [2.0, 3.0]])
        assert not prm.pRFFit.crossvalFullFit
    assert SG.cv_plan_of(sd) == SG.CVPlan(2, ((1, 4), (2, 3)), (), 1.0, False)
    assert sorted(np.ravel(sd.linearCoords)) == [1, 2, 3]
    # (a run that followed no plan -- a new analysis --: its params as they were)
    assert D._with_followed_plan(cont, []) is cont


def test_continue_follows_the_nested_start(session):
    """A cross-validated CSS analysis fitted with the nested start (nestedStart 'on'), continued
    with params that have no nestedStart of their own: the new voxels are fitted with it too --
    said --, their folds' nestedStartWon recorded."""
    v, said = session
    A._roi(v, "first", [2])
    A._roi(v, "rest", [5])
    p = A._cv(v, k=2, rfType="gaussian-css", nestedStart="on")
    p.restrict = "ROI: first"
    p.saveName = "nested"
    A._run(v, p)
    cont = A._continue_params(v, "ROI: rest", "nested")
    cont.pRFFit = cont.pRFFit.copy(deep=False)
    cont.pRFFit.rmfield("nestedStart")
    said.clear()
    job, _res, d = A._run(v, cont)
    assert job.scans[0].nested and job.scans[0].cv is not None
    assert [w for w in said.warnings if w.startswith("(pRF) Continuing analysis 'nested'")] == [
        "(pRF) Continuing analysis 'nested': the voxels of its scan 1 were fitted with the nested "
        "start, so the new voxels are fitted with it too (these settings have no nestedStart of "
        "their own)"]
    assert set(np.ravel(d.crossValidation.foldNestedStartWon)) <= {0.0, 1.0}
    assert np.ravel(d.linearCoords).tolist() == [5.0]


# ----------------------------------------------------------------------------------------------
# blocks, a shuffled restriction, workers; memory; pRFPlot without the fit of all runs
# ----------------------------------------------------------------------------------------------
#: the restriction's order (0-based rows of the 6 x 1 x 1 scan): blocks of 4 -> [4 1 5 0], [3 2]
SHUFFLE = [4, 1, 5, 0, 3, 2]
#: d's order: each block sorted (loadROITSeries' order), the blocks in turn -- 1-based rows
BLOCKS_ORDER = [1.0, 2.0, 5.0, 6.0, 3.0, 4.0]


def test_blocks_shuffled_restriction_and_memory(session, monkeypatch):
    """Blocks of 4 voxels and tasks of 1 on a shuffled restriction, CSS with the nested start:
    with the fit of all runs (1 worker) and without it (2 workers) d.linearCoords is in the
    blocks' order and d.crossValidation equals crossval.cross_validate's for the voxels in that
    order, bit for bit -- both runs the same record but fullDataFit; one prefit in memory at a time
    (the Gaussian's fold released before the model's is prepared, each fold released after its
    pass) and no fold result kept beyond its voxel (crossval.CVStore); pRFPlot on a voxel of the
    analysis without the fit of all runs says so."""
    from mrpytools.plot import prfplot as PP
    v, said = session
    monkeypatch.setattr(D, "BLOCK_SIZE", 4)
    monkeypatch.setattr(D, "CHUNK_VOXELS", 1)
    real_restriction = D.get_voxel_restriction

    def shuffled(*a, **k):
        x, y, z = real_restriction(*a, **k)
        return x[SHUFFLE], y[SHUFFLE], z[SHUFFLE]
    monkeypatch.setattr(D, "get_voxel_restriction", shuffled)
    plans, events, alive, peak = [], [], {}, {"prepared": 0, "live": 0}
    real_prepare_cv, real_prepare = CV.prepare_cv, CV.CVFold.prepare
    real_release, real_evaluate, real_failed = (CV.CVFold.release, CV.CVFold.evaluate,
                                                CV.CVFold.failed)

    class Result(dict):
        """A fold's result that can be watched (a weak reference): alive while kept."""

    def prepare_cv(*a, **k):
        plans.append(real_prepare_cv(*a, **k))
        return plans[-1]

    def prepare(self, **k):
        got = real_prepare(self, **k)
        events.append(("prepare", self.plan.model, self.index))
        plan = plans[-1]
        folds = plan.folds + (plan.gaussian.folds if plan.gaussian is not None else [])
        peak["prepared"] = max(peak["prepared"], sum(f.prepared for f in folds))
        return got

    def release(self):
        events.append(("release", self.plan.model, self.index))
        return real_release(self)

    def kept(real):
        def wrapped(self, *a, **k):
            out = Result(real(self, *a, **k))
            key = id(out)
            alive[key] = weakref.ref(out, lambda _ref, key=key: alive.pop(key, None))
            peak["live"] = max(peak["live"], len(alive))
            return out
        return wrapped
    monkeypatch.setattr(CV, "prepare_cv", prepare_cv)
    monkeypatch.setattr(CV.CVFold, "prepare", prepare)
    monkeypatch.setattr(CV.CVFold, "release", release)
    monkeypatch.setattr(CV.CVFold, "evaluate", kept(real_evaluate))
    monkeypatch.setattr(CV.CVFold, "failed", kept(real_failed))
    fit = {"rfType": "gaussian-css", "nestedStart": "on"}
    job, res, d_full = A._run(v, A._cv(v, k=2, **fit), n_workers=1)
    assert np.ravel(d_full.linearCoords).tolist() == BLOCKS_ORDER
    sj = job.scans[0]
    assert sj.nested and [sj.x.tolist()] == [[float(r + 1) for r in SHUFFLE]]
    # (one prefit at a time: per fold the Gaussian's prepared and released, then the model's)
    assert peak["prepared"] == 1 and peak["live"] <= 1
    folds = [e for e in events if e[0] == "prepare"]
    assert [(e[1], e[2]) for e in folds] == [("pRF_gaussian", 1), ("pRF_css", 1),
                                            ("pRF_gaussian", 2), ("pRF_css", 2)]
    for f in (1, 2):
        i = events.index(("prepare", "pRF_gaussian", f))
        assert events[i + 1] == ("release", "pRF_gaussian", f)
        j = events.index(("prepare", "pRF_css", f))
        assert events[j + 1][0] == "release" and events[j + 1][2] == f
    # the library on the voxels in d's order
    monkeypatch.setattr(CV.CVFold, "evaluate", real_evaluate)
    monkeypatch.setattr(CV.CVFold, "failed", real_failed)
    plan, _series, lib = A._library(job, res.scans[1])
    A._same(CV.cv_store(lib, plan, full_data_fit=True), d_full.crossValidation)
    # without the fit of all runs, two workers: the same order and record
    monkeypatch.setattr(CV.CVFold, "evaluate", kept(real_evaluate))
    monkeypatch.setattr(CV.CVFold, "failed", kept(real_failed))
    peak.update(prepared=0, live=0)
    spawned = A._count_calls(monkeypatch, P, "_spawn_executor")
    _job2, _res2, d_cv = A._run(v, A._cv(v, k=2, full=False, **fit), n_workers=2)
    assert len(spawned) == 4                      # (each fold's two passes in worker processes)
    assert multiprocessing.active_children() == []
    assert np.ravel(d_cv.linearCoords).tolist() == BLOCKS_ORDER
    assert peak["prepared"] == 1 and peak["live"] <= 1
    A._same(CV.cv_store(lib, plan, full_data_fit=False), d_cv.crossValidation)
    a = view_get(v, "analysis")
    A._same(A._at_voxels(a, "cvR2", d_cv), np.ravel(d_cv.crossValidation.cvR2))
    # pRFPlot on such an analysis: no fit to draw, said
    said.clear()
    assert PP.prf_plot(v, 1, 1, 5, 1, 1, [], show=False) is None
    assert said.lines[-1] == (
        "(pRFPlot) Voxel [5 1 1] of analysis 'pRF' has no fit of all runs: the analysis was "
        "cross-validated without it (crossvalFullFit off), so there is no model to plot -- its "
        "folds' results are in the overlays cvR2 and cvr and in d.crossValidation")


def test_cv_store_incremental_equals_cv_store():
    """crossval.CVStore -- the folds' results put in as they come, fold-major, voxels in any
    order -- gives cv_store's record of combine_folds' results bit for bit (failed folds, a
    flagged run, the nested start's choice); a fold given twice, another plan's fold, and a fold
    missing at the end are refused."""
    import test_prf_crossval as T
    plan = T.plan_for("gaussian", "canonical", T.LM)
    series = np.stack([T.voxel(plan, [1.0, -2.0, 1.5], noise=0.3, seed=s) for s in range(3)])
    series[2, plan.run_frames[2][5]] = np.nan          # (the folds training on run 3 fail there)
    per = [[] for _ in series]
    store = CV.CVStore(plan, len(series), full_data_fit=True)
    for fold in plan.folds:
        fold.prepare()
        for j in (2, 0, 1):
            one = fold.voxel(series[j])
            per[j].append(one)
            store.put(j, one)
        fold.release()
    A._same(CV.cv_store([CV.combine_folds(r) for r in per], plan, full_data_fit=True),
            store.record())
    with pytest.raises(ValueError, match="given twice"):
        store.put(0, per[0][0])
    other = CV.CVStore(plan, 1)
    bad = dict(per[0][0], testRuns=[9])
    with pytest.raises(ValueError, match="holds out runs"):
        other.put(0, bad)
    with pytest.raises(ValueError, match="has no result of fold 1"):
        other.record()


# ----------------------------------------------------------------------------------------------
# one voxel through a MAT file
# ----------------------------------------------------------------------------------------------
def test_one_voxel_through_a_mat_file(own_session):
    """A cross-validated analysis of one voxel, saved: the file's record (a MAT file gives its
    1 x 1 arrays back as numbers) reads back as the view's -- cv_load of the scan's d gives its
    linear coordinate --; continued on a second voxel, the merge joins the one-voxel record and
    the new one along the voxels, each column the separate runs'."""
    v, said, home = own_session
    A._roi(v, "one", [3])
    A._roi(v, "two", [6])
    p = A._cv(v, k=2)
    p.restrict = "ROI: one"
    p.saveName = "single"
    d1 = D.pRF(v, p, n_workers=1)
    an, sd = _saved(home, "Concatenation", "single")
    assert not isinstance(sd.crossValidation.cvR2, np.ndarray) or sd.crossValidation.cvR2.size == 1
    assert SG.cv_plan_of(sd) == SG.cv_plan_of(d1)
    back, mem = CV.cv_load(sd), CV.cv_load(d1)
    assert len(back) == 1 and back[0]["linear"] == 3 and back[0]["voxel"] == 0
    A._same_differences(CV.run_differences(back[0], mem[0]),
                        CV.run_differences(mem[0], mem[0]))
    assert CV.cv_load(sd.crossValidation)[0]["linear"] is None
    with pytest.raises(ValueError, match="2 linear coordinates for a record of 1 voxels"):
        CV.cv_load(sd.crossValidation, linear_coords=[3, 4])
    p2 = A._cv(v, k=2)
    p2.restrict = "ROI: two"
    p2.saveName = "second"
    d2 = D.pRF(v, p2, n_workers=1, save=False)
    assert D.pRF(v, A._continue_params(v, "ROI: two", "single"), n_workers=1) is not None
    _an, merged = _saved(home, "Concatenation", "single")
    assert np.ravel(merged.linearCoords).tolist() == [6.0, 3.0]
    for f in FLD.CV_VOXEL_FIELDS:
        want = np.concatenate([np.asarray(d2.crossValidation[f.name]),
                               np.asarray(d1.crossValidation[f.name])], axis=1)
        got = np.asarray(merged.crossValidation[f.name])
        A._same(want.reshape(got.shape) if want.size == got.size else want, got, f.name)
    assert [r["linear"] for r in CV.cv_load(merged)] == [6, 3]


# ----------------------------------------------------------------------------------------------
# an ordinary Continue on a one-slice scan; the merge rule
# ----------------------------------------------------------------------------------------------
def test_ordinary_continue_on_one_slice(own_session):
    """An ordinary analysis of three voxels continued on the other three (no crossval): the
    merged overlays -- in the view and in the file -- hold all six voxels' values, the file's
    three too (this scan is 6 x 1 x 1: the new analysis' overlays have that shape, the file's
    copy comes back from its MAT file as 6 x 1), each the value its run fitted."""
    v, said, home = own_session
    A._roi(v, "first", [1, 2, 3])
    A._roi(v, "rest", [4, 5, 6])
    p = A._params(v)
    p.restrict = "ROI: first"
    p.saveName = "ord"
    D.pRF(v, p, n_workers=1)
    first = {name: A._overlay(view_get(v, "analysis"), name).ravel(order="F")[:3]
             for name in D.OVERLAY_NAMES}
    D.pRF(v, A._continue_params(v, "ROI: rest", "ord"), n_workers=1)
    an, _sd = _saved(home, "Concatenation", "ord")
    a = view_get(v, "analysis", view_get(v, "analysisNum", "ord"))
    for x in (a, an):
        for name in D.OVERLAY_NAMES:
            data = A._overlay(x, name).ravel(order="F")
            assert np.all(np.isfinite(data)), name
            A._same(data[:3], first[name], name)


def test_merge_rule_compares_matlab_sizes():
    """pRFMergeParams' overlay rule (the cell branch): the file's nx x ny array fills the new
    analysis' nx x ny x 1 one (and the reverse) -- MATLAB's sizes agree --, an array of another
    size is left out as before, and equal shapes merge as before."""
    def cell(*arrays):
        c = np.empty((1, len(arrays)), dtype=object)
        for i, x in enumerate(arrays):
            c[0, i] = x
        return c
    params = cell(MatStruct(scanNum=1.0))
    old = np.array([[1.0, np.nan], [np.nan, 4.0], [5.0, np.nan]])
    new = np.full((3, 2, 1), np.nan)
    new[0, 1, 0] = 7.0
    for o, n in ((old, new), (old.reshape(3, 2, 1), new.reshape(3, 2))):
        _p, md = MG.pRFMergeParams("Concatenation", params, params, cell(o), cell(n))
        got = md[0, 0]
        assert got.shape == n.shape
        np.testing.assert_array_equal(got.reshape(3, 2), [[1.0, 7.0], [np.nan, 4.0],
                                                          [5.0, np.nan]])
    other = np.ones((3, 3))
    _p, md = MG.pRFMergeParams("Concatenation", params, params, cell(other), cell(new))
    A._same(md[0, 0], new)
    same = np.full((3, 2), np.nan)
    same[1, 0] = 9.0
    _p, md = MG.pRFMergeParams("Concatenation", params, params, cell(old), cell(same))
    np.testing.assert_array_equal(md[0, 0], [[1.0, np.nan], [9.0, 4.0], [5.0, np.nan]])
