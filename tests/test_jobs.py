"""Restructuring step 4 (notes/07): the analyses' prepare / compute / install stages and the job
runner (core/jobs.py).

* The split drivers give the results of the single-call drivers they replaced, bit for bit --
  tests/_legacy_drivers.py keeps those verbatim: installed analyses and overlays, saved files,
  return values, warnings and progress calls, on a synthetic session with two groups (a group
  switch, a merge with an earlier corAnal, several slice blocks, contrasts, a concatenation's
  filters) and, block by block, on the two example sessions.
* compute touches neither ``mlr`` nor the view (it runs here with both swapped out, in a thread).
* A cancelled compute raises Cancelled, and the job installs nothing.
* The threaded job runner without Qt (a queue stands in for the GUI's event loop): progress,
  Cancel, errors, the one-at-a-time rule, deferring a job's end, shutdown.
"""

import contextlib
import copy
import os
import queue
import threading
import time

import numpy as np
import pytest

import _legacy_drivers as legacy
from _session_factory import make_session
from mrpytools.analysis import coranal as CA
from mrpytools.analysis import eventrelated as ER
from mrpytools.analysis import glm as G
from mrpytools.analysis import signalproc as SP
from mrpytools.analysis import tsstats as TS
from mrpytools.analysis.concat import concat_tseries
from mrpytools.core import jobs as J
from mrpytools.core.jobs import (BackgroundJob, Cancelled, Job, JobBusy, JobRunner, Task,
                                 check_cancelled, never_cancelled, run_task)
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.ui import UserInterface
from mrpytools.core.view import new_view, to_cell, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io import tseries as TSIO
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list
from mrpytools.plugins import registry as R

DIMS = (4, 5, 3)
JUNK, NFR, NCYC, TR = 1, 40, 4, 1.5
HDRLEN = 5                                           # volumes
STIM = [np.array([3.0, 13.0, 23.0, 33.0]), np.array([8.0, 18.0, 28.0, 38.0])]
STIM_CAT = [np.concatenate([s, s + NFR]) for s in STIM]     # in the concatenation's time base
BLOCK_BYTES = 12800        # maxBlocksize: 2 slices of a Raw scan per block, 1 of the concatenation


# ============================================================================== the session
@pytest.fixture
def two_groups(tmp_path, monkeypatch):
    """Raw with two scans, and Concatenation: the two concatenated with concatTSeries' defaults
    (detrended, highpass filtered, percent signal), so that its concatInfo carries the filters
    makescm applies. The view is on Raw. Voxel (1,1,1) has a negative mean (corAnal's
    percentTSeries warns about it)."""
    rng = np.random.default_rng(11)
    t = np.arange(NFR)
    response = np.array([0.0, 1.0, 3.0, 2.0, 0.5])
    datas = []
    for k in range(2):
        d = 1000.0 + rng.standard_normal(DIMS + (NFR + JUNK,)) * 2.0
        d[1, 2, 1, JUNK:] += 20.0 * np.cos(2 * np.pi * NCYC * t / NFR - 0.7 * (k + 1))
        for onset in STIM[0]:
            for lag, amp in enumerate(response):
                if int(onset) - 1 + lag < NFR:
                    d[:, :, :, JUNK + int(onset) - 1 + lag] += 10.0 * amp
        d[0, 0, 0] = -500.0 + rng.standard_normal(NFR + JUNK)
        datas.append(d.astype(np.float32))
    v = make_session(str(tmp_path / "s"), datas, junk=JUNK, monkeypatch=monkeypatch)
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    concat_tseries(v, concat_tseries(v, just_get_params=True, default_params=True))
    assert view_get(v, "groupNames") == ["Raw", "Concatenation"] and view_get(v, "curGroup") == 1
    yield v
    close_session()


def _small_blocks(monkeypatch):
    real = ER.get_pref
    monkeypatch.setattr(ER, "get_pref",
                        lambda name: BLOCK_BYTES if name == "maxBlocksize" else real(name))


# ============================================================================ comparing runs
def _same(a, b, path="", skip=("date",)):
    """Bit-for-bit equality: MatStructs field by field (the same names in the same order, except
    the date fields: the two runs may straddle a second), arrays by dtype, shape and bytes, cells
    element by element."""
    if isinstance(a, MatStruct):
        assert isinstance(b, MatStruct), f"{path}: {type(b).__name__}"
        fa, fb = ([f for f in x.fieldnames if f not in skip] for x in (a, b))
        assert fa == fb, f"{path}: fields {fa} != {fb}"
        for f in fa:
            _same(a[f], b[f], f"{path}.{f}", skip)
    elif isinstance(a, MatStructArray):
        assert isinstance(b, MatStructArray) and a.shape == b.shape, path
        for i, (x, y) in enumerate(zip(as_list(a), as_list(b))):
            _same(x, y, f"{path}({i + 1})", skip)
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and (a.dtype, a.shape) == (b.dtype, b.shape), \
            f"{path}: {a.dtype}{a.shape} != {getattr(b, 'dtype', type(b))}{getattr(b, 'shape', '')}"
        if a.dtype == object:
            for i, (x, y) in enumerate(zip(a.ravel(order="F"), b.ravel(order="F"))):
                _same(x, y, f"{path}{{{i + 1}}}", skip)
        else:
            assert np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes(), \
                f"{path}: values differ"
    elif isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), path
        for k in a:
            _same(a[k], b[k], f"{path}[{k!r}]", skip)
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), f"{path}: {a!r} != {b!r}"
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]", skip)
    elif isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        pass
    else:
        assert type(a) is type(b) and a == b, f"{path}: {a!r} != {b!r}"


def _analysis_files(v):
    home = view_get(v, "homeDir")
    return [os.path.join(home, g, t, f"{n}.mat")
            for g in ("Raw", "Concatenation")
            for t, n in (("corAnal", "corAnal"), ("erAnal", "erAnal"), ("glmAnal", "glmAnal"),
                         ("glmcAnal", "glmAnal"), ("timeSeriesStats", "timeSeriesStats"))]


def _capture(v, run):
    """Run ``run(progress)`` and return what it produced: its return value, the view's group and
    that group's analyses, the saved analysis files, what it said and its progress calls."""
    said, progress = [], []
    mlr.warn = lambda m: said.append(("warn", m))
    mlr.disp = lambda m: said.append(("disp", m))
    out = run(lambda text, fraction: progress.append((text, fraction)))
    return {"out": copy.deepcopy(out), "group": view_get(v, "curGroup"),
            "analyses": copy.deepcopy(list(v.s.analyses or [])),
            "files": {p: matfile.loadmat(p) for p in _analysis_files(v) if os.path.isfile(p)},
            # the order differs on purpose: compute's messages are said after it, the 'Changing
            # view to group' warning when installing, the ncycles-0 warning before computing
            "said": sorted(said, key=repr), "progress": progress}


def _snapshot(v):
    return {k: copy.deepcopy(v.s[k]) for k in v.s.fieldnames}


def _restore(v, snap):
    """Back to the state of the snapshot (view fields; no saved analysis files)."""
    for k in list(v.s.fieldnames):
        if k not in snap:
            delattr(v.s, k)
    for k, val in snap.items():
        v.s[k] = copy.deepcopy(val)
    for p in _analysis_files(v):
        if os.path.exists(p):
            os.remove(p)


def _compare_runs(v, runs, skip=("date",)):
    """Each element of ``runs`` is a pair (legacy run, new run) of functions of ``progress``;
    the legacy runs go first, one after the other, then -- from the same starting state -- the
    new ones. Every capture must be the same (but for the fields ``skip`` names)."""
    snap = _snapshot(v)
    old = [_capture(v, a) for a, _ in runs]
    _restore(v, snap)
    new = [_capture(v, b) for _, b in runs]
    for i, (o, n) in enumerate(zip(old, new)):
        _same(o, n, f"run {i + 1}", skip)
    return old, new


#: the record of how eventRelated and eventRelatedGlm computed (params.mrpytoolsStatistics,
#: 2026-12-06: the model detrended like the data, and its version mrpytoolsStatisticsVersion) is
#: newer than the frozen legacy drivers; the legacy ones call make_scm / make_glm with their
#: defaults, the fix, as the drivers do
_NEWER_THAN_LEGACY = ("date", "mrpytoolsStatistics", "mrpytoolsStatisticsVersion")


# --------------------------------------------------------------------------- the params
def _coranal_params(recompute, ncycles, trig=("Cosine", "Sine"), detrend=("Linear", "Highpass")):
    p = CA.default_coranal_params("Raw")
    p.recompute = np.array([list(recompute)], dtype=float)
    p.ncycles = np.array([list(ncycles)], dtype=float)
    p.detrend = np.array([list(detrend)], dtype=object)
    p.trigonometricFunction = np.array([list(trig)], dtype=object)
    return p


def _er_params(v, group, scans):
    return ER.default_eventrelated_params(v, group, scan_list=scans, hdrlen=HDRLEN * TR,
                                          apply_filtering=True, save_name="erAnal")


HRF_PARAMS = MatStruct(description="hrfDiffGamma", x=6.0, y=16.0, z=6.0, stimDur=0.01, incDeriv=0)


def _glm_params(group, scans, contrast):
    sps = []
    for s in range(1, max(scans) + 1):
        sps.append(MatStruct(scan=f"{s}: scan{s}", description=f"GLM of {group}: {s}",
                             hdrlen=25.0, preprocess="", scanNum=float(s),
                             stimvolVarInfo=MatStruct(taskNum=1.0, segmentNum=1.0, varname="x")))
    return MatStruct(groupName=group, saveName="glmAnal", hrfModel="hrfDiffGamma",
                     trSupersampling=1.0, contrast=contrast, hrfParams=HRF_PARAMS.copy(),
                     scanNum=np.array([scans], dtype=float), scanParams=to_cell(sps))


def _ts_params(group, scans):
    return MatStruct(groupName=group, scanList=np.array([scans], dtype=float))


# ======================================================== the split drivers = the old drivers
def test_cor_anal_split_matches_the_old_driver(two_groups):
    """Two runs, the view on the other group: scan 2 skipped (ncycles 0), then scan 2 recomputed
    and merged with the first run's analysis and file."""
    v = two_groups
    view_set(v, "curGroup", 2)
    run1 = _coranal_params((1, 1), (NCYC, 0))
    run2 = _coranal_params((0, 1), (NCYC, NCYC), trig=("Sine", "Cosine"))
    old, new = _compare_runs(v, [
        (lambda pr: legacy.cor_anal(v, run1.copy(), progress=pr),
         lambda pr: CA.cor_anal(v, run1.copy(), progress=pr)),
        (lambda pr: legacy.cor_anal(v, run2.copy(), progress=pr),
         lambda pr: CA.cor_anal(v, run2.copy(), progress=pr))])
    # (the runs did something: a group switch, warnings, two saves, scan 2 filled by run 2)
    assert old[0]["group"] == 1 and ("warn", "Changing view to group: Raw") in old[0]["said"]
    assert any("ncycles set to 0" in m for _, m in old[0]["said"])
    assert any("negative value" in m for _, m in old[0]["said"])
    assert len(old[0]["progress"]) == DIMS[2] and len(old[1]["files"]) == 1
    amp = next(o for o in as_list(old[1]["analyses"][0].overlays) if o.name == "amp")
    assert not np.isnan(np.asarray(amp.data[0, 1], dtype=float)).all()


def test_compute_correlation_analysis_matches_the_old_one(two_groups):
    v = two_groups
    params = _coranal_params((1, 1), (NCYC, NCYC))
    out = []
    for fn in (legacy.compute_correlation_analysis, CA.compute_correlation_analysis):
        ovs = [CA._skeleton(k, 2) for k in ("co", "amp", "ph")]
        out.append(fn(v, params, *ovs, progress=lambda t, f: None))
    _same(out[0], out[1])


def test_event_related_split_matches_the_old_driver(two_groups, monkeypatch):
    """Raw's two scans with the view on the concatenation, then the concatenation (its hipass
    filters applied to the design); several slice blocks, the last one shorter."""
    v = two_groups
    _small_blocks(monkeypatch)
    view_set(v, "curGroup", 2)
    stim = {1: STIM, 2: STIM}
    old, new = _compare_runs(v, [
        (lambda pr: legacy.event_related(v, _er_params(v, "Raw", [1, 2]), stimvol=stim,
                                         progress=pr),
         lambda pr: ER.event_related(v, _er_params(v, "Raw", [1, 2]), stimvol=stim,
                                     progress=pr)),
        (lambda pr: legacy.event_related(v, _er_params(v, "Concatenation", [1]),
                                         stimvol=STIM_CAT, progress=pr),
         lambda pr: ER.event_related(v, _er_params(v, "Concatenation", [1]), stimvol=STIM_CAT,
                                     progress=pr))], skip=_NEWER_THAN_LEGACY)
    assert [run["analyses"][0].params.mrpytoolsStatistics for run in new] == ["corrected"] * 2
    assert [f for _, f in old[0]["progress"]] == [2 / 3, 1.0, 2 / 3, 1.0]     # 2 blocks a scan
    assert [f for _, f in old[1]["progress"]] == [1 / 3, 2 / 3, 1.0]
    assert old[0]["out"].ehdr.shape == DIMS + (2, HDRLEN) and len(old[1]["files"]) == 2


@pytest.mark.parametrize("group,scans,contrast", [
    ("Raw", [1, 2], "None"), ("Raw", [1, 2], "All"), ("Raw", [1, 2], "[1 -1]"),
    ("Concatenation", [1], "All")])
def test_glm_split_matches_the_old_driver(two_groups, monkeypatch, group, scans, contrast):
    v = two_groups
    _small_blocks(monkeypatch)
    view_set(v, "curGroup", 2 if group == "Raw" else 1)
    stim = {1: STIM, 2: STIM} if group == "Raw" else STIM_CAT
    old, new = _compare_runs(v, [
        (lambda pr: legacy.event_related_glm(v, _glm_params(group, scans, contrast),
                                             stimvol=stim, progress=pr),
         lambda pr: G.event_related_glm(v, _glm_params(group, scans, contrast), stimvol=stim,
                                        progress=pr))], skip=_NEWER_THAN_LEGACY)
    assert new[0]["analyses"][0].params.mrpytoolsStatistics == "corrected"
    names = [o.name for o in as_list(old[0]["analyses"][0].overlays)]
    assert names == {"None": ["r2"], "All": ["r2c", "1", "2"], "[1 -1]": ["r2c", "c 1 -1"]}[contrast]


def test_time_series_stats_split_matches_the_old_driver(two_groups):
    v = two_groups
    view_set(v, "curGroup", 2)
    old, _ = _compare_runs(v, [
        (lambda pr: legacy.time_series_stats(v, _ts_params("Raw", [1, 2]), progress=pr),
         lambda pr: TS.time_series_stats(v, _ts_params("Raw", [1, 2]), progress=pr))])
    assert old[0]["group"] == 1 and len(old[0]["analyses"][0].overlays) == 6


def test_the_registered_stages_are_the_drivers(two_groups):
    """The registry names each driver's own stage functions, and run_stages (the stages with
    given params, no dialog) installs what the driver installs."""
    for name, mod, stem in (("corAnal", CA, "cor_anal"), ("eventRelated", ER, "event_related"),
                            ("eventRelatedGlm", G, "event_related_glm"),
                            ("timeSeriesStats", TS, "time_series_stats")):
        at = R.analysis_type(name)
        assert at.background and R.resolve(at.run) is getattr(mod, stem)
        for stage in ("prepare", "compute", "install"):
            assert R.resolve(getattr(at, stage)) is getattr(mod, f"{stage}_{stem}"), name
    assert R.menu_entry("recomputeAnalysis").background and R.check_registry() == []
    v = two_groups
    at = R.analysis_type("timeSeriesStats")
    reconciled = TS.default_reconcile_params("Raw", _ts_params("Raw", [1, 2]))[0]
    _compare_runs(v, [
        (lambda pr: TS.time_series_stats(v, _ts_params("Raw", [1, 2]), progress=pr),
         lambda pr: at.run_stages(v, reconciled.copy(), progress=lambda f, t: pr(t, f)))])
    with pytest.raises(RuntimeError, match="not split"):
        R.AnalysisType(name="x", type="x", label="X", run="m:f").run_stages(v, None)


# ===================================================== compute without mlr, cancel, nothing installed
class _RaisingUI(UserInterface):
    def _record(self, name, *args, **kwargs):
        raise AssertionError(f"compute used mlr.ui.{name}")


class _Forbidden:
    """Stands in for mlr, view_get, view_set, get_pref, load_scan and load_tseries while compute
    runs: any use fails the test."""

    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        raise AssertionError(f"compute used {self._name}.{attr}")

    def __call__(self, *args, **kwargs):
        raise AssertionError(f"compute called {self._name}")


@contextlib.contextmanager
def _mlr_swapped_out():
    """mlr's session, groups and views gone, a UI that fails on any call, and the names through
    which the analysis modules reach mlr and the view replaced by _Forbidden."""
    saved = (mlr.home_dir, mlr.session, mlr.groups, mlr.views)
    with pytest.MonkeyPatch.context() as mp:
        for mod in (CA, ER, G, TS, SP, TSIO):
            for name in ("mlr", "view_get", "view_set", "get_pref", "load_scan", "load_tseries"):
                if hasattr(mod, name):
                    mp.setattr(mod, name, _Forbidden(f"{mod.__name__}.{name}"))
        previous = mlr.install_ui(_RaisingUI())
        mlr.home_dir = mlr.session = mlr.groups = None
        mlr.views = []
        try:
            yield
        finally:
            mlr.home_dir, mlr.session, mlr.groups, mlr.views = saved
            mlr.install_ui(previous)


def _in_thread(fn, *args):
    box = {}

    def work():
        try:
            box["out"] = fn(*args)
        except BaseException as e:  # noqa: BLE001
            box["error"] = e
    t = threading.Thread(target=work)
    t.start()
    t.join(60)
    assert not t.is_alive()
    if "error" in box:
        raise box["error"]
    return box["out"]


def _stage_cases(v):
    """(name, driver call, prepare call, compute, install) for each analysis on two_groups."""
    stim = {1: STIM, 2: STIM}

    def er_params():
        return ER.check_eventrelated_params(_er_params(v, "Raw", [1, 2]))

    def ts_params():
        return TS.default_reconcile_params("Raw", _ts_params("Raw", [1, 2]))[0]

    def ca_params():
        return CA.coranal_reconcile_params("Raw", _coranal_params((1, 1), (NCYC, NCYC)))[0]
    return {
        "corAnal": (lambda pr: CA.cor_anal(v, ca_params(), progress=pr),
                    lambda: CA.prepare_cor_anal(v, ca_params()),
                    CA.compute_cor_anal, CA.install_cor_anal),
        "eventRelated": (lambda pr: ER.event_related(v, er_params(), stimvol=stim, progress=pr),
                         lambda: ER.prepare_event_related(v, er_params(), stimvol=stim),
                         ER.compute_event_related, ER.install_event_related),
        "eventRelatedGlm": (lambda pr: G.event_related_glm(v, _glm_params("Raw", [1, 2], "All"),
                                                           stimvol=stim, progress=pr),
                            lambda: G.prepare_event_related_glm(
                                v, _glm_params("Raw", [1, 2], "All"), stimvol=stim),
                            G.compute_event_related_glm, G.install_event_related_glm),
        "timeSeriesStats": (lambda pr: TS.time_series_stats(v, ts_params(), progress=pr),
                            lambda: TS.prepare_time_series_stats(v, ts_params()),
                            TS.compute_time_series_stats, TS.install_time_series_stats)}


@pytest.mark.parametrize("name", ["corAnal", "eventRelated", "eventRelatedGlm", "timeSeriesStats"])
def test_compute_touches_neither_mlr_nor_the_view(two_groups, monkeypatch, name):
    """compute runs in another thread with mlr's state, its UI and every way the analysis modules
    reach mlr or the view swapped out; installed afterwards, its result is what the driver
    installs."""
    v = two_groups
    _small_blocks(monkeypatch)
    view_set(v, "curGroup", 2)
    driver, prepare, compute, install = _stage_cases(v)[name]

    def staged(pr):
        job = prepare()
        with _mlr_swapped_out():
            result = _in_thread(compute, job, lambda f, t: pr(t, f), never_cancelled)
        job.messages.replay()
        return install(v, result)
    _compare_runs(v, [(driver, staged)])


@pytest.mark.parametrize("name", ["corAnal", "eventRelated", "eventRelatedGlm", "timeSeriesStats"])
def test_cancelled_compute_raises_and_nothing_is_installed(two_groups, monkeypatch, name):
    v = two_groups
    _small_blocks(monkeypatch)
    view_set(v, "curGroup", 2)
    snap = _snapshot(v)
    _, prepare, compute, _ = _stage_cases(v)[name]
    job = prepare()
    assert _snapshot(v).keys() == snap.keys()
    _same(_snapshot(v), snap)                            # prepare changed nothing
    polls = []
    with pytest.raises(Cancelled):
        compute(job, lambda f, t: None, lambda: polls.append(1) or len(polls) > 1)
    assert len(polls) == 2                               # the first block ran, the second did not
    _same(_snapshot(v), snap)                            # and nothing was installed
    assert not any(os.path.exists(p) for p in _analysis_files(v))


def test_prepare_refuses_an_unknown_group_before_computing(two_groups):
    v = two_groups
    p = _er_params(v, "Raw", [1])
    p.groupName = "NoSuchGroup"
    with pytest.raises(RuntimeError, match="groupNum None out of range"):
        ER.prepare_event_related(v, p, stimvol=STIM)


def test_a_job_that_gives_up_returns_none_and_changes_nothing(two_groups):
    """No stim volumes: "No stim volumes found" and None, as before -- and the view stays on its
    group (the old driver had already switched it; docs/differences.md)."""
    v = two_groups
    view_set(v, "curGroup", 2)
    warned = []
    mlr.warn = warned.append
    assert ER.event_related(v, _er_params(v, "Raw", [1]), stimvol=[]) is None
    assert warned == ["No stim volumes found"] and view_get(v, "curGroup") == 2


# ============================================================== the example sessions, block by block
@pytest.fixture
def er7t(er_session_dir, monkeypatch):
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    open_session(er_session_dir)
    v = new_view()
    view_set(v, "curGroup", view_get(v, "groupNum", "Concatenation"))
    yield v
    close_session()


def _one_block(job, block):
    for s in job.scans:
        s.blocks = [block]
    return job


@pytest.mark.session
def test_event_related_compute_is_the_old_block_on_the_7t_session(er7t):
    """The stim volumes from the stimfiles and one slice block (the old driver's blocks are one
    slice each here) computed by compute_event_related and by the old driver's block code."""
    v = er7t
    var = MatStruct(taskNum=1.0, segmentNum=1.0, varname="location_x_orientation")
    params = ER.default_eventrelated_params(v, "Concatenation", scan_list=[1], hdrlen=25.0)
    params.scanParams[0, 0].stimvolVarInfo = var
    job = ER.prepare_event_related(v, ER.check_eventrelated_params(params), verbose=False)
    s = job.scans[0]
    assert s.blocks[:2] == [(1, 1), (2, 2)] and s.precision == "double"
    from mrpytools.analysis.stimvol import get_stimvol
    sv = get_stimvol(ER.load_scan(v, 1, None, 0), var, v=v, scan=1)          # the old way
    _same(list(sv.stimvol), list(s.stimvol))
    _same(sv.stimNames, s.stim_names)
    result = ER.compute_event_related(_one_block(job, (26, 26)), lambda f, t: None,
                                      never_cancelled)
    d = ER.load_scan(v, 1, None, [26, 26], s.precision)                       # the old block
    d.stimvol, d.stimNames = sv.stimvol, sv.stimNames
    d = ER.make_scm(d, int(np.ceil(25.0 / d.tr)), True)
    d = ER.get_r2(d, verbose=False)
    keep = result.er_d[0]
    for name in ("ehdr", "ehdrste"):
        _same(np.asarray(d[name], dtype=np.float32), keep[name], name)
    _same(np.asarray(d.r2, dtype=np.float32), result.r2[1], "r2")
    _same(d.scm, keep.scm, "scm")


@pytest.mark.session
@pytest.mark.parametrize("contrast", ["None", "[1 -1 1 -1]"])
def test_glm_compute_is_the_old_block_on_the_7t_session(er7t, contrast):
    v = er7t
    params = _glm_params("Concatenation", [1], contrast)
    params.scanParams[0, 0].stimvolVarInfo = MatStruct(taskNum=1.0, segmentNum=1.0,
                                                       varname="location_x_orientation")
    job = G.prepare_event_related_glm(v, params, verbose=False)
    s = job.scans[0]
    result = G.compute_event_related_glm(_one_block(job, (26, 26)), lambda f, t: None,
                                         never_cancelled)
    d = ER.load_scan(v, 1, None, [26, 26], s.precision)                       # the old block
    d.supersampling, d.impulse = 1.0, 0.0
    d.stimvol, d.stimNames = s.stimvol, s.stim_names
    d = G.make_glm(d, s.hrf)
    if job.contrast is None:
        d = ER.get_r2(d, verbose=False)
    else:
        d = G.get_glm_contrast(d, job.contrast)       # one hrf component: c is the contrast
    keep = result.er_d[0]
    for name in ("ehdr", "ehdrste"):
        _same(np.asarray(d[name], dtype=np.float32), keep[name], name)
    _same(np.asarray(d.r2, dtype=np.float32), result.scans[0].r2, "r2")
    _same(d.scm, keep.scm, "scm")


@pytest.mark.session
def test_cor_anal_and_tsstats_compute_are_the_old_slices_on_the_example_session(session_dir,
                                                                                monkeypatch):
    """Three slices of a Retinotopy scan (corAnal, with the stored analysis' params) and of the
    Averages scan (timeSeriesStats): compute against the old drivers' per-slice code."""
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    from mrpytools.io import session as session_io
    open_session(session_dir)
    try:
        v = new_view()
        names = view_get(v, "groupNames")
        path = os.path.join(session_dir, "Retinotopy", "corAnal", "corAnal.mat")
        if "Retinotopy" not in names or not os.path.isfile(path):
            pytest.skip("no Retinotopy corAnal in this session")
        g = names.index("Retinotopy") + 1
        if not os.path.isfile(view_get(v, "tseriesPathStr", 1, g)):
            pytest.skip("time series not available")
        params = CA.coranal_reconcile_params("Retinotopy",
                                             session_io.load_analysis_file(path).params)[0]
        params.recompute = np.array([[1.0] + [0.0] * (np.size(params.recompute) - 1)])
        job = CA.prepare_cor_anal(v, params)
        slices = [1, 27, 54]
        for s in job.scans:
            s.blocks = [(z, z) for z in slices]
        maps = CA.compute_cor_anal(job, lambda f, t: None, never_cancelled).maps[1]
        s = job.scans[0]
        nx, ny, _ = s.dims
        for z in slices:                                                      # the old slice
            view_set(v, "curGroup", g)
            ts = np.asarray(TSIO.load_tseries(v, 1, z)).reshape(nx, ny, -1)
            mat = ts.reshape(nx * ny, -1, order="F").T[s.junk:s.junk + s.nframes]
            c, a, p, _ = SP.compute_coranal(mat, s.ncycles, s.detrend, s.norm, s.trig)
            _same(np.asarray(c, dtype=float).reshape(nx, ny, order="F"), maps["co"][:, :, z - 1])
            _same(a.reshape(nx, ny, order="F"), maps["amp"][:, :, z - 1])
            _same(p.reshape(nx, ny, order="F"), maps["ph"][:, :, z - 1])

        ga = names.index("Averages") + 1
        job = TS.prepare_time_series_stats(v, MatStruct(groupName="Averages",
                                                        scanList=np.array([[1.0]])))
        job.scans[0].blocks = [(z, z) for z in (1, 30)]
        stats = TS.compute_time_series_stats(job, lambda f, t: None, never_cancelled).stats[1]
        s = job.scans[0]
        nx, ny, _ = s.dims
        view_set(v, "curGroup", ga)
        for z in (1, 30):
            ts = np.asarray(TSIO.load_tseries(v, 1, z)).reshape(nx, ny, -1)
            st = TS.compute_series_stats(ts.reshape(nx * ny, -1, order="F").T[s.junk:s.junk + s.nframes])
            for nm, x in zip(TS.OVERLAY_NAMES[:5], st):
                _same(x.reshape(nx, ny, order="F"), stats[nm][:, :, z - 1], nm)
    finally:
        close_session()


# ===================================================================== the job runner, without Qt
class _Loop:
    """The owner's (GUI) thread's event loop for a runner without Qt: the worker posts callables
    into a queue, ``run_until`` calls them in this thread."""

    def __init__(self):
        self.q = queue.Queue()

    def post(self, fn):
        self.q.put(fn)

    def run_until(self, done, timeout=20):
        deadline = time.monotonic() + timeout
        while not done():
            if time.monotonic() > deadline:
                raise TimeoutError("the job did not end")
            try:
                fn = self.q.get(timeout=0.05)
            except queue.Empty:
                continue
            fn()


def _runner(loop, states, **kw):
    return JobRunner(loop.post, on_state=lambda task, state, msg: states.append((state, msg)),
                     min_interval=0, **kw)


def _task(compute, install=None, name="fakeAnalysis"):
    return Task(name, "the view", Job(group_name="Raw"), compute,
                install or (lambda v, result: ("installed", v, result)))


def test_runner_computes_in_a_worker_and_installs_in_the_owner_thread(headless_ui):
    loop, states, seen = _Loop(), [], {}
    release = threading.Event()

    def compute(job, progress, cancelled):
        seen["compute"] = threading.current_thread()
        job.messages.warn("a warning from compute")
        job.messages.disp("a disp from compute")
        progress(0.5, "half way")
        assert release.wait(10)
        progress(1.0, "all done")
        return "the result"

    def install(v, result):
        seen["install"] = threading.current_thread()
        return (v, result)
    runner = _runner(loop, states)
    job = runner.submit(_task(compute, install))
    assert isinstance(job, BackgroundJob) and runner.busy and J.is_background_job(job)
    assert R.menu_entry("corAnal").done_text(job) is None                     # (reports itself)
    with pytest.raises(JobBusy, match="fakeAnalysis is still running"):
        runner.submit(_task(compute))
    release.set()
    with pytest.warns(UserWarning, match="a warning from compute"):
        loop.run_until(lambda: not runner.busy)
    assert seen["compute"] is not threading.main_thread()
    assert seen["install"] is threading.main_thread()
    assert states == [("started", None), ("finished", "fakeAnalysis done")]
    assert job.outcome == "finished" and job.result == "the result" and not job.running
    assert headless_ui.warnings == ["a warning from compute"]
    assert "a disp from compute" in headless_ui.messages
    calls = [(c.name, c.args, c.kwargs) for c in headless_ui.calls if c.name.startswith("progress")]
    assert calls == [("progress", ("fakeAnalysis",), {"cancellable": True, "background": True}),
                     ("progress_update", (0.5, "half way"), {}),
                     ("progress_update", (1.0, "all done"), {}),
                     ("progress_close", ("all done",), {})]


def test_runner_cancel_installs_nothing(headless_ui):
    loop, states = _Loop(), []
    started, installed = threading.Event(), []

    def compute(job, progress, cancelled):
        job.messages.warn("never said")
        started.set()
        while True:
            check_cancelled(cancelled)
            time.sleep(0.005)
    runner = _runner(loop, states)
    job = runner.submit(_task(compute, lambda v, r: installed.append(r)))
    assert started.wait(10)
    runner._bar.cancel()                             # the progress bar's Cancel button
    assert job.cancel_requested
    loop.run_until(lambda: not runner.busy)
    assert job.outcome == "cancelled" and installed == [] and headless_ui.warnings == []
    assert states == [("started", None), ("cancelling", "Cancelling fakeAnalysis ..."),
                      ("cancelled", "fakeAnalysis cancelled")]
    assert "fakeAnalysis cancelled" in headless_ui.messages
    # Cancel pressed after compute's last poll: its result is discarded all the same
    states.clear()
    job = runner.submit(_task(lambda job, p, c: "done anyway", lambda v, r: installed.append(r)))
    assert job.wait(10)
    runner.cancel()
    loop.run_until(lambda: not runner.busy)
    assert job.outcome == "finished" and installed == [] and states[-1][0] == "cancelled"


def test_runner_reports_errors_in_compute_and_install(headless_ui):
    loop, states = _Loop(), []

    def failing_compute(job, progress, cancelled):
        raise ValueError("compute failed")

    runner = _runner(loop, states)
    runner.submit(_task(failing_compute))
    loop.run_until(lambda: not runner.busy)
    assert states[-1] == ("failed", None)
    (err,) = headless_ui.errors
    assert err.text == "ValueError: compute failed" and err.title == "fakeAnalysis"
    assert "failing_compute" in err.details and "Traceback" in err.details
    headless_ui.errors.clear()

    def failing_install(v, result):
        raise RuntimeError("install failed")
    runner.submit(_task(lambda job, p, c: 1, failing_install))
    loop.run_until(lambda: not runner.busy)
    assert states[-1] == ("failed", None)
    (err,) = headless_ui.errors
    assert err.text == "RuntimeError: install failed" and "failing_install" in err.details
    headless_ui.errors.clear()


def test_runner_waits_for_modal_dialogs_before_installing():
    loop, states, installed = _Loop(), [], []
    answers = [False, False, True]

    class Deferring(JobRunner):
        def _can_end(self):
            return answers.pop(0)

        def _end_later(self, fn):
            loop.post(fn)
    runner = Deferring(loop.post, on_state=lambda t, s, m: states.append(s), min_interval=0)
    runner.submit(_task(lambda job, p, c: 7, lambda v, r: installed.append(r)))
    loop.run_until(lambda: not runner.busy)
    assert installed == [7] and answers == [] and states == ["started", "finished"]


def test_runner_shutdown_cancels_waits_and_drops_the_result(headless_ui):
    loop, states, installed = _Loop(), [], []
    started = threading.Event()

    def compute(job, progress, cancelled):
        started.set()
        while not cancelled():
            time.sleep(0.005)
        return "too late"                       # returns instead of raising: still discarded
    runner = _runner(loop, states)
    job = runner.submit(_task(compute, lambda v, r: installed.append(r)))
    assert started.wait(10)
    assert runner.shutdown(timeout=10) and not job.running and not runner.busy
    while not loop.q.empty():                   # what the worker still posted changes nothing
        loop.q.get()()
    assert installed == [] and states == [("started", None)]
    with pytest.raises(RuntimeError, match="shut down"):
        runner.submit(_task(compute))
    assert runner.shutdown(0)                   # again: nothing to do


def test_cancelling_a_real_analysis_through_the_runner(two_groups, monkeypatch, headless_ui):
    """event_related given a job runner returns the started job at once; Cancel before compute's
    first block (it raises Cancelled at its first poll) leaves view, group and files as they
    were."""
    v = two_groups
    _small_blocks(monkeypatch)
    view_set(v, "curGroup", 2)
    snap = _snapshot(v)
    loop, states = _Loop(), []
    runner = _runner(loop, states)
    started, proceed = threading.Event(), threading.Event()
    real = ER.compute_event_related

    def gated(job, progress, cancelled):
        started.set()
        assert proceed.wait(10)
        return real(job, progress, cancelled)
    monkeypatch.setattr(ER, "compute_event_related", gated)
    job = ER.event_related(v, _er_params(v, "Raw", [1, 2]), stimvol={1: STIM, 2: STIM},
                           runner=runner)
    assert isinstance(job, BackgroundJob) and runner.busy
    _same(_snapshot(v), snap)                        # prepare changed nothing
    assert started.wait(10)
    runner.cancel()
    proceed.set()
    loop.run_until(lambda: not runner.busy)
    assert job.outcome == "cancelled" and job.progress == (None, None)
    assert states[-1] == ("cancelled", "Event related analysis cancelled")
    _same(_snapshot(v), snap)
    assert not any(os.path.exists(p) for p in _analysis_files(v))


def test_recompute_through_the_runner_installs_what_the_script_installs(two_groups,
                                                                        headless_ui):
    """View/Modify Params & Recompute hands the runner to the corAnal driver: it returns at once,
    and the job's end installs the maps a script's call installs."""
    v = two_groups
    snap = _snapshot(v)
    CA.cor_anal(v, _coranal_params((1, 1), (NCYC, NCYC)), save=False)
    want = copy.deepcopy(view_get(v, "analysis"))
    _restore(v, snap)
    CA.cor_anal(v, _coranal_params((0, 0), (NCYC, NCYC)), save=False)  # a corAnal to recompute
    mlr.coranal_dialog = lambda group, seed: _coranal_params((1, 1), (NCYC, NCYC))
    loop, states = _Loop(), []
    runner = _runner(loop, states)
    out = R.recompute_analysis(v, runner=runner)
    assert out.analysis_type.name == "corAnal" and J.is_background_job(out.result)
    assert R.recompute_done(out) is None and runner.busy
    loop.run_until(lambda: not runner.busy)
    assert states[-1] == ("finished", "Correlation analysis done")
    got = view_get(v, "analysis")
    assert [o.name for o in as_list(got.overlays)] == ["co", "amp", "ph"]
    for a, b in zip(as_list(want.overlays), as_list(got.overlays)):
        _same(a.data, b.data, a.name)


def test_progress_handle_cancel():
    ui, got = UserInterface(), []
    p = ui.progress("Computing", cancellable=True, background=True)
    assert (p.cancellable, p.background, p.cancelled) == (True, True, False)
    p.on_cancel(lambda: got.append(1))
    p.cancel()
    p.cancel()                                        # once
    assert p.cancelled and got == [1]
    q = ui.progress("Again", cancellable=True)
    q.on_cancel(lambda: got.append(2))
    q.close()
    q.cancel()                                        # not after closing
    assert not q.cancelled and got == [1]


def test_run_task_without_a_runner_runs_now_and_says_compute_s_messages_on_error(headless_ui):
    def compute(job, progress, cancelled):
        job.messages.disp("before failing")
        raise ValueError("no")
    with pytest.raises(ValueError, match="no"):
        run_task(_task(compute))
    assert headless_ui.messages == ["before failing"]
    assert run_task(_task(lambda job, p, c: 3)) == ("installed", "the view", 3)
