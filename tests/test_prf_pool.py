"""analysis/prf/pool.py -- the records and the worker pool the pRF driver, crossval and the tools
share (the restructuring of 2026-12-15) -- and crossval.cross_validate, the fold loop of the
model-recovery simulation moved into crossval:

* pool.FitStatic's snapshot of the module switches a fit reads (pool.FIT_SWITCHES): taken when the
  record is made, kept through pickling and dataclasses.replace, set by apply_switches -- and by
  the worker processes of a FitPool, which run a custom worker function (FitPool's ``worker``,
  run's ``worker``), with a FitStatic or any picklable static data; every uppercase module-level
  scalar of the fitting modules is a listed switch or a constant named here (no switch's name
  begins with '_': the provenance record's struct fields); the record's own choices (lean,
  literal_power, double) in their switches' entries, the switches left as they were for an
  ordinary record -- and given explicitly to every fit, in this thread and in two processes, also
  where the switches say otherwise (a dropped explicit value shows); one worker refusing to fit
  after a switch changed since the snapshot (the record's own choices' switches aside); a worker
  function the processes cannot import (of the script run as __main__, a lambda) refused before
  anything is made or queued, one worker running it;
* pool.VoxelFit: what pool.fit_voxel returns of pRFFit's fit struct (nestedStartWon 1, 0 and NaN
  as the fit says); its as_nested() given as pRFFit's ``nested`` fits as the Gaussian's struct
  itself, bit for bit; crossval.fit_results of VoxelFits;
* pool.fit_task's messages: with the nested start the Gaussian's warnings before the model's call's
  messages (those the model's call gives too left out, each once), the NaN message naming the
  group; the voxels' numbers in pRFFit's 'Voxel i/N' (1-based, N the scan's voxels);
* pool.fit_voxels, the block loop: blocks in order, each block's coordinates sorted at its turn
  (the next block's left as they were until then), the callbacks in order, the results
  pool.fit_task gives task by task, in this thread and in two processes; a Cancel while a block's
  tasks are awaited, a block that cannot be read, a worker's error -- each raised at its block's
  turn, after the earlier blocks' results, the processes terminated;
* pool.pool_bytes: at least the bytes of the arrays a FitPool writes (exactly where nothing is
  pruned);
* crossval.cross_validate: the nested start's Gaussian shared, in one and two processes, the
  results of crossval's own fold.fit / evaluate / combine_folds, bit for bit; check_pool before
  each pool of more than one process (a refusal releases every fold prepared); a model fitted with
  the nested start without its Gaussian among the models refused; plans of other folds, of another
  concatenation, and series of other frames refused before anything is computed.

(The quad1d switch through the driver's worker processes: test_prf_driver.py
test_quad1d_switch_reaches_the_worker_processes.)"""

import importlib
import os
import pickle
import re
import sys
import tempfile

import numpy as np
import pytest

from mrpytools.analysis.prf import crossval as CV
from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import fit as F
from mrpytools.analysis.prf import lean as L
from mrpytools.analysis.prf import models as M
from mrpytools.analysis.prf import optim as O
from mrpytools.analysis.prf import pool as P
from mrpytools.core.jobs import Cancelled
from mrpytools.io.matfile import MatStruct

import test_prf_crossval as T

QUAD1D = "mrpytools.analysis.prf.optim.MATLAB_QUAD1D"
GIVE_UP = "mrpytools.analysis.prf.lean.GIVE_UP_AFTER"
MARGIN = "mrpytools.analysis.prf.lean.MARGIN"
LEAN = "mrpytools.analysis.prf.fit.LEAN_OBJECTIVE"
LM_SINGLE = "mrpytools.analysis.prf.fit.MATLAB_LM_SINGLE"
LITERAL = "mrpytools.analysis.prf.models.DOG_CSS_LITERAL_POWER"
DOG = "gaussian-DoG-CSS"


def _tiny_stim():
    """A stimulus operator of one small run (the pool writes its arrays for the workers)."""
    rng = np.random.default_rng(1)
    g = np.arange(-2.0, 3.0)
    x, y = np.meshgrid(g, g, indexing="ij")
    im = (rng.random((5, 5, 6)) > 0.5).astype(np.float32)
    return M.prepare_stim([MatStruct(x=x, y=y, t=np.arange(6.0).reshape(1, -1), im=im)])


def _static(**kw):
    """A FitStatic for the records' own checks (no fit)."""
    base = dict(stim=None, concat_info=None, prefit=None, params_info=None,
                fit_type_params=MatStruct(), frame_period=1.5, double=False)
    base.update(kw)
    return P.FitStatic(**base)


def _seen_in_worker(static, task):
    """(A worker function: the pool's processes import it by its module's name.) The switches
    of the static data's snapshot as this process has them, its process id, the task, and the
    static data itself where it is no FitStatic."""
    seen = {}
    for key in (static.switches if isinstance(static, P.FitStatic) else {}):
        module, _, name = key.rpartition(".")
        seen[key] = getattr(importlib.import_module(module), name)
    return {"pid": os.getpid(), "switches": seen, "task": task,
            "static": None if isinstance(static, P.FitStatic) else static}


def _indices(static, task):
    """(A worker function.) The task's voxel indices, no messages: pool.fit_task's shape."""
    return [int(i) for i in task[0]], []


def _fails_at_voxel_4(static, task):
    """(A worker function.) As :func:`_indices`, but ValueError for the task holding voxel 4."""
    if 4 in [int(i) for i in task[0]]:
        raise ValueError("the task of voxel 4 failed")
    return _indices(static, task)


# ----------------------------------------------------------------------------------------------
# FitStatic and the module switches
# ----------------------------------------------------------------------------------------------
def test_fit_static_snapshots_the_switches(monkeypatch):
    """A FitStatic holds every switch of pool.FIT_SWITCHES as it was when the record was made --
    not later changes, kept through pickling (the worker processes get it so) and replace;
    apply_switches sets them; the run's choices left None read their switches when the record
    is made (pRF_DoG_CSS's power, the lean objective, the precision: fit.fit_in_double with
    fit.MATLAB_LM_SINGLE); prefit_only reads fitTypeParams' prefitOnly."""
    monkeypatch.setattr(O, "MATLAB_QUAD1D", True)
    monkeypatch.setattr(L, "GIVE_UP_AFTER", 7)
    st = _static()
    assert len(st.switches) == len(P.FIT_SWITCHES)
    assert st.switches[QUAD1D] is True and st.switches[GIVE_UP] == 7
    monkeypatch.setattr(O, "MATLAB_QUAD1D", False)
    monkeypatch.setattr(L, "GIVE_UP_AFTER", 30)
    assert st.switches[QUAD1D] is True                      # (taken when the record was made)
    again = pickle.loads(pickle.dumps(st))
    assert again.switches == st.switches and again.replace(n=3).switches == st.switches
    assert again.replace(n=3).n == 3 and again.n == 1
    P.apply_switches(again.switches)                        # (monkeypatch restores both)
    assert O.MATLAB_QUAD1D is True and L.GIVE_UP_AFTER == 7
    # the run's choices left None: the switches now
    lm = MatStruct(algorithm="levenberg-marquardt")
    monkeypatch.setattr(M, "DOG_CSS_LITERAL_POWER", True)
    monkeypatch.setattr(F, "LEAN_OBJECTIVE", False)
    st = _static(fit_type_params=lm, double=None)
    assert st.literal_power is True and st.lean is False and st.double is True
    monkeypatch.setattr(F, "MATLAB_LM_SINGLE", True)
    assert _static(fit_type_params=lm, double=None).double is False
    assert _static(fit_type_params=lm, double=None, matlab=1).matlab is True
    assert _static(literal_power=False, lean=True).literal_power is False
    # prefitOnly
    assert not _static().prefit_only and not _static(fit_type_params=None).prefit_only
    assert _static(fit_type_params=MatStruct(prefitOnly=np.array([[1.0]]))).prefit_only
    assert not _static(fit_type_params=MatStruct(prefitOnly=np.zeros((0, 0)))).prefit_only
    with pytest.raises(ValueError, match="no nested start"):
        _static().gaussian()


#: The uppercase module-level scalars of the fitting modules that are no switch (pool.FIT_SWITCHES)
#: -- (module, name): why. A new scalar is either a switch (listed there, and classed in
#: signature.SWITCH_POLICY) or one of these.
FIT_CONSTANTS = {
    ("fit", "LIBRARY_REFUSAL"): "a message",
    ("fit", "SCAN_LENGTH_WARNING"): "how a message begins",
    ("fit", "_TINY"): "float64's smallest normal number",
    ("fit", "_U32"): "float32's unit roundoff",
    ("fit", "_RECHECK_ROWS"): "private: rows per block of the library prefit's double re-check "
                              "(memory), not a setting -- and a switch's name cannot begin with "
                              "'_': the provenance record keeps switches as MATLAB struct fields",
    ("models", "DOG_CSS_WARNING"): "a message",
    ("models", "DOG_CSS_SAVE_NOTE"): "a message",
    ("models", "GAUSSIAN_MODEL"): "a model file's name",
    ("optim", "_EPS"): "float64's eps",
    ("lean", "_EPS"): "float64's eps",
    ("hrflibrary", "CANONICAL"): "an hrfType's name",
    ("hrflibrary", "LIBRARY"): "an hrfType's name",
    ("hrflibrary", "LIBRARY_SIZE"): "the library's HRFs: the library file's",
    ("hrflibrary", "TSV_NAME"): "the library file's name",
    ("hrflibrary", "TSV_SHA256"): "the library file's checksum",
    ("hrflibrary", "_N_BASE"): "the library's samples (getcanonicalhrflibrary.m's)",
    ("hrflibrary", "_TROLD"): "the library's sampling (getcanonicalhrflibrary.m's trold)",
    ("stimulus", "COORDINATES_FIELD"): "a field's name",
    ("stimulus", "MATLAB_GRID"): "a stimulus grid's name",
    ("stimulus", "PIXEL_CENTRES"): "a stimulus grid's name",
    ("stimulus", "READ_ONLY_SAVE_MESSAGE"): "a message",
}
_FITTING_MODULES = ("fit", "models", "optim", "lean", "hrf", "hrflibrary", "stimulus")


def test_fit_switches_cover_the_fitting_modules():
    """Every uppercase module-level scalar of the modules a fit runs (fit, models, optim, lean,
    hrf, hrflibrary, stimulus: bools, numbers, texts -- public or not) is a switch listed in
    pool.FIT_SWITCHES, so that FitStatic carries it to the worker processes, or a constant named
    in :data:`FIT_CONSTANTS` with why; every listed switch and constant exists, none is both, and
    no switch's name begins with '_' (the provenance record keeps them as MATLAB struct fields,
    which cannot)."""
    listed = {(module.lstrip("."), name) for module, name in P.FIT_SWITCHES}
    for short in _FITTING_MODULES:
        mod = importlib.import_module("mrpytools.analysis.prf." + short)
        for name, value in vars(mod).items():
            if name.isupper() and isinstance(value, (bool, int, float, complex, str, bytes,
                                                     np.generic)):
                assert (short, name) in listed or (short, name) in FIT_CONSTANTS, (
                    "%s.%s (%r) is neither in pool.FIT_SWITCHES nor a constant of this test"
                    % (short, name, value))
    for module, name in P.FIT_SWITCHES:
        assert hasattr(importlib.import_module(module, "mrpytools.analysis.prf"), name)
        assert not name.startswith("_") and (module.lstrip("."), name) not in FIT_CONSTANTS
    for (short, name), why in FIT_CONSTANTS.items():
        assert why and hasattr(importlib.import_module("mrpytools.analysis.prf." + short), name)


def test_a_custom_worker_in_the_pool(monkeypatch):
    """A worker function of one's own runs through the pool (FitPool's ``worker``, or run's):
    in two processes -- not this one -- with the FitStatic's switches set there as the record
    holds them (optim.MATLAB_QUAD1D True, lean.GIVE_UP_AFTER 7, although this process has
    changed back since: what the processes import is not what reaches them), the tasks' results
    in order; with one worker in this thread; any picklable static data (not a FitStatic) reaches
    the worker as it is."""
    monkeypatch.setattr(O, "MATLAB_QUAD1D", True)
    monkeypatch.setattr(L, "GIVE_UP_AFTER", 7)
    st = _static(stim=_tiny_stim())
    monkeypatch.setattr(O, "MATLAB_QUAD1D", False)
    monkeypatch.setattr(L, "GIVE_UP_AFTER", 30)
    with P.FitPool(st, 2, 4, worker=_seen_in_worker) as pool:
        assert pool.executor is not None
        got = pool.run([1, 2, 3, 4], cancelled=lambda: False)
        more = pool.run(["a", "b"], cancelled=lambda: False, worker=_seen_in_worker)
    assert [g["task"] for g in got + more] == [1, 2, 3, 4, "a", "b"]
    assert os.getpid() not in {g["pid"] for g in got + more}
    for g in got + more:
        assert g["switches"] == st.switches and g["switches"][QUAD1D] is True
        assert g["switches"][GIVE_UP] == 7
    assert O.MATLAB_QUAD1D is False                          # (this process' own: untouched)
    with P.FitPool({"mine": 1}, 1, worker=_seen_in_worker) as local:
        out = local.run([5], cancelled=lambda: False)
    assert out[0]["pid"] == os.getpid() and out[0]["static"] == {"mine": 1}
    out = P.fit_pool({"mine": 2}, [6, 7], 2, cancelled=lambda: False, worker=_seen_in_worker)
    assert [o["static"] for o in out] == [{"mine": 2}] * 2 and out[1]["task"] == 7
    assert os.getpid() not in {o["pid"] for o in out}


def test_fit_static_puts_its_choices_in_the_snapshot(monkeypatch):
    """The record's own choices -- lean, literal_power, double -- go into their switches' entries
    of its snapshot (pool.RESOLVED_SWITCHES), so that it says what the fits use (the provenance
    record is made from it): an explicit value that differs from the switch too; fit.
    MATLAB_LM_SINGLE as ``not double`` only where it decides the precision (levenberg-marquardt
    without matlab), elsewhere as the switch was; every other switch as it was. The choices left
    None (an ordinary record) leave the snapshot as the switches are. replace() puts the copy's
    own choices in (the original's snapshot untouched); pickling keeps them."""
    lm, nm = MatStruct(algorithm="levenberg-marquardt"), MatStruct(algorithm="nelder-mead")
    for ftp, matlab in ((lm, False), (lm, True), (nm, False), (MatStruct(), False)):
        st = _static(fit_type_params=ftp, double=None, matlab=matlab)
        assert st.switches == P.switch_snapshot()
    monkeypatch.setattr(F, "MATLAB_LM_SINGLE", True)
    monkeypatch.setattr(F, "LEAN_OBJECTIVE", True)
    monkeypatch.setattr(M, "DOG_CSS_LITERAL_POWER", False)
    st = _static(fit_type_params=lm, double=True, lean=False, literal_power=True)
    assert (st.switches[LM_SINGLE], st.switches[LEAN], st.switches[LITERAL]) == (False, False, True)
    now = P.switch_snapshot()
    assert set(P.RESOLVED_SWITCHES) == {LEAN, LM_SINGLE, LITERAL}
    assert {k: v for k, v in st.switches.items() if k not in P.RESOLVED_SWITCHES} == \
        {k: v for k, v in now.items() if k not in P.RESOLVED_SWITCHES}
    assert _static(fit_type_params=lm, double=None).switches[LM_SINGLE] is True
    monkeypatch.setattr(F, "MATLAB_LM_SINGLE", False)
    assert _static(fit_type_params=lm, double=False).switches[LM_SINGLE] is True
    # where the switch decides nothing it says what it said, whatever ``double``
    for ftp, matlab in ((nm, False), (lm, True), (MatStruct(), False), (None, False)):
        for double in (True, False):
            st = _static(fit_type_params=ftp, double=double, matlab=matlab)
            assert st.switches[LM_SINGLE] is False and st.double is double
    monkeypatch.setattr(F, "MATLAB_LM_SINGLE", True)
    assert _static(fit_type_params=nm, double=False).switches[LM_SINGLE] is True
    # replace(): the copy's own choices
    st = _static(fit_type_params=lm, double=True, lean=True)
    cp = st.replace(double=False, lean=False)
    assert (cp.switches[LM_SINGLE], cp.switches[LEAN]) == (True, False)
    assert (st.switches[LM_SINGLE], st.switches[LEAN]) == (False, True)
    assert pickle.loads(pickle.dumps(cp)).switches == cp.switches


def _dog_lm():
    """pRF_DoG_CSS with a difference-of-gammas HRF fitted with levenberg-marquardt on the
    crossval experiment's concatenation: (the double stimulus operator, the first call -- double,
    the signed power --, fitTypeParams, two voxels' series), where each of the three choices --
    the precision, pRF_DoG_CSS's power, the lean objective -- changes the fits."""
    stim, ci, _labels = T.experiment()
    ftp = T.ftp(rfType=DOG, diffOfGamma=1.0, algorithm=T.LM)
    op = M.prepare_stim(stim, double=True)
    first = P.first_call(op, ci, ftp, frame_period=T.TR, junk_frames=0.0, double=True,
                         literal_power=False, disp=T.quiet, warn=T.quiet)
    plan = T.plan_for(DOG, alg=T.LM, diffOfGamma=1.0)
    ys = np.stack([T.voxel(plan, T.TRUTH[DOG], noise=0.3, seed=1),
                   T.voxel(plan, [-3.0, 2.0, 2.0, 4.0, 1.0, -0.1, 0.5], noise=0.3, seed=3)])
    return op, first, ftp, ys


def _same_fit(a, b, where=""):
    """Two VoxelFits equal, bit for bit."""
    assert (a is None) == (b is None), where
    for u, w in zip(a or (), b or ()):
        assert (u is None) == (w is None), where
        if u is not None:
            np.testing.assert_array_equal(u, w, err_msg=where)


def test_explicit_choices_reach_every_fit(monkeypatch):
    """A FitStatic's own choices -- double, lean, literal_power -- reach every fit as values,
    also where the module switches say the opposite (fit.MATLAB_LM_SINGLE, fit.LEAN_OBJECTIVE,
    models.DOG_CSS_LITERAL_POWER) -- with one worker (this process' switches) and with two
    worker processes (the snapshot's, which holds the record's choices): the fits pRFFit makes
    given the three values, bit for bit. Each choice changes these fits (else a dropped one would
    not show): a dropped explicit value, or a record that ignores one, fails here."""
    op, first, ftp, ys = _dog_lm()
    monkeypatch.setattr(F, "MATLAB_LM_SINGLE", True)
    monkeypatch.setattr(F, "LEAN_OBJECTIVE", True)
    monkeypatch.setattr(M, "DOG_CSS_LITERAL_POWER", True)
    static = P.FitStatic(stim=op, concat_info=first.concatInfo, prefit=first.prefit,
                         params_info=first.paramsInfo, fit_type_params=ftp, frame_period=T.TR,
                         n=len(ys), double=True, lean=False, literal_power=False)
    assert (static.double, static.lean, static.literal_power) == (True, False, False)
    assert (static.switches[LM_SINGLE], static.switches[LEAN], static.switches[LITERAL]) == \
        (False, False, False)

    def direct(y, **choices):
        fit = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=first.concatInfo,
                       prefit=first.prefit, fitTypeParams=ftp,
                       tSeries=np.asarray(y, dtype=float).reshape(-1, 1), framePeriod=T.TR,
                       junkFrames=0.0, paramsInfo=first.paramsInfo, disp=T.quiet, warn=T.quiet,
                       **choices)
        return P.VoxelFit.of(fit)

    chosen = dict(double=True, lean=False, literal_power=False)
    want = [direct(y, **chosen) for y in ys]
    for name, other in (("double", False), ("lean", True), ("literal_power", True)):
        alt = direct(ys[0], **dict(chosen, **{name: other}))
        assert not np.array_equal(alt.params, want[0].params, equal_nan=True), name
    ones = np.ones(1)
    tasks = [(np.array([k]), ones, ones, ones, ys[k:k + 1]) for k in range(len(ys))]
    for n_workers in (1, 2):
        with P.FitPool(static, n_workers, len(tasks)) as pool:
            assert (pool.executor is not None) == (n_workers > 1)
            done = pool.run(tasks, cancelled=lambda: False)
        for k, ((got, _msgs), w) in enumerate(zip(done, want)):
            _same_fit(got[0], w, "voxel %i, %i worker(s)" % (k, n_workers))


def test_one_worker_refuses_a_switch_changed_since_the_snapshot(monkeypatch):
    """One worker fits in this process, with its module switches as they are, worker processes
    with the snapshot's: a switch set after the record was made would make 1 and N workers
    differ, so one worker refuses to fit (RuntimeError naming each switch, then and now) --
    before any task runs; set back, it fits. The switches behind the record's own choices
    (lean, literal_power, double: pool.RESOLVED_SWITCHES) are read by no fit (every fit gets the
    record's values): changed, nothing is refused. Static data that is no FitStatic has no
    snapshot."""
    monkeypatch.setattr(O, "MATLAB_QUAD1D", False)
    st = _static(stim=_tiny_stim())
    margin = st.switches[MARGIN]
    monkeypatch.setattr(O, "MATLAB_QUAD1D", True)
    monkeypatch.setattr(L, "MARGIN", margin / 2)
    assert P.changed_switches(st) == [("optim.MATLAB_QUAD1D", False, True),
                                      ("lean.MARGIN", margin, margin / 2)]
    ran = []
    with P.FitPool(st, 1, worker=_seen_in_worker) as pool:
        with pytest.raises(RuntimeError, match=re.escape(
                "switches optim.MATLAB_QUAD1D (False then, True now), lean.MARGIN (%r then, %r "
                "now) changed" % (margin, margin / 2))):
            pool.run([1, 2], cancelled=lambda: False, on_done=lambda k, r: ran.append(k))
    assert ran == []
    monkeypatch.setattr(L, "MARGIN", margin)
    with P.FitPool(st, 1, worker=_seen_in_worker) as pool:
        with pytest.raises(RuntimeError, match=r"switch optim\.MATLAB_QUAD1D \(False then, True "
                                               r"now\) changed .* set it back"):
            pool.run([1], cancelled=lambda: False)
    monkeypatch.setattr(O, "MATLAB_QUAD1D", False)
    monkeypatch.setattr(F, "LEAN_OBJECTIVE", not st.lean)
    monkeypatch.setattr(M, "DOG_CSS_LITERAL_POWER", not st.literal_power)
    monkeypatch.setattr(F, "MATLAB_LM_SINGLE", not F.MATLAB_LM_SINGLE)
    assert P.changed_switches(st) == []
    with P.FitPool(st, 1, worker=_seen_in_worker) as pool:
        got = pool.run([1, 2], cancelled=lambda: False)
    assert [g["task"] for g in got] == [1, 2] and got[0]["pid"] == os.getpid()
    monkeypatch.setattr(O, "MATLAB_QUAD1D", True)
    assert P.changed_switches({"mine": 1}) == []
    assert P.fit_pool({"mine": 1}, [3], 1, cancelled=lambda: False,
                      worker=_seen_in_worker)[0]["task"] == 3


def test_a_worker_the_processes_cannot_import_is_refused(monkeypatch):
    """The worker processes import a worker function by its module's name and qualified name: one
    defined in the script run as __main__ (which they never run) or a lambda would kill them
    (the broken pool's 'killed, or out of memory?'), so it is refused at once -- ValueError
    saying to put it in a module of its own, before any folder is made or process started; per
    call (run / submit) before anything is queued, the pool going on. One worker runs it in
    this process."""
    made = []
    real = P._spawn_executor
    monkeypatch.setattr(P, "_spawn_executor", lambda *a, **k: made.append(a) or real(*a, **k))

    def in_main(static, task):
        return ("main", task)
    in_main.__module__ = "__main__"
    in_main.__qualname__ = in_main.__name__ = "_mrpytools_pool_test_worker"
    monkeypatch.setattr(sys.modules["__main__"], in_main.__name__, in_main, raising=False)
    st = _static(stim=_tiny_stim())
    folders = set(os.listdir(tempfile.gettempdir()))
    with pytest.raises(ValueError, match=r"_mrpytools_pool_test_worker is defined in the script "
                                         r"run as __main__.*module of its own"):
        P.FitPool(st, 2, 4, worker=in_main)
    with pytest.raises(ValueError, match="cannot be sent to them by reference"):
        P.fit_pool(st, [1, 2], 2, cancelled=lambda: False, worker=lambda s, t: t)
    assert made == [] and set(os.listdir(tempfile.gettempdir())) == folders
    assert P.fit_pool(st, [1, 2], 1, cancelled=lambda: False, worker=in_main) == [
        ("main", 1), ("main", 2)]
    with P.FitPool(st, 2, 2, worker=_seen_in_worker) as pool:
        with pytest.raises(ValueError, match="__main__"):
            pool.submit([1, 2], worker=in_main)
        assert pool._open == []
        got = pool.run([3, 4], cancelled=lambda: False)
    assert [g["task"] for g in got] == [3, 4] and os.getpid() not in {g["pid"] for g in got}


# ----------------------------------------------------------------------------------------------
# VoxelFit, fit_voxel, fit_results
# ----------------------------------------------------------------------------------------------
def test_voxel_fit_of_a_fit_struct():
    """VoxelFit.of takes pRFFit's fields as the driver always did (floats; params and r 1-D),
    the library's hrfIndex and the nested start's nestedStartWon where the fit has them (None
    otherwise; nestedStartWon 1, 0 or NaN as the fit says); crossval.fit_results turns VoxelFits
    into evaluate's arguments."""
    fit = MatStruct(r2=0.5, polarAngle=np.array([[0.25]]), eccentricity=np.array([[2.0]]),
                    std=np.array([[1.5]]), params=np.array([[1.0, 2.0, 3.0]]),
                    r=np.array([[0.7, 0.8]]))
    one = P.VoxelFit.of(fit)
    assert (one.r2, one.polar_angle, one.eccentricity, one.std) == (0.5, 0.25, 2.0, 1.5)
    assert all(type(v) is float for v in one[:4]) and one[6:] == (None, None)
    assert one.params.shape == (3,) and one.r.tolist() == [0.7, 0.8]
    assert one.as_nested()["hrfIndex"] is None and one.as_nested()["r2"] == 0.5
    assert one.as_nested()["params"] is one.params
    lib_fit = fit.copy(deep=False)
    lib_fit.hrfIndex = 4.0
    lib_fit.nestedStartWon = np.array([[1.0]])
    lib = P.VoxelFit.of(lib_fit)
    assert lib.hrf_index == 4.0 and lib.nested_start_won == 1.0
    for won in (0.0, float("nan")):                 # (the usual start's end; no nested point)
        other = lib_fit.copy(deep=False)
        other.nestedStartWon = np.array([[won]])
        got = P.VoxelFit.of(other).nested_start_won
        assert type(got) is float and (got == won or (got != got and won != won))
    got = CV.fit_results([([one, None], []), ([lib], [("warn", "w")])])
    assert got[1] is None and got[0][1] is None and got[0][2] == 0.5 and len(got[0]) == 3
    assert got[2][1] == 4.0 and got[2][3] == 1.0 and len(got[2]) == 4
    np.testing.assert_array_equal(got[2][0], [1.0, 2.0, 3.0])


def test_fit_voxel_and_the_nested_start():
    """pool.fit_voxel is pRFFit's per-voxel call with the static data (a fold's: the same numbers
    as pRFFit called directly), and a VoxelFit given as ``nested`` -- the Gaussian's fit --
    fits as the Gaussian's fit struct itself, bit for bit (nestedStartWon reported)."""
    stim, ci, labels = T.experiment()
    common = dict(labels=labels, frame_period=T.TR, folds=[[1, 2, 5, 6], [3, 4, 7, 8]])
    css = CV.prepare_cv(stim, ci, T.ftp(rfType="gaussian-css", nestedStart="on"), **common)
    y = T.voxel(css, [2.0, -3.0, 1.5, 0.6], noise=0.4, seed=5)
    fold = css.folds[0].prepare()
    try:
        gfold = fold.gaussian
        ts = gfold.train_series(y)
        gstatic = gfold.static(1)
        gv = P.fit_voxel(gstatic, ts)
        gfit = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=gstatic.stim,
                        concatInfo=gstatic.concat_info, prefit=gstatic.prefit,
                        fitTypeParams=gstatic.fit_type_params,
                        tSeries=np.asarray(ts, dtype=float).reshape(-1, 1),
                        framePeriod=gstatic.frame_period, junkFrames=0.0,
                        paramsInfo=gstatic.params_info, matlab=False, model=gstatic.model,
                        literal_power=gstatic.literal_power, double=gstatic.double,
                        lean=gstatic.lean, disp=T.quiet, warn=T.quiet)
        want = P.VoxelFit.of(gfit)
        for a, b in zip(gv, want):
            np.testing.assert_array_equal(a, b)
        static = fold.static(1).replace(nested=None)
        a = P.fit_voxel(static, ts, nested=gv)
        b = P.fit_voxel(static, ts, nested=gfit)
        assert a.nested_start_won is not None and a.hrf_index is None
        for u, w in zip(a, b):
            np.testing.assert_array_equal(u, w)
        got = fold.fit(y, nested=gfold.fit(y))
        np.testing.assert_array_equal(got["params"], a.params)
        assert got["r2"] == a.r2 and got["nestedStartWon"] == a.nested_start_won
    finally:
        fold.release()


# ----------------------------------------------------------------------------------------------
# fit_task's messages
# ----------------------------------------------------------------------------------------------
def test_fit_task_messages_with_the_nested_start(monkeypatch):
    """pool.fit_task's messages, voxel by voxel: with the nested start the circular Gaussian's
    warnings come first -- each once, and only those the model's own call for the voxel does not
    give too (percentTSeries', the scan-length one: the voxel's warnings as without the nested
    start) --, then the model's call's messages in their order (disp and warn as it gives them),
    its NaN message naming the static data's group; a task that brings the voxels' Gaussian fits
    along has no Gaussian call, nor its warnings. (pool.fit_voxel stood in for: what fit_task
    makes of its messages.)"""
    calls = []

    def fake_fit_voxel(static, series, x, y, z, *, index=None, nested=None, disp=None,
                       warn=None, optim_info=None):
        k = int(index)
        if nested is None:                          # (the Gaussian's call: no nested start)
            assert static.nested is None and static.model == M.GAUSSIAN_MODEL
            calls.append(("gaussian", k))
            for m in ("gaussian %i only" % k, "shared %i" % k, "gaussian %i only" % k):
                warn(m)
            return P.VoxelFit(0.5, 0.0, 1.0, 1.0, np.array([1.0, 2.0, 1.5]), np.array([0.7]))
        calls.append(("model", k))
        assert static.nested is not None and nested.params.tolist() == [1.0, 2.0, 1.5]
        disp("model %i disp" % k)
        warn("shared %i" % k)
        disp("(pRFFit) Nan found in tSeries for voxel [1 1 1] in scan :1. Abandoning fit")
        warn("model %i warn" % k)
        return None
    monkeypatch.setattr(P, "fit_voxel", fake_fit_voxel)
    nested = P.NestedGaussian(MatStruct(), None, None, None, M.GAUSSIAN_MODEL)
    st = _static(nested=nested, model="pRF_css", group_name="Concatenation")
    ones = np.ones(2)
    task = (np.array([3, 7]), ones, ones, ones, np.zeros((2, 5)))
    res, msgs = P.fit_task(st, task)
    assert res == [None, None]
    assert calls == [("gaussian", 3), ("model", 3), ("gaussian", 7), ("model", 7)]
    nan = "(pRFFit) Nan found in tSeries for voxel [1 1 1] in scan Concatenation:1. Abandoning fit"
    assert msgs == [("warn", "gaussian 3 only"), ("disp", "model 3 disp"), ("warn", "shared 3"),
                    ("disp", nan), ("warn", "model 3 warn"),
                    ("warn", "gaussian 7 only"), ("disp", "model 7 disp"), ("warn", "shared 7"),
                    ("disp", nan), ("warn", "model 7 warn")]
    calls.clear()
    given = [P.VoxelFit(0.5, 0.0, 1.0, 1.0, np.array([1.0, 2.0, 1.5]), np.array([0.7]))] * 2
    _res, msgs = P.fit_task(st, task + (given,))
    assert calls == [("model", 3), ("model", 7)]
    assert [m for kind, m in msgs if kind == "warn"] == ["shared 3", "model 3 warn", "shared 7",
                                                         "model 7 warn"]


def test_fit_task_numbers_the_voxels_among_the_scans():
    """pRFFit's 'Voxel i/N' (verbose) numbers a task's voxels by their place among the scan's
    voxels, 1-based (a task's indices are 0-based), N the static data's voxels, i padded to N's
    width."""
    plan = T.plan_for("gaussian", prefitOnly=1, verbose=1)
    fold = plan.folds[0].prepare()
    try:
        static = fold.static(12)
        series = np.stack([fold.train_series(T.voxel(plan, [1.0, -2.0, 1.5], seed=k))
                           for k in (1, 2)])
        ones = np.ones(2)
        _res, msgs = P.fit_task(static, (np.array([0, 10]), ones, ones, ones, series))
        heads = [m.split(":")[0] for kind, m in msgs if kind == "disp" and m.startswith("Voxel")]
        assert heads == ["Voxel  1/12 (prefit only)", "Voxel 11/12 (prefit only)"]
        one = P.fit_voxel(static, series[0], index=4, disp=heads.append)
        assert one is not None and heads[-1].startswith("Voxel  5/12 (prefit only): ")
    finally:
        fold.release()


# ----------------------------------------------------------------------------------------------
# fit_voxels: the block loop
# ----------------------------------------------------------------------------------------------
def _same_task(a, b):
    """Two results of pool.fit_task (the voxels' VoxelFits, the messages) equal, bit for bit."""
    assert a[1] == b[1] and len(a[0]) == len(b[0])
    for u, w in zip(a[0], b[0]):
        assert (u is None) == (w is None)
        for x, y in zip(u or (), w or ()):
            assert (x is None) == (y is None)
            if x is not None:
                np.testing.assert_array_equal(x, y)


def test_fit_voxels_blocks_and_callbacks():
    """pool.fit_voxels in blocks of 3 (two voxels a task, loadROITSeries' order): the blocks'
    turns in order, each block's coordinates sorted at its turn -- the next block's, read ahead
    meanwhile, still in their old order --, the callbacks in order (turn, results), every task's
    results those of pool.fit_task, the voxels counted as their fits end; in this thread and in
    two processes the same."""
    plan = T.plan_for("gaussian", prefitOnly=1)
    fold = plan.folds[0].prepare()
    try:
        xs = np.array([3.0, 1.0, 2.0, 2.0, 1.0, 3.0, 1.0])
        ys = np.array([1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 3.0])
        zs = np.ones(7)
        series = {(x, y): fold.train_series(T.voxel(plan, [x - 2.0, y - 2.0, 1.5], seed=int(x)))
                  for x, y in zip(xs, ys)}
        static = fold.static(7)

        def read(bx, by, bz):
            return np.stack([series[(x, y)] for x, y in zip(bx, by)])

        runs = []
        for n_workers in (1, 2):
            x, y, z = xs.copy(), ys.copy(), zs.copy()
            events, counts, results = [], [], {}

            def on_turn(blk, x=x, y=y, events=events):
                events.append(("turn", blk.start, blk.end))
                assert np.array_equal(x[blk.start:blk.end], blk.x)
                if blk.end < 7:                      # (not read ahead yet: its old order)
                    assert np.array_equal(x[blk.end:], xs[blk.end:])

            def on_results(blk, res, events=events, results=results):
                events.append(("results", blk.start))
                for task, one in zip(blk.tasks, res):
                    results[int(task[0][0])] = (task, one)

            with P.FitPool(static, n_workers, 2) as pool:
                assert (pool.executor is not None) == (n_workers > 1)
                P.fit_voxels(pool, x, y, z, read, cancelled=lambda: False, block_size=3,
                             chunk=2, order=D.loadroitseries_order, on_fitted=counts.append,
                             on_turn=on_turn, on_results=on_results)
            assert events == [("turn", 0, 3), ("results", 0), ("turn", 3, 6), ("results", 3),
                              ("turn", 6, 7), ("results", 6)]
            assert counts[-1] == 7 and counts == sorted(counts)
            for k in range(3):
                sl = slice(3 * k, min(3 * k + 3, 7))
                order = D.loadroitseries_order(xs[sl], ys[sl], zs[sl])
                assert np.array_equal(x[sl], xs[sl][order]) and np.array_equal(y[sl],
                                                                               ys[sl][order])
            for _first, (task, one) in sorted(results.items()):
                _same_task(one, P.fit_task(static, task))
            runs.append(results)
        assert runs[0].keys() == runs[1].keys()
        for k in runs[0]:
            _same_task(runs[0][k][1], runs[1][k][1])
    finally:
        fold.release()


def test_fit_voxels_cancel_and_errors():
    """pool.fit_voxels' ends other than the last block's results (seven voxels in blocks of 3,
    two a task): a Cancel at block 2's turn -- raised while its tasks are awaited (in this
    thread, and in two processes, which are then terminated) --, a block whose time series
    cannot be read, a worker's error in block 2's first task -- each raised at its block's
    turn, after block 1's results were taken in and nothing of block 2's."""
    xs = np.arange(1.0, 8.0)

    def run(pool, read=None, cancel_at=None):
        flag, results = [], []

        def on_turn(blk):
            if blk.start == cancel_at:
                flag.append(True)
        try:
            P.fit_voxels(pool, xs.copy(), np.ones(7), np.ones(7),
                         read or (lambda bx, by, bz: np.zeros((bx.size, 3))),
                         cancelled=lambda: bool(flag), block_size=3, chunk=2, on_turn=on_turn,
                         on_results=lambda blk, res: results.append((blk.start, res)))
        finally:
            assert [r[0] for r in results] == [0]
            assert results[0][1] == [([0, 1], []), ([2], [])]
    for n_workers in (1, 2):
        pool = P.FitPool({"static": 1}, n_workers, 2, worker=_indices)
        with pytest.raises(Cancelled):
            with pool:
                run(pool, cancel_at=3)
        assert pool.executor is None and pool.folder is None

    def unreadable(bx, by, bz):
        if 4.0 in bx:
            raise OSError("block 2 cannot be read")
        return np.zeros((bx.size, 3))
    with P.FitPool({"static": 1}, 1, worker=_indices) as pool:
        with pytest.raises(OSError, match="block 2 cannot be read"):
            run(pool, read=unreadable)
    for n_workers in (1, 2):
        pool = P.FitPool({"static": 1}, n_workers, 2, worker=_fails_at_voxel_4)
        with pytest.raises(ValueError, match="the task of voxel 4 failed"):
            with pool:
                run(pool)
        if n_workers > 1:
            assert pool.executor is None             # (terminated by collect)


def test_pool_bytes_bounds_what_the_pool_writes():
    """pool.pool_bytes is at least the bytes of the arrays a FitPool writes to its folder (the
    static data's .npy files: each run's frames, x, y and t, a double operator's double frames,
    for the lean objective the pixels kept and the pruned frames, the prefits) -- exactly them
    where nothing is pruned (lean off, a prefit-only run) --, for a double and a single
    operator, with and without the lean objective, prefit-only, and with the nested start's
    Gaussian prefit. (The folder is written when the pool is made; no process starts before a
    task is queued.)"""
    def written(folder):
        return sum(np.load(os.path.join(folder, f), mmap_mode="r").nbytes
                   for f in os.listdir(folder) if f.endswith(".npy"))
    for plan, changes, exact in ((T.plan_for("gaussian", alg=T.LM), {}, False),
                                 (T.plan_for("gaussian", alg=T.NM), {}, False),
                                 (T.plan_for("gaussian", alg=T.NM), {"lean": False}, True),
                                 (T.plan_for("gaussian", alg=T.NM, prefitOnly=1), {}, True),
                                 (T.plan_for("gaussian-css", alg=T.LM, nestedStart="on"), {},
                                  False)):
        fold = plan.folds[0].prepare()
        try:
            static = fold.static(4).replace(**changes)
            with P.FitPool(static, 2, 2) as pool:
                got = written(pool.folder)
                files = os.listdir(pool.folder)
            bound = P.pool_bytes(static)
            assert got <= bound and (got == bound) == exact, (changes, got, bound)
            assert ("nestedPrefitModelResponse.npy" in files) == (static.nested is not None)
        finally:
            fold.release()


# ----------------------------------------------------------------------------------------------
# crossval.cross_validate
# ----------------------------------------------------------------------------------------------
def _same(a, b, where=""):
    """Two combine_folds results (nested dicts, lists, arrays) equal, bit for bit."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), where
        for k in a:
            _same(a[k], b[k], "%s.%s" % (where, k))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (u, w) in enumerate(zip(a, b)):
            _same(u, w, "%s[%i]" % (where, i))
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        np.testing.assert_array_equal(a, b, err_msg=where)
    elif isinstance(a, float) and a != a:
        assert isinstance(b, float) and b != b, where
    else:
        assert a == b, where


def test_cross_validate_is_the_fold_loop():
    """crossval.cross_validate (the simulation's fold loop) with gaussian-css fitted with the
    nested start, its Gaussian shared and fitted once per fold: in one and in two processes the
    same results as crossval's own per-fold loop -- fold.fit of the Gaussian, fold.fit of CSS from
    it (nested=), evaluate, combine_folds --, bit for bit, every fold's nestedStartWon; the
    timings and the callbacks per (model, fold); a model fitted with the nested start whose
    Gaussian is not among the models refused before anything is fitted."""
    stim, ci, labels = T.experiment()
    common = dict(labels=labels, frame_period=T.TR, folds=[[1, 2, 5, 6], [3, 4, 7, 8]])
    g = CV.prepare_cv(stim, ci, T.ftp(rfType="gaussian"), model=M.GAUSSIAN_MODEL, **common)
    css = CV.prepare_cv(stim, ci, T.ftp(rfType="gaussian-css", nestedStart="on"), gaussian=g,
                        **common)
    assert css.nested and css.gaussian is g
    ys = np.stack([T.voxel(css, [2.0, -3.0, 1.5, 0.6], noise=0.4, seed=5),
                   T.voxel(css, [-1.0, 2.0, 2.0, 0.8], noise=0.5, seed=6)])
    plans = {"gaussian-css": css, "gaussian": g}
    with pytest.raises(ValueError, match="share one Gaussian plan"):
        CV.cross_validate({"gaussian-css": css}, ["gaussian-css"], ys)
    # crossval's own loop, fold by fold
    want = {m: [[], []] for m in plans}
    won = [{}, {}]
    for gf, cf in zip(g.folds, css.folds):
        cf.prepare()
        for k, y in enumerate(ys):
            gfit = gf.fit(y)
            cfit = cf.fit(y, nested=gfit)
            want["gaussian"][k].append(gf.evaluate(y, gfit["params"], gfit["hrfIndex"],
                                                   gfit["r2"]))
            want["gaussian-css"][k].append(cf.evaluate(y, cfit["params"], cfit["hrfIndex"],
                                                       cfit["r2"], cfit["nestedStartWon"]))
            won[k][cf.index] = cfit["nestedStartWon"]
        cf.release()
    want = {m: [CV.combine_folds(r) for r in per] for m, per in want.items()}
    for workers in (1, 2):
        seen, warned, pools = [], [], []
        results, timings, got_won = CV.cross_validate(
            plans, ["gaussian-css", "gaussian"], ys, workers=workers, warn=warned.append,
            on_fold=seen.append, group_name="test",
            check_pool=lambda static, n: pools.append((static, n)))
        _same(results, want, "workers=%i" % workers)
        assert got_won == {"gaussian-css": won}
        assert [(t["model"], t["fold"]) for t in timings] == [
            ("gaussian", 1), ("gaussian-css", 1), ("gaussian", 2), ("gaussian-css", 2)]
        assert seen == timings and [t["workers"] for t in timings] == [workers] * 4
        assert [t["nested"] for t in timings] == [False, True] * 2
        assert all(not f.prepared for f in css.folds + g.folds)
        # check_pool: before each pool of more than one process, given its static data
        assert len(pools) == (4 if workers > 1 else 0)
        assert all(isinstance(s, P.FitStatic) and s.n == 2 and n == 2 for s, n in pools)
        assert [s.nested is None for s, _n in pools] == [True] * len(pools)
    # a check_pool that refuses (the simulation's: SystemExit) ends the call before any process
    # starts -- the folds it prepared released
    def refuse(static, n_processes):
        raise SystemExit("no room for the pool")
    with pytest.raises(SystemExit, match="no room"):
        CV.cross_validate(plans, ["gaussian-css", "gaussian"], ys, workers=2, check_pool=refuse)
    assert all(not f.prepared for f in css.folds + g.folds)


def test_cross_validate_refuses_plans_of_other_folds(monkeypatch):
    """crossval.cross_validate's plans must share one fold plan -- with the nested start each
    model's fold i is fitted from the Gaussian's fold i: a model of 4 folds next to a Gaussian of
    2 fitted folds 1-2 and failed in combine_folds, one of 2 next to a Gaussian of 4 raised an
    IndexError, both after the work --, also without the nested start (the models are compared
    fold by fold), and be of one concatenation; the series must have its frames. Each refused
    (ValueError naming the models' folds, runs or frames) before any fold's first call."""
    stim, ci, labels = T.experiment()
    two, four = [[1, 2, 5, 6], [3, 4, 7, 8]], [[1, 5], [2, 6], [3, 7], [4, 8]]
    common = dict(labels=labels, frame_period=T.TR)

    def gaussian(folds):
        return CV.prepare_cv(stim, ci, T.ftp(rfType="gaussian"), folds, model=M.GAUSSIAN_MODEL,
                             **common)

    def css(folds, g=None, **kw):
        return CV.prepare_cv(stim, ci, T.ftp(rfType="gaussian-css", **kw), folds, gaussian=g,
                             **common)
    g2, g4 = gaussian(two), gaussian(four)
    nested2, nested4 = css(two, g2, nestedStart="on"), css(four, g4, nestedStart="on")
    ys = np.stack([T.voxel(nested2, [2.0, -3.0, 1.5, 0.6], noise=0.4, seed=5)])
    calls = []
    monkeypatch.setattr(CV, "first_call", lambda *a, **k: calls.append(a))
    for plans, words in (
            ({"g": g2, "css": nested2, "other": css(four)},
             "the folds of model 'g' hold out [[1, 2, 5, 6], [3, 4, 7, 8]], of model 'other' "
             "[[1, 5], [2, 6], [3, 7], [4, 8]]"),
            ({"g": g4, "css": nested4, "other": css(two)},
             "of model 'other' [[1, 2, 5, 6], [3, 4, 7, 8]]"),
            ({"g": g2, "other": css(four)}, "the plans must share their folds")):
        with pytest.raises(ValueError, match=re.escape(words)):
            CV.cross_validate(plans, list(plans), ys)
    junk = T.concat_info(stim, junk=[0, 0, 0, 0, 0, 0, 0, 2])
    shorter = CV.prepare_cv(stim, junk, T.ftp(rfType="gaussian"), two, model=M.GAUSSIAN_MODEL,
                            **common)
    with pytest.raises(ValueError, match="of one concatenation"):
        CV.cross_validate({"g": g2, "short": shorter}, ["g", "short"], ys)
    for bad in (ys[:, :-1], ys[0]):
        with pytest.raises(ValueError, match="series must hold one row per voxel of the "
                                             "concatenation's %i frames" % g2.n_frames):
            CV.cross_validate({"g": g2}, ["g"], bad)
    assert calls == [] and not any(f.prepared for p in (g2, g4, nested2, nested4)
                                   for f in p.folds)
