"""align/runner.py: the mrAlign window's Qt-free side -- the alignment stepped in a worker thread
with its events handed to the window's thread (here: the test's), MATLAB's questions asked there,
Stop Computing (also before the iterations start: no iteration then, also with a real worker),
one run at a time, a failure, a worker that cannot start, a wait bar that cannot close, the
question / end / error waiting while the window cannot handle them (a modal dialog), abandoning
a run when the window closes (the state put back; the alignment kept when the run was in its
last phase or had finished); the menu dispatch over the modules' MENU_COMMANDS, the items'
enabling while a run computes, and the window's place in MATLAB's characters (what File > Quit
saves)."""

import queue
import threading
import time

import numpy as np
import pytest

from mrpytools.align import checkfig, compute as C, fileops, manual, numerics as nm
from mrpytools.align import runner as R
from mrpytools.align import session_export, talairach
from mrpytools.align.state import MENU_BAR, MENU_TAGS, new_state

# (the commands' mlr.warn messages: asserted through headless_ui.warnings)
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


# ----------------------------------------------------------------------------------------------
# a synthetic pair with a known rigid transform (as tests/test_align_compute.py makes them)
# ----------------------------------------------------------------------------------------------
def _blur(v, n):
    k = np.array([1, 4, 6, 4, 1]) / 16.0
    for _ in range(n):
        v = nm.conv_xyz_sep(v, k, k, k, "repeat", "same")
    return v


def _brain(shape, seed=0):
    rng = np.random.default_rng(seed)
    pattern = _blur(rng.random(shape), 3)
    X, Y, Z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    head = (X ** 2 + Y ** 2 / 1.1 + Z ** 2 / 0.9) < 0.8
    v = np.where(head, np.where(pattern > np.median(pattern[head]), 140.0, 100.0), 15.0)
    return np.abs(_blur(v, 1) + 4.0 * rng.normal(size=shape))


def _rigid(angle_deg, trans):
    th = np.deg2rad(angle_deg)
    M = np.eye(4)
    M[0, 0], M[0, 1], M[1, 0], M[1, 1] = np.cos(th), -np.sin(th), np.sin(th), np.cos(th)
    T = np.eye(4)
    T[:3, 3] = trans
    return T @ M


VSHAPE, ISHAPE = (40, 42, 36), (28, 30, 22)


@pytest.fixture(scope="module")
def pair():
    vol = _brain(VSHAPE)
    start = np.eye(4)
    start[:3, 3] = (np.array(VSHAPE) - np.array(ISHAPE)) / 2
    truth = _rigid(3.0, (1.5, -1.0, 1.0)) @ start
    inpl = nm.interp_volume(vol, truth, ISHAPE)
    inpl[np.isnan(inpl)] = 0
    inpl = np.abs(inpl + 2.0 * np.random.default_rng(7).normal(size=ISHAPE))
    return vol, inpl, truth, start


def make_state(pair):
    vol, inpl, truth, start = pair
    st = new_state()
    st.volume, st.inplanes = vol, inpl
    st.vol_size, st.inplane_size = vol.shape, inpl.shape
    st.volume_voxel_size = np.ones(3)
    st.inplane_voxel_size = np.ones(3)
    st.xform = start.copy()
    st.refreshes = []
    st.refresh_hook = lambda s: s.refreshes.append(threading.get_ident())
    return st


def corner_error(a, b, size):
    corners = np.array([[x, y, z, 1] for x in (0, size[0] - 1) for y in (0, size[1] - 1)
                        for z in (0, size[2] - 1)], dtype=float).T
    return float(np.max(np.linalg.norm((np.asarray(a) @ corners - np.asarray(b) @ corners)[:3],
                                       axis=0)))


class Recorder:
    """The window's hooks, recording what reaches them (and in which thread)."""

    def __init__(self, answers=None, on_display=None, on_message=None):
        self.answers = answers or {}
        self.asked, self.displays, self.messages, self.states = [], [], [], []
        self.threads = set()
        self._on_display, self._on_message = on_display, on_message

    def ask(self, key, title, text, choices, default):
        self.threads.add(threading.get_ident())
        self.asked.append((key, title, text, tuple(choices), default))
        return self.answers.get(key, default)

    def display(self, xform):
        self.threads.add(threading.get_ident())
        self.displays.append(np.array(xform))
        if self._on_display is not None:
            self._on_display(xform)

    def message(self, kind, text):
        self.threads.add(threading.get_ident())
        self.messages.append((kind, text))
        if self._on_message is not None:
            self._on_message(kind, text)

    def state(self, event, result):
        self.threads.add(threading.get_ident())
        self.states.append(event)

    def hooks(self):
        return dict(ask=self.ask, on_display=self.display, on_message=self.message,
                    on_state=self.state)


def synchronous(st, rec, **kw):
    """A runner whose worker runs at once in the caller's thread and whose events are handled at
    once: the run and the window's handlers interleave deterministically (a handler may press
    Stop between two steps)."""
    return R.AlignmentRunner(st, lambda fn: fn(), start_thread=lambda target, *a: target(*a),
                             **rec.hooks(), **kw)


# ----------------------------------------------------------------------------------------------
# the run
# ----------------------------------------------------------------------------------------------
def test_run_to_the_end(pair, headless_ui):
    vol, inpl, truth, start = pair
    st = make_state(pair)
    rec = Recorder()
    r = synchronous(st, rec)
    assert r.start("fine") and not r.busy
    assert rec.states == ["started", "finished"]
    assert corner_error(st.xform, truth, inpl.shape) < 0.1 < corner_error(start, truth, inpl.shape)
    np.testing.assert_array_equal(r.result, st.xform)
    assert len(rec.displays) >= 2 and rec.asked == []
    assert rec.messages[0] == ("disp", C._WAIT_IC)
    # mrWaitBar: opened (cancellable: its Cancel is Stop), moved, closed
    (bar,) = headless_ui.calls_to("progress")
    assert bar.args == (R.PROGRESS_TEXT,) and bar.kwargs == {"cancellable": True,
                                                            "background": True}
    assert headless_ui.calls_to("progress_update")[0].args == (0.0, R.PROGRESS_TEXT)
    assert len(headless_ui.calls_to("progress_close")) == 1
    assert len(st.refreshes) == 1 and not st.currently_computing_alignment


def test_one_run_at_a_time(pair, headless_ui):
    st = make_state(pair)
    posted = []
    r = R.AlignmentRunner(st, posted.append, start_thread=lambda target, *a: None)
    assert r.start("coarse") and r.busy
    assert not r.start("fine")
    assert headless_ui.warnings == [R.ALREADY_COMPUTING]
    with pytest.raises(ValueError):
        R.AlignmentRunner(st, posted.append).start("medium")


def test_questions_are_asked_with_their_titles(pair, headless_ui):
    vol, inpl, truth, start = pair
    st = make_state(pair)
    st.xform_is_rigid_body = False
    rec = Recorder(answers={"rigid_after_nonrigid": "No"})
    synchronous(st, rec).start("fine")
    (q,) = rec.asked
    assert q[0] == "rigid_after_nonrigid" and q[1] == "Rigid body after non-rigid body"
    assert q[3] == ("Yes", "No") and q[4] == "No"
    assert rec.states == ["started", "finished"]
    np.testing.assert_array_equal(st.xform, start)
    # 'Yes' goes on (in a new worker step) and computes
    rec = Recorder(answers={"rigid_after_nonrigid": "Yes"})
    synchronous(st, rec).start("fine")
    assert corner_error(st.xform, truth, inpl.shape) < 0.1 and st.xform_is_rigid_body


def test_stop_during_the_iterations_asks_to_keep(pair, headless_ui):
    vol, inpl, truth, start = pair
    for keep in ("Yes", "No"):
        st = make_state(pair)
        holder = {}
        rec = Recorder(answers={"keep_xform": keep},
                       on_display=lambda xf: holder["r"].stop())   # Stop after the first step
        r = holder["r"] = synchronous(st, rec)
        r.start("fine")
        assert [q[0] for q in rec.asked] == ["keep_xform"]
        assert rec.asked[0][1] == "Keep Computed Xform ?"
        assert len(rec.displays) == 1 and rec.states == ["started", "finished"]
        assert R.CANCELLING in headless_ui.warnings
        if keep == "Yes":
            assert not np.array_equal(st.xform, start)
        else:
            np.testing.assert_array_equal(st.xform, start)
        assert not st.stop_computing_alignment and not st.currently_computing_alignment
        headless_ui.calls.clear()


def test_stop_before_the_iterations_takes_effect_when_they_start(pair, headless_ui):
    """MATLAB clears the stop flag when its iterations start (and its Stop says no computation
    runs before that): a Stop pressed while the source's intensity is corrected stops the run
    at its first wait bar -- no iteration, then the 'keep' question."""
    vol, inpl, truth, start = pair
    st = make_state(pair)
    holder = {}

    def press_stop(kind, text):
        if text == C._WAIT_IC and not holder.get("pressed"):
            holder["pressed"] = True
            holder["r"].stop()
            holder["r"].stop()                      # (once is enough: one warning)
    rec = Recorder(answers={"keep_xform": "No"}, on_message=press_stop)
    r = holder["r"] = synchronous(st, rec)
    r.start("fine")
    assert headless_ui.warnings.count(R.CANCELLING) == 1
    assert [q[0] for q in rec.asked] == ["keep_xform"] and rec.displays == []
    np.testing.assert_array_equal(st.xform, start)
    assert not st.stop_computing_alignment


def test_stop_without_a_run(headless_ui):
    r = R.AlignmentRunner(new_state(), lambda fn: fn())
    r.stop()
    assert headless_ui.warnings == ["(mrAlignGUI) No Alignment Computation is running"]


def test_the_wait_bars_cancel_is_stop(pair, headless_ui):
    st = make_state(pair)
    rec = Recorder(answers={"keep_xform": "Yes"})
    bars = []

    def progress(text):
        bar = headless_ui.progress(text, cancellable=True, background=True)
        bars.append(bar)
        return bar
    holder = {}

    def cancel_on_first_step(xf):
        if len(rec.displays) == 1:
            bars[0].cancel()                        # the wait bar's Cancel button
    rec._on_display = cancel_on_first_step
    r = holder["r"] = synchronous(st, rec, progress=progress)
    r.start("fine")
    assert [q[0] for q in rec.asked] == ["keep_xform"] and len(rec.displays) == 1


def test_a_failing_step_is_reported_and_the_state_put_back(pair, headless_ui, monkeypatch):
    vol, inpl, truth, start = pair
    st = make_state(pair)

    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError("degenerate")
    monkeypatch.setattr(C, "est_motion3", broken)
    rec = Recorder()
    r = synchronous(st, rec)
    r.start("coarse")
    assert rec.states == ["started", "failed"] and not r.busy
    (err,) = headless_ui.errors
    assert "degenerate" in err.text and err.title == "Compute Coarse Alignment"
    headless_ui.errors.clear()
    np.testing.assert_array_equal(st.xform, start)
    assert not st.currently_computing_alignment
    assert len(headless_ui.calls_to("progress_close")) == 1     # the wait bar closed


def test_an_answer_that_fails_ends_the_run(pair, headless_ui):
    st = make_state(pair)
    st.xform_is_rigid_body = False

    def ask(*args):
        raise RuntimeError("the dialog broke")
    rec = Recorder()
    hooks = rec.hooks()
    hooks["ask"] = ask
    r = R.AlignmentRunner(st, lambda fn: fn(), start_thread=lambda target, *a: target(*a),
                          **hooks)
    r.start("fine")
    assert not r.busy and rec.states == ["started", "failed"]
    assert "the dialog broke" in headless_ui.errors[0].text
    headless_ui.errors.clear()
    assert not st.currently_computing_alignment


def test_a_worker_that_cannot_start_fails_the_run(pair, headless_ui):
    """'started' is told before the worker starts: a thread that cannot start ends the run as
    'failed' (the error reported), not as a run computing for ever."""
    vol, inpl, truth, start = pair
    st = make_state(pair)
    rec = Recorder()

    def no_thread(target, *args):
        raise RuntimeError("can't start new thread")
    r = R.AlignmentRunner(st, lambda fn: fn(), start_thread=no_thread, **rec.hooks())
    assert r.start("fine") is False
    assert not r.busy and rec.states == ["started", "failed"]
    (err,) = headless_ui.errors
    assert "can't start new thread" in err.text and err.title == "Compute Alignment"
    headless_ui.errors.clear()
    np.testing.assert_array_equal(st.xform, start)
    assert not st.currently_computing_alignment
    r._start_thread = lambda target, *a: target(*a)       # (threads again: the next run goes)
    assert r.start("coarse") and rec.states[-1] == "finished"


def test_a_wait_bar_that_cannot_close_does_not_lose_the_end(pair, headless_ui):
    class BrokenBar:
        closed = False
        cancellable = False

        def update(self, fraction, text):
            pass

        def close(self):
            raise RuntimeError("Internal C++ object (QProgressDialog) already deleted")
    st = make_state(pair)
    rec = Recorder()
    r = synchronous(st, rec, progress=lambda text: BrokenBar())
    r.start("coarse")
    assert rec.states == ["started", "finished"] and not r.busy
    assert R.menu_enabled(st, r.busy)["saveAlignMenuItem"]


# ----------------------------------------------------------------------------------------------
# real threads: the worker computes, the test's thread plays the window's
# ----------------------------------------------------------------------------------------------
def drain(r, q, until, timeout=60.0):
    """The window's event loop: run what the worker posted until ``until()``."""
    t0 = time.monotonic()
    while not until():
        try:
            fn = q.get(timeout=0.05)
        except queue.Empty:
            if time.monotonic() - t0 > timeout:
                raise TimeoutError("the run did not end")
            continue
        fn()


def test_worker_thread_and_window_thread(pair, headless_ui, monkeypatch):
    vol, inpl, truth, start = pair
    st = make_state(pair)
    st.xform_is_rigid_body = False                   # a question first: a second worker
    steps = []
    real_step = C.AlignmentRun.step

    def step(self):
        steps.append(threading.current_thread())     # (objects: a thread's ident can be reused)
        return real_step(self)
    monkeypatch.setattr(C.AlignmentRun, "step", step)
    q = queue.Queue()
    rec = Recorder(answers={"rigid_after_nonrigid": "Yes"})
    r = R.AlignmentRunner(st, q.put, **rec.hooks())
    me = threading.get_ident()
    assert r.start("fine")
    drain(r, q, lambda: not r.busy)
    assert rec.states == ["started", "finished"]
    assert rec.threads == {me}                       # every hook in the window's thread
    assert threading.main_thread() not in steps     # the steps in two workers (the question)
    assert len({id(t) for t in steps}) == 2 and threading.current_thread() not in steps
    assert st.refreshes and st.refreshes[0] != me    # the run's last refresh: from the worker
    assert corner_error(st.xform, truth, inpl.shape) < 0.1


def test_abandon_waits_and_puts_the_state_back(pair, headless_ui, monkeypatch):
    vol, inpl, truth, start = pair
    st = make_state(pair)
    st.n_iter = 10000

    def slow(*args, **kwargs):                       # never converges: 0.3 voxel a step
        time.sleep(0.02)
        M = np.eye(4)
        M[0, 3] = 0.3
        return M
    monkeypatch.setattr(C, "est_motion3", slow)
    q = queue.Queue()
    rec = Recorder()
    r = R.AlignmentRunner(st, q.put, **rec.hooks())
    r.start("fine")
    drain(r, q, lambda: len(rec.displays) >= 2)
    assert st.currently_computing_alignment and not np.array_equal(st.xform, start)
    assert r.abandon(timeout=30)
    assert not r.busy and rec.states == ["started", "abandoned"]
    np.testing.assert_array_equal(st.xform, start)   # (AlignmentRun.close: as before the run)
    assert not st.currently_computing_alignment and not st.stop_computing_alignment
    n = len(rec.displays)
    while not q.empty():                             # what the worker posted meanwhile: ignored
        q.get()()
    assert len(rec.displays) == n and rec.states == ["started", "abandoned"]
    assert len(headless_ui.calls_to("progress_close")) == 1
    # a closed runner starts nothing
    r.shutdown()
    assert not r.start("fine")


def test_stop_from_the_window_thread_while_the_worker_computes(pair, headless_ui, monkeypatch):
    vol, inpl, truth, start = pair
    st = make_state(pair)
    st.n_iter = 10000

    def slow(*args, **kwargs):
        time.sleep(0.02)
        M = np.eye(4)
        M[1, 3] = 0.3
        return M
    monkeypatch.setattr(C, "est_motion3", slow)
    q = queue.Queue()
    rec = Recorder(answers={"keep_xform": "No"})
    r = R.AlignmentRunner(st, q.put, **rec.hooks())
    r.start("fine")
    drain(r, q, lambda: len(rec.displays) >= 1)
    r.stop()                                         # Stop Computing, in the window's thread
    drain(r, q, lambda: not r.busy)
    assert [x[0] for x in rec.asked] == ["keep_xform"]
    np.testing.assert_array_equal(st.xform, start)
    assert rec.states == ["started", "finished"]


def test_stop_before_the_iterations_runs_no_iteration_in_a_real_worker(pair, headless_ui,
                                                                     monkeypatch):
    """Stop pressed while the worker corrects the source's intensity (before the iterations):
    the worker itself sets MATLAB's stop flag at the iterations' first event, before it computes
    one -- the window's thread handles nothing here until the worker has stopped at the 'keep'
    question, so no iteration may run (the window thread used to apply it, one iteration
    late)."""
    vol, inpl, truth, start = pair
    st = make_state(pair)
    estimated = []
    monkeypatch.setattr(C, "est_motion3", lambda *a, **k: estimated.append(1) or np.eye(4))
    real_icc = nm.intensity_contrast_correction
    release = threading.Event()

    def icc(*args, **kwargs):
        if not kwargs.get("overwrite_input"):       # the source's (before the iterations)
            assert release.wait(30)
        return real_icc(*args, **kwargs)
    monkeypatch.setattr(nm, "intensity_contrast_correction", icc)
    q = queue.Queue()
    rec = Recorder(answers={"keep_xform": "No"})
    r = R.AlignmentRunner(st, q.put, **rec.hooks())
    r.start("fine")
    drain(r, q, lambda: ("disp", C._WAIT_IC) in rec.messages)    # the source is being corrected
    r.stop()
    assert headless_ui.warnings == [R.CANCELLING] and not st.stop_computing_alignment
    release.set()
    worker = r._thread
    worker.join(60)                                  # alone up to the 'keep' question
    assert not worker.is_alive()
    drain(r, q, lambda: not r.busy)
    assert estimated == [] and rec.displays == []    # no iteration
    assert [a[0] for a in rec.asked] == ["keep_xform"]
    assert rec.states == ["started", "finished"]
    np.testing.assert_array_equal(st.xform, start)
    assert not st.stop_computing_alignment and not st.currently_computing_alignment
    assert headless_ui.warnings == [R.CANCELLING]


def _last_phase_blocker(monkeypatch, holder, disp_text=None):
    """intensityContrastCorrection that, in the run's last phase (the volume corrected again at
    the kept alignment), waits until the runner abandons the run (its generation changes), then
    -- ``disp_text`` -- prints a line, so that the worker's step ends inside the last phase."""
    real_icc = nm.intensity_contrast_correction
    entered = threading.Event()

    def icc(*args, **kwargs):
        out = real_icc(*args, **kwargs)
        r = holder["r"]
        run = r.run
        if run is not None and run._kept is not None and not entered.is_set():
            entered.set()
            gen, t0 = holder["gen"], time.monotonic()
            while not r._stale(gen) and time.monotonic() - t0 < 30:
                time.sleep(0.005)
            if disp_text is not None and kwargs.get("disp") is not None:
                kwargs["disp"](disp_text)
        return out
    monkeypatch.setattr(nm, "intensity_contrast_correction", icc)
    return entered


def test_abandon_in_the_last_phase_keeps_the_alignment(pair, headless_ui, monkeypatch):
    """The window closes while the run corrects the volume at its new alignment (the last phase:
    the iterations ended, the alignment kept). align/compute.py AlignmentRun.close keeps that
    alignment -- complete, the fields at 0 and guiXform recomputed with it --, so abandon
    reports it ('abandoned' with the xform, also the runner's result); the corrected volumes
    are not made (Check Alignment recomputes them)."""
    vol, inpl, truth, start = pair
    st = make_state(pair)
    M = np.eye(4)
    M[0, 3] = 0.05                                   # displacement 0.05 < 0.1: one iteration
    monkeypatch.setattr(C, "est_motion3", lambda *a, **k: M.copy())
    holder = {}
    entered = _last_phase_blocker(monkeypatch, holder, "(the last correction's line)")
    q = queue.Queue()
    rec = Recorder()
    told = []
    hooks = rec.hooks()
    hooks["on_state"] = lambda event, result: told.append(
        (event, None if result is None else np.array(result)))
    joins = []

    def join(thread, timeout):                       # (the window's hook: it paints meanwhile)
        joins.append(timeout)
        thread.join(timeout)
    r = holder["r"] = R.AlignmentRunner(st, q.put, join=join, **hooks)
    r.start("fine")
    holder["gen"] = r._gen
    drain(r, q, entered.is_set)
    assert r.busy and not st.currently_computing_alignment
    want = start @ C.PERMUTE_M @ M @ C.PERMUTE_M     # (estMotion3's [y x z] swapped back)
    np.testing.assert_allclose(st.xform, want, atol=1e-12)     # (in the state before the wait)
    assert r.abandon(timeout=30)
    assert joins == [30] and not r.busy
    assert [e for e, _ in told] == ["started", "abandoned"]
    np.testing.assert_allclose(told[-1][1], want, atol=1e-12)
    np.testing.assert_array_equal(r.result, told[-1][1])
    np.testing.assert_array_equal(st.xform, told[-1][1])       # kept
    np.testing.assert_array_equal(st.old_xform, start)         # (Undo goes back to the start)
    assert st.gui.trans == ["0", "0", "0"] and st.gui.rot == ["0", "0", "0"]
    np.testing.assert_allclose(st.gui_xform, np.eye(4), atol=1e-12)
    assert st.corrected_volume is None and st.corrected_inplanes is None
    assert st.xform_ic_correction is None or not np.array_equal(st.xform_ic_correction, want)
    assert not st.currently_computing_alignment and not st.stop_computing_alignment
    n = len(told)
    while not q.empty():                             # what the worker posted: stale
        q.get()()
    assert len(told) == n


def test_abandon_after_the_run_finished_keeps_its_end(pair, headless_ui):
    """The worker has finished (its 'done' waits in the window's queue, unhandled) when the
    window closes: the run is complete -- its alignment and corrected volumes in the state --,
    so 'abandoned' reports its output xform, and the queued events change nothing."""
    vol, inpl, truth, start = pair
    st = make_state(pair)
    q = queue.Queue()
    rec = Recorder()
    told = []
    hooks = rec.hooks()
    hooks["on_state"] = lambda event, result: told.append(
        (event, None if result is None else np.array(result)))
    r = R.AlignmentRunner(st, q.put, **hooks)
    r.start("fine")
    worker = r._thread
    worker.join(120)                                 # the run's end, nothing handled yet
    assert not worker.is_alive() and r.busy and not q.empty()
    done = np.array(st.xform)
    assert corner_error(done, truth, inpl.shape) < 0.1 < corner_error(start, truth, inpl.shape)
    assert st.corrected_volume is not None
    assert r.abandon(timeout=5)
    assert [e for e, _ in told] == ["started", "abandoned"]
    np.testing.assert_array_equal(told[-1][1], done)
    np.testing.assert_array_equal(r.result, done)
    np.testing.assert_array_equal(st.xform, done)
    while not q.empty():
        q.get()()
    assert [e for e, _ in told] == ["started", "abandoned"] and rec.asked == []


def test_abandon_during_the_iterations_reports_nothing_kept(pair, headless_ui, monkeypatch):
    """(the counterpart) abandoned while it iterates: the state as before the run, 'abandoned'
    with None, the runner's result left as it was."""
    vol, inpl, truth, start = pair
    st = make_state(pair)
    st.n_iter = 10000

    def slow(*args, **kwargs):
        time.sleep(0.02)
        M = np.eye(4)
        M[2, 3] = 0.3
        return M
    monkeypatch.setattr(C, "est_motion3", slow)
    q = queue.Queue()
    told = []
    rec = Recorder()
    hooks = rec.hooks()
    hooks["on_state"] = lambda event, result: told.append((event, result))
    r = R.AlignmentRunner(st, q.put, **hooks)
    r.result = "earlier"
    r.start("fine")
    drain(r, q, lambda: len(rec.displays) >= 1)
    assert r.abandon(timeout=30)
    assert told[-1] == ("abandoned", None) and r.result == "earlier"
    np.testing.assert_array_equal(st.xform, start)


# ----------------------------------------------------------------------------------------------
# a question, the end, an error: not inside another dialog's event loop (can_handle / defer)
# ----------------------------------------------------------------------------------------------
def test_question_and_end_wait_while_the_window_cannot_handle_them(pair, headless_ui):
    """While ``can_handle()`` says no (the window: a modal dialog is open -- the 'Stop it and
    close?' question, Preferences, a file dialog), MATLAB's question and the run's end are
    handed to ``defer`` instead of being handled inside that dialog's event loop; the wait bar,
    the redraws and the messages go on at once. Handled when the window can."""
    vol, inpl, truth, start = pair
    st = make_state(pair)
    st.xform_is_rigid_body = False                   # 'Rigid body after non-rigid body' first
    q = queue.Queue()
    deferred = []
    modal = {"open": True}
    rec = Recorder(answers={"rigid_after_nonrigid": "Yes"})
    r = R.AlignmentRunner(st, q.put, can_handle=lambda: not modal["open"],
                          defer=deferred.append, **rec.hooks())
    r.start("fine")
    r._thread.join(60)                               # (the worker stops at the question)
    while not q.empty():                             # delivered inside the "modal dialog"
        q.get()()
    assert rec.asked == [] and len(deferred) == 1 and r.busy and not r.asking
    deferred.pop()()                                 # tried again: still open
    assert rec.asked == [] and len(deferred) == 1
    modal["open"] = False
    deferred.pop()()                                 # now: asked, answered, a new worker
    assert [a[0] for a in rec.asked] == ["rigid_after_nonrigid"] and not deferred
    r._thread.join(60)
    modal["open"] = True
    while not q.empty():
        q.get()()
    assert rec.displays and len(headless_ui.calls_to("progress")) == 1   # (at once)
    assert rec.states == ["started"] and r.busy and len(deferred) == 1    # the end waits
    modal["open"] = False
    deferred.pop()()
    assert rec.states == ["started", "finished"] and not r.busy and not deferred
    assert corner_error(st.xform, truth, inpl.shape) < 0.1


def test_an_error_waits_too_and_abandoning_drops_what_waits(pair, headless_ui, monkeypatch):
    st = make_state(pair)

    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError("degenerate")
    monkeypatch.setattr(C, "est_motion3", broken)
    q = queue.Queue()
    deferred = []
    modal = {"open": True}
    rec = Recorder()
    r = R.AlignmentRunner(st, q.put, can_handle=lambda: not modal["open"],
                          defer=deferred.append, **rec.hooks())
    r.start("coarse")
    r._thread.join(60)
    while not q.empty():
        q.get()()
    assert len(deferred) == 1 and headless_ui.errors == [] and r.busy
    modal["open"] = False
    deferred.pop()()                                 # the error, reported now
    assert rec.states == ["started", "failed"]
    assert "degenerate" in headless_ui.errors[0].text
    headless_ui.errors.clear()
    # the next run's error waits; the window closes meanwhile: nothing is reported later
    modal["open"] = True
    r.start("coarse")
    r._thread.join(60)
    while not q.empty():
        q.get()()
    assert len(deferred) == 1
    assert r.abandon() and rec.states[-1] == "abandoned"
    modal["open"] = False
    deferred.pop()()
    assert headless_ui.errors == [] and rec.states[-1] == "abandoned"


def test_the_default_defer_posts_again_later(pair, headless_ui, monkeypatch):
    """Without a ``defer`` hook, an event that must wait is posted again RETRY_SECONDS later
    (from a timer thread, through ``post``)."""
    monkeypatch.setattr(R, "RETRY_SECONDS", 0.01)
    st = make_state(pair)
    q = queue.Queue()
    calls = []

    def can_handle():
        calls.append(1)
        return len(calls) > 3                        # no, no, no, then yes
    rec = Recorder()
    r = R.AlignmentRunner(st, q.put, can_handle=can_handle, **rec.hooks())
    r.start("coarse")
    drain(r, q, lambda: not r.busy)
    assert rec.states == ["started", "finished"] and len(calls) == 4


def test_a_broken_can_handle_does_not_hold_the_run(pair, headless_ui):
    st = make_state(pair)
    rec = Recorder()

    def can_handle():
        raise RuntimeError("no window")
    r = synchronous(st, rec, can_handle=can_handle, defer=lambda fn: pytest.fail("deferred"))
    r.start("coarse")
    assert rec.states == ["started", "finished"]


# ----------------------------------------------------------------------------------------------
# a run by an external program (align/external.py ExternalRun: AlignmentRun's protocol)
# ----------------------------------------------------------------------------------------------
class FakeExternalRun:
    """What the runner needs of align/external.py's ExternalRun: AlignmentRun's protocol, a
    ``title`` and its own ``question_titles``. ``script``: the events its steps return, in order
    (an exception is raised); then 'done' with ``result``."""

    title = "Compute Alignment with a program"
    question_titles = {"not_rigid": "Not a rigid-body alignment"}

    def __init__(self, state, script, result=None):
        self.state, self.script, self.result = state, list(script), result
        self.answers, self.closed, self.finished = [], False, False

    def step(self):
        if not self.script:
            self.finished = True
            self.state.currently_computing_alignment = False
            return ("done", self.result)
        ev = self.script.pop(0)
        if isinstance(ev, BaseException):
            self.finished = True
            self.state.currently_computing_alignment = False
            raise ev
        if ev[0] == "progress":         # (the program runs between its first and last wait bar)
            self.state.currently_computing_alignment = ev[1] is not None
        return ev

    def answer(self, choice):
        self.answers.append(choice)

    def close(self):
        self.closed = self.finished = True
        self.state.currently_computing_alignment = False


def test_an_external_programs_run_is_stepped_as_compute_alignments(pair, headless_ui):
    """The runner steps any run of AlignmentRun's protocol: the question is asked under the run's
    own title, the wait bar shows the run's texts, the end tells its result."""
    st = make_state(pair)
    rec = Recorder(answers={"not_rigid": "Yes"})
    r = synchronous(st, rec)
    new = np.eye(4)
    new[0, 3] = 5
    run = FakeExternalRun(st, [("message", "disp", "(externalAlignment) the command line"),
                               ("question", "not_rigid", "Continue?", ("Yes", "No"), "No"),
                               ("progress", 0.0, "Writing the volumes..."),
                               ("progress", 0.1, "The program is running (0:01)"),
                               ("progress", None, "")], result=new)
    assert r._begin(lambda: run, None) is True and not r.busy
    assert r.resolution is None and r.title == run.title
    assert rec.states == ["started", "finished"]
    np.testing.assert_array_equal(r.result, new)
    assert rec.asked == [("not_rigid", "Not a rigid-body alignment", "Continue?", ("Yes", "No"),
                          "No")]
    assert run.answers == ["Yes"]
    assert rec.messages == [("disp", "(externalAlignment) the command line")]
    (bar,) = headless_ui.calls_to("progress")
    assert bar.args == ("Writing the volumes...",)
    assert bar.kwargs == {"cancellable": True, "background": True}
    assert [c.args for c in headless_ui.calls_to("progress_update")] == [
        (0.0, "Writing the volumes..."), (0.1, "The program is running (0:01)")]
    assert len(headless_ui.calls_to("progress_close")) == 1
    # a run of computeAlignment afterwards has its own title again
    assert r.start("fine") and r.resolution == "fine" and r.title == "Compute Alignment"


def test_an_external_programs_failure_is_reported_under_its_title(pair, headless_ui):
    st = make_state(pair)
    rec = Recorder()
    r = synchronous(st, rec)
    run = FakeExternalRun(st, [("progress", 0.0, "Writing the volumes..."),
                               RuntimeError("the program ended with status 1")])
    assert r._begin(lambda: run, None) is True
    assert rec.states == ["started", "failed"] and not r.busy
    (err,) = headless_ui.errors
    assert "status 1" in err.text and err.title == "Compute Alignment with a program"
    headless_ui.errors.clear()
    assert len(headless_ui.calls_to("progress_close")) == 1     # the wait bar closed


def test_stop_computing_reaches_an_external_programs_run(pair, headless_ui):
    """The wait bar's Cancel (Stop Computing) while the program runs sets MATLAB's stop flag,
    which the run polls."""
    st = make_state(pair)
    seen = []

    def cancel(kind, text):             # (the window: Cancel pressed while the program runs)
        r._bar.cancel()
        seen.append((st.currently_computing_alignment, st.stop_computing_alignment))
    rec = Recorder(on_message=cancel)
    r = synchronous(st, rec)
    run = FakeExternalRun(st, [("progress", 0.0, "Writing the volumes..."),
                               ("progress", 0.1, "The program is running (0:01)"),
                               ("message", "disp", "(externalAlignment) still running"),
                               ("progress", None, "")])
    assert r._begin(lambda: run, None) is True
    assert seen == [(True, True)] and headless_ui.warnings == [R.CANCELLING]
    assert rec.states == ["started", "finished"]


def test_stop_before_an_external_program_starts_is_applied_when_it_does(pair, headless_ui):
    """Stop pressed before the run's first wait bar (the program not started yet): MATLAB's
    warning at once, the stop flag set by the worker as soon as the run says it computes."""
    st = make_state(pair)
    seen = []

    def on_message(kind, text):
        if text == "found the program":
            r.stop()
            seen.append(("pressed", st.stop_computing_alignment))
        else:
            seen.append(("later", st.stop_computing_alignment))
    rec = Recorder(on_message=on_message)
    r = synchronous(st, rec)
    run = FakeExternalRun(st, [("message", "disp", "found the program"),
                               ("progress", 0.0, "Writing the volumes..."),
                               ("message", "disp", "the program runs"),
                               ("progress", None, "")])
    assert r._begin(lambda: run, None) is True
    assert seen == [("pressed", False), ("later", True)]
    assert headless_ui.warnings == [R.CANCELLING]


def test_start_external_makes_the_methods_run(pair, headless_ui, monkeypatch):
    from mrpytools.align import external
    st = make_state(pair)
    made = []

    def make(state, method, params=None):
        made.append((state, method, params))
        return FakeExternalRun(state, [])
    monkeypatch.setattr(external, "ExternalRun", make)
    rec = Recorder()
    r = synchronous(st, rec)
    assert r.start_external("flirt", {"dof": 6}) is True
    assert made == [(st, "flirt", {"dof": 6})]
    assert rec.states == ["started", "finished"] and r.resolution is None
    assert r.start_external("afni") is True and made[-1] == (st, "afni", None)

    # a method or a parameter the program does not have: ValueError, nothing started
    def refuse(state, method, params=None):
        raise ValueError(f"no method {method!r}")
    monkeypatch.setattr(external, "ExternalRun", refuse)
    with pytest.raises(ValueError, match="no method 'bogus'"):
        r.start_external("bogus")
    assert not r.busy and rec.states == ["started", "finished"] * 2
    # closed: nothing starts, the run is not even made
    r.closed = True
    assert r.start_external("flirt") is False


def test_dispatch_runs_an_external_program_through_the_runner(pair, headless_ui, monkeypatch):
    """Compute Alignment with > a program: the command (its dialog) gets the runner's
    start_external as its compute hook; while an alignment computes, MATLAB's refusal at once --
    no dialog."""
    from mrpytools.align import external
    st = make_state(pair)
    calls = []

    def command(state, compute=None):
        calls.append((state, compute))
        return compute("flirt", {"dof": 6})
    monkeypatch.setattr(external, "MENU_COMMANDS",
                        {tag: command for tag in external.MENU_COMMANDS})
    monkeypatch.setattr(external, "ExternalRun",
                        lambda state, method, params=None: FakeExternalRun(state, []))
    started = []
    r = R.AlignmentRunner(st, lambda fn: None, start_thread=lambda target, *a: started.append(a))
    d = R.menu_dispatch(st, r)
    assert d["flirtAlignmentMenuItem"]() is True and r.busy and len(started) == 1
    assert calls == [(st, r.start_external)]
    assert d["antsAlignmentMenuItem"]() is False                # one at a time
    assert headless_ui.warnings == [R.ALREADY_COMPUTING] and len(calls) == 1
    assert d["fineAlignmentMenuItem"]() is False
    r.abandon()
    assert d["bbregisterAlignmentMenuItem"]() is True and len(calls) == 2
    r.abandon()


# ----------------------------------------------------------------------------------------------
# the menus
# ----------------------------------------------------------------------------------------------
def _items(menu):
    for tag, label, sep, enabled in MENU_TAGS[menu][1]:
        yield tag
        if tag in MENU_TAGS:
            yield from _items(tag)


def test_dispatch_covers_every_menu_item(headless_ui):
    st = new_state()
    r = R.AlignmentRunner(st, lambda fn: fn())
    done = []
    d = R.menu_dispatch(st, r, on_tal_done=done.append)
    tags = [t for m in MENU_BAR for t in _items(m)]
    submenus = {t for t in tags if t in MENU_TAGS}
    assert submenus == {"importMenu", "exportMenu", "externalAlignmentMenu"}
    assert set(d) == set(tags) - submenus - R.WINDOW_TAGS
    assert set(R.MENU_LABELS) == set(tags)
    assert R.MENU_LABELS["setTalXform"] == "Set Talairach Tranform"
    # the modules' commands, on this state
    for table in (fileops.MENU_COMMANDS, manual.MENU_COMMANDS, session_export.MENU_COMMANDS):
        for tag, fn in table.items():
            if tag in R.WINDOW_TAGS or tag in ("coarseAlignmentMenuItem", "fineAlignmentMenuItem",
                                               "stopComputingMenuItem",
                                               "advancedAlignmentMenuItem"):
                continue
            assert d[tag].func is fn and d[tag].args == (st,), tag
    # the Compute items through the runner
    assert d["coarseAlignmentMenuItem"].func is manual.coarse_alignment
    assert d["coarseAlignmentMenuItem"].keywords == {"compute": r.start}
    assert d["fineAlignmentMenuItem"].keywords == {"compute": r.start}
    assert d["stopComputingMenuItem"] == r.stop
    assert d["advancedAlignmentMenuItem"].keywords == {"compute": r.start, "stop": r.stop}
    assert d["setTalXform"].func is talairach.set_tal_xform
    assert d["setTalXform"].keywords == {"on_done": done.append}
    assert d["showMosaicMenuItem"].func is checkfig.show_check_alignment
    assert d["jointHistogramMenuItem"].func is checkfig.show_joint_histogram
    # the port's own items: Compute Alignment with > a program (align/external.py)
    from mrpytools.align import external
    from mrpytools.align.state import PORT_ONLY_TAGS
    assert set(external.MENU_COMMANDS) == PORT_ONLY_TAGS - {"externalAlignmentMenu"}
    assert [t for t in _items("externalAlignmentMenu")] == [
        "antsAlignmentMenuItem", "afniAlignmentMenuItem", "flirtAlignmentMenuItem",
        "bbregisterAlignmentMenuItem"]
    assert all(callable(d[tag]) for tag in external.MENU_COMMANDS)
    # overrides go in last
    mine = R.menu_dispatch(st, r, overrides={"advancedAlignmentMenuItem": print})
    assert mine["advancedAlignmentMenuItem"] is print


def test_dispatch_runs_compute_through_the_runner(pair, headless_ui):
    """Compute Alignment from the menu: manual.fine_alignment hands 'fine' to the runner."""
    st = make_state(pair)
    started = []
    r = R.AlignmentRunner(st, lambda fn: None, start_thread=lambda target, *a: started.append(a))
    d = R.menu_dispatch(st, r)
    assert d["fineAlignmentMenuItem"]() is True and r.resolution == "fine" and r.busy
    assert d["coarseAlignmentMenuItem"]() is False          # one at a time
    assert headless_ui.warnings == [R.ALREADY_COMPUTING]
    d["stopComputingMenuItem"]()                            # before the iterations: pending
    assert headless_ui.warnings[-1] == R.CANCELLING


def test_menu_enabled(headless_ui):
    st = new_state()
    on = R.menu_enabled(st)
    assert on["loadSourceAsDestination"] is False and on["setBaseCoordinateFrameMenuItem"] is False
    assert on["setTalXform"] is False and on["exportTal2Session"] is False
    assert on["loadVolMenuItem"] and on["importMenu"] and on["quitMenuItem"]
    st.gui.menu_enabled["exportTal2Session"] = True          # (the Talairach tool's OK)
    assert R.menu_enabled(st)["exportTal2Session"]
    busy = R.menu_enabled(st, busy=True)
    for tag, enabled in busy.items():
        if tag in R.RUN_DISABLED:
            assert enabled is False, tag
        else:
            assert enabled == R.menu_enabled(st)[tag], tag
    for tag in ("coarseAlignmentMenuItem", "fineAlignmentMenuItem", "stopComputingMenuItem",
                "advancedAlignmentMenuItem", "quitMenuItem", "prefMenu", "writeTifMenuItem",
                "cropInplanesMenuItem"):
        assert busy[tag], tag
    assert R.RUN_DISABLED <= set(R.MENU_LABELS)


def test_advanced_button_labels(headless_ui):
    labels = R.advanced_button_labels(new_state())
    assert labels == {"identity": "Set Alignment to Identity",
                      "qform": "Initialize Alignment from Header Qform",
                      "sform": "Initialize Alignment from Header Sform",
                      "undo": "Undo Last Alignment"}


def test_controls_are_the_figs_and_the_arrows_manuals():
    tags = {c[0] for c in R.CONTROLS}
    assert set(manual.ARROW_BUTTONS) <= tags and set(manual.FIELD_TAGS) <= tags
    assert {c[0] for c in R.CONTROLS if c[1] == "pushbutton"} == set(manual.ARROW_BUTTONS)
    by_tag = {c[0]: c for c in R.CONTROLS}
    assert by_tag["sliceSlider"][3] == (15.8, 4.583333333333332, 28.8, 1.6666666666666665)
    # the axes start where the controls end (0.147 of the 53.9-character figure: 7.9 characters)
    assert abs(R.AXES_POSITION[1] * R.FIGURE_POSITION[3] - 7.908) < 0.01
    tops = [c[3][1] + c[3][3] for c in R.CONTROLS]
    assert max(tops) < R.AXES_POSITION[1] * R.FIGURE_POSITION[3]


# ----------------------------------------------------------------------------------------------
# the window's place in MATLAB's characters
# ----------------------------------------------------------------------------------------------
def test_figloc_round_trip():
    screen = (0, 0, 1440, 900)
    char = (7.0, 16.0)
    pos = [10.0, 2.0, 100.0, 50.0]
    x, y, w, h = R.figloc_geometry(pos, char, screen)
    assert (x, w, h) == (70.0, 700.0, 800.0)
    assert y == 900 - 32 - 800                       # from the bottom of the screen, y up
    np.testing.assert_allclose(R.geometry_figloc((x, y, w, h), char, screen), pos)
    # a second screen above/left of the primary one does not move MATLAB's origin
    np.testing.assert_allclose(R.geometry_figloc(R.figloc_geometry(pos, char, (0, 25, 1440, 875)),
                                                 char, (0, 25, 1440, 875)), pos)


def test_fit_geometry():
    avail = (0, 25, 1440, 850)
    assert R.fit_geometry((100, 100, 500, 400), avail) == (100, 100, 500, 400)
    assert R.fit_geometry((1200, 800, 500, 400), avail) == (940, 475, 500, 400)
    assert R.fit_geometry((-50, 0, 2000, 2000), avail, top_margin=28) == (0, 53, 1440, 822)


def test_valid_figloc():
    assert R.valid_figloc([1, 2, 3, 4]) and R.valid_figloc(np.array([[1.0, 2, 3, 4]]))
    for bad in (None, [], [1, 2, 3], [1, 2, 0, 4], [1, 2, np.nan, 4], "abcd",
                [[1, 2], [3, 4], [5, 6]]):
        assert not R.valid_figloc(bad), bad


def test_matlab_char_size_is_the_one_documented_constant(monkeypatch):
    """Figure positions (the .fig's, figloc.mrAlignGUI) convert with MATLAB's character -- one
    constant, an assumption until measured on the user's Mac (its docstring says how)."""
    assert R.matlab_char_size() == tuple(float(v) for v in R.MATLAB_CHAR_SIZE)
    assert all(v > 0 for v in R.matlab_char_size())
    monkeypatch.setattr(R, "MATLAB_CHAR_SIZE", (5.5, 14))
    assert R.matlab_char_size() == (5.5, 14.0)       # (read when called)


def test_saved_figloc_keeps_the_placed_size_at_the_windows_least():
    """File > Quit saves the window's place in MATLAB's characters; a width (height) the window
    has only because its controls need more than the .fig's 99.8 characters is saved as the one
    it was placed with -- its top left corner kept --, so MATLAB's window keeps its size."""
    screen = (0, 0, 1440, 900)
    char = (5.0, 13.0)
    placed = list(R.FIGURE_POSITION)                 # 99.8 x 53.9 characters: 499 x 700 pixels
    x, y = 300.0, 100.0
    own = R.geometry_figloc((x, y, 790, 700), char, screen)
    pos = R.saved_figloc((x, y, 790, 700), (790, 300), placed, char, screen)
    assert pos[2] == pytest.approx(placed[2])        # (not 790 / 5 = 158)
    assert pos[0] == pytest.approx(own[0]) and pos[3] == pytest.approx(own[3])
    assert pos[1] + pos[3] == pytest.approx(own[1] + own[3])      # the top edge kept
    # made larger by the user: its own size
    for g in ((x, y, 900, 700), (x, y, 790.0 + 5, 700)):
        assert R.saved_figloc(g, (790, 300), placed, char, screen) == pytest.approx(
            R.geometry_figloc(g, char, screen))
    # at its least height, placed lower: that height, the top edge kept
    pos = R.saved_figloc((x, y, 900, 400), (790, 400), [10, 5, 99.8, 20], char, screen)
    own = R.geometry_figloc((x, y, 900, 400), char, screen)
    assert pos[3] == pytest.approx(20) and pos[2] == pytest.approx(900 / 5)
    assert pos[1] + pos[3] == pytest.approx(own[1] + own[3])
    # placed at least as large (or nothing known): the window's own
    for p in ([10, 5, 200, 60], None, [1, 2], [1, 2, -3, 4]):
        assert R.saved_figloc((x, y, 790, 700), (790, 300), p, char, screen) == pytest.approx(
            R.geometry_figloc((x, y, 790, 700), char, screen)), p


# ----------------------------------------------------------------------------------------------
# the program's arguments (python -m mrpytools.align, mrpytools align)
# ----------------------------------------------------------------------------------------------
def test_main_refuses_a_missing_file_before_any_window(tmp_path, capsys):
    from mrpytools.align import app
    assert app.main([str(tmp_path / "nope.nii")]) == 1
    assert "no destination file" in capsys.readouterr().err
    (tmp_path / "vol.nii").write_bytes(b"")
    assert app.main([str(tmp_path / "vol.nii"), str(tmp_path / "nope.nii")]) == 1
    assert "no source file" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        app.main(["a.nii", "b.nii", "c.nii"])                  # (argparse: two at most)


def test_cli_align_subcommand(monkeypatch):
    from mrpytools import cli
    from mrpytools.align import app
    seen = []
    monkeypatch.setattr(app, "main", lambda argv=None: seen.append(argv) or 0)
    assert cli.main(["align"]) == 0
    assert cli.main(["align", "--read-only", "dest.nii"]) == 0
    assert cli.main(["align", "dest.nii", "src.nii"]) == 0
    assert seen == [[], ["--read-only", "dest.nii"], ["dest.nii", "src.nii"]]
