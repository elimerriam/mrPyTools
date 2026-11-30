"""Several mrLoadRet windows on one session (Window > New Window), without Qt: core/windows.py's
routing of a view's calls to its window, the asking window (also while a window's code waits in a
nested event loop, and never a disabled window when another can ask), busy windows, the per-window
widget values viewGet's GUI branches read, what New Window opens (mrOpenWindow('',[])), what
closing one of several windows does to the session, the job runner's stop (the window of a
running job closes while others stay), and Delete Scan with another window's view on the group
(its d reconciled, its current scan kept on its scan: core/viewset_analysis.py MATLAB_OTHER_VIEWS).
The windows here are plain objects with the attributes core/windows.py names; the Qt windows are
tested in tests/test_gui.py (two windows on the example session)."""

import queue
import threading
import time

import numpy as np
import pytest

from mrpytools.core import panels as P
from mrpytools.core.jobs import Job, JobRunner, Task, check_cancelled
from mrpytools.core.lastview import mr_open_window, mr_save_view
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.ui import UserInterface, use_ui
from mrpytools.core.view import delete_view, from_cell, new_view, view_get, view_set
from mrpytools.core.windows import WindowSet, WindowsUI, window_view
from mrpytools.io import nifti
from mrpytools.io import session as session_io
from mrpytools.io.matfile import MatStruct


class FakeWindow:
    """What core/windows.py asks of a window, recording the calls."""

    def __init__(self, name):
        self.name = name
        self.v = None
        self.gui_state = {}
        self.points = None
        self.reset()

    def reset(self):
        self.syncs = self.refreshes = 0
        self.interrogators, self.prompts, self.messages = [], [], []

    def __repr__(self):
        return f"<FakeWindow {self.name}>"

    def schedule_sync(self):
        self.syncs += 1

    def schedule_refresh(self):
        self.refreshes += 1

    def _update_interrogator(self, view_num, name):
        self.interrogators.append((view_num, name))

    def pick_points(self, prompt=""):
        self.prompts.append(prompt)
        return self.points

    def show_message(self, text):
        self.messages.append(text)


def _write_anat(path, shape):
    q = np.eye(4)
    h = MatStruct(pixdim=np.ones((8, 1)), xyzt_units=10.0, qform44=q, qform_code=1.0,
                  sform44=q.copy(), sform_code=1.0)
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape, order="F")
    nifti.write_nifti(str(path), data, h, "float32")


def _session(root, monkeypatch):
    """A synthetic session in ``root``: groups Raw (two scans of 4 x 5 x 3 voxels, 8 frames),
    MotionComp and Averages (empty), and two anatomies, a_anat (4 x 4 x 4) and b_anat
    (6 x 8 x 10). Open, without a view."""
    from _session_factory import make_session
    rng = np.random.default_rng(0)
    v = make_session(str(root), [rng.normal(100, 5, (4, 5, 3, 8)).astype(np.float32)
                                 for _ in range(2)], monkeypatch=monkeypatch)
    view_set(v, "newGroup", "MotionComp")       # (each saves the session's mrSession.mat)
    view_set(v, "newGroup", "Averages")
    (root / "Anatomy").mkdir(exist_ok=True)
    _write_anat(root / "Anatomy" / "b_anat.img", (6, 8, 10))
    _write_anat(root / "Anatomy" / "a_anat.img", (4, 4, 4))
    open_session(str(root))                     # (no view)
    return str(root)


@pytest.fixture
def two_windows(tmp_path, monkeypatch):
    """Two windows on a synthetic session, each with a view opened as Window > New Window opens
    one (mrOpenWindow('',[])), their WindowsUI installed as mlr.ui."""
    root = _session(tmp_path / "s", monkeypatch)
    w1, w2 = FakeWindow("w1"), FakeWindow("w2")
    ui = WindowsUI(w1)
    with use_ui(ui):
        w1.v = mr_open_window(last_view=None, figure=w1)
        ui.add_window(w2)
        w2.v = mr_open_window(last_view=None, figure=w2)
        w1.reset()
        w2.reset()
        yield ui, w1, w2, root
    mlr.reset()


# ------------------------------------------------------------------------------- the routing
def test_a_views_calls_go_to_its_window(two_windows):
    """mlrGuiSet(view, ...), refreshMLRDisplay(viewNum), mrInterrogator's updateInterrogator and
    getpts act on the view's own figure (MLR.views{viewNum}.figure); a view without a window
    (a script's) has nothing to update; no view: the asking window; a closed window gets
    nothing."""
    ui, w1, w2, _ = two_windows
    mlr.gui_set(w2.v, "nScans", 2)
    assert (w1.syncs, w2.syncs) == (0, 1)
    mlr.refresh_display(1)
    mlr.refresh_display(2.0)                    # (a view number as MATLAB holds it)
    assert (w1.refreshes, w2.refreshes) == (1, 1)
    mlr.update_interrogator(2, "glmPlot")
    assert w2.interrogators == [(2, "glmPlot")] and w1.interrogators == []
    w2.points = [[1.0, 2.0], [3.0, 4.0]]
    pts = mlr.ui.get_points(w2.v, "pick two")
    assert pts.shape == (2, 2) and pts[1, 0] == 3.0
    assert w2.prompts == ["pick two"] and w1.prompts == []
    v3 = new_view()                             # a script's view: no window
    mlr.gui_set(v3, "nScans", 2)
    mlr.refresh_display(v3.view_num)
    mlr.update_interrogator(v3.view_num, "x")
    assert mlr.ui.get_points(v3) is None and w1.prompts == []
    assert (w1.syncs, w2.syncs, w1.refreshes, w2.refreshes) == (0, 1, 1, 1)
    with ui.windows.acting(w2):
        mlr.gui_set(None, "nScans", 2)
        mlr.refresh_display()
    assert (w1.syncs, w2.syncs, w1.refreshes, w2.refreshes) == (0, 2, 1, 2)
    ui.remove_window(w2)                        # closed: its view's calls reach nothing
    mlr.gui_set(w2.v, "nScans", 2)
    mlr.refresh_display(2)
    assert (w2.syncs, w2.refreshes) == (2, 2)
    assert ui.window_of(w1.v) is w1 and ui.window_of(w2.v) is None


def test_viewget_gui_branches_read_the_views_window(two_windows):
    """viewGet's GUI branches read guidata(view.figure): each window's widget values for its
    view; a view without a window reads the no-GUI branch; gui/logic.py update_gui_state keeps
    the view's window's."""
    from mrpytools.gui import logic as L
    ui, w1, w2, _ = two_windows
    w1.gui_state["alphaSlider"] = 0.25
    w2.gui_state["alphaSlider"] = 0.75
    assert view_get(w1.v, "alpha") == 0.25 and view_get(w2.v, "alpha") == 0.75
    w2.gui_state["colorBlendingPopup"] = "Additive"
    assert view_get(w2.v, "colorBlending") == "Additive"
    assert view_get(w1.v, "colorBlending") == "Alpha blend"
    v3 = new_view()
    assert ui.view_gui_state(v3) is None and view_get(v3, "colorBlending") == "Alpha blend"
    gs = L.update_gui_state(w2.v, True, 1)
    assert gs is w2.gui_state and gs["clipAcrossOverlays"] is True
    assert "clipAcrossOverlays" not in w1.gui_state
    assert L.update_gui_state(v3, True, 1) is not ui.gui_state      # (kept nowhere)
    assert ui.gui_state is None


def test_without_windows_the_interface_keeps_one_state():
    """A WindowsUI with no window (a QtUI that only shows graph windows) behaves as the base
    interface: its own widget values, nothing to update, no asking window."""
    ui = WindowsUI()
    assert ui.window is None and not ui.windows
    assert ui.view_gui_state(None) is None
    assert ui.view_gui_state(None, create=True) == {} and ui.gui_state == {}
    ui.gui_set(None, "nScans", 1)
    ui.refresh_display(1)
    assert ui.get_points(None) is None
    assert UserInterface().view_gui_state(None) is None


def test_a_change_of_the_session_reaches_every_window(two_windows):
    """viewSet's session-level cases call mlrGuiSet for every live view: a group added in one
    window shows in the other's group popup (the window resyncs from the view)."""
    ui, w1, w2, _ = two_windows
    view_set(w1.v, "newGroup", "Concatenation")
    assert w1.syncs >= 1 and w2.syncs >= 1
    assert view_get(w2.v, "groupNames")[-1] == "Concatenation"
    w1.reset()
    w2.reset()
    view_set(w2.v, "curGroup", 1)                # (only the view's own window)
    assert w2.syncs >= 1 and w1.syncs == 0


def test_the_asking_window():
    """Dialogs, warnings and errors belong to the window whose code runs (acting, nested), else
    the window system's active one, else the one activated last, else the first opened; a
    closed window is skipped; the heir of a closing window."""
    w1, w2, w3 = FakeWindow("w1"), FakeWindow("w2"), FakeWindow("w3")
    ws = WindowSet([w1, w2])
    assert len(ws) == 2 and w1 in ws and w3 not in ws and None not in ws
    assert ws.current() is w1
    ws.activated(w2)
    assert ws.current() is w2 and ws.current(active=w1) is w1
    ws.activated(w3)                            # (not one of them: ignored)
    assert ws.current() is w2
    with ws.acting(w1):
        assert ws.current(active=w2) is w1
        with ws.acting(w2):
            assert ws.current(active=w1) is w2
        assert ws.current() is w1
    assert ws.current() is w2
    ws.add(w3)
    ws.add(w3)
    assert list(ws) == [w1, w2, w3] and ws.others(w2) == [w1, w3]
    assert ws.heir(w1) is w2 and ws.heir(w2) is w3 and ws.heir(w2, active=w1) is w1
    ws.remove(w2)
    assert ws.current() is w1                   # (the one activated last closed)
    with ws.acting(w2):
        assert ws.current() is w1               # (a closed window does not ask)
    assert ws.heir(w1) is w3
    ws.remove(w3)
    assert ws.heir(w1) is None and ws.window_of(None) is None
    ws.remove(w1)
    assert ws.current() is None and not ws
    ui = WindowsUI(w1)
    ui.add_window(w2)
    assert ui.window is w1
    with ui.windows.acting(w2):
        assert ui.window is w2


def test_window_view_names_a_view(two_windows):
    ui, w1, w2, _ = two_windows
    assert window_view(1) is w1.v and window_view(2.0) is w2.v and window_view(w2.v) is w2.v
    assert window_view(0) is None and window_view(9) is None and window_view(None) is None
    assert window_view(True) is None and window_view("1") is None
    assert window_view(float("nan")) is None


# ------------------------------------------------- nested event loops: suspended and busy windows
class BusyWindow(FakeWindow):
    """A FakeWindow that can be disabled (Qt's isEnabled: a window floating a dialog is) and say
    that a command of its is half-way (MainWindow.in_command)."""

    def __init__(self, name):
        super().__init__(name)
        self.enabled = True
        self.commands = 0

    def isEnabled(self):  # noqa: N802
        return self.enabled

    def in_command(self):
        return self.commands > 0


def test_a_window_waiting_in_a_nested_loop_asks_no_more():
    """A window whose code waits in a nested event loop (getpts, a floating dialog, a progress
    bar: WindowSet.suspended) no longer asks for what runs inside the loop: another window's
    code asks for itself, anything else is asked by the active window -- not by a disabled one
    (a dialog parented to it would be disabled too) --; after the loop the waiting code asks
    again. Barriers nest; a closed window is skipped."""
    w1, w2, w3 = BusyWindow("w1"), BusyWindow("w2"), BusyWindow("w3")
    ws = WindowSet([w1, w2])
    with ws.acting(w1):
        assert ws.current(active=w2) is w1
        with ws.suspended():
            assert ws.current(active=w2) is w2          # (not the suspended w1)
            assert ws.current() is w1                   # (no active window: the first opened)
            w1.enabled = False                          # (it floats a dialog)
            assert ws.current() is w2 and ws.current(active=w1) is w2
            with ws.acting(w2):                         # w2's handler runs inside the loop
                assert ws.current(active=w1) is w2
                with ws.suspended():                    # ... and waits in a loop of its own
                    w2.enabled = False
                    assert ws.current() is w1           # (none can take a dialog: the first)
                    w2.enabled = True
                    assert ws.current(active=w2) is w2
                assert ws.current() is w2
            w1.enabled = True
            assert ws.current(active=w2) is w2
        assert ws.current(active=w2) is w1              # the loop ended: w1's code again
    assert ws._acting == [] and ws.current() is w1
    ws.add(w3)
    ws.activated(w3)
    with ws.acting(w1), ws.suspended():
        assert ws.current() is w3                       # (the one activated last)
        ws.remove(w3)
        assert ws.current() is w1
    ui = WindowsUI(w1)
    ui.add_window(w2)
    with ui.windows.acting(w1), ui.windows.suspended():
        assert ui.window is w1                          # (WindowsUI has no active window)
        w1.enabled = False
        assert ui.window is w2


def test_busy_windows():
    """A window is busy while its code is on the acting stack -- its command suspended in a
    nested loop, under which another window's code runs -- or it says a command of its is
    half-way (in_command: MainWindow's counted commands, floating dialogs, point picking).
    Quitting, closing it and the other windows' session commands refuse then
    (gui/mainwindow.py); a closed window is never busy."""
    w1, w2 = BusyWindow("w1"), BusyWindow("w2")
    plain = FakeWindow("plain")                         # (no in_command: busy only when acting)
    ws = WindowSet([w1, w2, plain])
    assert ws.busy_window() is None and not ws.is_busy(w1) and not ws.is_busy(plain)
    with ws.acting(w1):
        with ws.suspended():
            assert ws.is_busy(w1) and not ws.is_busy(w2)
            with ws.acting(w2):                         # w2's command asks: is another busy?
                assert ws.busy_window(exclude=w2) is w1 and ws.busy_window(exclude=w1) is w2
    assert ws.busy_window() is None
    w2.commands = 1                                     # (e.g. a dialog floating beside it)
    assert ws.busy_window() is w2 and ws.busy_window(exclude=w2) is None
    with ws.acting(plain):
        assert ws.is_busy(plain) and ws.busy_window(exclude=w2) is plain
    ws.remove(w2)
    assert not ws.is_busy(w2) and ws.busy_window() is None
    ui = WindowsUI(w1)
    assert ui.busy_window() is None
    w1.commands = 2
    assert ui.busy_window() is w1 and ui.busy_window(exclude=w1) is None


# ------------------------------------------------- Delete Scan with another window on the group
def _three_scans(root, monkeypatch):
    """A synthetic session in ``root`` with three scans of group Raw (run01-03.nii, means 100,
    200 and 300) and two windows' views on it, each with a timeSeriesStats analysis whose d
    tags its scans (run01, run02, run03). Returns (ui, w1, w2)."""
    from _session_factory import make_session
    from mrpytools.analysis.tsstats import time_series_stats
    from mrpytools.core.viewset_analysis import _set_analysis_field
    datas = [np.full((4, 5, 3, 8), 100.0 * (k + 1), np.float32) for k in range(3)]
    make_session(str(root), datas, monkeypatch=monkeypatch)
    open_session(str(root))                     # (no view)
    w1, w2 = FakeWindow("w1"), FakeWindow("w2")
    ui = WindowsUI(w1)
    with use_ui(ui):
        w1.v = mr_open_window(last_view=None, figure=w1)
        ui.add_window(w2)
        w2.v = mr_open_window(last_view=None, figure=w2)
        for v in (w1.v, w2.v):
            view_set(v, "curGroup", 1)
            time_series_stats(v, scan_list=[1, 2, 3], default_params=True, save=False)
            _set_analysis_field(v, 1, "d", [MatStruct(tag=f"run0{k}") for k in (1, 2, 3)])
    return ui, w1, w2


def _d_tags(v):
    """The tags of the d of the view's current analysis, scan by scan (viewGet d)."""
    return [getattr(view_get(v, "d", s), "tag", None)
            for s in range(1, int(view_get(v, "nScans")) + 1)]


def _mean_overlay(v, scan):
    return float(np.nanmean(np.asarray(view_get(v, "overlayData", scan, 1), float)))


def test_delete_scan_keeps_the_other_windows_view_right(tmp_path, monkeypatch):
    """Delete Scan in one window while another window's view shows the same group (viewSet
    deleteScan, viewSet.m:670-692 and reconcileAnalyses' other views, :2560-2585). FIX (default,
    core/viewset_analysis.py MATLAB_OTHER_VIEWS): the other view's analysis d is reconciled with
    its params -- viewGet d of a scan gives that scan's, as the calling view's does -- and its
    current scan moves as the calling view's does (one back when after the deleted scan or the
    last): it shows the scan it showed, and never one past the end."""
    ui, w1, w2 = _three_scans(tmp_path / "s", monkeypatch)
    v1, v2 = w1.v, w2.v
    with use_ui(ui):
        view_set(v2, "curScan", 3)                     # run03
        assert _mean_overlay(v2, 3) == 300.0
        view_set(v1, "deleteScan", 1)                  # window 1 deletes run01
        assert [view_get(v2, "tseriesFile", s) for s in (1, 2)] == ["run02.nii", "run03.nii"]
        assert _d_tags(v1) == ["run02", "run03"] and _d_tags(v2) == ["run02", "run03"]
        assert view_get(v2, "curScan") == 2 and view_get(v2, "tseriesFile") == "run03.nii"
        assert [_mean_overlay(v2, s) for s in (1, 2)] == [200.0, 300.0]
        view_set(v2, "curScan", 2)
        view_set(v1, "deleteScan", 2)                  # run03: window 2's current scan
        assert view_get(v2, "nScans") == 1 and view_get(v2, "curScan") == 1
        assert _d_tags(v2) == ["run02"] and view_get(v2, "d").tag == "run02"
        assert w2.syncs > 0                            # (its window resyncs: mlrGuiSet / curScan)
        view_set(v1, "deleteScan", 1)                  # the last scan: both on scan 0
        assert view_get(v2, "nScans") == 0 and view_get(v2, "curScan") == 0 == view_get(v1, "curScan")
    mlr.reset()


def test_delete_scan_other_views_as_matlab(tmp_path, monkeypatch):
    """MATLAB_OTHER_VIEWS = True reproduces MATLAB: the other view's params are reconciled
    without its d (viewSet.m:2569-2570), so viewGet d of scan 1 still gives the deleted run01's
    -- eventRelatedPlot / glmPlot would plot it -- and its current scan stays (mlrGuiSet nScans
    only), past the end after the deletion of its last scans."""
    from mrpytools.core import viewset_analysis
    monkeypatch.setattr(viewset_analysis, "MATLAB_OTHER_VIEWS", True)
    ui, w1, w2 = _three_scans(tmp_path / "s", monkeypatch)
    v1, v2 = w1.v, w2.v
    with use_ui(ui):
        view_set(v2, "curScan", 3)
        view_set(v1, "deleteScan", 1)
        assert _d_tags(v1) == ["run02", "run03"]       # (the calling view's: reconciled)
        assert _d_tags(v2) == ["run01", "run02"]       # (the old numbering: run01 is gone)
        assert view_get(v2, "curScan") == 3 and view_get(v2, "nScans") == 2
        assert [_mean_overlay(v2, s) for s in (1, 2)] == [200.0, 300.0]   # (overlays follow)
    mlr.reset()


# ---------------------------------------------------------------------- New Window and closing
def test_new_window_opens_a_view_without_mrlastview(tmp_path, monkeypatch):
    """Window > New Window is mrOpenWindow('',[]) (mrLoadRetGUI.m:1777): a new view (the next
    view number) with the new window as its figure, the plugins' installs run for it, and no
    mrLastView.mat: the first anatomy, coronal at its middle slice, the last group, no analyses
    or ROIs, all perimeter with labels. The first window's view is left as it was, and only the
    new window is told to draw."""
    from mrpytools.plugins.registry import register_view_install
    root = _session(tmp_path / "s", monkeypatch)
    installs = []
    register_view_install(lambda v: installs.append((v.view_num, v.s.figure)), name="probe")
    w1, w2 = FakeWindow("w1"), FakeWindow("w2")
    ui = WindowsUI(w1)
    with use_ui(ui):
        v1 = mr_open_window(figure=w1)          # (no mrLastView.mat here either)
        view_set(v1, "curGroup", 1)
        view_set(v1, "newROI", MatStruct(name="r1", voxelSize=np.array([[1.0, 1.0, 1.0]]),
                                         xform=np.eye(4), coords=np.array([[1.0], [2.0], [3.0],
                                                                           [1.0]]),
                                         color="blue"))
        ui.add_window(w2)
        w1.reset()
        v2 = mr_open_window("", None, figure=w2)
        assert v2.view_num == 2 and v2.s.figure is w2 and mlr.views[1] is v2
        assert view_get(v2, "baseNames") == ["a_anat"]
        assert view_get(v2, "sliceOrientation") == 2 and view_get(v2, "curSlice") == 2
        assert view_get(v2, "curGroup") == 3 and view_get(v2, "groupName") == "Averages"
        assert view_get(v2, "numberofAnalyses") == 0 and view_get(v2, "numberofROIs") == 0
        assert view_get(v2, "showROIs") == "all perimeter" and view_get(v2, "labelROIs") == 1
        assert view_get(v1, "curGroup") == 1 and view_get(v1, "roiNames") == ["r1"]
        assert installs == [(1, w1), (2, w2)]
        assert w2.refreshes >= 1 and w1.refreshes == 0 and w1.syncs == 0
    mlr.reset()
    assert root


def test_closing_one_window_deletes_its_view_and_keeps_the_session(two_windows):
    """What MainWindow.closeEvent does to the session: one of several windows deletes its view
    (deleteView -- its panels go, with a 'removed' event --) and the session stays open for the
    others; the last one saves its view as mrLastView.mat (mrSaveView: its panels only) and
    closes the session."""
    ui, w1, w2, root = two_windows
    p1 = P.add_panel(w1.v, "Panel one", 0.25)
    p2 = P.add_panel(w2.v, "Panel two", 0.25)
    events = []
    listener = events.append
    P.add_listener(listener)
    try:
        v1, v2 = w1.v, w2.v
        ui.remove_window(w2)
        w2.reset()                              # (add_panel told it: mlrGuiSet 'addPanel')
        delete_view(v2)
        assert mlr.is_open and mlr.views[1] is None and mlr.live_views() == [v1]
        assert P.view_panels(v1) == [p1] and not any(p is p2 for p in mlr.panels)
        assert [e.panel for e in events if e.kind == "removed"] == [p2]
        assert view_get(v1, "nScans") == 0 and view_get(v1, "groupName") == "Averages"
        mlr.gui_set(v2, "nScans", 1)
        assert w2.syncs == 0
        view_set(v1, "curGroup", 1)
        assert mr_save_view(v1).endswith("mrLastView.mat")
        saved, settings = session_io.load_last_view(root)
        assert saved.viewNum == 1.0 and saved.curGroup == 1.0 and saved.figure is None
        assert [str(from_cell(p)[0]) for p in from_cell(settings.panels)] == ["Panel one"]
        ui.remove_window(w1)
        close_session()
        assert not mlr.is_open and [e.panel for e in events if e.kind == "removed"] == [p2, p1]
    finally:
        P.remove_listener(listener)


# --------------------------------------------------------- the job runner the windows share
class _Loop:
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


def test_job_runner_stop_cancels_the_job_and_keeps_the_runner(headless_ui):
    """The window of the view a job computes for closes while other windows stay: JobRunner.stop
    cancels the job and waits for its worker -- nothing installed, 'cancelled' told --, and the
    runner takes the next job (shutdown would refuse it)."""
    loop, states, installed = _Loop(), [], []
    started = threading.Event()

    def endless(job, progress, cancelled):
        started.set()
        while True:
            check_cancelled(cancelled)
            time.sleep(0.005)

    runner = JobRunner(loop.post, on_state=lambda task, state, msg: states.append((state, msg)),
                       min_interval=0)
    task = Task("fakeAnalysis", "view 2", Job(group_name="Raw"), endless,
                lambda v, r: installed.append(r))
    job = runner.submit(task)
    assert started.wait(10)
    assert runner.stop(10) and not job.running and not runner.busy
    assert states == [("started", None), ("cancelled", "fakeAnalysis cancelled")]
    loop.run_until(lambda: loop.q.empty())      # (what the worker still posted is ignored)
    assert installed == [] and job.outcome == "cancelled"
    assert runner.stop(1)                       # (nothing running: nothing to do)
    job2 = runner.submit(Task("next", "view 1", Job(group_name="Raw"),
                              lambda job, p, c: 7,
                              lambda v, r: installed.append((v, r)) or (v, r)))
    loop.run_until(lambda: not runner.busy)
    assert job2.outcome == "finished" and installed == [("view 1", 7)]
    assert states[-1] == ("finished", "next done")


# ------------------------------------------------------------------- window_method (signals)
def _pyside_call(slot, *signal_args):
    """How PySide6 calls a Python slot (a bound method of a function): it gives it as many of the
    signal's arguments as the function's code takes -- co_argcount, less one for the bound self
    -- and none to a ``*args`` function. The user's GUI run of 2026-11-30 showed it: a ``*args``
    wrapper connected to QAction.triggered(bool) got no ``checked``."""
    code = slot.__func__.__code__
    return slot(*signal_args[:code.co_argcount - 1])


def test_window_method_keeps_a_fixed_signature_for_signals():
    """core/windows.py window_method: a fixed-signature method keeps its positional parameters
    (names too: keyword calls work), so a Qt signal connected to it straight gives it its
    arguments -- Plots > Interrogate Overlay's triggered(bool) reached _set_interrogate without
    'on' and the action did nothing; the interrogator popup's activated(int) the same. A method
    with defaults or *args keeps a *args wrapper (explicit calls only, or a lambda)."""
    import inspect
    from mrpytools.core.windows import window_method

    class Win:
        def __init__(self):
            self.acting, self.calls = [], []

        def _acting(self):
            win = self

            class _Ctx:
                def __enter__(self_):
                    win.acting.append(True)

                def __exit__(self_, *exc):
                    win.acting.pop()
            return _Ctx()

        @window_method
        def toggle(self, on):
            self.calls.append(("toggle", on, list(self.acting)))
            return on

        @window_method
        def chosen(self, index):
            self.calls.append(("chosen", index))

        @window_method
        def plain(self):
            self.calls.append(("plain", list(self.acting)))

        @window_method
        def two(self, which, value):
            self.calls.append(("two", which, value))

        @window_method
        def with_default(self, fn, done=None):
            self.calls.append(("with_default", fn, done))

        @window_method
        def varargs(self, fn, *args):
            self.calls.append(("varargs", fn, args))

    w = Win()
    assert _pyside_call(w.toggle, True) is True                 # triggered(bool)
    _pyside_call(w.chosen, 3)                                    # activated(int)
    _pyside_call(w.plain, True)                                  # a signal's extra argument dropped
    w.two(which="rotate", value=30.0)                            # keyword calls keep working
    w.with_default("f")
    w.with_default("f", done="msg")
    w.varargs("g", 1, 2)
    assert w.calls == [("toggle", True, [True]), ("chosen", 3), ("plain", [True]),
                       ("two", "rotate", 30.0), ("with_default", "f", None),
                       ("with_default", "f", "msg"), ("varargs", "g", (1, 2))]
    assert w.acting == []
    assert list(inspect.signature(Win.toggle).parameters) == ["self", "on"]
    assert Win.toggle.__name__ == "toggle" and Win.toggle.__wrapped__.__name__ == "toggle"


def test_signals_reach_window_methods_with_their_arguments():
    """In gui/mainwindow.py a signal with arguments is connected to a @_in_window method only if
    that method has a fixed signature (window_method keeps it), or through a lambda: the source is
    read as text (Qt cannot run in the sandbox) -- every ``.connect(self.<name>)`` and every menu
    item made with ``act(..., self.<name>, ...)`` whose <name> is decorated."""
    import os
    import re
    path = os.path.join(os.path.dirname(__file__), os.pardir, "src", "mrpytools", "gui",
                        "mainwindow.py")
    src = open(path, encoding="utf-8").read()
    decorated = dict(re.findall(r"@_in_window\s*\n\s*def (\w+)\(self([^)]*)\)", src))
    assert {"_set_interrogate", "_interrogator_chosen", "_interrogate_coords"} <= set(decorated)
    connected = set(re.findall(r"\.connect\(self\.(\w+)\)", src))
    connected |= set(re.findall(r"\bact\([^\n]*?,\s*self\.(\w+)\s*[,)]", src))
    bad = [name for name in sorted(connected & set(decorated))
           if "=" in decorated[name] or "*" in decorated[name]]
    assert not bad, f"signals connected straight to *args wrappers: {bad}"
