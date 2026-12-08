"""Qt-free tests of mrDispOverlay's port (analysis/dispoverlay.py) beyond its MATLAB reference
(tests/test_dispoverlay_reference.py) and the older tests in tests/test_projection.py: MATLAB's
option strings (evalargs), the decisions -- whether a window opens (display_mode), whether the
call waits for it (event_loop_plan, ipython_state with a fake IPython, _after_install with a
fake window side), what Ctrl-C does while it waits (_Interrupts) --, every refusal before the
window opens, the window path with a fake GUI backend (the window's view, a second call,
get_mlr_view, a view passed in, show=True with a save name, wait_for_windows), read-only kept
for the folder when the session closes (core/mlr.py; core/view.py delete_view's keep_session),
the behaviour without PySide6, the maps read from files (load_overlay_maps, File > Import >
Overlay's reader), and the terminal command ``mrpytools disp-overlay``'s arguments, checks, save
path and window-failure path. The real window is tests/test_gui.py's (end of the file)."""

import argparse
import os
import sys
import threading
import types

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools import cli
from mrpytools.analysis import dispoverlay as D
from mrpytools.analysis.dispoverlay import (display_mode, evalargs, event_loop_plan,
                                            get_mlr_view, ipython_state, load_overlay_maps,
                                            map_name, mr_disp_overlay, mrDispOverlay,
                                            getMLRView, wait_for_windows)
from mrpytools.core.mlr import (ReadOnlySessionError, close_session, mlr, open_session,
                                read_only_folders)
from mrpytools.core.view import delete_view, new_view, view_get, view_set
from mrpytools.core.viewget_analysis import MatlabError
from mrpytools.io import matfile, nifti
from mrpytools.io.matfile import MatStruct, as_list, is_empty
from mrpytools.mlab import cell_items, cell_row, hot

DIMS = (4, 5, 3)
PIX = (2.0, 2.0, 3.0)


@pytest.fixture(autouse=True)
def _logging_put_back():
    """``mrpytools disp-overlay`` configures the log (stderr and the log file) as the GUI does:
    undone after each test, as tests/test_cli.py does."""
    yield
    from mrpytools.core.ui import reset_logging
    reset_logging()


@pytest.fixture
def sess(tmp_path, monkeypatch):
    """A synthetic session (two scans of 4 x 5 x 3) and a view on group 1; mlr reset
    afterwards."""
    rng = np.random.default_rng(5)
    v = make_session(str(tmp_path), [rng.normal(100, 5, DIMS + (6,)).astype(np.float32)
                                     for _ in range(2)], monkeypatch=monkeypatch)
    mlr.reset_hooks()                     # (make_session silenced mlr.warn for mrInit)
    yield v, str(tmp_path)
    mlr.reset()


def _tree(root):
    """Every file and folder under ``root``: {relative path: (size, mtime_ns)}."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            p = os.path.join(dirpath, name)
            st = os.lstat(p)
            out[os.path.relpath(p, root)] = (st.st_size, st.st_mtime_ns)
    return out


# ----------------------------------------------------------------------------------------------
# evalargs and the options
# ----------------------------------------------------------------------------------------------
def test_evalargs_follows_matlabs_rules():
    assert evalargs(["overlayName=my map"]) == [("overlayName", "my map")]
    (name, value), = evalargs(["range=[0 1]"])
    assert name == "range" and np.array_equal(value, [[0.0, 1.0]])
    assert evalargs(["clip=-1"]) == [("clip", -1.0)]
    assert evalargs(["overlayName='q map'"]) == [("overlayName", "q map")]
    assert evalargs(["interrogator=timecoursePlot"]) == [("interrogator", "timecoursePlot")]
    # a name takes the next argument, whatever it is -- a text holding an '=' too
    # (alwaysUseNextArg); a name last alone is 1; what is no text and no value is skipped
    m = np.ones((2, 2))
    out = evalargs([5, "cmap", m, "overlayName", "saveName=x", "params.x", 3, "last"])
    assert [n for n, _ in out] == ["cmap", "overlayName", "params.x", "last"]
    assert out[0][1] is m and out[1][1] == "saveName=x" and out[2][1] == 3 and out[3][1] == 1.0
    with pytest.raises(ValueError, match="nothing after the '='"):
        evalargs(["saveName="])


def test_option_strings_and_keywords_together(sess, headless_ui):
    v, _ = sess
    m = np.arange(60, dtype=float).reshape(DIMS)
    _, a = mr_disp_overlay([m, -m], 1, 1, v, "overlayNames", ["a", "b"], "range", [0, 1],
                           "colormapType", "normal", "colormapType=setRangeToMaxAroundZero",
                           "params.x", 2, "params.y=3", clip=[0.5, 1], overlay_name="ignored")
    o = as_list(a.overlays)
    assert [x.name for x in o] == ["a", "b"]
    assert all(x.colormapType == "setRangeToMaxAroundZero" for x in o)       # the last wins
    np.testing.assert_array_equal(o[1].range, [[0, 1]])
    np.testing.assert_array_equal(o[1].clip, [[0.5, 1]])                     # (a keyword)
    assert o[0].params.x == 2 and o[0].params.y == 3 and o[0].params.scanNum == 1
    # 'params', s then 'params.x': a copy of s gets the field (MATLAB's value semantics)
    s = MatStruct(a=1.0)
    _, a = mr_disp_overlay(m, 2, 1, v, "params", s, "params.x", 5, overlayName="p")
    p = as_list(a.overlays)[-1].params
    assert p.a == 1 and p.x == 5 and "x" not in s
    # an empty value is no value (ieNotDefined): the defaults
    _, a = mr_disp_overlay(m, 1, 1, v, "range", [], saveName="", overlayName="e")
    np.testing.assert_array_equal(as_list(a.overlays)[-1].range, [[0, 59]])
    assert a.name == "mrDispOverlayAnal"                                      # (not saved)


def test_unknown_options(sess, headless_ui):
    v, _ = sess
    m = np.ones(DIMS)
    with pytest.raises(TypeError, match="unknown option"):
        mr_disp_overlay(m, 1, 1, v, colormaptype="x")
    mr_disp_overlay(m, 1, 1, v, "foo=3", "scanNum", 2, overlayName="u")
    said = headless_ui.messages
    assert ("(mrDispOverlay) foo is not an option of mrDispOverlay: ignored (MATLAB's evalargs "
            "sets a variable foo that mrDispOverlay does not read)") in said
    assert any(s.startswith("(mrDispOverlay) scanNum is an argument of MATLAB's mrDispOverlay")
               and s.endswith("give the scans as the second argument") for s in said)
    assert view_get(v, "curScan") == 1                    # (the argument, not the string)


def test_names_values_and_colormap_names(sess, headless_ui):
    v, _ = sess
    m = np.ones(DIMS)
    _, a = mr_disp_overlay([m, m], 1, 1, v, overlayNames="abc")      # one text: one name
    assert [o.name for o in a.overlays] == ["abc", "abc2"]
    _, a = mr_disp_overlay(m, 1, 1, v, overlayName=7)                 # a number: num2str
    assert as_list(a.overlays)[-1].name == "x7"
    from mrpytools.core.colormaps import eval_colormap
    _, a = mr_disp_overlay(m, 1, 1, v, overlayName="j", cmap="jet")    # a name (port only)
    np.testing.assert_array_equal(as_list(a.overlays)[-1].colormap, eval_colormap("jet", 256))
    # mrTools' grays-then-colours colormaps by name: 0 grays and 256 colours (name(256), viewSet
    # 'overlayCmap''s evaluation, gives 256 grays and 96 colours: a mostly grey overlay)
    from mrpytools.core.colormaps import red_green_cmap, rygb_cmap
    _, a = mr_disp_overlay(m, 1, 1, v, overlayName="rg", cmap="redGreenCmap")
    np.testing.assert_array_equal(as_list(a.overlays)[-1].colormap, red_green_cmap(0, 256))
    assert eval_colormap("redGreenCmap", 256).shape == (352, 3)       # (what it was)
    _, a = mr_disp_overlay(m, 1, 1, v, overlayName="ry", cmap="rygbCmap")  # (needs numColors)
    np.testing.assert_array_equal(as_list(a.overlays)[-1].colormap, rygb_cmap(0, 256))
    with pytest.raises(TypeError, match="params must be a struct"):
        mr_disp_overlay(m, 1, 1, v, params=5)


def test_matlab_names_and_no_arguments(capsys):
    assert mrDispOverlay is mr_disp_overlay and getMLRView is get_mlr_view
    assert mr_disp_overlay(np.ones(2)) == (None, None)
    out = capsys.readouterr().out
    assert out.startswith("v, analysis = mr_disp_overlay(overlay, scan_num, group_num")
    assert "Where the overlays go -- the window" in out and "Differences from MATLAB" in out
    assert get_mlr_view(1) is None
    assert capsys.readouterr().out.startswith("v = get_mlr_view()")


# ----------------------------------------------------------------------------------------------
# the decisions
# ----------------------------------------------------------------------------------------------
def test_display_mode(sess):
    v, _ = sess
    assert display_mode(None) == D.WINDOW
    assert display_mode(None, "saved") == D.TEMPORARY                 # (MATLAB's own rule)
    assert display_mode(None, "") == D.WINDOW                         # (ieNotDefined)
    assert display_mode(None, show=False) == D.TEMPORARY              # (MATLAB's nargout >= 2)
    assert display_mode(None, "saved", show=True) == D.WINDOW
    assert display_mode(v) == D.HIDDEN and display_mode(v, "saved", show=False) == D.HIDDEN
    with pytest.raises(ValueError, match="has no window"):
        display_mode(v, show=True)
    v.s.figure = object()                                             # a window's view
    assert display_mode(v) == display_mode(v, show=False) == D.REFRESH


def test_event_loop_plan():
    plan = event_loop_plan
    for block in (None, True, False):
        assert plan(block, loop_running=True, ipython="off") == D.RUNNING  # never a 2nd loop
    assert plan(True, ipython="qt") == D.BLOCK and plan(False) == D.RETURN
    assert plan(ipython="qt") == D.IPYTHON
    assert plan(ipython="off") == D.ENABLE
    for state in (None, "other", "script"):
        assert plan(ipython=state) == D.BLOCK


def _fake_ipython(monkeypatch, loop=None, interact=None, shell=True):
    mod = types.ModuleType("IPython")
    if shell:
        app = types.SimpleNamespace(interact=interact) if interact is not None else None
        sh = types.SimpleNamespace(active_eventloop=loop, parent=app, calls=[])

        def enable_gui(gui=None):
            sh.calls.append(gui)
            sh.active_eventloop = gui
        sh.enable_gui = enable_gui
        mod.get_ipython = lambda: sh
    else:
        mod.get_ipython = lambda: None
    monkeypatch.setitem(sys.modules, "IPython", mod)
    return mod


def test_ipython_state(monkeypatch):
    monkeypatch.delitem(sys.modules, "IPython", raising=False)
    assert ipython_state() is None
    _fake_ipython(monkeypatch, shell=False)
    assert ipython_state() is None                      # (imported, not running)
    for loop, state in ((None, "off"), ("inline", "off"), ("qt", "qt"), ("qt6", "qt"),
                        ("QT5", "qt"), ("tk", "other"), ("osx", "other"),
                        # ipykernel's names for matplotlib backends that run no GUI loop
                        ("nbagg", "off"), ("notebook", "off"), ("ipympl", "off"),
                        ("widget", "off"), ("webagg", "off"), ("agg", "off")):
        _fake_ipython(monkeypatch, loop)
        assert ipython_state() == state, loop
    _fake_ipython(monkeypatch, "qt", interact=False)    # ipython script.py: ends with the file
    assert ipython_state() == "script"
    _fake_ipython(monkeypatch, "qt", interact=True)
    assert ipython_state() == "qt"


# ----------------------------------------------------------------------------------------------
# after the install: return or wait (_after_install), Ctrl-C while waiting (_Interrupts)
# ----------------------------------------------------------------------------------------------
class _FakeSide:
    """gui/show.py's functions _after_install uses: loop_running, enable_ipython_qt and
    wait_for_windows -- recorded."""

    def __init__(self, running=False, enables=True):
        self.running, self.enables, self.calls = running, enables, []

    def loop_running(self):
        return self.running

    def enable_ipython_qt(self):
        self.calls.append("enable")
        if self.enables:
            sh = sys.modules["IPython"].get_ipython()
            sh.active_eventloop = "qt"
        return self.enables

    def wait_for_windows(self):
        self.calls.append("wait")


def test_after_install_returns_or_waits(monkeypatch, headless_ui):
    monkeypatch.delitem(sys.modules, "IPython", raising=False)
    side = _FakeSide()
    assert D._after_install(side, None, opened=True) and side.calls == ["wait"]   # a script
    side = _FakeSide()
    assert not D._after_install(side, False, opened=True) and side.calls == []
    # inside a running loop: never waits; block=True said so
    side = _FakeSide(running=True)
    assert not D._after_install(side, True, opened=True) and side.calls == []
    assert headless_ui.messages[-1].startswith("(mrDispOverlay) block=True not followed")
    # a call into a window's view waits only with block=True (block=True: also there)
    side = _FakeSide()
    assert not D._after_install(side, None, opened=False) and side.calls == []
    assert D._after_install(side, True, opened=False) and side.calls == ["wait"]
    # IPython with Qt's loop: returns; without a loop: Qt's turned on, returns
    _fake_ipython(monkeypatch, "qt")
    side = _FakeSide()
    assert not D._after_install(side, None, opened=True) and side.calls == []
    _fake_ipython(monkeypatch, None)
    side = _FakeSide()
    assert not D._after_install(side, None, opened=True) and side.calls == ["enable"]
    assert "Qt's event loop turned on in IPython" in headless_ui.messages[-1]


def test_after_install_cannot_turn_qt_on_in_ipython(monkeypatch, headless_ui):
    """IPython without an event loop whose enable_gui('qt') fails: the call waits as in a
    script, with a line saying so."""
    _fake_ipython(monkeypatch, None)
    side = _FakeSide(enables=False)
    assert D._after_install(side, None, opened=True)
    assert side.calls == ["enable", "wait"]
    assert headless_ui.messages[-1].startswith("(mrDispOverlay) Qt's event loop could not be "
                                               "turned on in IPython: waiting until the "
                                               "mrLoadRet window is closed")


def test_after_install_with_another_toolkits_loop(monkeypatch, headless_ui):
    """IPython running matplotlib's macosx loop ('osx', which pyplot turns on on a Mac): IPython
    refuses %gui qt while it runs, so the call waits -- and says how to get a live window."""
    _fake_ipython(monkeypatch, "osx")
    side = _FakeSide()
    assert D._after_install(side, None, opened=True) and side.calls == ["wait"]
    said = headless_ui.messages[-1]
    assert "another toolkit's event loop (osx)" in said and "refuses %gui qt" in said
    assert "%matplotlib qt before plotting" in said and "%gui (no argument: turns that loop " \
        "off) then %gui qt" in said
    side = _FakeSide()                                  # block=True: no advice, it waits
    n = len(headless_ui.messages)
    assert D._after_install(side, True, opened=True) and len(headless_ui.messages) == n


def test_ctrl_c_while_waiting():
    """The first Ctrl-C asks the windows to close (File > Quit, run by the event loop); when
    they stay open a line says so; a second Ctrl-C stops the wait; count > 0 makes the wait
    raise KeyboardInterrupt (gui/show.py wait_for_windows)."""
    later, said, stopped, quits = [], [], [], []

    def quit_windows():
        quits.append(1)
        return False                                    # (a dialog waits: they stay open)
    ints = D._Interrupts(later=later.append, quit_windows=quit_windows,
                         stop=lambda: stopped.append(1), say=said.append)
    ints(2, None)
    assert ints.count == 1 and len(later) == 1 and quits == [] and stopped == []
    assert said == ["\n(mrLoadRet) Ctrl-C: closing the mrLoadRet window(s) (File > Quit)"]
    later[0]()                                          # (the event loop runs the quit)
    assert quits == [1] and said[-1].startswith("(mrLoadRet) The window did not close") and \
        "once it is answered" in said[-1]
    ints(2, None)
    assert ints.count == 2 and stopped == [1] and len(later) == 1
    ok = D._Interrupts(later=lambda f: f(), quit_windows=lambda: True, stop=lambda: None,
                       say=said.append)
    n = len(said)
    ok()
    assert ok.count == 1 and len(said) == n + 1          # (closed: no second line)


# ----------------------------------------------------------------------------------------------
# the window path, with a fake GUI backend (the real one: tests/test_gui.py)
# ----------------------------------------------------------------------------------------------
class _FakeWindow:
    def __init__(self, read_only):
        self.v = None
        self.read_only = read_only


class _FakeBackend:
    """gui/show.py's functions: open_window makes a view whose figure is the 'window' (as
    MainWindow.open_view's mr_open_window does; ``restore`` installs an analysis into it, as
    mrLastView.mat's restore does), loop_running / enable_ipython_qt as given, wait_for_windows
    recorded -- when ``waited`` it closes the session as the window's closing does (mrQuit)."""

    def __init__(self, waited=False, restore=None, running=False):
        self.windows, self.waits, self.waited = [], 0, waited
        self.restore, self.running = restore, running

    def open_window(self, *, read_only=None, last_view="mrLastView.mat"):
        w = _FakeWindow(bool(mlr.read_only) if read_only is None else read_only)
        w.v = new_view()
        w.v.s.figure = w
        if self.restore is not None:
            view_set(w.v, "newAnalysis", self.restore.copy(deep=True))
        self.windows.append(w)
        return w

    def loop_running(self):
        return self.running

    def enable_ipython_qt(self):
        return False

    def wait_for_windows(self):
        self.waits += 1
        if self.waited:
            for w in mlr.live_views():
                w.s.figure = None
            close_session()


def _backend(monkeypatch, **kw):
    backend = _FakeBackend(**kw)
    monkeypatch.setattr(D, "_gui_backend", lambda quiet=False: backend)
    monkeypatch.delitem(sys.modules, "IPython", raising=False)
    return backend


def test_no_view_opens_the_window_and_installs_there(sess, headless_ui, monkeypatch):
    v, _ = sess
    backend = _backend(monkeypatch)
    m = np.arange(60, dtype=float).reshape(DIMS)
    w, a = mr_disp_overlay(m, 2, 1, block=False)
    win = backend.windows[0]
    assert w is win.v and backend.waits == 0
    assert view_get(w, "curScan") == 2 and view_get(w, "curGroup") == 1
    assert view_get(w, "overlayNames") == ["mrDispOverlay"] and a.name == "mrDispOverlayAnal"
    assert ("refresh_display", (w.view_num,), {}) in [(c.name, c.args, c.kwargs)
                                                      for c in headless_ui.calls]
    assert view_get(v, "analysisNames") in (None, [])          # the script's view untouched
    # get_mlr_view: the window's view
    assert get_mlr_view() is w
    # into that window: no new window, the window redrawn, no wait (block None)
    n_refresh = len(headless_ui.calls_to("refresh_display"))
    w2, _ = mr_disp_overlay(-m, 2, 1, get_mlr_view(), overlayName="minus")
    assert w2 is w and len(backend.windows) == 1 and backend.waits == 0
    assert view_get(w, "overlayNames") == ["mrDispOverlay", "minus"]
    assert len(headless_ui.calls_to("refresh_display")) == n_refresh + 1
    # block=True into the window's view: it waits too (10c) -- returning no view, as a call that
    # waited until the window closed (the fake's wait returns with it open)
    w2, _ = mr_disp_overlay(2 * m, 2, 1, get_mlr_view(), overlayName="twice", block=True)
    assert w2 is None and backend.waits == 1
    # a second call without a view opens another window, as MATLAB's mrLoadRet does; getMLRView
    # then returns the last one, with MATLAB's line
    w3, _ = mr_disp_overlay(m, 1, 1, block=False)
    assert len(backend.windows) == 2 and w3 is backend.windows[1].v
    assert get_mlr_view() is w3
    assert headless_ui.messages[-1] == "(getView) Multiple figures open, returning last one"


def test_a_call_that_waited_returns_no_view(sess, headless_ui, monkeypatch):
    backend = _backend(monkeypatch, waited=True)
    w, a = mr_disp_overlay(np.ones(DIMS), 1, 1)
    assert w is None and a.name == "mrDispOverlayAnal" and backend.waits == 1
    assert not mlr.is_open                                    # (closing the window: mrQuit)


def test_wait_for_windows(sess, headless_ui, monkeypatch):
    """The public wait: at once (False) when no window is open; otherwise gui/show.py's wait
    (True); never inside a running event loop (a line says so)."""
    backend = _backend(monkeypatch)
    assert wait_for_windows() is False and backend.waits == 0           # (no window)
    mr_disp_overlay(np.ones(DIMS), 1, 1, block=False)
    mr_disp_overlay(np.ones(DIMS), 2, 1, get_mlr_view(), overlayName="second")
    assert backend.waits == 0
    assert wait_for_windows() is True and backend.waits == 1
    backend.running = True
    assert wait_for_windows() is False and backend.waits == 1
    assert headless_ui.messages[-1].startswith("(mrDispOverlay) wait_for_windows: Qt's event "
                                               "loop is running already")
    # without the GUI side importable (no PySide6): nothing to wait for
    monkeypatch.setattr(D, "_gui_backend", lambda quiet=False: None)
    assert wait_for_windows() is False


def test_saving_or_show_false_opens_no_window(sess, headless_ui, monkeypatch):
    v, root = sess
    backend = _backend(monkeypatch)
    m = np.ones(DIMS)
    w, a = mr_disp_overlay(m, 1, 1, None, "saveName=keep")
    assert w is None and backend.windows == [] and a.name == "keep"
    assert os.path.isfile(os.path.join(root, "Raw", "mrDispOverlayAnal", "keep.mat"))
    w, a = mr_disp_overlay(m, 1, 1, show=False, overlayName="quiet")
    assert w is None and backend.windows == [] and a.overlays[0].name == "quiet"
    assert mlr.is_open and view_get(v, "analysisNames") in (None, [])   # (v keeps it open)
    # the view made and deleted leaves the session open also when it was the only view
    delete_view(v)
    assert not mlr.is_open
    open_session(root)
    w, a = mr_disp_overlay(m, 1, 1, show=False)
    assert w is None and a is not None and mlr.is_open and mlr.live_views() == []
    w, a = mr_disp_overlay(m, 1, 1, None, "saveName=again")
    assert w is None and mlr.is_open and mlr.live_views() == []


def test_show_true_with_a_save_name_saves_what_matlab_saves(sess, headless_ui, monkeypatch):
    """show=True and a save name: first MATLAB's saveName call -- a new view, a new analysis
    saved as <saveName>, the view deleted --, then the window, the overlays installed there
    without the save: an analysis the window restored (here 'corAnal') keeps its name, and is
    not saved under the save name (it was, before: the window's restored analysis renamed)."""
    v, root = sess
    _, restored = mr_disp_overlay(np.zeros(DIMS), 1, 1, show=False, analName="corAnal",
                                  overlayName="co")
    backend = _backend(monkeypatch, restore=restored)
    m = np.arange(60, dtype=float).reshape(DIMS)
    w, a = mr_disp_overlay(m, 1, 1, saveName="both", show=True, block=False, overlayName="map")
    assert w is backend.windows[0].v and backend.waits == 0
    assert a.name == "corAnal" and [o.name for o in a.overlays] == ["co", "map"]
    assert view_get(w, "analysisNames") == ["corAnal"]
    saved = matfile.loadmat(os.path.join(root, "Raw", "mrDispOverlayAnal", "both.mat"))["both"]
    assert saved.name == "both" and saved.type == "mrDispOverlayAnal"
    assert [o.name for o in as_list(saved.overlays)] == ["map"]
    np.testing.assert_array_equal(cell_items(as_list(saved.overlays)[0].data)[0], m)
    assert not os.path.exists(os.path.join(root, "Raw", "corAnal"))
    assert mlr.is_open and [x for x in mlr.live_views()] == [v, w]       # (the temporary gone)


def test_refusals_come_before_the_window(sess, headless_ui, monkeypatch, tmp_path):
    """Every refusal decided from the arguments and the session -- before the window opens,
    and with an analysis struct before viewSet newAnalysis installs it."""
    v, root = sess
    backend = _backend(monkeypatch)
    m = np.ones(DIMS)
    refused = [
        ((m, 1, 7), MatlabError, r"^\(viewSet\) groupNum 7 out of range: \[1 1\]$"),
        ((m, 1, 0), MatlabError, "groupNum 0 out of range"),
        ((m, 1, "Nope"), ValueError, "No group Nope"),
        ((m, 1, None), ValueError, "No group given"),
        ((m, 5, 1), ValueError, r"Scan 5 out of range \[1:2\] of group Raw: nothing installed"),
        ((m, None, 1), ValueError, "No scan given"),
        ((m, [1, 2], 1, None, "d", MatStruct(x=1.0)), ValueError, "one scan only"),
        ((m, 1, 1, None, "params", 5), TypeError, "params must be a struct"),
        ((m, 1, 1, None, "cmap=noSuchMap"), ValueError, "cmap 'noSuchMap'"),
        ((m, 1, 1, None, "range", "abc"), ValueError, "range and clip take numbers"),
        ((m, 1, 1, None, "saveName="), ValueError, "nothing after the '='"),
        ((np.array(["a", "b"], dtype=object), 1, 1), ValueError, "holds no numbers"),
    ]
    for args, error, words in refused:
        with pytest.raises(error, match=words):
            mr_disp_overlay(*args, show=True, block=False)
        assert backend.windows == [], args
    # an analysis struct: its group checked, and a scan out of range refused, before it is
    # installed into the view passed in
    _, er = mr_disp_overlay(m, 1, 1, show=False, analName="erAnal", overlayName="r2")
    er = er.copy(deep=True)
    w = new_view()
    with pytest.raises(ValueError, match="Scan 5 out of range"):
        mr_disp_overlay(m, 5, er, w)
    assert view_get(w, "analysisNames") in (None, [])                  # (not installed)
    bad = er.copy(deep=False)
    bad.groupName = "Nope"
    with pytest.raises(ValueError, match="no group of this session"):
        mr_disp_overlay(m, 1, bad)
    assert backend.windows == [] and view_get(w, "analysisNames") in (None, [])
    # no session open, none in the current folder: refused before the window
    mlr.reset()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    with pytest.raises(RuntimeError, match="No session is open"):
        mr_disp_overlay(m, 1, 1)
    assert backend.windows == [] and not mlr.is_open
    # ... and the current folder's session opened when it holds one (MATLAB's mrGlobals)
    monkeypatch.chdir(root)
    w, a = mr_disp_overlay(m, 1, 1, block=False)
    assert w is backend.windows[0].v and mlr.home_dir == os.path.abspath(root)


def test_a_map_of_the_wrong_size_is_warned_about_not_refused(sess, headless_ui, monkeypatch):
    """MATLAB's behaviour kept: viewSet newOverlay warns and installs nothing; the window opens
    all the same."""
    backend = _backend(monkeypatch)
    w, a = mr_disp_overlay(np.ones((2, 2, 2)), 1, 1, block=False)
    assert w is backend.windows[0].v
    assert any("Incorrect data array size" in t for t in headless_ui.warnings)
    assert is_empty(a.overlays)


def test_maps_are_copied(sess, headless_ui):
    """MATLAB copies the maps (value semantics): the script's array changed afterwards does not
    change the overlay; one map for several scans is one copy; a nested list is a map."""
    v, _ = sess
    m = np.arange(60, dtype=float).reshape(DIMS)
    _, a = mr_disp_overlay(m, 1, 1, v)
    m[:] = -1                                           # (still writable: not frozen either)
    np.testing.assert_array_equal(cell_items(as_list(a.overlays)[0].data)[0],
                                  np.arange(60).reshape(DIMS))
    one = np.ones(DIMS)
    _, a = mr_disp_overlay(one, [1, 2], 1, v, overlayName="both")
    d1, d2 = cell_items(view_get(v, "overlay", view_get(v, "overlayNum", "both")).data)
    assert d1 is d2 and d1 is not one
    nested = np.arange(60, dtype=float).reshape(DIMS).tolist()      # (a map as nested lists)
    _, a = mr_disp_overlay([nested], 1, 1, v, overlayName="nested")
    o = view_get(v, "overlay", view_get(v, "overlayNum", "nested"))
    np.testing.assert_array_equal(cell_items(o.data)[0], np.arange(60).reshape(DIMS))
    # the analysis returned is the view's own struct (view_get's design)
    assert a is view_get(v, "analysis", view_get(v, "curAnalysis"))


def test_text_arrays_are_lists_of_names(sess, headless_ui):
    v, _ = sess
    m = np.ones(DIMS)
    _, a = mr_disp_overlay([m, 2 * m], 1, 1, v, overlayNames=np.array(["first", "second"]),
                           colormapType=np.array(["normal", "setRangeToMaxAroundZero"]))
    o = as_list(a.overlays)
    assert [x.name for x in o] == ["first", "second"]
    assert [x.colormapType for x in o] == ["normal", "setRangeToMaxAroundZero"]
    _, a = mr_disp_overlay(m, 1, 1, v, overlayNames=np.array("single"))   # (0-d: one name)
    assert as_list(a.overlays)[-1].name == "single"


def test_from_another_thread(sess, headless_ui, monkeypatch):
    """A call that would open, redraw or wait for a window from another thread than the main
    one is refused (Qt's windows live there); into a view without a window it works."""
    v, _ = sess
    backend = _backend(monkeypatch)
    win_view, _ = mr_disp_overlay(np.ones(DIMS), 1, 1, block=False)
    out = {}

    def run(name, *args, **kw):
        try:
            out[name] = mr_disp_overlay(*args, **kw)
        except Exception as e:  # noqa: BLE001
            out[name] = e
    for name, args, kw in (("open", (np.ones(DIMS), 1, 1), {"block": False}),
                           ("redraw", (np.ones(DIMS), 1, 1, win_view), {}),
                           ("hidden", (np.ones(DIMS), 1, 1, v), {"overlayName": "t"})):
        t = threading.Thread(target=run, args=(name, *args), kwargs=kw)
        t.start()
        t.join()
    assert isinstance(out["open"], RuntimeError) and "main thread" in str(out["open"])
    assert isinstance(out["redraw"], RuntimeError) and "redraw" in str(out["redraw"])
    assert out["hidden"][0] is v and len(backend.windows) == 1


def test_views_refused(sess, headless_ui, monkeypatch):
    v, _ = sess
    m = np.ones(DIMS)
    with pytest.raises(TypeError, match="pass None for it"):
        mr_disp_overlay(m, 1, 1, "overlayName=x")
    with pytest.raises(ValueError, match="has no window"):
        mr_disp_overlay(m, 1, 1, v, show=True)
    gone = new_view()
    delete_view(gone)
    with pytest.raises(ValueError, match="no longer exists"):
        mr_disp_overlay(m, 1, 1, gone)
    w, _ = mr_disp_overlay(m, 1, 1, v.view_num, overlayName="by_number")   # a view number
    assert w is v and view_get(v, "overlayNames") == ["by_number"]
    with pytest.raises(ValueError, match="Scan 3 out of range"):
        mr_disp_overlay(m, [1, 3], 1, v)
    assert view_get(v, "overlayNames") == ["by_number"]                 # nothing installed


def test_a_view_made_here_goes_also_when_the_call_fails(sess, headless_ui):
    v, _ = sess
    n = len(mlr.live_views())
    with pytest.raises(ValueError, match="one scan only"):
        mr_disp_overlay(np.ones(DIMS), [1, 2], 1, None, "d", MatStruct(x=1.0), show=False)
    assert len(mlr.live_views()) == n
    w, a = mr_disp_overlay([np.ones(DIMS)] * 2, [1, 2, 2], 1, show=False)   # 'Only 2 ...'
    assert (w, a) == (None, None) and len(mlr.live_views()) == n


def test_without_pyside6_the_overlays_go_into_a_new_view(sess, headless_ui, monkeypatch):
    import mrpytools.gui as G
    monkeypatch.setitem(sys.modules, "PySide6", None)
    monkeypatch.setitem(sys.modules, "mrpytools.gui.show", None)
    monkeypatch.delattr(G, "show", raising=False)
    v, _ = sess
    w, a = mr_disp_overlay(np.ones(DIMS), 1, 1)
    assert w is not None and w is not v and w in mlr.live_views()
    assert view_get(w, "overlayNames") == ["mrDispOverlay"] and a is not None
    (text,) = headless_ui.warnings
    assert text.startswith("(mrDispOverlay) The mrLoadRet window cannot open") and \
        "pip install -e '.[gui]'" in text and "new view without a window" in text


def test_no_display_on_linux(sess, headless_ui, monkeypatch, tmp_path, capsys):
    """On Linux without a display Qt would end the process when the application is made: no
    window then -- the overlays go into a new view, with a warning; the command refuses."""
    monkeypatch.setattr(sys, "platform", "linux")
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(sys.modules, "PySide6.QtWidgets", None)
    assert "no display" in D._display_unavailable()
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    assert D._display_unavailable() is None
    monkeypatch.delenv("QT_QPA_PLATFORM")
    monkeypatch.setenv("DISPLAY", ":0")
    assert D._display_unavailable() is None
    monkeypatch.delenv("DISPLAY")
    monkeypatch.setattr(sys, "platform", "darwin")
    assert D._display_unavailable() is None
    monkeypatch.setattr(sys, "platform", "linux")
    fake = types.ModuleType("mrpytools.gui.show")             # (the GUI importable)
    import mrpytools.gui as G
    monkeypatch.setattr(G, "show", fake, raising=False)
    monkeypatch.setitem(sys.modules, "mrpytools.gui.show", fake)
    v, root = sess
    w, a = mr_disp_overlay(np.ones(DIMS), 1, 1)
    assert w is not None and w is not v and a is not None
    assert headless_ui.warnings[-1].startswith("(mrDispOverlay) The mrLoadRet window cannot open: "
                                               "there is no display")
    mlr.reset()
    monkeypatch.chdir(tmp_path)
    f = _write_map(tmp_path / "m.nii", np.ones(DIMS))
    assert cli.cmd_disp_overlay(_args(root, f)) == 1
    assert "the mrLoadRet window cannot open: there is no display" in capsys.readouterr().err


def test_into_an_analysis_and_d_without_maps(sess, headless_ui):
    """An analysis struct as the group (MATLAB's mrDispOverlay(map,1,erAnal)), then d installed
    into the current analysis with no maps."""
    v, _ = sess
    m = np.ones(DIMS)
    _, er = mr_disp_overlay(m, 1, 1, show=False, analName="erAnal", overlayName="r2",
                            interrogator="eventRelatedPlot")
    er = er.copy(deep=True)
    w = new_view()
    _, a = mr_disp_overlay(2 * m, 1, er, w, overlayName="added")
    assert a.name == "erAnal" and [o.name for o in a.overlays] == ["r2", "added"]
    assert as_list(a.overlays)[1].interrogator == "timecoursePlot"
    _, a = mr_disp_overlay(None, 1, 1, w, d=MatStruct(x=3.0))
    assert cell_items(a.d)[0].x == 3 and [o.name for o in a.overlays] == ["r2", "added"]
    bad = er.copy(deep=False)
    bad.groupName = "Nope"
    with pytest.raises(ValueError, match="no group of this session"):
        mr_disp_overlay(m, 1, bad, w)


# ----------------------------------------------------------------------------------------------
# read-only sticks to the folder (core/mlr.py), the view made and deleted keeps the session
# (core/view.py delete_view's keep_session)
# ----------------------------------------------------------------------------------------------
def test_delete_view_keep_session(sess):
    v, root = sess
    delete_view(v, keep_session=True)
    assert mlr.is_open and mlr.live_views() == []
    w = new_view()
    delete_view(w)                                      # (MATLAB's: the last view closes it)
    assert not mlr.is_open


def test_read_only_is_kept_after_show_false_and_a_save_refused(sess, headless_ui, monkeypatch):
    """The reviewer's sequence: a session made read-only in the script, a show=False call (its
    view made and deleted -- before: the session closed with it, read-only lost), then a
    saveName call: refused before anything is installed, nothing written; with show=True too,
    before the window opens."""
    v, root = sess
    close_session()
    open_session(root)
    mlr.read_only = True
    before = _tree(root)
    w, a = mr_disp_overlay(np.ones(DIMS), 1, 1, show=False)
    assert w is None and a is not None and mlr.is_open and mlr.read_only
    n = len(headless_ui.messages)
    with pytest.raises(ReadOnlySessionError):
        mr_disp_overlay(np.ones(DIMS), 1, 1, None, "saveName=written")
    assert len(headless_ui.messages) == n                # (refused before the install's lines)
    assert mlr.is_open and mlr.read_only and mlr.live_views() == []
    backend = _backend(monkeypatch)
    with pytest.raises(ReadOnlySessionError):
        mr_disp_overlay(np.ones(DIMS), 1, 1, saveName="shown", show=True, block=False)
    assert backend.windows == [] and mlr.live_views() == []
    assert _tree(root) == before


def test_read_only_survives_the_session_closing(sess, headless_ui, monkeypatch):
    """close_session remembers a folder closed read-only: an implicit reopen from the current
    folder (a call without a view, MATLAB's mrGlobals) is read-only again, with a warning; a
    saveName call is refused with nothing written. open_session(read_only=False) writes."""
    v, root = sess
    mlr.read_only = True
    close_session()
    assert read_only_folders() == [os.path.realpath(root)]
    monkeypatch.chdir(root)
    before = _tree(root)
    with pytest.raises(ReadOnlySessionError):
        mr_disp_overlay(np.ones(DIMS), 1, 1, None, "saveName=written")
    assert mlr.is_open and mlr.read_only
    assert headless_ui.warnings[-1] == (
        f"(open_session) {mlr.home_dir} was open read-only in this process: opened "
        f"read-only again -- open_session({mlr.home_dir!r}, read_only=False) to write")
    assert os.path.samefile(mlr.home_dir, root) and _tree(root) == before
    # a window closing (mrQuit, here the fake's) keeps it read-only too
    backend = _backend(monkeypatch, waited=True)
    w, _ = mr_disp_overlay(np.ones(DIMS), 1, 1)
    assert w is None and backend.waits == 1 and backend.windows[0].read_only
    assert not mlr.is_open and read_only_folders() == [os.path.realpath(root)]
    # explicitly writable: forgotten, and the save goes through
    open_session(root, read_only=False)
    assert not mlr.read_only and read_only_folders() == []
    w, a = mr_disp_overlay(np.ones(DIMS), 1, 1, None, "saveName=written")
    assert os.path.isfile(os.path.join(root, "Raw", "mrDispOverlayAnal", "written.mat"))
    close_session()                                     # (closed writable: nothing remembered)
    assert read_only_folders() == []


def test_open_session_read_only_keyword(sess, headless_ui, tmp_path):
    """open_session(read_only=True) opens read-only and remembers the folder at once; another
    path of the same folder (a symlink) is the same folder; reopening the open session keeps
    read-only (before: open_session made it writable)."""
    v, root = sess
    open_session(root, read_only=True)
    assert mlr.read_only and read_only_folders() == [os.path.realpath(root)]
    open_session(root)                                  # (the same folder again)
    assert mlr.read_only
    link = tmp_path.parent / (tmp_path.name + "_link")
    try:
        os.symlink(root, link)
    except (OSError, NotImplementedError):
        pytest.skip("no symlinks here")
    try:
        close_session()
        n = len(headless_ui.warnings)
        open_session(str(link))
        assert mlr.read_only and len(headless_ui.warnings) == n + 1
        open_session(str(link), read_only=False)
        assert not mlr.read_only and read_only_folders() == []
    finally:
        os.remove(link)


# ----------------------------------------------------------------------------------------------
# maps from files: load_overlay_maps (File > Import > Overlay's reader)
# ----------------------------------------------------------------------------------------------
def _write_map(path, data, sform=None, pix=PIX):
    pd = np.ones((8, 1))
    pd[1:4, 0] = pix
    q = np.diag([*pix, 1.0])
    h = MatStruct(pixdim=pd, qform44=q, qform_code=1.0,
                  sform44=q if sform is None else np.asarray(sform, dtype=float),
                  sform_code=0.0 if sform is False else 1.0)
    if sform is False:
        h.sform44 = q
    nifti.write_nifti(str(path), np.asarray(data, dtype=np.float32), h, "float32")
    return str(path)


def test_map_name():
    assert map_name("/x/zstat1.nii.gz") == "zstat1"
    assert map_name("a.b.nii") == "a.b" and map_name("t.hdr") == "t" and map_name("m.mat") == "m"
    assert map_name("betas.nii", 2, 3) == "betas (frame 2)" and map_name("x", 1, 1) == "x"


def test_load_overlay_maps(sess, tmp_path):
    v, _ = sess
    m = np.arange(60, dtype=float).reshape(DIMS)
    import gzip
    f1 = _write_map(tmp_path / "one.nii", m)
    raw = _write_map(tmp_path / "four.nii", np.stack([m, 2 * m, 3 * m], axis=3))
    f4 = raw + ".gz"                                    # (a compressed file, as FSL writes)
    with open(raw, "rb") as fi, gzip.open(f4, "wb") as fo:
        fo.write(fi.read())
    os.remove(raw)
    maps, names = load_overlay_maps(v, [f1, f4], 1, 1)
    assert names == ["one", "four (frame 1)", "four (frame 2)", "four (frame 3)"]
    np.testing.assert_allclose(maps[0], m)
    np.testing.assert_allclose(maps[3], 3 * m)
    # several scans: a map per scan, or one for all; other counts refused
    maps, names = load_overlay_maps(v, [f1], [1, 2], "Raw")
    assert len(maps) == 1 and names == ["one"]
    maps, _ = load_overlay_maps(v, [f1, f1], [1, 2], 1)
    assert len(maps) == 2
    with pytest.raises(ValueError, match="4 maps for 2 scans"):
        load_overlay_maps(v, [f1, f4], [1, 2], 1)
    for args, words in ((([str(tmp_path / "none.nii")], 1, 1), "no such file"),
                        (([f1], 3, 1), "has no scan 3"), (([f1], 1, "Nope"), "No group Nope"),
                        (([f1], 1, 5), "No group 5")):
        with pytest.raises(ValueError, match=words):
            load_overlay_maps(v, *args)
    junk = tmp_path / "junk.nii"
    junk.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="not an image mrTools can read"):
        load_overlay_maps(v, [str(junk)], 1, 1)


def test_load_overlay_maps_refuses_an_image_of_no_frame(sess, tmp_path, monkeypatch):
    """A file whose header gives no frame (a 4-D image of 0 volumes) is refused with a message
    naming it -- it was skipped without a word ('No maps given' when alone)."""
    from mrpytools.edit import imports
    v, _ = sess
    f = _write_map(tmp_path / "empty4d.nii", np.ones(DIMS))
    ok = _write_map(tmp_path / "ok.nii", np.ones(DIMS))
    real = imports.image_frames

    def frames(path):
        data, hdr, n = real(path)
        return (None, hdr, 0) if path == f else (data, hdr, n)
    monkeypatch.setattr(imports, "image_frames", frames)
    for paths in ([f], [ok, f]):
        with pytest.raises(ValueError, match=r"empty4d.nii: its header gives 0 frames .*holds "
                                             r"no map"):
            load_overlay_maps(v, paths, 1, 1)


def test_load_overlay_maps_other_dimensions_and_sforms(sess, tmp_path):
    """Another grid: resampled through its sform into the scan, as importOverlay forces
    useSform -- refused without an sform; the scan's own grid with use_sform: resampled only
    when the sform differs from the scan's."""
    from mrpytools.edit.imports import scan_space_frame
    v, _ = sess
    small = np.arange(24, dtype=float).reshape(2, 4, 3)
    f = _write_map(tmp_path / "small.nii", small, pix=(4.0, 2.0, 3.0))
    maps, _ = load_overlay_maps(v, [f], 1, 1, interp_method="nearest")
    want = scan_space_frame(v, small, np.diag([4.0, 2.0, 3.0, 1.0]), 1, "nearest", 1)
    assert maps[0].shape == DIMS
    np.testing.assert_array_equal(maps[0], want)
    f0 = _write_map(tmp_path / "nosform.nii", small, sform=False, pix=(4.0, 2.0, 3.0))
    with pytest.raises(ValueError, match=r"its dimensions \(2 4 3\) are not those of scan 1 of "
                                         r"group Raw \(4 5 3\) and its sform is empty"):
        load_overlay_maps(v, [f0], 1, 1)
    m = np.arange(60, dtype=float).reshape(DIMS)
    same = _write_map(tmp_path / "same.nii", m)
    maps, _ = load_overlay_maps(v, [same], 1, 1, use_sform=True)
    np.testing.assert_array_equal(maps[0], m)                         # (aligned: as it is)
    shifted = np.diag([*PIX, 1.0])
    shifted[0, 3] = 2.0                                              # one voxel in x
    fs = _write_map(tmp_path / "shifted.nii", m, sform=shifted)
    maps, _ = load_overlay_maps(v, [fs], 1, 1, use_sform=True, interp_method="nearest")
    assert not np.array_equal(maps[0], m)
    np.testing.assert_array_equal(maps[0][1:], m[:-1])                # moved by one voxel
    maps, _ = load_overlay_maps(v, [fs], 1, 1)                        # (without: as it is)
    np.testing.assert_array_equal(maps[0], m)


def test_import_overlay_reads_as_before(sess, tmp_path, headless_ui):
    """File > Import > Overlay after the reader was shared: a file of the scan's size and one of
    another size with an sform, default params."""
    from mrpytools.edit.imports import import_overlay
    v, _ = sess
    mr_disp_overlay(np.ones(DIMS), 1, 1, v)                          # (an analysis to import into)
    m = np.arange(60, dtype=float).reshape(DIMS)
    f = _write_map(tmp_path / "imp.nii", m)
    names = import_overlay(v, default_params=True, pathname=f)
    assert names == ["Frame 1 (imp.nii)"]
    o = view_get(v, "overlay", view_get(v, "overlayNum", names[0]))
    np.testing.assert_allclose(cell_items(o.data)[0], m)
    f0 = _write_map(tmp_path / "bad.nii", np.ones((2, 4, 3)), sform=False, pix=(4.0, 2.0, 3.0))
    assert import_overlay(v, default_params=True, pathname=f0) is None
    assert headless_ui.warnings[-1] == ("(importOverlay) Could not import overlay because "
                                        "dimensions differ (2  4  3 vs 4  5  3) and overlay "
                                        "sform is empty")


# ----------------------------------------------------------------------------------------------
# mrpytools disp-overlay
# ----------------------------------------------------------------------------------------------
def _args(*argv):
    p = argparse.ArgumentParser(prog="mrpytools")
    sub = p.add_subparsers(dest="cmd", required=True)
    cli._add_disp_overlay_parser(sub)
    return p.parse_args(["disp-overlay", *argv])


def test_disp_overlay_is_a_subcommand(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["disp-overlay", "--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "usage: mrpytools disp-overlay [-h]" in out and "mrDispOverlay" in out
    for flag in ("--scan", "--group", "--name", "--overlay-name", "--overlay-names", "--range",
                 "--clip", "--cmap", "--colormap-type", "--interrogator", "--anal-name",
                 "--save-name", "--overwrite", "--read-only", "--use-sform", "--interp-method"):
        assert flag in out, flag
    assert "exit status: 0" in out and "File > Import > Overlay" in out
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "disp-overlay" in capsys.readouterr().out


def test_disp_overlay_arguments_to_options():
    a = _args("s", "m1.nii", "m2.nii", "--scan", "2", "--group", "Raw", "--range", "-1", "1",
              "--clip", "0.1", "-0.1", "--cmap", "jet", "--colormap-type", "normal",
              "--interrogator", "glmPlot", "--anal-name", "zs", "--save-name", "out")
    assert a.scan == [2] and a.group == "Raw" and a.maps == ["m1.nii", "m2.nii"]
    opts = cli._disp_overlay_options(a, ["m1", "m2"])
    assert opts == {"overlayNames": ["m1", "m2"], "range": [-1.0, 1.0], "clip": [0.1, -0.1],
                    "cmap": "jet", "colormapType": "normal", "interrogator": "glmPlot",
                    "analName": "zs", "saveName": "out"}
    a = _args("s", "m.nii", "--scan", "1", "2")
    assert cli._disp_overlay_options(a, ["m"]) == {"overlayName": "m"}
    a = _args("s", "m.nii", "--overlay-names", "a", "--overlay-name", "b")
    assert cli._disp_overlay_options(a, ["m"]) == {"overlayNames": ["a"], "overlayName": "b"}
    a = _args("s", "m.nii")
    assert a.scan == [1] and a.group == "1" and not a.read_only and a.save_name is None


def test_disp_overlay_negative_numbers():
    """Negative numbers in every spelling, scientific notation included ('-5e-1': argparse
    before Python 3.14 took it for an option -- 'expected 2 arguments')."""
    a = _args("s", "m.nii", "--range", "-5e-1", "5", "--clip", "2", "-2")
    assert a.range == [-0.5, 5.0] and a.clip == [2.0, -2.0]
    a = _args("s", "m.nii", "--range", "-.5", "1E1", "--clip", "-1.5E+1", "-2.")
    assert a.range == [-0.5, 10.0] and a.clip == [-15.0, -2.0]
    with pytest.raises(SystemExit):                     # (an option is still an option)
        _args("s", "m.nii", "--range", "-x", "5")


def test_disp_overlay_his_command_line(sess, tmp_path, monkeypatch, capsys):
    """His line `mrpytools disp-overlay <session> map.nii --scan 1 --group Raw --name myMap`:
    --name is the overlay's name (--overlay-name was the only spelling); with --save-name in a
    synthetic session, through the whole command line (cli.main)."""
    _, root = sess
    a = _args(root, "map.nii", "--scan", "1", "--group", "Raw", "--name", "myMap")
    assert a.overlay_name == "myMap" and a.scan == [1] and a.group == "Raw"
    assert cli._disp_overlay_options(a, ["map"]) == {"overlayName": "myMap"}
    mlr.reset()
    monkeypatch.chdir(tmp_path)
    f = _write_map(tmp_path / "map.nii", np.arange(60, dtype=float).reshape(DIMS))
    assert cli.main(["disp-overlay", root, f, "--scan", "1", "--group", "Raw", "--name",
                     "myMap", "--save-name", "mine"]) == 0
    saved = matfile.loadmat(os.path.join(root, "Raw", "mrDispOverlayAnal", "mine.mat"))["mine"]
    assert [o.name for o in as_list(saved.overlays)] == ["myMap"]
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("(mrDispOverlay) Saved ")


def test_disp_overlay_saves_without_the_window(sess, tmp_path, monkeypatch, capsys):
    _, root = sess
    mlr.reset()
    monkeypatch.chdir(tmp_path)
    m = np.arange(60, dtype=float).reshape(DIMS)
    f = _write_map(tmp_path / "zstat1.nii", m)
    assert cli.cmd_disp_overlay(_args(root, f, "--save-name", "zs", "--range", "0", "10")) == 0
    target = os.path.join(root, "Raw", "mrDispOverlayAnal", "zs.mat")
    # (the last line: saveAnalysis' own 'Saving <file>...done' may come before it)
    assert capsys.readouterr().out.strip().splitlines()[-1] == \
        f"(mrDispOverlay) Saved {target} (1 overlay(s))"
    a = matfile.loadmat(target)["zs"]
    o = as_list(a.overlays)[0]
    assert o.name == "zstat1" and np.array_equal(o.range, [[0, 10]])
    np.testing.assert_allclose(cell_items(o.data)[0], m)
    assert not mlr.is_open
    # an existing file: refused without --overwrite, replaced with it
    assert cli.cmd_disp_overlay(_args(root, f, "--save-name", "zs")) == 1
    assert "exists: give --overwrite" in capsys.readouterr().err
    assert cli.cmd_disp_overlay(_args(root, f, "--save-name", "zs", "--overwrite",
                                      "--overlay-name", "again")) == 0
    assert as_list(matfile.loadmat(target)["zs"].overlays)[0].name == "again"
    # into group 2 by name? (the session has one group): a group that does not exist
    assert cli.cmd_disp_overlay(_args(root, f, "--save-name", "x", "--group", "Nope")) == 1
    assert "No group Nope" in capsys.readouterr().err


def test_disp_overlay_refusals(sess, tmp_path, monkeypatch, capsys):
    import mrpytools.gui as G
    _, root = sess
    mlr.reset()
    monkeypatch.chdir(tmp_path)
    f = _write_map(tmp_path / "m.nii", np.ones(DIMS))
    assert cli.cmd_disp_overlay(_args(str(tmp_path / "nosession"), f)) == 1
    assert capsys.readouterr().err.startswith(f"No mrSession.mat in {tmp_path / 'nosession'}")
    assert cli.cmd_disp_overlay(_args(root, f, "--save-name", "x", "--read-only")) == 2
    assert "which --read-only forbids" in capsys.readouterr().err
    assert cli.cmd_disp_overlay(_args(root, f, "--overwrite")) == 2
    f0 = _write_map(tmp_path / "bad.nii", np.ones((2, 4, 3)), sform=False, pix=(4.0, 2.0, 3.0))
    assert cli.cmd_disp_overlay(_args(root, f0, "--save-name", "bad")) == 1
    err = capsys.readouterr().err
    assert "its sform is empty" in err and err.rstrip().endswith("Nothing was shown or saved.")
    assert not os.path.exists(os.path.join(root, "Raw", "mrDispOverlayAnal", "bad.mat"))
    # the window without PySide6: what to install, nothing done
    monkeypatch.setitem(sys.modules, "PySide6", None)
    monkeypatch.setitem(sys.modules, "mrpytools.gui.show", None)
    monkeypatch.delattr(G, "show", raising=False)
    assert cli.cmd_disp_overlay(_args(root, f)) == 1
    err = capsys.readouterr().err
    assert "the mrLoadRet window needs the GUI" in err and "pip install -e '.[gui]'" in err
    assert not mlr.is_open


def _fake_show(monkeypatch, windows, closed, open_error=None):
    """A stand-in for gui/show.py (no PySide6 here) for the command's window path: windows are
    views whose figure is a plain object; closing one is mrQuit (the session closed), recording
    the window's read_only."""
    import mrpytools.gui as G

    class Win:
        def __init__(self):
            self.v, self.read_only = None, False

        def close(self):
            closed.append(self.read_only)
            self.v = None
            close_session()

    def open_window(read_only=None, last_view="mrLastView.mat"):
        if open_error is not None:
            raise open_error
        w = Win()
        w.v = new_view()
        w.v.s.figure = w
        windows.append(w)
        return w
    fake = types.ModuleType("mrpytools.gui.show")
    fake.open_window = open_window
    fake.session_windows = lambda: [w for w in windows if w.v is not None and mlr.is_open]
    fake.install_message_handler = lambda: (lambda: None)
    fake.loop_running = lambda: False
    fake.enable_ipython_qt = lambda: False
    fake.wait_for_windows = lambda: None
    monkeypatch.setattr(G, "show", fake, raising=False)
    monkeypatch.setitem(sys.modules, "mrpytools.gui.show", fake)
    monkeypatch.setattr(D, "_display_unavailable", lambda: None)
    return fake


def test_disp_overlay_window_path_and_its_failures(sess, tmp_path, monkeypatch, capsys):
    """The command's window path with a stand-in window side: the window opened with the map
    (not waited for: block=False); an error once the window is open (the install, made to fail)
    closes it again without writing (read-only for its close), the session closed, exit status
    1; a refusal of mr_disp_overlay (a colormap name not known) and a window that fails to open
    come before anything is shown: 'Nothing was shown or saved.'"""
    _, root = sess
    mlr.reset()
    monkeypatch.chdir(tmp_path)
    f = _write_map(tmp_path / "m.nii", np.arange(60, dtype=float).reshape(DIMS))
    windows, closed = [], []
    _fake_show(monkeypatch, windows, closed)
    before = _tree(root)
    assert cli.cmd_disp_overlay(_args(root, f, "--name", "myMap"), block=False) == 0
    (win,) = windows
    assert view_get(win.v, "overlayNames") == ["myMap"] and mlr.is_open
    assert [w for w in mlr.live_views()] == [win.v]             # (the command's own view gone)
    mlr.reset()
    windows.clear()
    real = D._apply

    def failing(v, p, save_name, *, viewing):
        raise RuntimeError("the install failed")
    monkeypatch.setattr(D, "_apply", failing)
    assert cli.cmd_disp_overlay(_args(root, f), block=False) == 1
    err = capsys.readouterr().err
    assert "mrpytools disp-overlay: the install failed. The window was closed again; nothing " \
        "was saved." in err
    assert len(windows) == 1 and closed == [True] and not mlr.is_open
    monkeypatch.setattr(D, "_apply", real)
    windows.clear()
    assert cli.cmd_disp_overlay(_args(root, f, "--cmap", "noSuchMap"), block=False) == 1
    err = capsys.readouterr().err
    assert "cmap 'noSuchMap'" in err and err.rstrip().endswith("Nothing was shown or saved.")
    assert windows == [] and not mlr.is_open
    _fake_show(monkeypatch, windows, closed, open_error=RuntimeError("no window today"))
    assert cli.cmd_disp_overlay(_args(root, f), block=False) == 1
    err = capsys.readouterr().err
    assert "no window today. Nothing was shown or saved." in err and not mlr.is_open
    assert _tree(root) == before
