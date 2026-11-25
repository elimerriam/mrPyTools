"""Tests for core/ui.py -- the user-interface services behind ``mlr.ui`` -- and for the old
``mlr.<hook>`` call styles that forward to it, the logging and the error reports (restructuring
step 2, notes/07_design_review.md)."""

import inspect
import logging
import os
import sys
import threading
import warnings

import pytest

from mrpytools.core import ui as U
from mrpytools.core.mlr import close_session, mlr
from mrpytools.core.ui import HeadlessUI, UserInterface, report_error, use_ui

INFO = [["x", 1, "a number"], ["name", "a", "a string"]]


def _inner():
    raise ValueError("boom")


def _outer():
    try:
        _inner()
    except ValueError as e:
        raise RuntimeError("wrapped") from e


# ------------------------------------------------------------------------- the headless interface
def test_headless_answers_are_the_dialogs_defaults():
    ui = UserInterface()
    assert ui.ask_question("Overwrite?", ["Yes", "No"], "No") == "No"
    assert ui.select_from_list("Pick", ["a", "b"], [1]) is None
    assert ui.select_from_list("Pick", ["a", "b"], default=[2]) == [2]
    assert ui.get_file("Open") is None and ui.put_file("Save", "/tmp", "*.mat") is None
    d = {"x": 3}
    assert ui.ask_params("Edit", INFO, d) is d                     # unchanged: the same object
    # params_dialog: the paramsInfo defaults updated with ``defaults`` (extra keys kept)
    assert ui.params_dialog("Edit", INFO, {"x": 3, "extra": 1}) == {"x": 3, "name": "a", "extra": 1}
    called = []
    assert ui.params_dialog("Live", INFO, {}, callback=called.append) is None and called == []
    assert ui.params_dialog("Live", INFO, {}, callback=called.append, modal=True) == {"x": 1, "name": "a"}
    assert ui.gui_state is None
    assert ui.coranal_dialog is None and ui.eventrelated_dialog is None and ui.glm_dialog is None
    assert ui.gui_set(None, "nScans", 3) is None and ui.refresh_display(1) is None
    assert ui.update_interrogator(1, "corAnalPlot") is None


def test_progress_handle():
    with UserInterface().progress("Computing") as p:
        assert not p.cancelled                                     # no Cancel before step 4
        p.update(0.5)
        p.update(text="Still computing")
        assert (p.fraction, p.text, p.closed) == (0.5, "Still computing", False)
    assert p.closed
    p.update(0.9)                                                  # ignored once closed
    assert p.fraction == 0.5


def test_headless_disp_prints_nothing_and_warn_warns(capsys):
    ui = UserInterface()
    ui.disp("a message")
    ui.info("another")
    assert capsys.readouterr().err == ""                           # as the old mlr.disp
    with pytest.warns(UserWarning, match="careful"):
        ui.warn("careful")


def test_headless_ui_records_every_call(headless_ui):
    assert mlr.ui is headless_ui                                   # conftest installs a fresh one
    mlr.disp("hello")
    mlr.ui.info("hi")
    with pytest.warns(UserWarning):
        mlr.warn("careful")
    v = object()
    mlr.gui_set(v, "nScans", 3)
    mlr.refresh_display(2)
    mlr.update_interrogator(3, "corAnalPlot")
    assert headless_ui.messages == ["hello", "hi"] and headless_ui.warnings == ["careful"]
    assert [c.name for c in headless_ui.calls] == ["disp", "disp", "warn", "gui_set",
                                                   "refresh_display", "update_interrogator"]
    (g,) = headless_ui.calls_to("gui_set")
    assert g.args == ("nScans", 3) and not any(a is v for a in g.args)   # the view is not kept
    assert headless_ui.calls_to("refresh_display")[0].args == (2,)
    assert headless_ui.calls_to("update_interrogator")[0].args == (3, "corAnalPlot")


def test_install_and_use_ui(headless_ui):
    a, b = HeadlessUI(), HeadlessUI()
    assert mlr.install_ui(a) is headless_ui and mlr.ui is a
    with use_ui(b):
        assert mlr.ui is b
        mlr.disp("inside")
    assert mlr.ui is a and b.messages == ["inside"] and a.messages == []
    with pytest.raises(RuntimeError):
        with use_ui(b):
            raise RuntimeError("x")
    assert mlr.ui is a                                             # put back after an error too
    with pytest.raises(TypeError):
        mlr.install_ui(object())
    mlr.ui = headless_ui                                           # assigning = install_ui
    assert mlr.ui is headless_ui


def test_ui_and_hooks_survive_close_session(headless_ui):
    f = lambda m: None                                             # noqa: E731
    mlr.warn = f
    close_session()
    assert mlr.ui is headless_ui and mlr.warn is f


# ------------------------------------------------------------- the old mlr.<hook> call styles
def test_old_ask_forms_reach_the_explicit_methods(headless_ui):
    d = {"x": 2}
    assert mlr.ask("Delete?", ["Yes", "No", "Cancel"], "Yes") == "Yes"
    assert mlr.ask("Pick", {"dialog": "selectInList", "items": ["a", "b"], "preselected": [2]},
                   None) is None
    assert mlr.ask("Open", {"dialog": "getfile", "startPath": "/x", "filterspec": "*.*",
                            "multiSelect": 1}, None) is None
    assert mlr.ask("Save", {"dialog": "putfile", "startPath": "/y", "filterspec": "*.mat"},
                   None) is None
    assert mlr.ask("Edit", INFO, d) is d                           # the default itself, as before
    # anything else: the default, without asking anyone (as before)
    assert mlr.ask("Odd", 42, "dflt") == "dflt" and mlr.ask("Empty", [], "dflt") == "dflt"
    assert mlr.ask("q") is None and mlr.ask("Unknown", {"dialog": "other"}, 7) == 7
    assert [c.name for c in headless_ui.calls] == ["ask_question", "select_from_list", "get_file",
                                                   "put_file", "ask_params"]
    sel = headless_ui.calls_to("select_from_list")[0]
    assert sel.args == ("Pick", ["a", "b"], [2]) and sel.kwargs == {"default": None}
    assert headless_ui.calls_to("get_file")[0].kwargs == {"start_path": "/x", "filterspec": "*.*",
                                                          "multi_select": True, "default": None}
    assert headless_ui.calls_to("put_file")[0].kwargs == {"start_path": "/y", "filterspec": "*.mat",
                                                          "default": None}
    assert headless_ui.calls_to("ask_question")[0].args == ("Delete?", ["Yes", "No", "Cancel"], "Yes")


def test_old_params_dialog_and_progress_calls(headless_ui):
    assert mlr.params_dialog("Edit", INFO, {"x": 5}) == {"x": 5, "name": "a"}
    assert mlr.params_dialog("Live", INFO, {"x": 5}, callback=lambda v: None) is None
    assert [c.kwargs["modal"] for c in headless_ui.calls_to("params_dialog")] == [True, False]
    headless_ui.calls.clear()
    # mlr.progress(text, fraction): one bar from the first call until fraction >= 1
    mlr.progress("Computing", 0.0)
    mlr.progress("Computing slice 2", 0.5)
    mlr.progress("Done", 1.0)
    mlr.progress("Next", None)
    assert [(c.name, c.args) for c in headless_ui.calls] == [
        ("progress", ("Computing",)), ("progress_update", (0.0, "Computing")),
        ("progress_update", (0.5, "Computing slice 2")), ("progress_update", (1.0, "Done")),
        ("progress_close", ("Done",)), ("progress", ("Next",)), ("progress_update", (None, "Next"))]


def test_assigned_hooks_win_until_removed(headless_ui):
    got = []
    mlr.warn = got.append                                          # the old way of capturing
    mlr.warn("w1")
    assert got == ["w1"] and headless_ui.warnings == []
    del mlr.warn                                                   # back to mlr.ui
    with pytest.warns(UserWarning):
        mlr.warn("w2")
    assert headless_ui.warnings == ["w2"]
    saved = mlr.ask                                                # save / replace / restore
    mlr.ask = lambda q, c=None, d=None: "always"
    assert mlr.ask("q?", ["Yes", "No"], "No") == "always"
    mlr.ask = saved
    assert mlr.ask("q?", ["Yes", "No"], "No") == "No" and "ask" not in mlr._hook_overrides
    with pytest.MonkeyPatch.context() as mp:                       # monkeypatch, and its undo
        mp.setattr(mlr, "disp", got.append)
        mlr.disp("m")
    assert got[-1] == "m" and "disp" not in mlr._hook_overrides
    mlr.disp("m2")
    assert headless_ui.messages == ["m2"]
    h = mlr.disp                                                   # a saved hook follows mlr.ui
    other = HeadlessUI()
    with use_ui(other):
        h("to the other")
    assert other.messages == ["to the other"]
    mlr.refresh_display = lambda n=None: None
    mlr.update_interrogator = None
    mlr.reset_hooks()
    mlr.refresh_display(5)
    assert headless_ui.calls_to("refresh_display")[-1].args == (5,) and callable(mlr.update_interrogator)


def test_analysis_dialog_hooks_follow_the_ui(headless_ui):
    assert mlr.coranal_dialog is None and mlr.eventrelated_dialog is None and mlr.glm_dialog is None

    class WithDialog(HeadlessUI):
        def coranal_dialog(self, group_name, params):
            return ("table", group_name)

    with use_ui(WithDialog()):
        assert mlr.coranal_dialog("Raw", None) == ("table", "Raw")
        mlr.coranal_dialog = None                                  # a test switches it off
        assert mlr.coranal_dialog is None
    del mlr.coranal_dialog
    assert mlr.coranal_dialog is None


def test_gui_state_is_the_interface_s(headless_ui):
    assert mlr.gui_state is None
    mlr.gui_state = {"alphaSlider": 0.5}
    assert headless_ui.gui_state == {"alphaSlider": 0.5}
    with use_ui(HeadlessUI()):
        assert mlr.gui_state is None                               # a new interface: no widgets
    assert mlr.gui_state == {"alphaSlider": 0.5}


def _warns_like_core_code(msg):
    mlr.warn(msg)


def _warns_through_the_ui(msg):
    mlr.ui.warn(msg)


@pytest.mark.parametrize("fn", [_warns_like_core_code, _warns_through_the_ui])
def test_warnings_name_the_caller_of_the_warning_function(fn):
    """As the old hook (warnings.warn(msg, stacklevel=3) in a lambda): the warning is attributed
    to the code that called the function that warned."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        line = inspect.currentframe().f_lineno + 1
        fn("attributed")
    assert [str(x.message) for x in w] == ["attributed"]
    assert (os.path.normcase(w[0].filename), w[0].lineno) == (os.path.normcase(__file__), line)


# --------------------------------------------------------------------------- logging, errors
def test_messages_are_logged(headless_ui, caplog):
    caplog.set_level(logging.DEBUG, logger="mrpytools")
    mlr.disp("information")
    with pytest.warns(UserWarning):
        mlr.warn("a warning")
    try:
        raise KeyError("missing")
    except KeyError as e:
        report_error(e, "(test)")
    headless_ui.errors.clear()                                     # expected
    assert [(r.name, r.levelno, r.getMessage()) for r in caplog.records] == [
        ("mrpytools", logging.INFO, "information"), ("mrpytools", logging.WARNING, "a warning"),
        ("mrpytools", logging.ERROR, "(test) KeyError: 'missing'")]
    assert caplog.records[-1].exc_info[1].args == ("missing",)
    assert "Traceback (most recent call last)" in caplog.text


def test_report_error_formats_the_full_traceback(headless_ui, capsys):
    try:
        _outer()
    except RuntimeError as e:
        text = report_error(e, "(refreshMLRDisplay)", title="mrLoadRet")
    assert text == "(refreshMLRDisplay) RuntimeError: wrapped"
    (err,) = headless_ui.errors
    assert err.title == "mrLoadRet" and err.text == text
    for s in ("Traceback (most recent call last)", "in _inner", "in _outer", "ValueError: boom",
              "direct cause of the following exception", "RuntimeError: wrapped"):
        assert s in err.details, s
    assert headless_ui.calls_to("error")[0].args == (text, err.details)
    printed = capsys.readouterr().err                              # no configure_logging: stderr
    assert printed.startswith("Error: (refreshMLRDisplay) RuntimeError: wrapped") and "in _inner" in printed
    headless_ui.errors.clear()


def test_report_error_of_a_message_or_an_unraised_exception(headless_ui):
    assert report_error("No current analysis") == "No current analysis"
    assert report_error(ValueError("never raised"), title="ROI") == "ValueError: never raised"
    assert report_error(ValueError()) == "ValueError"
    first, second, third = headless_ui.errors
    for e in (first, second):
        assert e.details.startswith("Reported from (most recent call last):")
        assert "test_report_error_of_a_message_or_an_unraised_exception" in e.details
        assert os.path.join("core", "ui.py") not in e.details      # the machinery is left out
    assert second.details.rstrip().endswith("ValueError: never raised") and second.title == "ROI"

    class Broken(Exception):
        def __str__(self):
            raise RuntimeError("no")

    assert U.format_error(Broken())[0] == "Broken: <unprintable message>"
    assert U.format_error("plain", "(ctx)")[:1] == ("(ctx) plain",)
    headless_ui.errors.clear()


def test_quiet_reports_are_logged_once_per_location(headless_ui, caplog, monkeypatch):
    monkeypatch.setattr(U, "_quiet_seen", set())
    caplog.set_level(logging.DEBUG, logger="mrpytools")
    for _ in range(3):
        try:
            _inner()
        except ValueError as e:
            assert report_error(e, "(mouse coordinates)", quiet=True) is None
    assert headless_ui.calls == [] and headless_ui.errors == []    # nothing shown
    recs = [r for r in caplog.records if r.name == "mrpytools"]
    assert len(recs) == 1 and recs[0].levelno == logging.DEBUG and recs[0].exc_info
    assert recs[0].getMessage().startswith("(mouse coordinates) ValueError: boom")


def _real_handlers():
    return [h for h in U.log.handlers if not isinstance(h, logging.NullHandler)]


def test_configure_logging_writes_stderr_and_the_log_file(tmp_path, capsys):
    path = tmp_path / "logs" / "mrpytools.log"
    level = U.log.level
    try:
        assert U.configure_logging(path) == str(path) == U.log_file_path()
        assert U.configure_logging(path) == str(path)              # again: replaced, not doubled
        assert len(_real_handlers()) == 2
        with use_ui(HeadlessUI()) as ui:
            ui.disp("a disp message")
            with pytest.warns(UserWarning):
                ui.warn("a warning")
            try:
                _inner()
            except ValueError as e:
                report_error(e, "(ctx)")
        err = capsys.readouterr().err
        assert "a disp message\n" in err and "Warning: a warning\n" in err
        assert "Error: (ctx) ValueError: boom\nTraceback (most recent call last)" in err
        assert err.count("Traceback (most recent call last)") == 1  # printed once, not echoed too
        text = path.read_text()
        assert "INFO    mrpytools: a disp message" in text and "WARNING mrpytools: a warning" in text
        assert "ERROR   mrpytools: (ctx) ValueError: boom" in text and "in _inner" in text
    finally:
        U.reset_logging()
    assert U.log_file_path() is None and _real_handlers() == [] and U.log.level == level


def test_default_log_file(monkeypatch, tmp_path):
    monkeypatch.delenv("MRPY_LOG_FILE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(sys, "platform", "darwin")
    assert U.default_log_file() == str(tmp_path / "Library" / "Logs" / "mrpytools" / "mrpytools.log")
    monkeypatch.setattr(sys, "platform", "linux")
    assert U.default_log_file() == str(tmp_path / ".mrpytools" / "mrpytools.log")
    monkeypatch.setenv("MRPY_LOG_FILE", str(tmp_path / "x.log"))
    assert U.default_log_file() == str(tmp_path / "x.log")
    monkeypatch.setenv("MRPY_LOG_FILE", "")                        # (the test suite's setting)
    assert U.default_log_file() is None


def test_log_file_falls_back_when_the_macos_folder_cannot_be_written(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("MRPY_LOG_FILE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(sys, "platform", "darwin")
    (tmp_path / "Library").write_text("a file where the Logs folder should be")
    try:
        path = U.configure_logging(console=False)
    finally:
        U.reset_logging()
    assert path == str(tmp_path / ".mrpytools" / "mrpytools.log")
    assert "cannot write the log file" in capsys.readouterr().err


def test_excepthook_reports_uncaught_exceptions(headless_ui, monkeypatch, caplog):
    seen = []
    monkeypatch.setattr(sys, "excepthook", lambda *a: seen.append(a[0]))
    monkeypatch.setattr(threading, "excepthook", lambda args: seen.append(args.exc_type))
    restore = U.install_excepthook()
    try:
        try:
            _inner()
        except ValueError as e:
            sys.excepthook(type(e), e, e.__traceback__)
        (err,) = headless_ui.errors
        assert err.text == "(uncaught exception) ValueError: boom" and "in _inner" in err.details
        sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)   # Ctrl-C: the previous hook
        assert seen == [KeyboardInterrupt]
        t = threading.Thread(target=_inner, name="worker")             # another thread: logged
        t.start()
        t.join()
        assert seen[-1] is ValueError                                  # (and printed: not configured)
        assert any(r.getMessage() == "Uncaught exception in thread worker" and r.exc_info
                   for r in caplog.records)
    finally:
        restore()
    assert sys.excepthook is not None and threading.excepthook is not None
    headless_ui.errors.clear()


# ------------------------------------------------------------------------------ figures
def _spec(name="fig", **kw):
    from mrpytools.plot.figure import FigureSpec, Panel
    return FigureSpec(name, 1, 1, [Panel(0, 0)], **kw)


def test_show_figure_replaces_the_graph_window(headless_ui):
    """selectGraphWin with 'Replace' (the default): the current graph window is reused -- its
    previous figure goes (closed, on_close called) and a new handle shows the new spec."""
    gone = []
    h1 = mlr.ui.show_figure(_spec("a"))
    h1.on_close(lambda: gone.append("a"))
    assert isinstance(h1, U.FigureHandle) and h1.spec.name == "a" and not h1.closed
    assert mlr.ui.current_figure() is h1
    h2 = mlr.ui.show_figure(_spec("b"))
    assert h1.closed and gone == ["a"] and not h2.closed and mlr.ui.current_figure() is h2
    assert headless_ui.figures == [h1, h2]
    assert headless_ui.calls_to("show_figure")[-1].kwargs == {"window": None, "new": False}
    # 'make new': both stay open; the newest is the current one
    h3 = mlr.ui.show_figure(_spec("c"), new=True)
    assert not h2.closed and mlr.ui.current_figure() is h3
    h3.close()
    assert h3.closed and mlr.ui.current_figure() is h2              # back to the older one
    h3.close()                                                      # (twice: nothing)
    assert len(headless_ui.calls_to("figure_close")) == 1


def test_show_figure_with_the_make_new_preference(headless_ui, monkeypatch):
    from mrpytools.core import prefs
    monkeypatch.setattr(prefs, "get_pref", lambda name: "Make new" if name == "graphWindow" else None)
    h1 = mlr.ui.show_figure(_spec("a"))
    h2 = mlr.ui.show_figure(_spec("b"))
    assert not h1.closed and not h2.closed


def test_named_windows_persist(headless_ui):
    """name=: a window of its own (mlrSmartfig): reused for the same name, never taken by a graph
    figure, and its on_close called when it goes (mlrDisplayEPIClose)."""
    closed = []
    epi = mlr.ui.show_figure(_spec("epi"), name="mlrDisplayEPI")
    epi.on_close(lambda: closed.append(1))
    graph = mlr.ui.show_figure(_spec("graph"))
    assert not epi.closed and mlr.ui.current_figure() is graph
    assert mlr.ui.current_figure("mlrDisplayEPI") is epi
    assert epi.update(_spec("epi 2"), drawnow=True) and epi.spec.name == "epi 2"
    assert headless_ui.calls_to("figure_update")[-1].kwargs == {"window": "mlrDisplayEPI",
                                                                 "drawnow": True}
    epi2 = mlr.ui.show_figure(_spec("epi 3"), name="mlrDisplayEPI")
    assert epi.closed and closed == [1] and mlr.ui.current_figure("mlrDisplayEPI") is epi2
    assert not graph.closed
    epi2.window_closed()                                            # the user closed it
    assert epi2.closed and mlr.ui.current_figure("mlrDisplayEPI") is None
    assert not epi2.update(_spec("late"))                           # a closed figure: nothing


def test_replace_reuses_the_most_recently_activated_graph_window(headless_ui):
    """selectGraphWin.m:34-36 takes the first of MLR.graphFigure in the figure stack: the graph
    window the user brought to the front last, not the newest one."""
    h1 = mlr.ui.show_figure(_spec("a"))
    h2 = mlr.ui.show_figure(_spec("b"), new=True)
    assert mlr.ui.current_figure() is h2
    h1.window_activated()                                           # the user clicked window 1
    assert mlr.ui.current_figure() is h1
    h3 = mlr.ui.show_figure(_spec("c"))                             # 'Replace': window 1's
    assert h1.closed and not h2.closed and mlr.ui.current_figure() is h3
    epi = mlr.ui.show_figure(_spec("epi"), name="mlrDisplayEPI")
    epi.window_activated()                                          # not a graph window
    assert mlr.ui.current_figure() is h3
    h2.window_activated()
    assert mlr.ui.current_figure() is h2
    h1.window_activated()                                           # closed: nothing changes
    assert mlr.ui.current_figure() is h2


def test_new_is_ignored_for_a_named_window(headless_ui):
    """A named window is one window per name: new=True does not leave the open figure of that
    name orphaned; it is replaced (its on_close runs) as without new."""
    gone = []
    a = mlr.ui.show_figure(_spec("a"), name="mlrDisplayEPI")
    a.on_close(lambda: gone.append("a"))
    b = mlr.ui.show_figure(_spec("b"), name="mlrDisplayEPI", new=True)
    assert a.closed and gone == ["a"] and mlr.ui.current_figure("mlrDisplayEPI") is b


def test_drawnow_and_wait_cursor_are_recorded(headless_ui):
    """MATLAB's drawnow mid-command and the busy cursor around a computation: no-ops without a
    GUI, recorded for tests; the cursor is put back when the block raises."""
    mlr.ui.drawnow()
    with mlr.ui.wait_cursor():
        pass
    seen = []
    ui = U.HeadlessUI()
    ui._set_wait_cursor = seen.append
    with pytest.raises(ZeroDivisionError):
        with ui.wait_cursor():
            1 / 0
    assert seen == [True, False]
    assert [c.name for c in headless_ui.calls if c.name in ("drawnow", "wait_cursor")] == \
        ["drawnow", "wait_cursor"]


def test_figure_handle_runs_the_handlers(headless_ui):
    from mrpytools.plot.figure import FigureSpec, Panel
    clicks = []

    def on_click(i, x, y, mods):
        clicks.append((i, x, y, mods))
        return FigureSpec("clicked", 1, 1, [Panel(0, 0, title="%g,%g" % (x, y))],
                          on_click=on_click, on_key=on_key)

    def on_key(key):
        return None if key != "right" else FigureSpec("keyed", 1, 1, [Panel(0, 0)])
    h = mlr.ui.show_figure(_spec(on_click=on_click, on_key=on_key))
    new = h.click(0, 2.0, 3.0, ("shift",))
    assert h.spec is new and new.panels[0].title == "2,3"
    assert clicks == [(0, 2.0, 3.0, frozenset({"shift"}))]
    assert h.key("left") is None and h.spec is new                  # unchanged
    assert h.key("right").name == "keyed" and h.spec.name == "keyed"
    assert h.click(0, 1, 1) is None                                 # keyed has no click handler
    h.close()
    assert h.click(0, 1, 1) is None and h.key("right") is None


def test_on_close_errors_are_reported(headless_ui):
    h = mlr.ui.show_figure(_spec())
    h.on_close(lambda: 1 / 0)
    later = []
    h.on_close(lambda: later.append(1))
    h.close()
    assert later == [1] and len(headless_ui.errors) == 1             # reported, the rest ran
    assert "ZeroDivisionError" in headless_ui.errors[0].text
    headless_ui.errors.clear()


def test_get_points_and_info_dialog(headless_ui, caplog):
    import numpy as np
    assert mlr.ui.get_points("view", "Click") is None                # no GUI: cancelled
    pts = mlr.ui.get_points("view", "Click", default=[[1, 2], [3, 4]])
    assert pts.shape == (2, 2) and pts.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert headless_ui.calls_to("get_points")[0].args == ("Click",)
    with caplog.at_level(logging.INFO, logger="mrpytools"):
        mlr.ui.info_dialog("10.0 mm", title="Calculate Distance")
    assert headless_ui.calls_to("info_dialog") == [U.UICall("info_dialog", ("10.0 mm",),
                                                            {"title": "Calculate Distance"})]
    assert "10.0 mm" in caplog.text
    assert isinstance(np.asarray(pts), np.ndarray)


# ------------------------------------------------------------------------------ 3-D scenes
def _scene(name="scene", **kw):
    from mrpytools.plot.scene3d import Scene
    return Scene(name, **kw)


def test_show_scene_named_windows_and_new_ones(headless_ui):
    """show_scene: a named scene window is reused (its previous scene goes, on_close called);
    without a name every scene gets a window of its own. Nothing is drawn without a GUI."""
    assert UserInterface.draws is False and HeadlessUI.draws is False
    gone = []
    a = mlr.ui.show_scene(_scene("a"), name="mrSurfViewer")
    a.on_close(lambda: gone.append("a"))
    assert isinstance(a, U.SceneHandle) and a.scene.name == "a" and not a.closed
    assert mlr.ui.current_scene("mrSurfViewer") is a and mlr.ui.current_scene() is a
    b = mlr.ui.show_scene(_scene("b"), name="mrSurfViewer")
    assert a.closed and gone == ["a"] and mlr.ui.current_scene("mrSurfViewer") is b
    c = mlr.ui.show_scene(_scene("c"))
    d = mlr.ui.show_scene(_scene("d"))
    assert not c.closed and not d.closed and not b.closed and mlr.ui.current_scene() is d
    assert headless_ui.scenes == [a, b, c, d]
    assert headless_ui.calls_to("show_scene")[0].kwargs == {"window": "mrSurfViewer"}
    assert b.update(_scene("b2"), drawnow=True) and b.scene.name == "b2"
    assert headless_ui.calls_to("scene_update")[-1].kwargs == {"window": "mrSurfViewer",
                                                                "drawnow": True}
    b.window_closed()                                             # the user closed it
    assert b.closed and mlr.ui.current_scene("mrSurfViewer") is None
    assert not b.update(_scene("late"))
    assert headless_ui.calls_to("scene_closed_by_user")
    mlr.ui.close_scenes()
    assert c.closed and d.closed and mlr.ui.current_scene() is None
    d.close()                                                     # (twice: nothing)
    assert len(headless_ui.calls_to("scene_close")) == 2


def test_scene_handle_runs_the_handlers(headless_ui):
    """click / move / key / camera_moved run the scene's handlers and show what they return."""
    from mrpytools.plot.scene3d import Hit
    got = []

    def click(hit, mods):
        got.append((hit, mods))
        return _scene("clicked", on_key=key)

    def key(k):
        return _scene("keyed") if k == "right" else None
    h = mlr.ui.show_scene(_scene(on_click=click, on_move=lambda hit: got.append(hit),
                                 on_camera=lambda a, e, u: _scene("turned %g %g" % (a, e))))
    hit = Hit(0, vertex=3)
    new = h.click(hit, ("shift",))
    assert h.scene is new and got == [(hit, frozenset({"shift"}))]
    assert h.key("left") is None and h.scene is new
    assert h.key("right").name == "keyed"
    assert h.move(hit) is None                                    # keyed has no on_move
    h2 = mlr.ui.show_scene(_scene(on_camera=lambda a, e, u: _scene("turned %g %g" % (a, e))))
    assert h2.camera_moved(30, -20).name == "turned 30 -20"
    assert headless_ui.calls_to("scene_camera")[-1].args == (None, 30.0, -20.0)
    h2.close()
    assert h2.click(hit) is None and h2.camera_moved(1, 2) is None


def test_scene_on_close_errors_are_reported(headless_ui):
    h = mlr.ui.show_scene(_scene())
    h.on_close(lambda: 1 / 0)
    later = []
    h.on_close(lambda: later.append(1))
    h.close()
    assert later == [1] and len(headless_ui.errors) == 1
    headless_ui.errors.clear()


def test_field_callbacks_are_mrparamsdialogs_per_field_callbacks(headless_ui):
    """A field's own callback (``'callback', fn, 'callbackArg', arg``) runs when that field
    changes, with (arg, params) -- or (params) -- as mrParamsDialog.m:706-714 calls it; push
    buttons and MATLAB function names are not field callbacks; values set by mrParamsSet are
    not edits."""
    got = []
    info = [["a", ["x", "y"], "callback", lambda arg, p: got.append((arg, p["a"])),
             "callbackArg", "A"],
            ["b", 1, "callback", lambda p: got.append(("b", p["b"]))],
            ["c", 0, "type=pushbutton", "callback", lambda: got.append("pushed")],
            ["d", 2, "callback", "mrInitJunkFrames"],
            ["e", "text"]]
    fields = U.FieldCallbacks(info, {"b": 5})
    assert fields and sorted(fields.callbacks) == ["a", "b"]
    assert fields({"a": "x", "b": 5, "c": 0, "d": 2, "e": "text"}) == []      # nothing changed
    assert fields({"a": "y", "b": 5, "e": "more"}) == ["a"] and got == [("A", "y")]
    fields.seen({"b": 7})                                                     # mrParamsSet
    assert fields({"a": "y", "b": 7}) == []
    assert fields({"a": "y", "b": 8}) == ["b"] and got[-1] == ("b", 8)
    bad = U.FieldCallbacks([["z", 1, "callback", lambda p: 1 / 0]])
    bad({"z": 2})
    assert len(headless_ui.errors) == 1 and "callback of z" in headless_ui.errors[0].text
    headless_ui.errors.clear()
    assert not U.FieldCallbacks(INFO)
