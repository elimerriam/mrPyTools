"""GUI smoke tests (PySide6 + vispy + pytest-qt). Marked ``gui``: run on a desktop machine:

    pytest -m gui tests/test_gui.py
"""

import glob
import os
import sys

import numpy as np
import pytest

import _example_data       # (where the example data are: no name of theirs in the repository)

pytestmark = pytest.mark.gui
pytest.importorskip("PySide6")
pytest.importorskip("vispy")
pytest.importorskip("pytestqt")

from mrpytools.gui.dialogs import QtUI  # noqa: E402

_REAL_EXEC_ERROR_DIALOG = QtUI._exec_error_dialog          # (win replaces it with a recorder)

#: seconds a test may keep a modal dialog open before the watchdog closes it (_no_hanging_dialog)
DIALOG_WATCHDOG_S = 120


@pytest.fixture(autouse=True)
def _no_hanging_dialog(request):
    """A modal dialog that nothing answers would hang the whole run (2026-12-06: his Mac's run
    froze in this file): after DIALOG_WATCHDOG_S seconds the test's open modal widgets are closed
    -- rejected, so the code that opened them goes on -- and the test fails naming them. A test
    stuck elsewhere (a native file dialog, a wait) is named on the terminal once, so that a frozen
    run says where. The check runs in Qt's event loop, which a modal dialog's exec() keeps
    running."""
    import time
    from PySide6 import QtCore, QtWidgets
    if QtWidgets.QApplication.instance() is None:
        yield
        return
    start, closed, said = time.monotonic(), [], []

    def check():
        if time.monotonic() - start < DIALOG_WATCHDOG_S:
            return
        w = QtWidgets.QApplication.activeModalWidget()
        if w is None:
            if not said:
                said.append(1)
                print(f"\n(test_gui watchdog) {request.node.nodeid} has run "
                      f"{DIALOG_WATCHDOG_S} s without a Qt modal dialog to close (a native "
                      "dialog, or a wait?)", file=sys.__stderr__, flush=True)
            return
        closed.append(w.windowTitle() or type(w).__name__)
        print(f"\n(test_gui watchdog) {request.node.nodeid}: closing the modal "
              f"{type(w).__name__} {closed[-1]!r}, open for over {DIALOG_WATCHDOG_S} s",
              file=sys.__stderr__, flush=True)
        if isinstance(w, QtWidgets.QDialog):
            w.reject()
        else:
            w.close()

    timer = QtCore.QTimer()
    timer.timeout.connect(check)
    timer.start(1000)
    try:
        yield
    finally:
        timer.stop()
    if closed:
        pytest.fail(f"modal dialog(s) left open over {DIALOG_WATCHDOG_S} s, closed by the "
                    f"watchdog: {closed}", pytrace=False)


@pytest.fixture
def win(qtbot, session_dir, monkeypatch):
    """An open main window on the example session. mlr's hooks and mlr.ui need no saving: the
    window puts back the interface it replaced when it closes (pytest-qt closes it), and conftest
    gives every test a fresh one. Error dialogs must not block: they are recorded in
    ``win.error_dialogs``, and a test that leaves any there fails (a callback raised -- before
    restructuring step 2 that was a silent status-bar line)."""
    from mrpytools.core.mlr import mlr, open_session
    from mrpytools.gui.mainwindow import MainWindow
    dialogs = []
    monkeypatch.setattr(QtUI, "_exec_error_dialog",
                        lambda self, box: dialogs.append((box.windowTitle(), box.text(), box.detailedText())))
    open_session(session_dir)
    w = MainWindow(read_only=True)           # never writes mrLastView.mat
    qtbot.addWidget(w)
    w.show()
    w.open_view()
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    w.error_dialogs = dialogs
    yield w
    w.v = None
    mlr.reset()
    if dialogs:
        pytest.fail("error dialog(s) shown during the test:\n\n"
                    + "\n\n".join(f"[{t}] {x}\n{d}" for t, x, d in dialogs), pytrace=False)


# The example data's names that hold the subject's ID or a date are read from the data, found by
# the part of the name that holds neither (tests/_example_data.py).
def _example_anatomy_name(session_dir, pattern):
    """The name, without extension, of the example session's Anatomy file matching ``pattern`` --
    the name of the base made from it: '*_left_WM.hdr' the left white-matter surface,
    '*_left_WM_Flat_77_44_114_Rad45.hdr' its Rad45 flat patch."""
    anat = os.path.join(session_dir, "Anatomy")
    return os.path.splitext(_example_data.find_name(anat, pattern))[0]


def _example_tseries_file(session_dir):
    """The example session's Averages scan's file, tseries-<date>-<time>.img: without the
    extension, the name of the tseries base."""
    folder = os.path.join(session_dir, "Averages", "TSeries")
    return _example_data.find_name(folder, "tseries-*.img")


def _surfrelax_prefix(sr):
    """The example subject's prefix in its surfRelax folder's file names: the name of its left
    white-matter surface (*_left_WM.off) without '_left_WM.off'."""
    return _example_data.find_name(sr, "*_left_WM.off")[:-len("_left_WM.off")]


#: the reason the tests that need the example subject's surfRelax folder skip without it
NO_SURFRELAX = ("the example subject's surfRelax folder not available (MRPY_TEST_SURFRELAX: "
                "tests/_example_data.py)")


@pytest.mark.session
def test_window_opens_with_restored_state(win, qtbot, session_dir):
    prefix = _example_anatomy_name(session_dir, "*_left_WM.hdr")[:-len("_left_WM")]
    assert win.groupPopup.currentText() == "Averages"
    assert win.basePopup.currentText().startswith("x" + prefix + "_left_WM_Flat")
    assert win.stackA.currentIndex() == 1                       # flat: cortical depth rows
    assert [win.overlayList.item(i).text() for i in range(win.overlayList.count())] == ["co", "amp", "ph"]
    assert win.overlayList.selected1() == [3]
    assert win.roiList.selected1() == [1]
    assert win.imageView._shape == (361, 361)
    assert win.colorbar.isVisible()
    assert os.path.basename(os.path.normpath(session_dir)) in win.windowTitle()


@pytest.mark.session
def test_switch_base_and_slice(win, qtbot):
    win.basePopup.setCurrentIndex(4)
    win.basePopup.activated.emit(4)                             # tseries volume
    qtbot.waitUntil(lambda: win.stackA.currentIndex() == 0, timeout=5000)
    qtbot.waitUntil(lambda: win.imageView._shape != (361, 361), timeout=5000)
    win.sliceSE.edit.setText("30")
    win.sliceSE.edit.editingFinished.emit()
    from mrpytools.core.view import view_get
    qtbot.waitUntil(lambda: view_get(win.v, "curSlice") == 30, timeout=5000)
    assert win.sliceSE.edit.text() == "30"


@pytest.mark.session
def test_overlay_multiselect_disables_minmax(win, qtbot):
    win.overlayList.item(0).setSelected(True)                   # co + ph
    qtbot.waitUntil(lambda: not win.minSE.edit.isEnabled(), timeout=5000)
    assert not win.clipList.isEnabled()


@pytest.mark.session
def test_mouse_readout(win, qtbot):
    from mrpytools.render.display import refresh_display
    out = refresh_display(win.v)
    q = out.roi[0]
    win._mouse_moved(int(q.x[0]), int(q.y[0]))
    assert win._readouts["scan"][1].text().startswith("[")
    assert win._readouts["overlay"][0].text() == "ph"


@pytest.mark.session
def test_interrogate_click_opens_graph_window(win, qtbot):
    pytest.importorskip("pyqtgraph")
    from mrpytools.render.display import refresh_display
    out = refresh_display(win.v)
    q = out.roi[0]
    row, col = int(q.x[0]), int(q.y[0])            # a pixel inside ROI lV1
    win._interrogate_action.trigger()               # Plots > Interrogate Overlay on
    assert win._interrogate and win.interrogatorEdit.isVisible()
    win.interrogatorEdit.setText("timecoursePlot")
    win.interrogatorEdit.editingFinished.emit()
    assert win._interrogator == "timecoursePlot"
    win._mouse_clicked(row, col)
    qtbot.waitUntil(lambda: win._graph_win is not None and win._graph_win.isVisible(), timeout=10000)
    assert win._graph_win.windowTitle() == "timecoursePlot"
    # corAnalPlot via the popup; 'Replace' reuses the same window
    first = win._graph_win
    win.interrogatorPopup.activated.emit(win.interrogatorPopup.findText("corAnalPlot"))
    assert win._interrogator == "corAnalPlot"
    win._mouse_clicked(row, col)
    assert win._graph_win is first and first.windowTitle() == "corAnalPlot"
    # a name that is not a function goes back to the old one
    win.interrogatorEdit.setText("nope")
    win.interrogatorEdit.editingFinished.emit()
    assert win._interrogator == "corAnalPlot" and win.interrogatorEdit.text() == "corAnalPlot"


@pytest.mark.session
@pytest.mark.parametrize("mode", [1, 2])
def test_multi_axis_display(win, qtbot, mode):
    from mrpytools.core.view import view_get, view_set
    win.basePopup.setCurrentIndex(4)
    win.basePopup.activated.emit(4)                             # tseries volume
    qtbot.waitUntil(lambda: win.stackA.currentIndex() == 0, timeout=5000)
    win._do_set("baseMultiAxis", mode)
    qtbot.waitUntil(lambda: win.imageView.multi is not None and win.imageView.stack.currentWidget() is win.imageView.multi,
                    timeout=20000)
    assert set(win._multi_shapes) == {1, 2, 3}
    if mode == 1:
        cur = np.ravel(view_get(win.v, "curCoords")).copy()
        shape = win._multi_shapes[3]
        win._multi_clicked(3, 5, 7)                              # a click in the axial panel
        qtbot.waitUntil(lambda: not np.array_equal(np.ravel(view_get(win.v, "curCoords")), cur), timeout=10000)
        assert np.ravel(view_get(win.v, "curCoords"))[2] == cur[2]   # axial click keeps the slice
    win._do_set("baseMultiAxis", 0)
    qtbot.waitUntil(lambda: win.imageView.stack.currentIndex() == 0, timeout=10000)


@pytest.mark.session
def test_draw_roi_rectangle_polygon_and_undo(win, qtbot, monkeypatch):
    from mrpytools.core.mlr import mlr
    from mrpytools.core.view import view_get
    # the tools read Alt/Cmd/Shift from the keyboard: pin them so that a key held while the test runs
    # (e.g. Cmd-Tab to another window) cannot turn a click into a "finishing" click
    monkeypatch.setattr(win, "_tool_modifiers", lambda: (False, False))
    win.basePopup.setCurrentIndex(4)
    win.basePopup.activated.emit(4)                             # tseries volume (single axis)
    qtbot.waitUntil(lambda: win.stackA.currentIndex() == 0, timeout=5000)
    qtbot.waitUntil(lambda: win.imageView._shape != (361, 361), timeout=5000)
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: d)       # New ROI dialog: defaults
    n0 = int(view_get(win.v, "nROIs"))
    win._start_tool("rectangle", 1, create=True)
    assert win._tool is not None and win.imageView.tool_active
    h, w = win.imageView._shape
    x0, y0 = w // 2, h // 2
    win._tool_pointer("press", x0, y0, 1)
    win._tool_pointer("move", x0 + 2, y0 + 2, 1)
    assert win.imageView._preview                                # rubber band drawn
    win._tool_pointer("press", x0 + 4, y0 + 3, 1)                # second corner
    qtbot.waitUntil(lambda: win._tool is None, timeout=5000)
    assert not win.imageView.tool_active and int(view_get(win.v, "nROIs")) == n0 + 1
    assert view_get(win.v, "roiCoords").shape[1] == 5 * 4
    # add a far-away single voxel (Enter finishes the selection)
    win._start_tool("single voxels", 1)
    win._tool_pointer("press", x0 + 10, y0 + 10, 1)
    win._tool_key("enter")
    qtbot.waitUntil(lambda: win._tool is None, timeout=5000)
    assert view_get(win.v, "roiCoords").shape[1] == 21
    # Undo removes it again
    win._roi_command(__import__("mrpytools.roi.ops", fromlist=["undo_roi"]).undo_roi)
    assert view_get(win.v, "roiCoords").shape[1] == 20
    # subtracting the same rectangle empties the ROI
    win._start_tool("rectangle", 0)
    win._tool_pointer("press", x0, y0, 1)
    win._tool_pointer("press", x0 + 4, y0 + 3, 1)
    qtbot.waitUntil(lambda: win._tool is None, timeout=5000)
    assert view_get(win.v, "roiCoords") is None or view_get(win.v, "roiCoords").shape[1] == 0
    # Escape cancels without changing the ROI
    win._roi_command(__import__("mrpytools.roi.ops", fromlist=["undo_roi"]).undo_roi)
    assert view_get(win.v, "roiCoords").shape[1] == 20
    win._start_tool("polygon", 1)
    win._tool_pointer("press", x0, y0, 1)
    win._tool_pointer("release", x0, y0, 1)                      # (Esc while the press holds the corner
    win._tool_key("escape")                                      #  would only undo the press)
    assert win._tool is None and view_get(win.v, "roiCoords").shape[1] == 20


@pytest.mark.session
def test_surface_hover_picking_and_polygon_tool(win, qtbot, monkeypatch):
    from mrpytools.core.mlr import mlr
    from mrpytools.core.view import view_get
    monkeypatch.setattr(win, "_tool_modifiers", lambda: (False, False))      # see the ROI test: pin the keyboard state
    win.basePopup.setCurrentIndex(0)
    win.basePopup.activated.emit(0)                             # the surface base of the example session
    qtbot.waitUntil(lambda: win.imageView.surface_scene() is not None, timeout=20000)
    assert int(view_get(win.v, "baseType")) == 2
    qtbot.wait(100)                                             # (the surface page laid out)
    # picking by screen position returns a vertex near the middle of the surface display's canvas
    w, h = win.imageView.surface.canvas.size
    vertex = win.imageView.pick_surface_vertex((w / 2, h / 2))
    assert vertex >= 0
    win._surface_pointer("move", vertex, 1)
    assert win._readouts["base"][1].text().startswith("[")
    # the polygon tool on a surface collects vertices; Esc cancels
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: d)
    win._start_tool("rectangle", 1)                             # not available on surfaces
    assert win._tool is None
    win._start_tool("polygon", 1, create=True)
    assert win._tool is not None and win._tool.descriptor == "surface polygon"
    for k in range(3):
        win._surface_pointer("press", vertex + k, 1)
    assert win._tool.vertices == [vertex, vertex + 1, vertex + 2]
    win._tool_key("escape")
    assert win._tool is None


@pytest.mark.session
def test_edit_menus_and_dialogs(win, qtbot, monkeypatch):
    from PySide6 import QtWidgets
    from mrpytools.core.mlr import mlr
    from mrpytools.core.view import view_get
    from mrpytools.edit import overlay as EOV
    # Edit overlay: a modeless dialog that applies edits at once; Cancel restores the overlay
    before = np.array(view_get(win.v, "overlay").clip).copy()
    win._roi_command(EOV.edit_overlay)
    dlg = [w for w in QtWidgets.QApplication.topLevelWidgets() if w.windowTitle() == "Edit overlay parameters"]
    assert dlg, "Edit overlay dialog did not open"
    d = dlg[0]
    d.set_values({"flipColormap": 0})
    d._set("flipColormap", 1)                                   # an edit: applied immediately
    qtbot.waitUntil(lambda: not np.array_equal(np.array(view_get(win.v, "overlay").colormap)[0],
                                               np.array(view_get(win.v, "overlay").colormap)[-1]), timeout=5000)
    d.reject()                                                  # Cancel: the original overlay returns
    np.testing.assert_allclose(view_get(win.v, "overlay").clip, before)
    # Info dialogs (modal) are answered by the hook so that the test does not block
    seen = []
    monkeypatch.setattr(mlr, "params_dialog", lambda title, info, defaults=None, **k: seen.append(title))
    win._roi_command(__import__("mrpytools.edit.info", fromlist=["scan_info"]).scan_info)
    assert seen == ["Scan info"]
    # arrow keys are opt-in
    win._arrow_action.trigger()
    assert win._arrow_keys


@pytest.mark.session
def test_correlation_analysis_menu_and_dialog(win, qtbot, monkeypatch):
    """Analysis > Correlation Analysis with the dialog answered by the test (the first scan only)."""
    from mrpytools.core.mlr import mlr
    from mrpytools.core.view import view_get, view_set
    from mrpytools.gui.coranaldialog import CorAnalDialog
    names = [g.name for g in __import__("mrpytools.io.matfile", fromlist=["as_list"]).as_list(mlr.groups)]
    if "Retinotopy" not in names:
        pytest.skip("no Retinotopy group")
    view_set(win.v, "curGroup", names.index("Retinotopy") + 1)
    saved = []
    monkeypatch.setattr("mrpytools.edit.filesave.save_analysis", lambda *a, **k: saved.append(1))
    # the dialog itself: build, edit the table, read the params back
    from mrpytools.analysis.coranal import default_coranal_params
    p = default_coranal_params("Retinotopy")
    dlg = CorAnalDialog("Retinotopy", p, ["a", "b"], win)
    rc, nc, combos = dlg._widgets[0]
    rc.setChecked(True); nc.setValue(10); combos[2].setCurrentText("Cosine")
    dlg.table.selectRow(0); dlg._copy()
    out = dlg.params()
    assert list(np.ravel(out.recompute)) == [1.0] * len(dlg._widgets) and list(np.ravel(out.ncycles)) == [10.0] * len(dlg._widgets)
    assert str(np.ravel(out.trigonometricFunction)[0]) == "Cosine"
    dlg.close()


@pytest.mark.session
def test_analysis_menu_matches_the_registry(win):
    """The Analysis menu is built from the analysis registry's description (plugins/registry.py
    menu_description): the same items, order, separators, submenus, shortcuts and disabled
    placeholders, read off the QMenu as menu_outline rows. The registry's own test
    (tests/test_plugins.py) checks that description against the menu as it was hand-built."""
    from mrpytools.plugins.registry import menu_description, menu_outline

    analysis = [a.menu() for a in win.menuBar().actions() if a.text() == "Analysis"]
    assert len(analysis) == 1
    assert _outline(analysis[0].actions()) == menu_outline(menu_description("/Analysis"))
    names = set()
    for m in ("/Analysis", "/Plots", "/Overlays", "/File/Import", "/File/Export", "/Edit/Scan",
              "/Edit", "/File/Base anatomy", "/File/ROI", "/ROI"):
        names |= set(_registered_names(menu_description(m)))
    assert set(win._registered_actions) == names


def _outline(actions, depth=0):
    """menu_outline's rows read off a list of QActions (a submenu's enabled state included); an
    item's '&' is stored escaped as '&&' (not a mnemonic: MainWindow._act)."""
    rows = []
    for a in actions:
        if a.isSeparator():
            rows.append((depth, "separator", "", True, ""))
        elif a.menu() is not None:
            rows.append((depth, "menu", a.text(), a.isEnabled(), ""))
            rows.extend(_outline(a.menu().actions(), depth + 1))
        else:
            rows.append((depth, "item", a.text().replace("&&", "&"), a.isEnabled(),
                         a.shortcut().toString()))
    return rows


def _top_menu(win, title):
    return next(a.menu() for a in win.menuBar().actions() if a.text() == title)


def _submenu(menu, title):
    return next(a.menu() for a in menu.actions() if a.menu() is not None and a.text() == title)


def _title(plot):
    """A graph-window panel's title as plain text. pyqtgraph keeps the HTML it was given
    (gui/graphwindow.py escapes each line and joins them with <br>), so '>' reads '&gt;' there."""
    import html
    return html.unescape(plot.titleLabel.text.replace("<br>", "\n"))


def _registered_names(nodes):
    for n in nodes:
        if n.is_menu:
            yield from _registered_names(n.children)
        else:
            yield n.name


@pytest.mark.session
def test_analysis_menu_items_run_the_analyses(win, qtbot, monkeypatch):
    """Analysis > Motion Compensation (submenu), Average, Concatenate, Time Series Statistics,
    Correlation Analysis, Event Related Analysis and GLM Analysis call the Qt-free analyses with
    the window's view (their dialogs are tested separately), and View/Modify Params & Recompute
    reruns the current analysis (the example session's corAnal) through the registry. (Every
    analysis is replaced here: the read-only window's session is made writable for the test,
    _allow_session_writes.)"""
    calls = []
    _allow_session_writes()
    import mrpytools.analysis.average as A, mrpytools.analysis.concat as C, mrpytools.analysis.motioncomp as M
    import mrpytools.analysis.tsstats as S
    import mrpytools.analysis.coranal as CA, mrpytools.analysis.eventrelated as ER
    import mrpytools.analysis.glm as G
    for mod, fn in ((M, "motion_comp"), (M, "motion_comp_within_scan"), (M, "motion_comp_between_scans"),
                    (M, "slice_time_correct"), (A, "average_tseries"), (C, "concat_tseries"),
                    (S, "time_series_stats"), (CA, "cor_anal"), (ER, "event_related"),
                    (G, "event_related_glm")):
        monkeypatch.setattr(mod, fn, lambda v, _n=fn, **k: calls.append((_n, v)) or True)
    labels = {"Within Scans": "motion_comp_within_scan", "Between Scans": "motion_comp_between_scans",
              "Slice Time Correction (only)": "slice_time_correct",
              "Average Time Series": "average_tseries",
              "Concatenate Time Series": "concat_tseries", "Time Series Statistics": "time_series_stats",
              "Correlation Analysis": "cor_anal", "Event Related Analysis": "event_related",
              "GLM Analysis": "event_related_glm"}
    seen = {}
    others = ("Full Motion Comp", "View/Modify Params & Recompute")

    def walk(menu):
        for a in menu.actions():
            text = a.text().replace("&&", "&")              # (an escaped '&': MainWindow._act)
            if a.menu() is not None:
                walk(a.menu())
            elif text in labels or text in others:
                seen.setdefault(text, a)
    walk(win.menuBar())
    for text in list(labels) + ["Full Motion Comp"]:
        assert seen[text].isEnabled(), text
    for text, fn in labels.items():
        seen[text].trigger()
        assert calls[-1] == (fn, win.v)
    assert win.statusBar().currentMessage() == "GLM analysis done"
    seen["Full Motion Comp"].trigger()
    assert calls[-1] == ("motion_comp", win.v)
    assert win.statusBar().currentMessage() == "Motion compensation done"
    from mrpytools.core.view import view_get
    assert view_get(win.v, "analysisType") == "corAnal"
    seen["View/Modify Params & Recompute"].trigger()
    assert calls[-1] == ("cor_anal", win.v)
    assert win.statusBar().currentMessage() == "Correlation analysis done"


@pytest.mark.session
def test_surface_rotate_moves_the_camera_without_redrawing(win, qtbot):
    """Rotate/Tilt change no pixel of a surface (disp_base forces rotate = 0 for baseType 2),
    so they must move the camera only. On a flat or a volume they must still redraw."""
    from mrpytools.core.view import view_get, view_set
    names = view_get(win.v, "baseNames") or []
    surf = next((i + 1 for i, _ in enumerate(names) if int(view_get(win.v, "baseType", i + 1)) == 2), None)
    flat = next((i + 1 for i, _ in enumerate(names) if int(view_get(win.v, "baseType", i + 1)) == 1), None)
    if surf is None:
        pytest.skip("no surface base in this session")
    view_set(win.v, "curBase", surf)
    win.refresh()
    qtbot.waitUntil(lambda: win.imageView.surface_scene() is not None, timeout=5000)

    redraws = []
    win._refresh_timer.timeout.connect(lambda: redraws.append(1))
    cam = win.imageView.surface.drawer.cam              # (the scene renderer's camera)
    before = (cam.azimuth, cam.elevation)
    win.rotateSE.committed.emit(45.0, False)
    qtbot.wait(150)
    assert cam.azimuth != before[0]                      # the camera moved
    assert view_get(win.v, "baseRotate") == 45           # and the view remembers the angle
    assert not redraws, "a surface rotate must not trigger refreshMLRDisplay"

    win.tiltSE.committed.emit(20.0, False)
    qtbot.wait(150)
    assert cam.elevation != before[1] and not redraws
    win.rotateSE.moved.emit(90.0)                        # live drag follows the cursor
    assert cam.azimuth % 360 == (360 - 90) % 360 and not redraws   # vispy normalises to [-180, 180]

    if flat is not None:                                 # a flat rotate really does change pixels
        view_set(win.v, "curBase", flat)
        win.refresh()
        redraws.clear()
        win.rotateSE.committed.emit(30.0, False)
        qtbot.waitUntil(lambda: bool(redraws), timeout=5000)


@pytest.mark.session
def test_surface_colour_change_does_not_reupload_the_mesh(win, qtbot, monkeypatch):
    """Changing an overlay repaints the vertices; the 140k-vertex geometry must not be
    re-uploaded: the scene renderer keeps the surface's visual (gui/sceneview.py SurfaceMesh)
    and its data object and replaces the colours only -- no new vertex positions, no new faces
    (the surface scene's mesh has the same vertex and face arrays: scene3d.same_geometry)."""
    from mrpytools.core.view import view_get, view_set
    names = view_get(win.v, "baseNames") or []
    surf = next((i + 1 for i, _ in enumerate(names) if int(view_get(win.v, "baseType", i + 1)) == 2), None)
    if surf is None:
        pytest.skip("no surface base in this session")
    view_set(win.v, "curBase", surf)
    win.refresh()
    qtbot.waitUntil(lambda: win.imageView.surface_scene() is not None, timeout=5000)
    drawn = win.imageView.surface.drawer._drawn[0]
    assert drawn.item.tag == "surface"
    visual, data = drawn.visual, drawn.visual.mesh_data

    uploads = []
    for name in ("set_vertices", "set_faces", "set_colors"):
        real = getattr(visual, name)
        monkeypatch.setattr(visual, name, lambda *a, _n=name, _r=real, **k: (uploads.append(_n), _r(*a, **k))[1])
    before = np.array(data.get_vertex_colors(), copy=True)
    # 'overlayMax' is what the Max slider sets; there is no 'overlayClip' setter (a typo there
    # is silently ignored, and the fixture mutes mlr.warn, so check the image really changed)
    clip = np.ravel(np.asarray(view_get(win.v, "overlayClip"), dtype=float))
    from mrpytools.render.display import refresh_display
    img_before = np.asarray(refresh_display(win.v).img, dtype=float).copy()
    view_set(win.v, "overlayMax", (clip[0] + clip[1]) / 2)
    assert not np.array_equal(img_before, np.asarray(refresh_display(win.v).img, dtype=float)), \
        "the stimulus did not change the rendered image, so this test proves nothing"
    win.refresh()
    now = win.imageView.surface.drawer._drawn[0]
    after = np.asarray(now.visual.mesh_data.get_vertex_colors())

    assert now.visual is visual and visual.mesh_data is data, "the surface was drawn anew"
    assert uploads == ["set_colors"], uploads              # the colours only
    assert not np.array_equal(before, after), "the new clip did not repaint the surface"
    assert after.shape == before.shape


# ------------------------------------------------------------------ user interface (step 2)
def _failing_callback(v):
    raise ValueError("a handler failed")


def _second_failure(v):
    raise RuntimeError("second failure")


@pytest.mark.session
def test_window_installs_and_restores_its_ui(qtbot, session_dir, headless_ui):
    """open_view installs the window's QtUI as mlr.ui (the old hooks reach the window through
    it); closing the window puts back the interface that was there before."""
    from mrpytools.core.mlr import mlr, open_session
    from mrpytools.gui.mainwindow import MainWindow
    open_session(session_dir)
    w = MainWindow(read_only=True)
    qtbot.addWidget(w)
    w.show()
    assert mlr.ui is headless_ui                          # nothing installed before open_view
    w.open_view()
    ui = mlr.ui
    assert isinstance(ui, QtUI) and ui.window is w
    # viewGet's GUI branches read the widget values of the view's window (mlr.ui.view_gui_state,
    # MATLAB's guidata(view.figure)); mlr.gui_state is the interface's own dict, which they read
    # only while no window is open
    assert mlr.ui.view_gui_state(w.v) is w.gui_state and w.gui_state is not ui.gui_state
    assert isinstance(mlr.gui_state, dict) and mlr.gui_state is ui.gui_state
    assert mlr.coranal_dialog == ui.coranal_dialog        # the window's corAnal table
    w._sync_timer.stop()
    w._refresh_timer.stop()
    mlr.gui_set(w.v, "nScans", 1)                         # mlrGuiSet -> the window's resync
    mlr.refresh_display(1)                                # refreshMLRDisplay -> its redraw
    assert w._sync_timer.isActive() and w._refresh_timer.isActive()
    w.close()
    assert mlr.ui is headless_ui
    assert mlr.gui_state is None and mlr.coranal_dialog is None
    assert headless_ui.calls_to("gui_set") == []          # the window got them all


@pytest.mark.session
def test_handler_exception_shows_an_error_dialog_with_the_traceback(win, qtbot, monkeypatch, caplog):
    """An exception in a GUI callback opens an error dialog (its exec is replaced so that it does
    not block) whose Details hold the traceback; the one-line text goes to the status bar and the
    whole report to the log. A second error while the dialog is open opens no second dialog."""
    import logging
    from PySide6 import QtWidgets
    caplog.set_level(logging.ERROR, logger="mrpytools")
    shown, nested = [], []

    def fake_exec(box):
        shown.append({"icon": box.icon(), "title": box.windowTitle(), "text": box.text(),
                      "details": box.detailedText()})
        if not nested:
            nested.append(1)
            win._do(_second_failure)                      # fails while the dialog is "open"
        return 0

    monkeypatch.setattr(QtUI, "_exec_error_dialog", _REAL_EXEC_ERROR_DIALOG)
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", fake_exec)
    win._do(_failing_callback)
    assert len(shown) == 1, "the second error must not open a second dialog"
    d = shown[0]
    assert d["icon"] == QtWidgets.QMessageBox.Icon.Critical
    if sys.platform != "darwin":         # macOS ignores message-box titles (Apple's guidelines)
        assert d["title"] == "mrLoadRet"
    assert d["text"] == "ValueError: a handler failed"
    assert "Traceback (most recent call last)" in d["details"]
    assert "_failing_callback" in d["details"] and "ValueError: a handler failed" in d["details"]
    assert win.statusBar().currentMessage() == "RuntimeError: second failure"
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert [r.getMessage() for r in errors] == ["ValueError: a handler failed",
                                                "RuntimeError: second failure"]
    assert all(r.exc_info for r in errors)                # logged with the traceback
    # a menu command reports with mrErrorDlg's title
    shown.clear()
    win._roi_command(_failing_callback)
    assert len(shown) == 1 and "_failing_callback" in shown[0]["details"]
    if sys.platform != "darwin":
        assert shown[0]["title"] == "ROI"


# ------------------------------------------------------- analyses in the background (step 4)
def _background_tsstats(win, monkeypatch, compute=None, slices=2):
    """Analysis > Time Series Statistics on scan 1 of the window's group (its scan dialog
    answered), on its first ``slices`` slices only, saving nothing into the example session.
    ``compute`` replaces the compute stage. Returns (saved, jobs, compute threads). (The
    read-only window's session is made writable for the test -- its save is replaced:
    _allow_session_writes.)"""
    import threading
    import mrpytools.analysis.tsstats as S
    from mrpytools.core.mlr import mlr
    saved, jobs, threads = [], [], []
    _allow_session_writes()
    monkeypatch.setattr("mrpytools.edit.filesave.save_analysis", lambda *a, **k: saved.append(1))
    # the scan dialog: timeSeriesStats' selectInList (core/selectinlist.py, since 2026-12-16)
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda title, items, pre=None, **k: [1])
    real_prepare, real_compute = S.prepare_time_series_stats, S.compute_time_series_stats

    def prepare(v, params, **kw):
        job = real_prepare(v, params, **kw)
        for s in job.scans:
            s.blocks = s.blocks[:slices]
        jobs.append(job)
        return job

    def recording_compute(job, progress, cancelled):
        threads.append(threading.current_thread())
        return (compute or real_compute)(job, progress, cancelled)
    monkeypatch.setattr(S, "prepare_time_series_stats", prepare)
    monkeypatch.setattr(S, "compute_time_series_stats", recording_compute)
    return saved, jobs, threads


def _polling_compute(started):
    """A compute stage that runs until it is cancelled, reporting progress."""
    import time
    from mrpytools.core.jobs import check_cancelled

    def compute(job, progress, cancelled):
        started.set()
        for i in range(6000):
            check_cancelled(cancelled)
            progress(i / 6000, f"step {i}")
            time.sleep(0.005)
        raise AssertionError("never cancelled")
    return compute


@pytest.mark.session
def test_an_analysis_runs_in_the_background(win, qtbot, monkeypatch):
    """The menu item returns at once with the computation in a worker thread; the Analysis menu
    is disabled until the job ends; the result installed in the GUI thread is, bit for bit, what
    the same job computed synchronously gives."""
    import threading
    import mrpytools.analysis.tsstats as S
    from mrpytools.core.jobs import never_cancelled
    from mrpytools.core.view import view_get
    saved, jobs, threads = _background_tsstats(win, monkeypatch)
    action = win._registered_actions["timeSeriesStats"]
    action.trigger()
    assert win._jobs.busy and not action.isEnabled()
    assert not win._registered_actions["corAnal"].isEnabled()
    qtbot.waitUntil(lambda: not win._jobs.busy, timeout=60000)
    assert threads and threads[0] is not threading.main_thread()
    assert action.isEnabled() and saved == [1]
    assert win.statusBar().currentMessage() == "Time series statistics done"
    assert view_get(win.v, "analysisName") == "timeSeriesStats"
    want = S.compute_time_series_stats(jobs[0], lambda f, t: None, never_cancelled).stats[1]
    for i, name in enumerate(S.OVERLAY_NAMES, 1):
        got = np.asarray(view_get(win.v, "overlay", i).data[0, 0])
        assert got.dtype == want[name].dtype and got.tobytes() == want[name].tobytes(), name


@pytest.mark.session
def test_cancel_stops_a_background_analysis_and_installs_nothing(win, qtbot, monkeypatch):
    import threading
    from PySide6 import QtCore, QtWidgets
    from mrpytools.core.view import view_get
    started = threading.Event()
    saved, _, _ = _background_tsstats(win, monkeypatch, compute=_polling_compute(started))
    names, group = view_get(win.v, "analysisNames"), view_get(win.v, "curGroup")
    win._registered_actions["timeSeriesStats"].trigger()
    qtbot.waitUntil(started.is_set, timeout=10000)
    bar = win._jobs._bar
    assert bar.background and bar.cancellable
    assert bar._dlg.windowModality() == QtCore.Qt.WindowModality.NonModal
    qtbot.waitUntil(bar._dlg.isVisible, timeout=5000)
    button = bar._dlg.findChild(QtWidgets.QPushButton)
    assert button is not None
    button.click()                                       # the progress dialog's Cancel
    assert bar.cancelled
    qtbot.waitUntil(lambda: not win._jobs.busy, timeout=10000)
    assert saved == [] and view_get(win.v, "analysisNames") == names
    assert view_get(win.v, "curGroup") == group
    assert win.statusBar().currentMessage() == "Time series statistics cancelled"
    assert win._registered_actions["timeSeriesStats"].isEnabled()


@pytest.mark.session
def test_a_second_analysis_is_refused_while_one_runs(win, qtbot, monkeypatch):
    import threading
    import mrpytools.analysis.coranal as CA
    started = threading.Event()
    _background_tsstats(win, monkeypatch, compute=_polling_compute(started))
    calls = []
    monkeypatch.setattr(CA, "cor_anal", lambda v, **k: calls.append(1) or True)
    win._registered_actions["timeSeriesStats"].trigger()
    qtbot.waitUntil(started.is_set, timeout=10000)
    from mrpytools.plugins.registry import menu_entry
    # one analysis at a time: every item waits, except the plots (they only read)
    assert not any(a.isEnabled() for n, a in win._registered_actions.items()
                   if not menu_entry(n).concurrent)
    assert win._registered_actions["plotMeanTseriesCurrentCurrent"].isEnabled()
    win._run_registered("corAnal")                       # (a shortcut, a script, ...)
    assert calls == [] and "is still running" in win.statusBar().currentMessage()
    win._jobs.cancel()
    qtbot.waitUntil(lambda: not win._jobs.busy, timeout=10000)
    enabled = {n: a.isEnabled() for n, a in win._registered_actions.items()}
    assert enabled["corAnal"] and enabled["motionComp"] and enabled["glmAnalysis"] and enabled["editStimfileMenuItem"]
    win._run_registered("corAnal")
    assert calls == [1]


@pytest.mark.session
def test_closing_the_window_cancels_a_background_analysis(win, qtbot, monkeypatch):
    """Closing waits for the cancelled worker thread (it stops at its next block); nothing is
    installed or saved, and no signal reaches the closed window."""
    import threading
    started = threading.Event()
    saved, _, threads = _background_tsstats(win, monkeypatch, compute=_polling_compute(started))
    win._registered_actions["timeSeriesStats"].trigger()
    qtbot.waitUntil(started.is_set, timeout=10000)
    job = win._jobs.job
    win.close()
    assert job.cancel_requested and not job.running and job.outcome == "cancelled"
    assert not win._jobs.busy and saved == []
    qtbot.wait(100)                                      # what the worker posted is ignored


@pytest.mark.session
def test_background_progress_dialog(win, qtbot):
    """mrWaitBar for a job: modeless, with a Cancel button that sets ``cancelled`` and calls the
    on_cancel functions; closing it after the job ended cancels nothing."""
    from PySide6 import QtWidgets
    got = []
    bar = win._ui.progress("Testing", cancellable=True, background=True)
    bar.on_cancel(lambda: got.append(1))
    assert bar._dlg.isVisible() and not bar._dlg.isModal()
    bar.update(0.25, "a quarter")
    assert bar._dlg.value() == 25 and bar._dlg.labelText() == "a quarter"
    bar._dlg.findChild(QtWidgets.QPushButton).click()
    assert bar.cancelled and got == [1]
    bar.close()
    other = win._ui.progress("Closing", cancellable=True, background=True)
    other.on_cancel(lambda: got.append(2))
    other.close()                                        # QProgressDialog emits canceled: ignored
    assert not other.cancelled and got == [1]


@pytest.mark.session
def test_import_surface_menu_items(win, monkeypatch):
    """File > Base anatomy > Import surface (importSurfaceMenuItem_Callback) and Import FreeSurfer
    subject (mrPyTools' own) are enabled and run edit/surfaces.py's commands with the view."""
    from mrpytools.edit import surfaces as SURF
    calls = []
    monkeypatch.setattr(SURF, "import_surface", lambda v, *a: calls.append(("surface", v)))
    monkeypatch.setattr(SURF, "import_freesurfer", lambda v, *a: calls.append(("freesurfer", v)))
    file_menu = next(a.menu() for a in win.menuBar().actions() if a.text() == "File")
    base_menu = next(a.menu() for a in file_menu.actions() if a.text() == "Base anatomy")
    acts = {a.text(): a for a in base_menu.actions() if a.text()}
    for label in ("Import surface", "Import FreeSurfer subject..."):
        assert acts[label].isEnabled(), label
        acts[label].trigger()
    assert [c[0] for c in calls] == ["surface", "freesurfer"]
    assert all(c[1] is win.v for c in calls)


@pytest.mark.session
def test_import_flat_menu_item(win, monkeypatch):
    """File > Base anatomy > Import flat (importFlatMenuItem_Callback) is enabled and runs
    edit/surfaces.py's import_flat with the view; the base it returns is announced."""
    from mrpytools.edit import surfaces as SURF
    from mrpytools.io.matfile import MatStruct
    calls = []
    monkeypatch.setattr(SURF, "import_flat",
                        lambda v, *a: calls.append(v) or MatStruct(name="my_flat"))
    file_menu = next(a.menu() for a in win.menuBar().actions() if a.text() == "File")
    base_menu = next(a.menu() for a in file_menu.actions() if a.text() == "Base anatomy")
    acts = {a.text(): a for a in base_menu.actions() if a.text()}
    assert acts["Import flat"].isEnabled()
    acts["Import flat"].trigger()
    assert calls == [win.v]
    assert "my_flat" in win.statusBar().currentMessage()


def _fake_make_flat_stages(win, monkeypatch, started=None):
    """makeFlat's prepare/compute replaced (no dialogs, no flattening): compute returns, in a
    worker thread, a copy of the current base named 'xflat' -- or, with ``started``, waits to be
    cancelled. Returns the list of compute threads."""
    import threading
    from mrpytools.analysis import makeflat as MF
    from mrpytools.core.jobs import check_cancelled
    from mrpytools.core.view import view_get
    from mrpytools.io.matfile import MatStruct
    base = view_get(win.v, "base").copy(deep=False)
    base.name = "xflat"
    threads = []

    def prepare(v, params=None, **kw):
        return MF.MakeFlatJob(group_name="Averages", surf=None,
                              params=MatStruct(path="/nowhere", flatFileName="xflat.off"))

    def compute(job, progress, cancelled):
        threads.append(threading.current_thread())
        if started is not None:
            started.set()
            while True:
                check_cancelled(cancelled)
                threading.Event().wait(0.01)
        progress(0.5, "flattening")
        return MF.MakeFlatResult(job=job, summary=None, flipped=False, flat_file="", base=base)
    monkeypatch.setattr(MF, "prepare_make_flat", prepare)
    monkeypatch.setattr(MF, "compute_make_flat", compute)
    return threads


def _choose_make_flat(win):
    """makeFlat as the window's interrogator (Interrogate Overlay on). makeFlat writes a patch,
    so the read-only window's session is made writable for the test (_allow_session_writes): the
    tests fake its stages or cancel its dialog -- nothing is written."""
    from mrpytools.render.display import refresh_display
    _allow_session_writes()
    q = refresh_display(win.v).roi[0]
    win._interrogate_action.trigger()                    # Plots > Interrogate Overlay on
    win.interrogatorEdit.setText("makeFlat")
    win.interrogatorEdit.editingFinished.emit()
    assert win._interrogator == "makeFlat"
    return int(q.x[0]), int(q.y[0])


@pytest.mark.session
def test_make_flat_interrogator_runs_in_the_background(win, qtbot, monkeypatch):
    """makeFlat as the interrogator: the click hands the flattening to the window's job runner
    and opens no graph window; the Analysis menu waits while it runs; the flat base the job
    installs becomes the current base and the status bar names it."""
    import threading
    from mrpytools.core.view import view_get
    threads = _fake_make_flat_stages(win, monkeypatch)
    row, col = _choose_make_flat(win)
    n_graph = len(win._graph_windows)
    win._mouse_clicked(row, col)
    assert win._jobs.busy and win._jobs.job.task.title == "Make flat"
    assert not win._registered_actions["corAnal"].isEnabled()
    clicked = view_get(win.v, "mouseDownBaseCoords")
    assert clicked.shape == (1, 3) and np.all(np.isfinite(clicked))
    qtbot.waitUntil(lambda: not win._jobs.busy, timeout=30000)
    assert threads and threads[0] is not threading.main_thread()
    assert len(win._graph_windows) == n_graph            # no graph window for an act
    assert view_get(win.v, "baseName") == "xflat"
    qtbot.waitUntil(lambda: win.basePopup.currentText() == "xflat", timeout=5000)
    assert win.statusBar().currentMessage() == "Installed flat base xflat"
    assert win._registered_actions["corAnal"].isEnabled()


@pytest.mark.session
def test_make_flat_is_refused_while_a_job_runs_and_can_be_cancelled(win, qtbot, monkeypatch):
    import threading
    from mrpytools.core.view import view_get
    started = threading.Event()
    threads = _fake_make_flat_stages(win, monkeypatch, started=started)
    row, col = _choose_make_flat(win)
    names = view_get(win.v, "baseNames")
    win._mouse_clicked(row, col)
    qtbot.waitUntil(started.is_set, timeout=10000)
    win._mouse_clicked(row, col)                         # a second click: refused
    assert len(threads) == 1 and "is still running" in win.statusBar().currentMessage()
    win._jobs.cancel()
    qtbot.waitUntil(lambda: not win._jobs.busy, timeout=10000)
    assert view_get(win.v, "baseNames") == names
    assert win.statusBar().currentMessage() == "Make flat cancelled"


# --------------------------------------------- registry menus, figures, Plots items (step 1A)
@pytest.mark.session
def test_registry_menus_match_the_registry(win):
    """Plots (after the window's Interrogate Overlay), Overlays, File > Import / Export, Edit >
    Scan, Edit's Select Plugins section, the sections of File > Base anatomy and File > ROI
    (between the window's Load and Save items) and the ROI menu's (between Combine and Restrict)
    are built from the registry: the same rows as
    menu_outline, in MATLAB's order, with the placeholders disabled; a window-built submenu that
    the registry fills (File > Import, File > Export) is enabled exactly when one of its items
    is (disabled while it held placeholders only, before step 3a ported them)."""
    from mrpytools.plugins.registry import menu_description, menu_outline
    plots = _top_menu(win, "Plots").actions()
    assert plots[0].text() == "Interrogate Overlay" and plots[0].isCheckable()
    assert _outline(plots[1:]) == menu_outline(menu_description("/Plots"))
    assert _outline(_top_menu(win, "Overlays").actions()) == \
        menu_outline(menu_description("/Overlays"))
    file_menu = _top_menu(win, "File")
    for title, path in (("Import", "/File/Import"), ("Export", "/File/Export")):
        sub = _submenu(file_menu, title)
        nodes = menu_description(path)
        assert _outline(sub.actions()) == menu_outline(nodes), path
        assert sub.menuAction().isEnabled() == any(n.enabled for n in nodes), path
    for title, path, before, after in (
            ("Base anatomy", "/File/Base anatomy", ("Load", "Load from volume directory"),
             ("Save", "Save As...")),
            ("ROI", "/File/ROI", ("Load",), ("Save selected ROI(s)", "Save Many", "Save All"))):
        assert _outline(_submenu(file_menu, title).actions()) == \
            [(0, "item", t, True, "") for t in before] + menu_outline(menu_description(path)) + \
            [(0, "separator", "", True, "")] + [(0, "item", t, True, "") for t in after], path
    edit = _top_menu(win, "Edit")
    assert _outline(_submenu(edit, "Scan").actions()) == menu_outline(menu_description("/Edit/Scan"))
    acts = edit.actions()
    i = next(k for k, a in enumerate(acts) if a.menu() is not None and a.text() == "ROI")
    j = next(k for k, a in enumerate(acts) if a.text() == "Preferences")
    assert _outline(acts[i + 1:j - 1]) == menu_outline(menu_description("/Edit"))
    assert acts[j - 1].isSeparator()
    # the ROI menu's section, between the window's Combine and its Restrict submenu: GLM_v2's
    # Transform (roi/transform.py), enabled
    roi_acts = _top_menu(win, "ROI").actions()
    c = next(k for k, a in enumerate(roi_acts) if a.menu() is None and a.text() == "Combine")
    r = next(k for k, a in enumerate(roi_acts) if a.menu() is not None and a.text() == "Restrict")
    assert [a.text() for a in roi_acts[:c]] == ["Create", "Add", "Subtract"]
    assert _outline(roi_acts[c + 1:r]) == menu_outline(menu_description("/ROI")) == \
        [(0, "item", "Transform", True, "")]


@pytest.mark.session
def test_menu_rules_follow_the_base_type(win):
    """When a menu opens: Calculate Distance (and its submenu) enabled on a flat only, the Flat
    Viewer item called Surface Viewer on a surface (mlrGuiSet 'baseType')."""
    from mrpytools.core.view import view_set
    calc = win._registered_actions["calcDistMenuItemSeg"]
    calc_menu = win._registry_menus["/Plots/Calculate Distance"]
    viewer = win._registered_actions["flatViewerMenuItem"]
    win._update_registered_actions()                     # (what aboutToShow does)
    assert calc.isEnabled() and calc_menu.menuAction().isEnabled()
    view_set(win.v, "curBase", 1)                        # the surface
    win._update_registered_actions()
    assert not calc.isEnabled() and not calc_menu.menuAction().isEnabled()
    assert viewer.text() == "Surface Viewer" and viewer.isEnabled()      # (ported: step 4a)
    view_set(win.v, "curBase", 5)                        # a volume: no viewer
    win._update_registered_actions()
    assert not viewer.isEnabled()
    view_set(win.v, "curBase", 3)
    win._update_registered_actions()
    assert viewer.text() == "Flat Viewer" and calc.isEnabled()


@pytest.mark.session
def test_plots_menu_mean_time_series_and_fourier(win, qtbot, monkeypatch):
    """Plots > Mean Time Series / Mean Fourier Amp on the restored lV1 and Averages scan: graph
    windows ('Replace' reuses one); a cancelled scan selection plots nothing."""
    pytest.importorskip("pyqtgraph")
    win._registered_actions["plotMeanTseriesCurrentCurrent"].trigger()
    qtbot.waitUntil(lambda: win._graph_win is not None and win._graph_win.isVisible(), timeout=20000)
    first = win._graph_win
    assert first.windowTitle() == "Mean timeseries, group Averages" and len(first.plots) == 1
    win._registered_actions["plotMeanFourierAmpCurrentCurrent"].trigger()
    assert win._graph_win is first and first.windowTitle() == "Mean Fourier amplitude, group Averages"
    assert "Signal (" in _title(first.plots[0])
    monkeypatch.setattr(win._ui, "select_from_list", lambda *a, **k: None)
    win._registered_actions["plotMeanFourierAmpAllSelect"].trigger()   # cancelled
    assert first.windowTitle() == "Mean Fourier amplitude, group Averages"
    monkeypatch.setattr(win._ui, "select_from_list", lambda *a, **k: [1])
    win._registered_actions["plotMeanTseriesAllSelect"].trigger()
    assert first.windowTitle() == "Mean timeseries, group Averages"


@pytest.mark.session
def test_plots_menu_motion_correction_matrices(win):
    """The example session's Averages scan has no motion-compensation transforms:
    dispmotioncorrect's message, in the status bar."""
    win._registered_actions["plotMotionCorrectionMatrices"].trigger()
    assert win.statusBar().currentMessage() == "No associated motion correction transforms"


# ------------------------------------------ Display EPI Images, Spike detection (step 2A)
@pytest.mark.session
def test_graph_window_colorbar_coloured_text_and_partial_redraw(win, qtbot):
    """FigureSpec additions of step 2A: a colorbar under an image panel (the panel's cell holds
    the plot and the bar), a text in several colours, and an update that gives the window the
    same Panel object again (that panel's PlotItem is kept; only the new panel is redrawn)."""
    pytest.importorskip("pyqtgraph")
    import pyqtgraph as pg
    from mrpytools.plot.figure import Colorbar, FigureSpec, Image, Panel, Text, Trace
    matrix = Panel(1, 0, image=Image(np.arange(12.0).reshape(3, 4), cmap="gray", clim=(0, 8)),
                   ydir="normal", colorbar=Colorbar("southoutside", "Max FFT Z value"))

    def tseries(x):
        return Panel(0, 0, vlines=[(x, (0, 0, 0), "-")],
                     traces=[Trace(np.arange(1.0, 5.0), np.ones(4), "linepoints")],
                     texts=[Text(1.0, 1.0, parts=[("Slices: ", (0, 0, 0)), ("1", (1, 0, 0))])])
    h = win._ui.show_figure(FigureSpec("partial", 2, 1, [tseries(1.0), matrix]),
                            name="partialRedrawTest")
    w = h.window
    qtbot.waitUntil(w.isVisible, timeout=5000)
    assert isinstance(w._items[1], pg.GraphicsLayout) and w._items[0] is w.plots[0]
    bars = [it for it in w._items[1].items if isinstance(it, pg.PlotItem) and it is not w.plots[1]]
    assert len(bars) == 1 and len(bars[0].items) == 1           # the colormap strip
    texts = [it for it in w.plots[0].items if isinstance(it, pg.TextItem)]
    assert len(texts) == 1
    assert "Slices: 1" in texts[0].textItem.toPlainText().replace("\xa0", " ")   # (&nbsp;)
    kept, old = w.plots[1], w.plots[0]
    h.update(FigureSpec("partial", 2, 1, [tseries(3.0), matrix]))
    assert w.plots[1] is kept and w.plots[0] is not old
    lines = [it for it in w.plots[0].items if isinstance(it, pg.InfiniteLine)]
    assert len(lines) == 1 and lines[0].value() == 3.0
    h.close()


def _visible_params_dialogs(win, title=None):
    from mrpytools.gui.paramsdialog import ParamsDialog
    return [d for d in win.findChildren(ParamsDialog)
            if d.isVisible() and (title is None or d.windowTitle() == title)]


@pytest.mark.session
def test_plots_menu_display_epi_images(win, qtbot):
    """Plots > Display EPI Images: the modeless dialog and the named window 'mlrDisplayEPI' with
    the restored scan's image; ticking 'displayAllSlices' redraws a montage; 'Animate over
    frames' runs until the button is pressed again (the movie draws with drawnow, so the button
    works meanwhile); OK closes the window and the dialog."""
    pytest.importorskip("pyqtgraph")
    import time
    from PySide6 import QtCore, QtWidgets
    from pyqtgraph import ImageItem
    from mrpytools.plot.epi import EpiDisplay
    win._registered_actions["plotsDisplayEPIImages"].trigger()
    h = win._ui.current_figure("mlrDisplayEPI")
    assert h is not None and not h.closed
    w = h.window
    qtbot.waitUntil(w.isVisible, timeout=10000)
    dialogs = _visible_params_dialogs(win, "EPI images for Averages")
    assert len(dialogs) == 1
    dlg = dialogs[0]
    display = dlg._callback.__self__
    assert isinstance(display, EpiDisplay) and display.handle is h

    def image():
        return [it for it in w.plots[0].items if isinstance(it, ImageItem)][0].image
    assert image().shape == (168, 204, 3)                        # one 168 x 204 slice
    assert _title(w.plots[0]).startswith("Scan: 1 slice ")
    dlg._rows["displayAllSlices"].setChecked(True)               # -> the dialog's callback
    assert image().shape[:2] == (168 * 8, 204 * 8)               # 54 slices: 8 x 8 tiles
    assert "slice 1:54 frame 1/160" in _title(w.plots[0])
    dlg._rows["displayAllSlices"].setChecked(False)
    movie = dlg._rows["frameNumMovie"]
    t0 = time.monotonic()
    QtCore.QTimer.singleShot(400, movie.click)                   # pressed again during the movie
    QtCore.QTimer.singleShot(8000, lambda: setattr(display, "stop_animating", True))  # (safety)
    movie.click()
    assert time.monotonic() - t0 < 6, "the button did not stop the movie"
    assert not display.animating and "frame 1/160" not in _title(w.plots[0])
    assert dlg._rows["frameNum"].findChild(QtWidgets.QLineEdit).text() == \
        "%d" % display.params["frameNum"]                        # the dialog followed it
    bb = dlg.findChild(QtWidgets.QDialogButtonBox)
    bb.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
    assert h.closed and display.closed
    assert not _visible_params_dialogs(win, "EPI images for Averages")


@pytest.mark.session
def test_plots_menu_spike_detection(win, qtbot, monkeypatch):
    """Plots > Spike detection on the restored Averages scan (two slices only, to keep it
    short; nothing is saved): the parameter dialog (answered OK here), the detection in the
    background, then the figure -- four panels, the spike matrix with its colorbar -- and the
    controller dialog. A click on the matrix and an arrow key move the cursor; a higher
    criterion rebuilds the controller in place; OK stores the criterion and closes the figure."""
    pytest.importorskip("pyqtgraph")
    import pyqtgraph as pg
    from PySide6 import QtCore, QtWidgets
    import mrpytools.core.mlr as M
    from mrpytools.core.view import view_get
    from mrpytools.plot import spikes as S
    _allow_session_writes()               # (its save is replaced: computing is allowed then)
    monkeypatch.setattr(M, "save_session", lambda *a, **k: None)      # never the example session
    real_prepare = S.prepare_spike_detector

    def two_slices(*a, **k):
        job = real_prepare(*a, **k)
        for s in job.scans:
            if s.dims:
                s.dims = (s.dims[0], s.dims[1], 2)
        return job
    monkeypatch.setattr(S, "prepare_spike_detector", two_slices)
    real_dialog = QtUI.params_dialog

    def dialog(self, title, info, defaults=None, **kw):              # the modal one: OK
        if kw.get("callback") is None:
            return dict(defaults or {})
        return real_dialog(self, title, info, defaults, **kw)
    monkeypatch.setattr(QtUI, "params_dialog", dialog)
    win._registered_actions["plotSpikeDetection"].trigger()
    qtbot.waitUntil(lambda: not win._jobs.busy, timeout=60000)
    w = win._graph_win
    assert w is not None and w.windowTitle().startswith("Spike Detector - Averages:1 ")
    h = w.handle
    assert len(w.plots) == 4 and isinstance(w._items[3], pg.GraphicsLayout)   # matrix + colorbar
    hit = w.panel_at(w.plots[3].getViewBox().mapViewToScene(QtCore.QPointF(10.0, 2.0)))
    assert hit is not None and hit[0] == 3
    h.click(*hit, frozenset())
    assert _title(w.plots[0]).startswith("Slice 2, Frame 10")
    qtbot.keyClick(w.layout_widget, QtCore.Qt.Key.Key_Left)    # (drawn just after the key event)
    qtbot.waitUntil(lambda: _title(w.plots[0]).startswith("Slice 2, Frame 9"),
                    timeout=5000)
    old = _visible_params_dialogs(win, "mlrSpikeDetector")
    assert len(old) == 1
    old, pos = old[0], old[0].pos()
    up = [b for b in old._rows["criterion"].findChildren(QtWidgets.QToolButton)
          if b.text() == "▲"][0]
    up.click()                                                   # criterion 4.5: rebuilt
    new = _visible_params_dialogs(win, "mlrSpikeDetector")
    assert len(new) == 1 and new[0] is not old
    assert (new[0].pos() - pos).manhattanLength() < 40           # where the old one was
    assert "z>4.5)" in _title(w.plots[2])
    bb = new[0].findChild(QtWidgets.QDialogButtonBox)
    bb.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
    assert h.closed and not _visible_params_dialogs(win, "mlrSpikeDetector")
    stored = view_get(win.v, "spikeInfo", 1, view_get(win.v, "currentGroup"))
    assert stored.currentCriterion == 4.5 and stored.currentFrame == 9.0


def _local_surfrelax():
    """The example subject's surfRelax folder (MRPY_TEST_SURFRELAX: tests/_example_data.py) if it
    holds the left white-matter surface (*_left_WM.off), else None."""
    p = _example_data.data_path("MRPY_TEST_SURFRELAX")
    return p if p is not None and glob.glob(os.path.join(glob.escape(p), "*_left_WM.off")) \
        else None


@pytest.mark.session
def test_calculate_distance_picks_points_on_the_flat(win, qtbot, monkeypatch):
    """Plots > Calculate Distance > Calculate Distance (segments): getpts as a point-picking mode
    on the main image (clicks injected while the item waits in its local event loop), then the
    distances in an information dialog; Esc cancels."""
    from PySide6 import QtCore
    from mrpytools.core.view import view_set
    surf = _local_surfrelax()
    if surf is None:
        pytest.skip(NO_SURFRELAX)
    view_set(win.v, "baseCoordMapPath", surf)            # (in memory; the window is read-only)
    monkeypatch.setattr(win, "_tool_modifiers", lambda: (False, False))
    shown = []
    monkeypatch.setattr(QtUI, "_exec_info_dialog",
                        lambda self, box: shown.append(box.informativeText()))
    win.refresh()

    held = []

    def clicks():
        assert win._picking is not None and win.imageView.tool_active
        win._tool_pointer("press", 150.0, 180.0, 1)
        win._tool_pointer("move", 170.0, 180.0, 1)
        assert win.imageView._preview                        # the line follows the pointer
        win._tool_pointer("press", 180.0, 180.0, 1)
        win._tool_pointer("double", 180.0, 180.0, 1)         # the point under it is held ...
        held.append(win._tool is not None and win._tool.dragging)
        win._tool_pointer("release", 180.0, 180.0, 1)        # ... and the release ends the picking
    guard = QtCore.QTimer(win)                               # (a safety net: the picking waits in an event
    guard.setSingleShot(True)                                #  loop of its own -- never for ever)
    guard.timeout.connect(win._cancel_tool)
    guard.start(20000)
    try:
        QtCore.QTimer.singleShot(0, clicks)
        win._registered_actions["calcDistMenuItemSeg"].trigger()
        assert win._picking is None and win._tool is None and held == [True]
        assert len(shown) == 1 and shown[0].startswith("Dijkstra Distance betwen pts A and B on surface:")
        assert win.imageView._preview                        # calcDist's line, until the redraw
        # Esc cancels: nothing computed, no dialog (the first Esc undoes the press that holds
        # the point, the second cancels the picking)
        QtCore.QTimer.singleShot(0, lambda: (win._tool_pointer("press", 150.0, 180.0, 1),
                                             win._tool_key("escape"), win._tool_key("escape")))
        win._registered_actions["calcDistMenuItemSeg"].trigger()
        assert len(shown) == 1 and win._tool is None and win._picking is None
    finally:
        guard.stop()


@pytest.mark.session
def test_graph_window_images_handlers_and_named_windows(win, qtbot):
    """A FigureSpec with an image panel (gray, row 1 at the top, equal aspect, axis off), a line
    and a text on it, and a plot panel with hline and ylim; the click handler gets data
    coordinates, a key reaches on_key, closing a named window calls its on_close."""
    pytest.importorskip("pyqtgraph")
    from PySide6 import QtCore
    from pyqtgraph import ImageItem
    from mrpytools.plot.figure import FigureSpec, Image, Panel, Text, Trace
    state = {"clicks": [], "keys": []}

    def build():
        return FigureSpec("interactive", 1, 2, [
            Panel(0, 0, title="clicks %d" % len(state["clicks"]), equal=True, axis_off=True,
                  image=Image(np.arange(12, dtype=float).reshape(3, 4), cmap="gray"),
                  traces=[Trace(np.array([1.0, 4.0]), np.array([1.0, 3.0]), "line", (1, 0, 1), 3.0)],
                  texts=[Text(1.0, 1.0, "a")]),
            Panel(0, 1, ylim=(-1.0, 1.0), hlines=[(0.0, (0, 0, 0), ":")],
                  traces=[Trace(np.arange(5.0), np.zeros(5), "linepoints")])],
            on_click=on_click, on_key=on_key)

    def on_click(i, x, y, mods):
        state["clicks"].append((i, round(x, 3), round(y, 3)))
        return build()

    def on_key(key):
        state["keys"].append(key)
        return build()
    h = win._ui.show_figure(build(), name="testWindow")
    w = h.window
    qtbot.waitUntil(w.isVisible, timeout=5000)
    qtbot.wait(200)                                       # (the layout settles)
    images = [it for it in w.plots[0].items if isinstance(it, ImageItem)]
    assert len(images) == 1 and images[0].image.shape == (3, 4, 3)
    assert w.plots[0].getViewBox().yInverted() and not w.plots[1].getViewBox().yInverted()
    vb = w.plots[0].getViewBox()
    hit = w.panel_at(vb.mapViewToScene(QtCore.QPointF(2.0, 1.0)))
    assert hit is not None and hit[0] == 0 and abs(hit[1] - 2.0) < 0.05 and abs(hit[2] - 1.0) < 0.05
    h.click(*hit, frozenset())
    assert state["clicks"][0][0] == 0 and "clicks 1" in _title(w.plots[0])
    qtbot.keyClick(w.layout_widget, QtCore.Qt.Key.Key_Right)
    assert state["keys"] == ["right"]
    assert win._graph_win is not w                        # a named window is not a graph window
    closed = []
    h.on_close(lambda: closed.append(1))
    w.close()
    assert h.closed and closed == [1]


@pytest.mark.session
def test_new_graph_window_becomes_the_current_one(win, qtbot):
    pytest.importorskip("pyqtgraph")
    from mrpytools.plot.figure import FigureSpec, Panel
    window_menu = _top_menu(win, "Window")
    next(a for a in window_menu.actions() if a.text() == "New Graph Window").trigger()
    w = win._graph_win
    assert w is not None and w.windowTitle() == "Graph"
    win._ui.show_figure(FigureSpec("reused", 1, 1, [Panel(0, 0)]))
    assert win._graph_win is w and w.windowTitle() == "reused"
    assert w in win._graph_windows


@pytest.mark.session
def test_edit_scan_items_from_the_registry(win, monkeypatch):
    """Edit > Scan > Info and Transforms > sform run as registry items (the sform dialog is
    MATLAB's editable 'scanSform', edit/transforms.py; cancelled here: nothing asked, nothing
    saved -- the read-only window's session is made writable for it: _allow_session_writes)."""
    from mrpytools.core.mlr import mlr
    _allow_session_writes()
    seen = []
    monkeypatch.setattr(mlr, "params_dialog", lambda title, info, defaults=None, **k: seen.append(title))
    monkeypatch.setattr(mlr, "ask", lambda *a, **k: pytest.fail("no question after a Cancel"))
    win._registered_actions["infoScanMenuItem"].trigger()
    win._registered_actions["sformScanMenuItem"].trigger()
    assert seen == ["Scan info", "scanSform"]
    assert win._registered_actions["infoScanMenuItem"].shortcut().toString() == "Ctrl+I"


# ------------------------------------------------------- File > Import / Export (step 3a)
_IMPORT_EXPORT = ("importGroupMenuItem", "importTSeriesMenuItem", "importOverlayMenuItem",
                  "mlrExportForAnalysis", "exportAnatomyMenuItem", "exportTSeriesMenuItem",
                  "exportOverlayMenuItem", "exportROIMenuItem", "exportImageMenuItem")


@pytest.mark.session
def test_file_import_export_items_from_the_registry(win, monkeypatch, tmp_path):
    """File > Import / Export: every item enabled; Anatomy and Time Series say MATLAB's 'not yet
    implemented'; a cancelled file dialog does nothing; Export > Overlay writes the current
    overlay (co of the restored Averages corAnal) into the current base's space, in tmp_path."""
    from mrpytools.core.mlr import mlr
    win._update_registered_actions()
    acts = win._registered_actions
    for name in _IMPORT_EXPORT:
        assert acts[name].isEnabled(), name
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    acts["exportAnatomyMenuItem"].trigger()
    acts["exportTSeriesMenuItem"].trigger()
    assert warned == ["exportAnatomy not yet implemented", "exportTSeries not yet implemented"]
    monkeypatch.setattr(win._ui, "put_file", lambda *a, **k: None)
    acts["exportOverlayMenuItem"].trigger()                    # cancelled: nothing written
    monkeypatch.setattr(win._ui, "put_file", lambda *a, **k: str(tmp_path / "ov.img"))
    acts["exportOverlayMenuItem"].trigger()
    assert (tmp_path / "ov.hdr").is_file() and (tmp_path / "ov.img").is_file()
    assert win.statusBar().currentMessage() == "Exported the overlay to ov.img"


@pytest.mark.session
def test_export_images_item_opens_a_modeless_dialog(win, qtbot):
    """File > Export > Export Images: GLM_v2's modeless 'Export Slices Parameters' dialog (a
    flat base: depthMode instead of sliceList) with its Export Image button; the window stays
    usable. Closing it does nothing."""
    from PySide6 import QtWidgets
    from mrpytools.gui.paramsdialog import ParamsDialog
    win._registered_actions["exportImageMenuItem"].trigger()
    dialogs = [w for w in QtWidgets.QApplication.topLevelWidgets()
               if isinstance(w, ParamsDialog) and w.isVisible()
               and w.windowTitle() == "Export Slices Parameters"]
    assert len(dialogs) == 1
    dlg = dialogs[0]
    assert not dlg.isModal()
    assert "depthMode" in dlg.values() and "sliceList" not in dlg.values()
    buttons = [b.text() for b in dlg.findChildren(QtWidgets.QPushButton)]
    assert "Export Image" in buttons
    dlg.close()                                  # (deleted on close: look it up again)
    qtbot.waitUntil(lambda: not any(isinstance(w, ParamsDialog) and w.isVisible()
                                    for w in QtWidgets.QApplication.topLevelWidgets()),
                    timeout=5000)


def test_import_and_export_items_in_the_window(scan_win, qtbot, monkeypatch, tmp_path):
    """File > Import > Time Series (the test answers the dialogs) adds a scan -- the status bar
    says so and the scan slider follows -- and File > Export > Export for Analysis writes the
    structure to the chosen file."""
    from mrpytools.core.view import view_get
    from mrpytools.io import matfile, nifti
    from mrpytools.io.matfile import MatStruct
    w, root = scan_win
    ext = tmp_path / "ext"
    ext.mkdir()
    pd = np.ones((8, 1))
    pd[1:4, 0] = (2.0, 2.0, 3.0)
    pd[4, 0] = 1.5
    q = np.diag([2.0, 2.0, 3.0, 1.0])
    nifti.write_nifti(str(ext / "new.nii"), np.ones((4, 5, 3, 8), np.float32),
                      MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0,
                                sform44=q.copy(), sform_code=1.0), "float32")
    monkeypatch.setattr(w._ui, "get_file", lambda *a, **k: [str(ext / "new.nii")])
    monkeypatch.setattr(w._ui, "params_dialog",
                        lambda title, info, defaults=None, **k: dict(defaults or {}))
    w._update_registered_actions()
    w._registered_actions["importTSeriesMenuItem"].trigger()
    assert view_get(w.v, "nScans") == 3
    assert w.statusBar().currentMessage() == "Imported 1 scan: new.nii"
    qtbot.waitUntil(lambda: w._state.get("nScans") == 3, timeout=5000)
    monkeypatch.setattr(w._ui, "put_file", lambda *a, **k: str(tmp_path / "out.mat"))
    w._registered_actions["mlrExportForAnalysis"].trigger()
    out = matfile.loadmat(str(tmp_path / "out.mat"))["output"]
    assert out.groupName == "Raw" and out.nroi == 0
    assert w.statusBar().currentMessage() == "Exported to out.mat"


@pytest.mark.session
def test_combine_transform_overlays_item(win, qtbot, monkeypatch):
    """Overlays > Combine/Transform Overlays (step 3b) on the restored Averages corAnal: the
    parameter dialog (answered here: coherenceToP with n = 160), the overlay choice (co), a new
    overlay in the analysis and in the overlay list, the status-bar line."""
    from mrpytools.core.view import view_get
    seen = {}

    def dialog(title, info, defaults=None, **k):
        seen["title"] = title
        values = {e[0]: (e[1][0] if isinstance(e[1], list) else e[1]) for e in info}
        values.update(combineFunction="coherenceToP", additionalArgs="150.6")
        return values
    monkeypatch.setattr(win._ui, "params_dialog", dialog)
    monkeypatch.setattr(win._ui, "select_from_list", lambda *a, **k: [1])
    action = win._registered_actions["transformOverlaysMenuItem"]
    win._update_registered_actions()
    assert action.isEnabled()
    action.trigger()
    assert seen["title"] == "Overlay Combination parameters"
    assert view_get(win.v, "overlayNames")[-1] == "coherenceToP(co,150.6)"
    assert win.statusBar().currentMessage() == "Installed 1 overlay: coherenceToP(co,150.6)"
    qtbot.waitUntil(lambda: win.overlayList.count() == 4, timeout=5000)


# ----------------------------------- graph windows, menus, jobs (review of steps 1A and 2A)
@pytest.mark.session
def test_graph_window_panels_are_static_and_blank_cells_stay(win, qtbot):
    """As MATLAB axes: no context menu, no mouse panning or zooming, no autoscale button; the
    cells of the grid no panel takes keep their place (subplot's blank slots) instead of
    collapsing."""
    pytest.importorskip("pyqtgraph")
    import pyqtgraph as pg
    from mrpytools.plot.figure import FigureSpec, Image, Panel, Trace
    spec = FigureSpec("grid", 2, 2, [
        Panel(0, 0, traces=[Trace(np.arange(3.0), np.arange(3.0), "linepoints")]),
        Panel(1, 1, image=Image(np.arange(6.0).reshape(2, 3)))])
    h = win._ui.show_figure(spec, name="gridTest")
    w = h.window
    qtbot.waitUntil(w.isVisible, timeout=5000)
    ci = w.layout_widget.ci
    assert ci.getItem(0, 0) is w.plots[0] and ci.getItem(1, 1) is w.plots[1]
    for r, c in ((0, 1), (1, 0)):
        blank = ci.getItem(r, c)
        assert blank is not None and not isinstance(blank, pg.PlotItem)
    for plot in w.plots:
        vb = plot.getViewBox()
        assert list(vb.state["mouseEnabled"]) == [False, False]
        assert not plot.menuEnabled() and not vb.menuEnabled() and plot.buttonsHidden
    h.close()


@pytest.mark.session
def test_graph_window_moves_cursors_in_place(win, qtbot):
    """A panel whose only change is its cursors (figure.with_cursors) keeps its PlotItem: the
    cursor lines are replaced, nothing else (mlrSpikeDetector's time-series cursor)."""
    pytest.importorskip("pyqtgraph")
    from mrpytools.plot.figure import FigureSpec, Panel, Trace, with_cursors
    base = Panel(0, 0, xlim=(0.0, 10.0), ylim=(0.0, 1.0),
                 traces=[Trace(np.arange(10.0), np.linspace(0, 1, 10), "linepoints")])

    def at(x):
        return FigureSpec("cursor", 1, 1, [with_cursors(
            base, [Trace(np.array([x, x]), np.array([0.0, 1.0]), "line")])])
    h = win._ui.show_figure(at(1.0), name="cursorTest")
    w = h.window
    qtbot.waitUntil(w.isVisible, timeout=5000)
    plot, first = w.plots[0], list(w._cursor_items[0])
    n = len(plot.items)
    h.update(at(4.0))
    assert w.plots[0] is plot and len(plot.items) == n            # not redrawn
    assert not any(it in plot.items for it in first)
    (line,) = w._cursor_items[0]
    assert list(line.getData()[0]) == [4.0, 4.0]
    h.update(FigureSpec("cursor", 1, 1, [Panel(0, 0, traces=[Trace(np.arange(3.0), np.ones(3))])]))
    assert w.plots[0] is not plot                                  # another panel: redrawn
    h.close()


@pytest.mark.session
def test_a_handler_redraw_waits_until_its_event_is_handled(win, qtbot):
    """A click or key handler runs inside pyqtgraph's event dispatch: the redraw it asks for is
    made just after (the items under the mouse are not removed while their event runs). A key
    held down is dropped while that redraw is pending."""
    pytest.importorskip("pyqtgraph")
    from PySide6 import QtCore, QtGui
    from mrpytools.plot.figure import FigureSpec, Panel
    state = {"n": 0, "keys": []}

    def build():
        return FigureSpec("deferred", 1, 1, [Panel(0, 0, title="n=%d" % state["n"])],
                          on_key=on_key, on_click=on_click)

    def on_key(key):
        state["n"] += 1
        state["keys"].append(key)
        return build()

    def on_click(i, x, y, mods):
        state["n"] += 1
        return build()
    h = win._ui.show_figure(build(), name="deferredTest")
    w = h.window
    qtbot.waitUntil(w.isVisible, timeout=5000)
    drawn = w.spec
    w._dispatch(lambda: h.click(0, 1.0, 1.0, frozenset()))         # (as _clicked does)
    assert state["n"] == 1 and h.spec is not drawn and w.spec is drawn and w._pending
    qtbot.waitUntil(lambda: w.spec is h.spec, timeout=2000)
    assert "n=1" in _title(w.plots[0])
    no = QtCore.Qt.KeyboardModifier.NoModifier
    press = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Right, no, "", False)
    repeat = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Right, no, "", True)
    assert w._key(press) and state["keys"] == ["right"] and w._pending is not None
    assert w._key(repeat) and state["keys"] == ["right"]           # dropped: a redraw pending
    qtbot.waitUntil(lambda: w._pending is None, timeout=2000)
    assert w._key(repeat) and state["keys"] == ["right", "right"]
    h.close()


@pytest.mark.session
def test_a_failing_partial_redraw_falls_back_to_a_full_one(win, qtbot, monkeypatch):
    """If replacing one panel fails half-way, the window draws the figure whole and keeps a
    consistent state (the next click does not trip over items no longer in the layout); the
    failure goes to the log only."""
    pytest.importorskip("pyqtgraph")
    from mrpytools.plot.figure import FigureSpec, Panel
    keep = Panel(0, 0, title="kept")
    h = win._ui.show_figure(FigureSpec("fallback", 2, 1, [keep, Panel(1, 0, title="a")]),
                            name="fallbackTest")
    w = h.window
    qtbot.waitUntil(w.isVisible, timeout=5000)
    real, calls = w.layout_widget.removeItem, []

    def broken(item):
        calls.append(item)
        raise ValueError("Could not determine index of item")
    monkeypatch.setattr(w.layout_widget, "removeItem", broken)
    h.update(FigureSpec("fallback", 2, 1, [keep, Panel(1, 0, title="b")]))
    assert calls and w.spec is h.spec and len(w.plots) == len(w._items) == 2
    assert "b" in _title(w.plots[1])
    monkeypatch.setattr(w.layout_widget, "removeItem", real)
    kept = w.plots[0]
    h.update(FigureSpec("fallback", 2, 1, [keep, Panel(1, 0, title="c")]))   # partial again
    assert w.plots[0] is kept and "c" in _title(w.plots[1])
    h.close()


@pytest.mark.session
def test_mouse_moves_reach_on_move_with_the_last_position(win, qtbot):
    """Moves faster than ~30 a second are coalesced, and the last position is always handed on
    (a cursor does not stop short of the mouse)."""
    pytest.importorskip("pyqtgraph")
    from PySide6 import QtCore
    from mrpytools.plot.figure import FigureSpec, Panel
    seen = []

    def on_move(i, x, y):
        seen.append(round(x, 1))
        return None
    h = win._ui.show_figure(FigureSpec("moves", 1, 1, [Panel(0, 0, xlim=(0.0, 10.0),
                                                              ylim=(0.0, 10.0))],
                                       on_move=on_move), name="movesTest")
    w = h.window
    qtbot.waitUntil(w.isVisible, timeout=5000)
    qtbot.wait(200)                                                # (the layout settles)
    vb = w.plots[0].getViewBox()
    for x in (2.0, 3.0, 4.0, 5.0):
        w._moved(vb.mapViewToScene(QtCore.QPointF(x, 5.0)))
    qtbot.waitUntil(lambda: bool(seen) and seen[-1] == 5.0, timeout=2000)
    # only the test's own positions count: the real pointer resting or moving over the new
    # window adds hover moves of its own (his run of 2026-11-30: 0.8, 0.9, 0.9, 0.9, then 5.0)
    assert len([x for x in seen if x in (2.0, 3.0, 4.0, 5.0)]) <= 2
    h.close()


@pytest.mark.session
def test_activating_a_graph_window_makes_it_the_one_replace_reuses(win, qtbot):
    """selectGraphWin's 'Replace' reuses the graph window the user brought to the front last."""
    pytest.importorskip("pyqtgraph")
    from PySide6 import QtCore
    from mrpytools.plot.figure import FigureSpec, Panel
    h1 = win._ui.show_figure(FigureSpec("first", 1, 1, [Panel(0, 0)]))
    h2 = win._ui.show_figure(FigureSpec("second", 1, 1, [Panel(0, 0)]), new=True)
    assert win._graph_win is h2.window
    w1 = h1.window
    w1.isActiveWindow = lambda: True                               # (the window manager's say)
    w1.changeEvent(QtCore.QEvent(QtCore.QEvent.Type.ActivationChange))
    assert win._graph_win is w1
    h3 = win._ui.show_figure(FigureSpec("third", 1, 1, [Panel(0, 0)]))
    assert h3.window is w1 and h1.closed and not h2.closed
    h2.close()
    h3.close()


@pytest.mark.session
def test_a_job_end_waits_for_point_picking_and_commands(win):
    """A background analysis' install (it may switch the group) waits while getpts picks points
    in its local event loop or a command runs, as it waits for a modal dialog."""
    assert win._jobs._can_end()
    win._picking = {"tool": None, "loop": None, "points": None}
    try:
        assert not win._jobs._can_end()
    finally:
        win._picking = None
    win._commands_running += 1
    try:
        assert not win._jobs._can_end()
    finally:
        win._commands_running -= 1
    assert win._jobs._can_end()


@pytest.mark.session
def test_menu_labels_ampersand_motion_compensation_and_roi_info(win):
    """An '&' in a label is shown (not taken as a mnemonic), also after the labels are applied
    again; Analysis > Motion Compensation reads as MATLAB's (with GLM_v2's Apply MotionComp
    Transforms, ported: analysis/applymotioncomp.py); Edit > ROI > Info has its separator."""
    a = win._registered_actions["recomputeAnalysis"]
    assert a.text() == "View/Modify Params && Recompute"
    win._update_registered_actions()
    assert a.text() == "View/Modify Params && Recompute"           # not escaped twice
    mc = _submenu(_top_menu(win, "Analysis"), "Motion Compensation").actions()
    assert [x.text() for x in mc] == ["Full Motion Comp", "Within Scans", "Between Scans",
                                      "Slice Time Correction (only)", "Apply MotionComp Transforms"]
    assert all(x.isEnabled() for x in mc)
    roi = _submenu(_top_menu(win, "Edit"), "ROI").actions()
    i = next(k for k, x in enumerate(roi) if x.text() == "Info")
    assert roi[i - 1].isSeparator()


@pytest.mark.session
def test_calculate_distance_busy_cursor_covers_the_computation_only(win, qtbot, monkeypatch):
    """No busy cursor while the points are picked; the wait cursor while the surfaces load and
    Dijkstra runs; put back afterwards."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.core.view import view_set
    from mrpytools.plot import calcdist as CD
    surf = _local_surfrelax()
    if surf is None:
        pytest.skip(NO_SURFRELAX)
    view_set(win.v, "baseCoordMapPath", surf)
    monkeypatch.setattr(win, "_tool_modifiers", lambda: (False, False))
    monkeypatch.setattr(QtUI, "_exec_info_dialog", lambda self, box: None)
    win.refresh()
    cursors = {}

    def shape():
        c = QtWidgets.QApplication.overrideCursor()
        return None if c is None else c.shape()
    real = CD._distances

    def distances(*a, **k):
        cursors["computing"] = shape()
        return real(*a, **k)
    monkeypatch.setattr(CD, "_distances", distances)

    def clicks():
        cursors["picking"] = shape()
        win._tool_pointer("press", 150.0, 180.0, 1)
        win._tool_pointer("press", 180.0, 180.0, 1)
        win._tool_pointer("double", 180.0, 180.0, 1)
        win._tool_pointer("release", 180.0, 180.0, 1)        # (a double click ends at its release)
    guard = QtCore.QTimer(win)                               # (a safety net: never wait for ever)
    guard.setSingleShot(True)
    guard.timeout.connect(win._cancel_tool)
    guard.start(20000)
    QtCore.QTimer.singleShot(0, clicks)
    try:
        win._registered_actions["calcDistMenuItemSeg"].trigger()
    finally:
        guard.stop()
    assert cursors["picking"] is None
    assert cursors["computing"] == QtCore.Qt.CursorShape.WaitCursor
    assert QtWidgets.QApplication.overrideCursor() is None


@pytest.mark.session
def test_spike_detection_stays_usable_while_a_job_runs(win, qtbot, monkeypatch):
    """Plots > Spike detection is concurrent: enabled while an analysis computes; a scan without
    stored spike information would have to compute, so it is refused -- a warning, no
    parameter dialog, no second job."""
    import threading
    from mrpytools.core.mlr import mlr
    started = threading.Event()
    _background_tsstats(win, monkeypatch, compute=_polling_compute(started))
    win._registered_actions["timeSeriesStats"].trigger()
    qtbot.waitUntil(started.is_set, timeout=10000)
    try:
        win._update_registered_actions()
        assert win._registered_actions["plotSpikeDetection"].isEnabled()
        warned, dialogs = [], []
        monkeypatch.setattr(mlr, "warn", warned.append)
        monkeypatch.setattr(QtUI, "params_dialog", lambda self, *a, **k: dialogs.append(a[0]))
        win._registered_actions["plotSpikeDetection"].trigger()
        assert dialogs == [] and warned and "is still running" in warned[-1]
        assert win._jobs.job.task.name == "timeSeriesStats"
    finally:
        win._jobs.cancel()
        qtbot.waitUntil(lambda: not win._jobs.busy, timeout=10000)


# ------------------------------------ searchForVoxel, Edit > Scan, Select Plugins (step 2B)
def _params_dialogs(win, title):
    """The open parameter dialogs (gui/paramsdialog.py) titled ``title``."""
    from mrpytools.gui.paramsdialog import ParamsDialog
    return [d for d in win.findChildren(ParamsDialog) if d.windowTitle() == title and d.isVisible()]


def _choose_search_for_voxel(win):
    from mrpytools.render.display import refresh_display
    q = refresh_display(win.v).roi[0]
    win._interrogate_action.trigger()                    # Plots > Interrogate Overlay on
    i = win.interrogatorPopup.findText("searchForVoxel")
    assert i == 3                                        # after timecoursePlot and makeFlat
    win.interrogatorPopup.activated.emit(i)
    assert win._interrogator == "searchForVoxel"
    return int(q.x[0]), int(q.y[0])


@pytest.mark.session
def test_search_for_voxel_marks_the_voxel(win, qtbot, session_dir):
    """A click on the flat with searchForVoxel: 'Look for voxel' opens without blocking the window
    and continuous mode's window follows the pointer over the image; OK switches to the volume
    base and the slice through the voxel and draws the dot, which the next redraw removes."""
    pytest.importorskip("pyqtgraph")
    from mrpytools.plot import searchvoxel as SV
    tseries = os.path.splitext(_example_tseries_file(session_dir))[0]     # the volume base
    row, col = _choose_search_for_voxel(win)
    win._mouse_clicked(row, col)
    dialogs = _params_dialogs(win, "Look for voxel")
    assert len(dialogs) == 1 and not dialogs[0].isModal()
    cm = SV.continuous_mode()
    assert cm is not None
    qtbot.waitUntil(lambda: cm.handle.window is not None and cm.handle.window.isVisible(),
                    timeout=10000)
    assert cm.handle.window.windowTitle() == "searchForVoxel"
    win._mouse_moved(row, col)                           # the pointer over the flat
    assert cm.handle.spec.panels[0].title.startswith("BaseCoord: ")
    assert cm.handle.spec.panels[0].image is not None
    dialogs[0].accept()                                  # OK
    assert not SV.continuous_mode_active() and cm.handle.closed
    qtbot.waitUntil(lambda: win.basePopup.currentText() == tseries, timeout=10000)
    qtbot.waitUntil(lambda: len(win.imageView._marks) == 1, timeout=10000)
    assert win.stackA.currentIndex() == 0                # a volume: the slice rows
    win.refresh()                                        # the next redraw: the dot goes
    assert not win.imageView._marks


@pytest.mark.session
def test_search_for_voxel_click_ends_continuous_mode_and_cancel(win, qtbot):
    """While continuous mode runs, a click on the main image ends it (MATLAB's
    WindowButtonDownFcn) and opens no second dialog; Cancel changes nothing."""
    pytest.importorskip("pyqtgraph")
    from mrpytools.core.view import view_get
    from mrpytools.plot import searchvoxel as SV
    row, col = _choose_search_for_voxel(win)
    base = view_get(win.v, "curBase")
    win._mouse_clicked(row, col)
    (dlg,) = _params_dialogs(win, "Look for voxel")
    cm = SV.continuous_mode()
    win._mouse_clicked(row, col)
    assert not SV.continuous_mode_active() and cm.handle.closed
    assert len(_params_dialogs(win, "Look for voxel")) == 1
    dlg.reject()                                         # Cancel
    assert view_get(win.v, "curBase") == base
    win.refresh()
    assert not win.imageView._marks


@pytest.mark.session
def test_marks_layer_on_images_and_surfaces(win, qtbot):
    """gui/imageview.py set_marks: dots at image positions on a 2-D base, nothing where they do
    not apply; None removes them. On a surface the marks are items of the surface display's
    scene (gui/surfpick.py surface_mark_items): the redraw after mark_image draws a dot at each
    vertex of the surface (numbers past its end left out), and the 2-D layer draws nothing."""
    from mrpytools.core.view import view_set
    from mrpytools.plot.mainimage import ImageMarks, mark_image
    win.refresh()
    iv = win.imageView
    assert iv.set_marks(ImageMarks(points=np.array([[10.0, 20.0], [30.0, 40.0]]),
                                   color=(1.0, 0.0, 0.0))) == 2
    assert len(iv._marks) == 1
    assert iv.set_marks(ImageMarks(vertices=(5,))) == 0          # no surface on screen
    assert iv.set_marks(None) == 0 and not iv._marks
    view_set(win.v, "curBase", 1)                                # the surface
    win.refresh()
    mark_image(win.v, vertices=(5, 10 ** 9), size=12.0)          # (past the end: left out)
    win.refresh()
    marks = [d for d in iv.surface.drawer._drawn if getattr(d.item, "tag", "") == "mark"]
    assert len(marks) == 1 and len(marks[0].item.points) == 1
    assert iv.set_marks(ImageMarks(points=np.array([[1.0, 1.0]]))) == 0
    win.refresh()                                                # the redraw after: gone
    assert not [d for d in iv.surface.drawer._drawn if getattr(d.item, "tag", "") == "mark"]
    iv.set_marks(None)


@pytest.fixture
def scan_win(qtbot, tmp_path, monkeypatch):
    """A window on a small synthetic session in tmp_path (Edit > Scan writes files): a writable
    window -- a read-only one refuses every command that writes into the session (--read-only,
    since 2026-12-02); a mrLastView.mat, if one is written, goes into tmp_path too."""
    from _session_factory import make_session
    from mrpytools.core.mlr import mlr
    from mrpytools.gui.mainwindow import MainWindow
    dialogs = []
    monkeypatch.setattr(QtUI, "_exec_error_dialog",
                        lambda self, box: dialogs.append((box.windowTitle(), box.text(), box.detailedText())))
    rng = np.random.default_rng(0)
    make_session(str(tmp_path), [rng.normal(100, 5, (4, 5, 3, 8)).astype(np.float32)
                                 for _ in range(2)], monkeypatch=monkeypatch)
    w = MainWindow(read_only=False)
    qtbot.addWidget(w)
    w.show()
    w.open_view()
    yield w, tmp_path
    w.v = None
    mlr.reset()
    if dialogs:
        pytest.fail("error dialog(s) shown during the test:\n\n"
                    + "\n\n".join(f"[{t}] {x}\n{d}" for t, x, d in dialogs), pytrace=False)


def test_edit_scan_commands_in_the_window(scan_win, qtbot, monkeypatch):
    """Edit > Scan > Copy scan(s)..., Paste Scan, Delete Scan, Link / Unlink Stimfile and Add Scan
    from their menu items (the test answers the dialogs): the status bar says what happened and
    the scan slider follows the number of scans."""
    import shutil
    from mrpytools.core.view import view_get
    from mrpytools.io import matfile
    w, root = scan_win
    acts = w._registered_actions
    w._update_registered_actions()
    for name in ("addScanMenuItem", "copyScanMenuItem", "pasteScanMenuItem",
                 "deleteScanMenuItem", "linkStimfileMenuItem", "unlinkStimfileMenuItem"):
        assert acts[name].isEnabled(), name
    assert acts["editStimfileMenuItem"].isEnabled()            # (ported 2026-11-29)
    monkeypatch.setattr(w._ui, "select_from_list", lambda *a, **k: [1])
    acts["copyScanMenuItem"].trigger()
    assert w.statusBar().currentMessage() == "Copied 1 scan (1) to the clipboard"
    acts["pasteScanMenuItem"].trigger()
    assert view_get(w.v, "nScans") == 3
    assert w.statusBar().currentMessage().startswith("Pasted 1 scan: tseries-")
    qtbot.waitUntil(lambda: w._state.get("nScans") == 3, timeout=5000)
    monkeypatch.setattr(w._ui, "select_from_list", lambda *a, **k: [3])
    acts["deleteScanMenuItem"].trigger()
    assert view_get(w.v, "nScans") == 2
    qtbot.waitUntil(lambda: w._state.get("nScans") == 2, timeout=5000)
    etc = root / "Etc"
    etc.mkdir(exist_ok=True)
    matfile.savemat(str(etc / "stim.mat"), {"x": 1.0})
    monkeypatch.setattr(w._ui, "get_file", lambda *a, **k: str(etc / "stim.mat"))
    acts["linkStimfileMenuItem"].trigger()
    assert w.statusBar().currentMessage() == "Linked stimfile stim.mat to the current scan"
    assert view_get(w.v, "stimFileName") == [str(etc / "stim.mat")]
    acts["unlinkStimfileMenuItem"].trigger()
    assert view_get(w.v, "stimFileName") == []
    # Add Scan: a file already in the TSeries directory, then Edit Group's dialog (unchanged)
    ts = root / "Raw" / "TSeries"
    shutil.copy(ts / "run01.nii", ts / "added.nii")
    monkeypatch.setattr(w._ui, "get_file", lambda *a, **k: str(ts / "added.nii"))
    monkeypatch.setattr(w._ui, "params_dialog",
                        lambda title, info, defaults=None, **k: dict(defaults or {}))
    acts["addScanMenuItem"].trigger()
    assert view_get(w.v, "nScans") == 3 and w.statusBar().currentMessage() == "Added scan added.nii"


@pytest.mark.session
def test_select_plugins_item(win, monkeypatch, tmp_path):
    """Edit > Select Plugins: the plugin dialog (Default and GLM_v2 shown as built in); OK
    without a change writes no preferences file."""
    from mrpytools.core import prefs
    monkeypatch.setenv("MRPY_MRDEFAULTS", str(tmp_path / "prefs.mat"))
    prefs.reload_prefs()
    seen = []
    monkeypatch.setattr(win._ui, "params_dialog", lambda title, info, defaults=None, **k:
                        (seen.append((title, [e[0] for e in info])), dict(defaults or {}))[1])
    win._update_registered_actions()
    act = win._registered_actions["selectPluginMenuItem"]
    assert act.isEnabled()
    act.trigger()
    assert seen and seen[0][0] == "Choose plugins you wish to install"
    assert seen[0][1][:2] == ["Default", "GLM_v2"]
    assert not (tmp_path / "prefs.mat").exists()


# -------------------------------- searchForVoxel / Edit > Scan review fixes (step 2B, later)
@pytest.mark.session
def test_interrogate_overlay_off_ends_continuous_mode(win, qtbot):
    """Turning Plots > Interrogate Overlay off while continuous mode runs resets the view's
    interrogator state: continuous mode ends and its window closes (it used to stay half alive,
    its window open and its mouse functions gone)."""
    pytest.importorskip("pyqtgraph")
    from mrpytools.plot import mainimage as MI
    from mrpytools.plot import searchvoxel as SV
    row, col = _choose_search_for_voxel(win)
    win._mouse_clicked(row, col)
    (dlg,) = _params_dialogs(win, "Look for voxel")
    cm = SV.continuous_mode()
    assert cm is not None and MI.mouse_functions_owner(win.v) is cm
    win._interrogate_action.trigger()                    # Interrogate Overlay off
    assert not SV.continuous_mode_active() and cm.handle.closed
    assert MI.mouse_functions(win.v) == (None, None)
    dlg.reject()


@pytest.mark.session
def test_surface_marks_are_depth_tested_toward_the_viewer(win, qtbot):
    """searchForVoxel's dot on a surface is depth-tested -- the far side of the brain hides it,
    as MATLAB's plot3 point -- and drawn half its size toward the viewer on the line of sight
    through the vertex, so that the surface around it does not cut it; turning the camera (the
    Rotate slider) puts it on the new line of sight. Dots on a 2-D image stay on top. (On the
    surface the dot is an item of the surface display's scene: gui/surfpick.py
    surface_mark_items, placed by the scene renderer.)"""
    from mrpytools.core.view import view_set
    from mrpytools.gui.sceneview import FRONT_IS_MIN, visual_gl_states
    from mrpytools.plot.mainimage import ImageMarks, mark_image
    iv = win.imageView
    win.refresh()
    assert iv.set_marks(ImageMarks(points=np.array([[10.0, 20.0]]))) == 1
    assert iv._marks[0]._vshare.gl_state.get("depth_test") is False
    view_set(win.v, "curBase", 1)                                # the surface
    win.refresh()
    mark_image(win.v, vertices=(5,), size=12.0)
    win.refresh()
    drawer = iv.surface.drawer
    mark = next(d for d in drawer._drawn if getattr(d.item, "tag", "") == "mark")
    assert visual_gl_states(mark.visual)[0]["depth_test"] is True and not mark.item.on_top
    assert mark.item.toward_viewer == 6.0
    vertex = np.asarray(mark.points[0:1], float)                 # (the window's coordinates)
    surface = drawer._drawn[0]

    def placed():
        tr = surface.visual.get_transform("visual", "canvas")
        moved = np.asarray(mark.placed, float)
        a, b = (np.asarray(tr.map(p), float)[0] for p in (vertex, moved))
        a, b = a[:3] / a[3], b[:3] / b[3]
        assert abs(a[0] - b[0]) < 0.05 and abs(a[1] - b[1]) < 0.05      # the vertex's pixel
        assert (b[2] < a[2]) == FRONT_IS_MIN                              # nearer the viewer
        assert 0 < np.linalg.norm(moved - vertex) < 50
        return moved
    m1 = placed()
    win.rotateSE.committed.emit(90.0, False)                     # the camera alone turns
    assert next(d for d in drawer._drawn if getattr(d.item, "tag", "") == "mark") is mark
    m2 = placed()
    assert not np.allclose(m1, m2)


def test_quit_after_a_declined_save_asks(qtbot, tmp_path, monkeypatch):
    """Quitting after a save of mrSession.mat was declined (another program had changed the
    file): the window asks first (core/mlr.py confirm_quit). Cancel keeps it open and the session
    loaded; Quit without saving closes it, leaves the file alone and writes a mrLastView.mat that
    fits the session on disk (core/lastview.py), not one naming the group only mrPyTools had."""
    from _session_factory import make_session
    from mrpytools.core.mlr import CANCEL, OVERWRITE, QUIT_WITHOUT_SAVING, SessionChangedError, mlr
    from mrpytools.core.view import view_set
    from mrpytools.gui.mainwindow import MainWindow
    from mrpytools.io import matfile
    from mrpytools.io import session as session_io
    dialogs = []
    monkeypatch.setattr(QtUI, "_exec_error_dialog",
                        lambda self, box: dialogs.append((box.windowTitle(), box.text(), box.detailedText())))
    rng = np.random.default_rng(0)
    make_session(str(tmp_path), [rng.normal(100, 5, (4, 5, 3, 8)).astype(np.float32)],
                 monkeypatch=monkeypatch)
    w = MainWindow(read_only=False)             # (a synthetic session: mrLastView.mat may be written)
    qtbot.addWidget(w)
    w.show()
    w.open_view()
    path = tmp_path / "mrSession.mat"
    d = matfile.loadmat(str(path))              # "MATLAB" saves the session
    d["session"].description = "saved by MATLAB"
    matfile.savemat(str(path), d,
                    header_text="MATLAB 5.0 MAT-file, Platform: MACA64, Created on: Wed Nov 25 10:41:17 2026")
    answers = []

    def ask(question, choices, default=None):
        answers.append((question, list(choices), default))
        return CANCEL if len(answers) <= 2 else QUIT_WITHOUT_SAVING
    monkeypatch.setattr(w._ui, "ask_question", ask)
    with pytest.raises(SessionChangedError):
        view_set(w.v, "newGroup", "Averages")   # the save is declined; the group stays in memory
    view_set(w.v, "curGroup", 2)
    w.close()                                   # asked: Cancel
    assert len(answers) == 2 and answers[1][1] == [OVERWRITE, QUIT_WITHOUT_SAVING, CANCEL]
    assert answers[1][2] == CANCEL and w.isVisible() and mlr.is_open and w.v is not None
    w.close()                                   # asked: Quit without saving
    assert len(answers) == 3 and not mlr.is_open
    saved, _ = session_io.load_last_view(str(tmp_path))
    assert saved.curGroup == 1.0
    assert matfile.loadmat(str(path))["session"].description == "saved by MATLAB"
    assert not dialogs, dialogs


# ------------------------------------------- 3-D scenes, Flat Viewer / Surface Viewer (step 4a)
def _scene_window(win, name):
    h = win._ui.current_scene(name)
    assert h is not None and not h.closed and h.window is not None
    return h, h.window


def _choose(dlg, name, text):
    """Pick ``text`` in the dialog's popup ``name`` as the user does (the dialog's callback)."""
    combo = dlg._rows[name]
    i = combo.findText(text)
    assert i >= 0, (name, text)
    combo.setCurrentIndex(i)
    combo.activated.emit(i)


@pytest.mark.session
def test_scene_window_draws_a_scene_and_maps_events(win, qtbot):
    """gui/scenewindow.py: a Scene's mesh, lines, points and image plane are drawn; an update
    with the same geometry recolours the mesh in place; MATLAB's view(az, el) and camup set
    vispy's camera (also over the top); a click on the mesh picks a vertex, a key reaches
    on_key, closing the window tells the handle."""
    from PySide6 import QtCore
    from mrpytools.plot.scene3d import (Camera, ImagePlane, Lines, Mesh, Points, Scene,
                                        plane_transform, turntable_angles)
    v = np.array([[-10.0, 0, -10], [10, 0, -10], [10, 0, 10], [-10, 0, 10]])   # the x-z plane:
    f = np.array([[0, 1, 2], [0, 2, 3]])                                       # faces view(0, 0)
    clicks, keys = [], []
    mesh = Mesh(v, f, colors=np.tile([0.5, 0.5, 0.5], (4, 1)))
    plane = ImagePlane(np.zeros((4, 5, 3), np.uint8),
                       transform=plane_transform(origin=(0, 5, 0), y_axis=(0, 0, 1)))

    def scene(m, cam=Camera(0, 0, interactive=True)):
        return Scene("test scene", [m, Lines(v[[0, 2]]), Points(v[:2], color=(1, 0, 0)), plane],
                     camera=cam, title="a title", status="a status",
                     on_click=lambda hit, mods: clicks.append((hit, mods)),
                     on_key=lambda k: keys.append(k))
    h = win._ui.show_scene(scene(mesh), name="test scene")
    h_, w = _scene_window(win, "test scene")
    assert h_ is h
    qtbot.waitUntil(w.isVisible, timeout=10000)
    assert w.windowTitle() == "test scene" and w.title_label.text() == "a title"
    assert w.status_label.text() == "a status" and len(w._drawn) == 4
    assert (w.cam.azimuth, w.cam.elevation, w.cam.up) == turntable_angles(Camera(0, 0))
    visual = w._drawn[0].visual
    h.update(scene(Mesh(mesh.vertices, mesh.faces, colors=np.tile([1.0, 0, 0], (4, 1)))))
    assert w._drawn[0].visual is visual                 # recoloured in place (vispy re-uploads the data)
    over = Camera(30, 120, up=(0, 0, -1), interactive=True)
    h.update(scene(mesh, over))
    assert (w.cam.azimuth, w.cam.elevation, w.cam.up) == turntable_angles(over)
    h.update(scene(mesh))                               # back to the front view
    qtbot.wait(50)
    c = w.canvas.native
    centre = (c.width() / 2, c.height() / 2)
    hit = w.hit_at(centre)
    assert hit is not None and hit.item == 0 and hit.vertex in range(4)
    w._clicked(centre, QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.ShiftModifier)
    assert clicks and clicks[-1] == (hit, frozenset({"shift"}))
    qtbot.keyClick(c, QtCore.Qt.Key.Key_Left)
    assert keys == ["left"]
    w.close()
    assert h.closed and win._ui.current_scene("test scene") is None


@pytest.mark.session
def test_flat_viewer_menu_item_opens_the_viewer(win, qtbot):
    """Plots > Flat Viewer on the restored flat base: the dialog 'View flat patch location on
    surface' and the window 'mrFlatViewer' with the outer surface (the patch in red); the
    dialog's popups drive the window (3D Anatomy: the slice and the nodes, from above; the
    patch; a distortion colouring's title); Cancel closes both."""
    from PySide6 import QtWidgets
    from mrpytools.core.view import view_set
    from mrpytools.plot import viewers as VW
    sr = _local_surfrelax()
    if sr is None:
        pytest.skip(NO_SURFRELAX)
    view_set(win.v, "baseCoordMapPath", sr)
    win._update_registered_actions()
    act = win._registered_actions["flatViewerMenuItem"]
    assert act.isEnabled() and act.text() == "Flat Viewer"
    act.trigger()
    h, w = _scene_window(win, VW.FLAT_WINDOW)
    qtbot.waitUntil(w.isVisible, timeout=20000)
    (dlg,) = _params_dialogs(win, "View flat patch location on surface")
    assert w.windowTitle() == "mrFlatViewer" and len(w._drawn) == 1
    assert w._drawn[0].visual.mesh_data.get_vertices().shape == (140663, 3)
    assert w.cam.interactive
    _choose(dlg, "whichSurface", "3D Anatomy")
    assert [type(d.item).__name__ for d in w._drawn] == \
        ["ImagePlane", "Points", "Points", "Points", "Points"]
    assert w.cam.elevation == 90 and not w.cam.interactive
    _choose(dlg, "whichSurface", "Patch")
    assert len(w._drawn) == 1 and w._drawn[0].item.tag == "patch"
    _choose(dlg, "patchColoring", "Stretched areas in red")
    assert w.title_label.isVisible() and w.title_label.text().startswith("Stretch: max=")
    bb = dlg.findChild(QtWidgets.QDialogButtonBox)
    bb.button(QtWidgets.QDialogButtonBox.StandardButton.Cancel).click()
    assert h.closed and not _params_dialogs(win, "View flat patch location on surface")


@pytest.mark.session
def test_surface_viewer_menu_item_and_the_camera(win, qtbot):
    """Plots > Surface Viewer on the left surface base: the dialog 'View surface' and the window
    'mrSurfViewer'; a rotation typed into the dialog turns the view (setViewAngle: view(-45, 0));
    turning it with the mouse moves the dialog's rotate and tilt; OK closes both."""
    from PySide6 import QtWidgets
    from mrpytools.core.view import view_set
    from mrpytools.plot import viewers as VW
    sr = _local_surfrelax()
    if sr is None:
        pytest.skip(NO_SURFRELAX)
    view_set(win.v, "curBase", 1)
    view_set(win.v, "baseCoordMapPath", sr)
    win._update_registered_actions()
    act = win._registered_actions["flatViewerMenuItem"]
    assert act.isEnabled() and act.text() == "Surface Viewer"
    act.trigger()
    h, w = _scene_window(win, VW.SURF_WINDOW)
    qtbot.waitUntil(w.isVisible, timeout=20000)
    (dlg,) = _params_dialogs(win, "View surface")
    viewer = VW._OPEN[VW.SURF_WINDOW]
    assert viewer.handle is h and w.windowTitle() == "mrSurfViewer"
    edit = dlg._rows["rotate"].findChild(QtWidgets.QLineEdit)
    edit.setText("45")
    edit.editingFinished.emit()
    assert w.cam.azimuth == -45.0 and w.cam.interactive
    w.cam.azimuth, w.cam.elevation = 10.0, 20.0         # as a drag with the mouse leaves it
    w._camera_released()
    assert (viewer.h_pos, viewer.v_pos) == (-10.0, -20.0) and edit.text() == "-10"
    _choose(dlg, "whichSurface", "3D Anatomy")
    assert type(w._drawn[0].item).__name__ == "ImagePlane"
    bb = dlg.findChild(QtWidgets.QDialogButtonBox)
    bb.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
    assert h.closed and viewer.closed and viewer.result is not None


@pytest.mark.session
def test_import_surface_shows_mrsurfviewers_preview(win, qtbot):
    """File > Base anatomy > Import surface: mrSurfViewer's view opens beside the dialog -- which
    blocks only the main window, so the view can still be turned -- follows its popups, and
    closes with it (Cancel: nothing imported)."""
    from PySide6 import QtCore
    from mrpytools.edit import surfaces as SURF
    from mrpytools.plot import viewers as VW
    sr = _local_surfrelax()
    if sr is None:
        pytest.skip(NO_SURFRELAX)
    gm = _example_data.find_name(sr, "*_left_GM.off")
    wm = _example_data.find_one(sr, "*_left_WM.off")
    seen = {}

    def answer():
        dialogs = _params_dialogs(win, "Import surface (mrSurfViewer)")
        if not dialogs:
            QtCore.QTimer.singleShot(200, answer)
            return
        dlg = dialogs[0]
        h = win._ui.current_scene(VW.SURF_PREVIEW_WINDOW)
        seen["preview"] = h is not None and h.window is not None and h.window.isVisible()
        seen["modality"] = dlg.windowModality()
        before = h.scene if h is not None else None
        _choose(dlg, "innerSurface", gm)
        seen["followed"] = h is not None and h.scene is not before
        dlg.reject()
    QtCore.QTimer.singleShot(200, answer)
    assert SURF.import_surface(win.v, wm) is None
    assert seen == {"preview": True, "modality": QtCore.Qt.WindowModality.NonModal,
                    "followed": True}
    assert win._ui.current_scene(VW.SURF_PREVIEW_WINDOW) is None


@pytest.mark.session
def test_import_flat_shows_mrflatviewers_preview(win, qtbot):
    """File > Base anatomy > Import flat: mrFlatViewer's view of the patch on its surface beside
    the dialog, following its popups; it closes with the dialog."""
    from PySide6 import QtCore
    from mrpytools.edit import surfaces as SURF
    from mrpytools.plot import viewers as VW
    sr = _local_surfrelax()
    if sr is None:
        pytest.skip(NO_SURFRELAX)
    inflated = _example_data.find_name(sr, "*_left_Inf.off")
    flat = _example_data.find_one(sr, "*_left_WM_Flat_77_44_114_Rad45.off")
    seen = {}

    def answer():
        dialogs = _params_dialogs(win, "Import flat patch (mrFlatViewer, importFlatOFF)")
        if not dialogs:
            QtCore.QTimer.singleShot(200, answer)
            return
        dlg = dialogs[0]
        h = win._ui.current_scene(VW.FLAT_PREVIEW_WINDOW)
        seen["preview"] = h is not None and h.window.isVisible()
        _choose(dlg, "innerCoordsFileName", inflated)
        seen["inner"] = h is not None and h.scene.items[0].vertices.shape == (140663, 3)
        dlg.reject()
    QtCore.QTimer.singleShot(200, answer)
    assert SURF.import_flat(win.v, flat) is None
    assert seen == {"preview": True, "inner": True}
    assert win._ui.current_scene(VW.FLAT_PREVIEW_WINDOW) is None


# ------------------------------------------------------------------- Plots > 3D Viewer (step 4b)
@pytest.mark.session
def test_3d_viewer_menu_item_opens_render_in_3d(win, qtbot):
    """Plots > 3D Viewer on the restored flat base: the window 'RenderRois3D - ...' (the flat's
    image, lV1's edges, the overlay's cubes) and its controls in the dialog 'RenderRois3D';
    'Opaque' draws lV1's faces; alpha 0.5 makes the cubes translucent (drawn after the opaque
    items, writing no depth); a turn with the mouse moves the azimuth/elevation boxes; on the
    volume base the three far slices show; Cancel closes both."""
    from PySide6 import QtWidgets
    from mrpytools.core.view import view_set
    from mrpytools.plot import render3d as R3
    win._update_registered_actions()
    act = win._registered_actions["viewIn3DMenuItem"]
    assert act.isEnabled() and act.text() == "3D Viewer"
    act.trigger()
    h, w = _scene_window(win, R3.WINDOW)
    qtbot.waitUntil(w.isVisible, timeout=20000)
    (dlg,) = _params_dialogs(win, R3.DIALOG_TITLE)
    assert w.windowTitle().startswith("RenderRois3D - ") and w.cam.interactive
    kinds = lambda: [type(d.item).__name__ for d in w._drawn]          # noqa: E731
    assert "ImagePlane" in kinds() and "Lines" in kinds() and "Mesh" in kinds()
    _choose(dlg, "roiDisplay", "Opaque")
    assert "Mesh" in [type(d.item).__name__ for d in w._drawn
                      if getattr(d.item, "tag", "") == "roi:lV1"]
    edit = dlg._rows["overlayAlpha"].findChild(QtWidgets.QLineEdit)
    edit.setText("0.5")
    edit.editingFinished.emit()
    cubes = next(d for d in w._drawn if getattr(d.item, "tag", "") == "overlay")
    assert cubes.item.translucent and cubes.visual.order == 5
    w.cam.azimuth, w.cam.elevation = 20.4, 15.6          # as a drag with the mouse leaves it
    w._camera_released()
    az = dlg._rows["azimuth"].findChild(QtWidgets.QLineEdit)
    assert az.text() == "20" and dlg.values()["elevation"] == 16.0
    bb = dlg.findChild(QtWidgets.QDialogButtonBox)
    bb.button(QtWidgets.QDialogButtonBox.StandardButton.Cancel).click()
    assert h.closed and not _params_dialogs(win, R3.DIALOG_TITLE)
    # the volume base (the tseries volume): the three slices on the far side of view(3)
    view_set(win.v, "curBase", 5)
    win._update_registered_actions()
    win._registered_actions["viewIn3DMenuItem"].trigger()
    h, w = _scene_window(win, R3.WINDOW)
    qtbot.waitUntil(w.isVisible, timeout=20000)
    assert [d.item.tag for d in w._drawn if type(d.item).__name__ == "ImagePlane"] == \
        ["base:1:1", "base:2:2", "base:3:1"]
    w.close()
    assert h.closed and not _params_dialogs(win, R3.DIALOG_TITLE)


# --------------------------------------------- viewer review fixes (2026-11-25): camera, dialogs
@pytest.mark.session
def test_a_typed_angle_moves_the_view_back_after_a_mouse_turn(win, qtbot):
    """Surface Viewer: type rotate 45 (view(-45, 0)), turn the view with the mouse, type 45
    again: the view goes back to view(-45, 0) -- the window counts the turn as the last camera
    (it compared with the camera applied before the turn and ignored the request)."""
    from PySide6 import QtWidgets
    from mrpytools.core.view import view_set
    from mrpytools.plot import viewers as VW
    sr = _local_surfrelax()
    if sr is None:
        pytest.skip(NO_SURFRELAX)
    view_set(win.v, "curBase", 1)
    view_set(win.v, "baseCoordMapPath", sr)
    win._update_registered_actions()
    win._registered_actions["flatViewerMenuItem"].trigger()
    h, w = _scene_window(win, VW.SURF_WINDOW)
    qtbot.waitUntil(w.isVisible, timeout=20000)
    (dlg,) = _params_dialogs(win, "View surface")
    edit = dlg._rows["rotate"].findChild(QtWidgets.QLineEdit)
    edit.setText("45")
    edit.editingFinished.emit()
    assert (w.cam.azimuth, w.cam.elevation) == (-45.0, 0.0)
    w.cam.azimuth = 10.0                                  # a drag with the mouse, sideways
    w._camera_released()
    assert edit.text() == "-10"
    edit.setText("45")                                    # view(-45, 0) again: the camera the
    edit.editingFinished.emit()                           # window applied before the turn
    assert (w.cam.azimuth, w.cam.elevation) == (-45.0, 0.0)
    bb = dlg.findChild(QtWidgets.QDialogButtonBox)
    bb.button(QtWidgets.QDialogButtonBox.StandardButton.Cancel).click()
    assert h.closed and VW.SURF_WINDOW not in VW._OPEN


@pytest.mark.session
def test_import_dialog_floats_beside_its_preview(win, qtbot):
    """File > Base anatomy > Import surface: the dialog is not Qt-modal (a window-modal one is a
    sheet on macOS, fixed to the main window); the main window is disabled while it is open and
    counts as running a command (no redraws, no job end installed), the preview stays usable,
    and everything is back once the dialog closes."""
    from PySide6 import QtCore
    from mrpytools.edit import surfaces as SURF
    from mrpytools.plot import viewers as VW
    sr = _local_surfrelax()
    if sr is None:
        pytest.skip(NO_SURFRELAX)
    wm = _example_data.find_one(sr, "*_left_WM.off")
    seen = {}

    def answer():
        dialogs = _params_dialogs(win, "Import surface (mrSurfViewer)")
        if not dialogs:
            QtCore.QTimer.singleShot(200, answer)
            return
        dlg = dialogs[0]
        h = win._ui.current_scene(VW.SURF_PREVIEW_WINDOW)
        seen.update(modality=dlg.windowModality(), window_enabled=win.isEnabled(),
                    dialog_enabled=dlg.isEnabled(), busy=win._commands_running > 0,
                    can_end=win._jobs._can_end(),
                    preview_enabled=h is not None and h.window.isEnabled())
        dlg.reject()
    QtCore.QTimer.singleShot(200, answer)
    assert SURF.import_surface(win.v, wm) is None
    assert seen == {"modality": QtCore.Qt.WindowModality.NonModal, "window_enabled": False,
                    "dialog_enabled": True, "busy": True, "can_end": False,
                    "preview_enabled": True}
    assert win.isEnabled() and win._commands_running == 0
    assert win._ui.current_scene(VW.SURF_PREVIEW_WINDOW) is None


@pytest.mark.session
def test_closing_the_window_closes_the_viewers(win, qtbot):
    """The viewers' modeless dialogs are the main window's children: closing the window
    (QtUI.close_figures) closes each viewer -- dialog and window -- so none stays 'open' with
    its surfaces and the old session's view."""
    from mrpytools.core.view import view_set
    from mrpytools.plot import viewers as VW
    sr = _local_surfrelax()
    if sr is None:
        pytest.skip(NO_SURFRELAX)
    view_set(win.v, "baseCoordMapPath", sr)
    win._update_registered_actions()
    win._registered_actions["flatViewerMenuItem"].trigger()
    h, w = _scene_window(win, VW.FLAT_WINDOW)
    qtbot.waitUntil(w.isVisible, timeout=20000)
    viewer = VW._OPEN[VW.FLAT_WINDOW]
    assert viewer.view is win.v
    win._ui.close_figures()
    assert viewer.closed and viewer.view is None and not VW._OPEN and h.closed
    assert not _params_dialogs(win, "View flat patch location on surface")


# ---------------------------- 3D Viewer review fixes (2026-11-25): GL state, draw order, zoom
def _centre_pixel(w):
    """The RGB (0-255) at the middle of the scene window's canvas, rendered offscreen now."""
    img = w.canvas.render()
    hh, ww = img.shape[:2]
    return tuple(int(x) for x in img[hh // 2, ww // 2, :3])


@pytest.mark.session
def test_scene_window_gl_state_survives_a_translucent_mesh(win, qtbot):
    """gui/scenewindow.py: every visual sets glDepthMask and polygon offset fill itself (a
    translucent mesh writes no depth, everything else does; polygon offset only where a mesh asks
    for it), and the canvas turns depth writes on before it clears: a frame drawn after one with
    a translucent mesh still clears the depth buffer, so the opaque square is there in every
    frame (before, it failed the depth test against the old depth and vanished)."""
    from mrpytools.gui.scenewindow import POLYGON_OFFSET, visual_gl_states
    from mrpytools.plot.scene3d import (Camera, ImagePlane, Lines, Mesh, Points, Scene,
                                        plane_transform)

    def square(x0, x1, z0, z1, y, rgba, **kw):
        v = np.array([[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]], float)
        return Mesh(v, [[0, 1, 2], [0, 2, 3]], colors=np.tile(rgba, (4, 1)), **kw)
    opaque = square(-10, 10, -10, 10, 0.0, [0.0, 1.0, 0.0, 1.0])          # green, at the centre
    behind = square(-1, 1, -1, 1, 5.0, [0.0, 0.0, 1.0, 1.0], polygon_offset=True)
    glass = square(6, 9, 6, 9, -5.0, [1.0, 0.0, 0.0, 0.5])               # off the centre
    line = Lines(np.array([[-10.0, -1, -8], [10, -1, -8]]))
    dots = Points(np.array([[8.0, -1, 8]]), color=(1, 1, 0))
    plane = ImagePlane(np.zeros((2, 2, 3), np.uint8),
                       transform=plane_transform(origin=(0, 8, 0), y_axis=(0, 0, 1)))
    items = [opaque, behind, line, dots, plane, glass]
    win._ui.show_scene(Scene("gl state", items, camera=Camera(0, 0), bgcolor=(0.7, 0.7, 0.7)),
                       name="gl state")
    h, w = _scene_window(win, "gl state")
    qtbot.waitUntil(w.isVisible, timeout=10000)
    qtbot.wait(100)
    drawn = {id(d.item): d for d in w._drawn}
    for d in w._drawn:
        states = visual_gl_states(d.visual)
        assert states and all("depth_mask" in s and "polygon_offset_fill" in s for s in states), \
            type(d.item).__name__
    first = lambda item, key: visual_gl_states(drawn[id(item)].visual)[0][key]   # noqa: E731
    assert first(glass, "depth_mask") is False and first(opaque, "depth_mask") is True
    assert first(line, "depth_mask") is True and first(plane, "depth_mask") is True
    assert first(behind, "polygon_offset_fill") is True
    assert tuple(first(behind, "polygon_offset")) == POLYGON_OFFSET
    assert first(opaque, "polygon_offset_fill") is False and first(dots, "depth_test") is False
    assert drawn[id(glass)].visual.order == 5.0 and drawn[id(dots)].visual.order == 10.0
    for _ in range(3):                                   # frame after frame: still green
        r, g, b = _centre_pixel(w)
        assert g > 200 and r < 60 and b < 60, (r, g, b)
    w.close()
    assert h.closed


@pytest.mark.session
def test_scene_window_blends_translucent_meshes_back_to_front(win, qtbot):
    """Two overlapping translucent squares are drawn from the farthest to the nearest -- also
    after the view turns to the other side, when their order swaps (vispy caches the order it
    draws in until the scene graph changes; a new order alone was not used)."""
    from mrpytools.plot.scene3d import Camera, Mesh, Scene

    def square(y, rgba):
        v = np.array([[-5.0, y, -5], [5, y, -5], [5, y, 5], [-5, y, 5]])
        return Mesh(v, [[0, 1, 2], [0, 2, 3]], colors=np.tile(rgba, (4, 1)))
    red, blue = square(-1.0, [1.0, 0, 0, 0.5]), square(1.0, [0, 0, 1.0, 0.5])
    lim = ((-5, 5), (-5, 5), (-5, 5))

    def scene(az):
        return Scene("glass", [red, blue], camera=Camera(az, 0), bgcolor=(0.7, 0.7, 0.7),
                     limits=lim)
    h = win._ui.show_scene(scene(0), name="glass")
    _, w = _scene_window(win, "glass")
    qtbot.waitUntil(w.isVisible, timeout=10000)
    qtbot.wait(100)
    r, g, b = _centre_pixel(w)                  # seen from -y: red is nearer, blended last
    assert r > b + 40, (r, g, b)
    h.update(scene(180))                        # seen from +y: blue is nearer
    qtbot.wait(50)
    r, g, b = _centre_pixel(w)
    assert b > r + 40, (r, g, b)
    w.close()


@pytest.mark.session
def test_scene_window_keeps_the_zoom_when_an_axis_flips(win, qtbot):
    """Only an axis direction changing (MATLAB's Reverse X Axis: the same limits, x mirrored)
    keeps the camera's zoom and mirrors its centre -- before, the window refitted and the zoom
    went back; another extent is still fitted."""
    from mrpytools.plot.scene3d import Camera, Points, Scene
    pts = Points(np.array([[0.0, 0, 0], [4, 6, 8]]))
    lim = ((0, 4), (0, 6), (0, 8))
    cam = Camera(-37.5, 30, interactive=True)
    h = win._ui.show_scene(Scene("flip", [pts], camera=cam, xdir="reverse", limits=lim),
                           name="flip")
    _, w = _scene_window(win, "flip")
    qtbot.waitUntil(w.isVisible, timeout=10000)
    w.cam.scale_factor = w.cam.scale_factor / 2          # zoomed in with the wheel
    w.cam.center = (-1.0, 2.0, 3.0)                      # and panned
    zoom = w.cam.scale_factor
    h.update(Scene("flip", [pts], camera=cam, xdir="normal", limits=lim))
    assert w.cam.scale_factor == pytest.approx(zoom)
    assert tuple(w.cam.center) == pytest.approx((1.0, 2.0, 3.0))
    h.update(Scene("flip", [pts], camera=cam, xdir="normal", limits=((0, 8), (0, 6), (0, 8))))
    assert w.cam.scale_factor != pytest.approx(zoom)     # another extent: fitted again
    w.close()


@pytest.mark.session
def test_3d_viewer_colour_range_offset_faces_and_closing(win, qtbot):
    """Plots > 3D Viewer: the dialog shows the range the overlay colours span (renderIn3D's: the
    clip), not editable; in 'Opaque' the ROI's faces carry a polygon offset and its edges not
    (the edges are drawn in front instead of z-fighting); Reverse X Axis keeps the zoom;
    closing the main window (QtUI.close_figures) closes the viewer -- window and dialog -- and
    it is no longer kept."""
    from mrpytools.gui.scenewindow import visual_gl_states
    from mrpytools.plot import render3d as R3
    win._update_registered_actions()
    win._registered_actions["viewIn3DMenuItem"].trigger()
    h, w = _scene_window(win, R3.WINDOW)
    qtbot.waitUntil(w.isVisible, timeout=20000)
    (dlg,) = _params_dialogs(win, R3.DIALOG_TITLE)
    fig = R3._OPEN[R3.WINDOW]
    edit = dlg._rows["colorRange"]
    assert fig.d.colors == "matlab" and edit.text() == fig.color_range_text() != ""
    assert not edit.isEnabled()
    _choose(dlg, "roiDisplay", "Opaque")
    faces = next(d for d in w._drawn if getattr(d.item, "tag", "") == "roi:lV1")
    edges = next(d for d in w._drawn if getattr(d.item, "tag", "") == "roi:lV1:edges")
    assert visual_gl_states(faces.visual)[0]["polygon_offset_fill"] is True
    assert all(s["polygon_offset_fill"] is False for s in visual_gl_states(edges.visual))
    w.cam.scale_factor = w.cam.scale_factor / 2
    zoom = w.cam.scale_factor
    dlg._rows["reverseX"].setChecked(False)              # (the dialog's callback)
    assert fig.reversed_x is False and w.cam.scale_factor == pytest.approx(zoom)
    win._ui.close_figures()
    assert h.closed and fig.closed and not R3._OPEN
    assert not _params_dialogs(win, R3.DIALOG_TITLE)


# ----------------------- the main window's 3-D views on scenes (gui/sceneview.py, 2026-11-28)
def _show_surface(win, qtbot, base=1):
    """Make ``base`` (a surface of the example session) the current base and wait for the
    surface display's scene; returns its SceneDrawer."""
    from mrpytools.core.view import view_set
    view_set(win.v, "curBase", base)
    win.refresh()
    qtbot.waitUntil(lambda: win.imageView.surface_scene() is not None, timeout=20000)
    qtbot.wait(100)                                    # (the surface page laid out)
    return win.imageView.surface.drawer


def _mouse(kind, pos):
    """A Qt mouse event at canvas position ``pos`` without a button (a hover move)."""
    from PySide6 import QtCore, QtGui
    p = QtCore.QPointF(float(pos[0]), float(pos[1]))
    none = QtCore.Qt.MouseButton.NoButton
    return QtGui.QMouseEvent(kind, p, p, none, none, QtCore.Qt.KeyboardModifier.NoModifier)


@pytest.mark.session
def test_surface_display_draws_a_multidisplayed_surface_translucent(win, qtbot, session_dir):
    """The left white-matter surface with the right one multiDisplayed at baseAlpha 0.5 (the
    mlrAnatomy panel's settings): the surface display is gui/mainscene.py's scene drawn by the
    scene renderer -- two surface meshes, the current one opaque, pickable and pushed back for
    what lies on it, the other translucent (its colours' alpha 0.5), drawn after the opaque items
    without writing depth -- and the canvas shows it, frame after frame: the current surface
    itself (drawn with the other one hidden, and under the middle of the view), and the
    translucent one over it."""
    from mrpytools.core.view import view_get, view_set
    from mrpytools.gui.sceneview import SurfaceMesh, visual_gl_states
    right = _example_anatomy_name(session_dir, "*_right_WM.hdr")       # base 2
    view_set(win.v, "baseMultiDisplay", 1, 2)
    view_set(win.v, "baseAlpha", 0.5, 2)
    drawer = _show_surface(win, qtbot)
    meshes = [d for d in drawer._drawn if isinstance(d.visual, SurfaceMesh)]
    assert [d.item.tag for d in meshes[:2]] == ["surface", "altBase:" + right]
    cur, alt = meshes[0], meshes[1]
    assert drawer._drawn[0] is cur and cur.item.pickable and not cur.item.translucent
    assert visual_gl_states(cur.visual)[0]["polygon_offset_fill"] is True
    assert cur.visual.mesh_data.get_vertices().shape == (len(view_get(win.v, "baseSurface").vtcs), 3)
    assert alt.item.alpha == 0.5 and alt.item.translucent and not alt.item.pickable
    assert np.allclose(alt.visual.mesh_data.get_vertex_colors()[:, 3], 0.5)
    assert visual_gl_states(alt.visual)[0]["depth_mask"] is False and alt.visual.order >= 5
    assert all(not d.item.pickable for d in drawer._drawn[1:] if hasattr(d.item, "pickable"))
    canvas = win.imageView.surface.canvas
    bg = np.asarray(win.imageView.bgcolor, float) * 255

    def drawn(img):
        return np.any(np.abs(img[..., :3].astype(float) - bg) > 12, axis=-1)
    for _ in range(2):                                 # (frame after frame: the depth buffer clears)
        img = canvas.render()
        assert drawn(img).mean() > 0.05, drawn(img).mean()
    alt.visual.visible = False                         # the current surface alone
    try:
        alone = canvas.render()
    finally:
        alt.visual.visible = True
    assert drawn(alone).mean() > 0.05, drawn(alone).mean()
    hh, ww = alone.shape[:2]
    assert drawn(alone)[hh // 2, ww // 2]              # (the view is centred on mean(vtcs))
    native = canvas.native
    hit = drawer.hit_at((native.width() / 2, native.height() / 2))
    assert hit is not None and hit.item == 0
    assert not np.array_equal(alone, img)              # the translucent surface over it


@pytest.mark.session
def test_surface_picking_maps_a_vertex_to_the_readout(win, qtbot, monkeypatch):
    """Hovering the surface display (a Qt mouse move on its canvas, through the scene renderer's
    move throttle and picking) shows the coordinates of the vertex under the pointer -- the
    readout always visible --; leaving clears them. With Interrogate Overlay on, rotate3d is off
    (the camera is fixed) and a click goes to the interrogator with that vertex; off, rotate3d
    comes back."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.gui import logic as L
    drawer = _show_surface(win, qtbot)
    native = win.imageView.surface.canvas.native
    centre = (native.width() / 2, native.height() / 2)
    vertex = win.imageView.pick_surface_vertex(centre)
    assert vertex >= 0
    hit = drawer.hit_at(centre)
    assert hit.item == 0 and hit.vertex == vertex
    expect = L.format_coords(L.surface_mouse_coords(win.v, vertex))
    win._show_coords(None)
    QtWidgets.QApplication.sendEvent(native, _mouse(QtCore.QEvent.Type.MouseMove, centre))
    qtbot.waitUntil(lambda: win._readouts["base"][1].text() == expect["base"], timeout=5000)
    assert win._readouts["scan"][1].text() == expect["scan"]
    QtWidgets.QApplication.sendEvent(native, QtCore.QEvent(QtCore.QEvent.Type.Leave))
    assert win._readouts["base"][1].text() == ""
    # Interrogate Overlay: rotate3d off, the click runs the interrogator on the vertex
    assert drawer.cam.interactive
    win._interrogate_action.trigger()
    assert win._interrogate and not drawer.cam.interactive
    assert not win.imageView.surface_scene().camera.interactive
    seen = []
    monkeypatch.setattr(win, "_interrogate_coords", lambda c: seen.append(c))
    drawer._clicked(centre, QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier)
    qtbot.wait(50)
    assert seen and seen[-1]["vertex"] == vertex
    win._interrogate_action.trigger()
    assert not win._interrogate and drawer.cam.interactive


@pytest.mark.session
def test_surface_sliders_and_a_mouse_turn_move_only_the_camera(win, qtbot, monkeypatch):
    """Rotate / Tilt on a surface (released, typed or dragged) and a turn with the mouse move the
    scene renderer's camera only: no refresh_display, the surface's visual and its data object
    stay, nothing is uploaded again. A turn with the mouse sets the view's rotate and tilt
    (mlrSetRotate3d: the turned view rounded) and the sliders follow without a redraw."""
    from mrpytools.core.view import view_get
    from mrpytools.plot.scene3d import turntable_angles
    drawer = _show_surface(win, qtbot)
    surface = drawer._drawn[0]
    visual, data = surface.visual, surface.visual.mesh_data
    calls, redraws = [], []
    for name in ("set_vertices", "set_faces", "set_colors"):
        real = getattr(visual, name)
        monkeypatch.setattr(visual, name, lambda *a, _n=name, _r=real, **k: (calls.append(_n), _r(*a, **k))[1])
    win._refresh_timer.timeout.connect(lambda: redraws.append(1))
    win.rotateSE.committed.emit(120.0, False)
    win.tiltSE.committed.emit(40.0, False)
    assert float(view_get(win.v, "rotateSurface")) == 120.0 and float(view_get(win.v, "baseTilt")) == 40.0
    assert (drawer.cam.azimuth, drawer.cam.elevation, drawer.cam.up) == \
        turntable_angles(win._view_camera(None, None))
    win.rotateSE.moved.emit(150.0)                     # the thumb dragged: the camera follows
    assert (drawer.cam.azimuth, drawer.cam.elevation) == turntable_angles(win._view_camera(150.0, None))[:2]
    assert float(view_get(win.v, "rotateSurface")) == 120.0
    qtbot.wait(100)
    assert not redraws and not calls
    assert drawer._drawn[0].visual is visual and visual.mesh_data is data
    # a turn with the mouse (as vispy's camera leaves it when the button is released)
    drawer.cam.azimuth, drawer.cam.elevation = 30.0, -20.0
    drawer._camera_released()
    qtbot.wait(50)
    assert float(view_get(win.v, "rotateSurface")) == 330.0 and float(view_get(win.v, "baseTilt")) == 20.0
    assert win.rotateSE.value() == 330.0 and win.tiltSE.value() == 20.0
    assert (drawer.cam.azimuth, drawer.cam.elevation) == (30.0, -20.0)     # the view stays put
    assert not redraws and not calls and drawer._drawn[0].visual is visual


@pytest.mark.session
def test_multi_axis_3d_panel_draws_a_surface_with_the_slices(win, qtbot, session_dir):
    """The tseries volume in the multi-axis display with the left white-matter surface
    multiDisplayed: the 3-D panel is gui/mainscene.py's multi_axis_scene drawn by the scene
    renderer bound to the panel's ViewBox -- the three slice planes (pushed back for their ROI
    lines) and the surface; the camera is fixed in mode 1 and turns in the 3-D-only mode 2
    (rotate3d), not while Interrogate Overlay is on."""
    from mrpytools.core.view import view_set
    from mrpytools.gui.sceneview import visual_gl_states
    alt_tag = "altBase:" + _example_anatomy_name(session_dir, "*_left_WM.hdr")    # base 1
    view_set(win.v, "baseMultiDisplay", 1, 1)
    win.basePopup.setCurrentIndex(4)
    win.basePopup.activated.emit(4)                    # tseries volume
    qtbot.waitUntil(lambda: win.stackA.currentIndex() == 0, timeout=5000)
    win._do_set("baseMultiAxis", 1)
    iv = win.imageView
    qtbot.waitUntil(lambda: iv.multi_scene() is not None, timeout=20000)
    drawer = iv.multi.drawer
    tags = [getattr(d.item, "tag", "") for d in drawer._drawn]
    assert tags[0] == "slice:3" and {"slice:2", "slice:1", alt_tag} <= set(tags)
    plane = drawer._drawn[0]
    assert visual_gl_states(plane.visual)[0]["polygon_offset_fill"] is True
    alt = next(d for d in drawer._drawn if getattr(d.item, "tag", "") == alt_tag)
    assert type(alt.visual).__name__ == "SurfaceMesh"
    assert alt.visual.mesh_data.get_vertices().shape[0] > 100000
    assert drawer.view is iv.multi._views["3d"] and not drawer.cam.interactive
    win._do_set("baseMultiAxis", 2)                    # (a new grid: a new drawer)
    qtbot.waitUntil(lambda: iv.multi.drawer.cam.interactive, timeout=20000)
    drawer = iv.multi.drawer
    assert alt_tag in [getattr(d.item, "tag", "") for d in drawer._drawn]
    win._interrogate_action.trigger()
    assert not drawer.cam.interactive
    win._interrogate_action.trigger()
    assert drawer.cam.interactive
    win._do_set("baseMultiAxis", 0)
    qtbot.waitUntil(lambda: iv.stack.currentIndex() == 0, timeout=10000)


@pytest.mark.session
def test_surface_contours_on_a_volume_slice(win, qtbot):
    """The example session's mrLastView.mat sets baseMultiDisplayContours for the left
    white-matter surface: on the tseries volume (its restored slice 102 cuts the hemisphere) the
    image shows the surface's contours (refresh_display's surfaceContours) as line strips, one
    line visual per colour (WM/GM and GM/CSF), with line's default width, drawn under the ROI
    lines; in multi-axis mode 1 the 2-D panels draw theirs."""
    from mrpytools.render.display import refresh_display
    from mrpytools.render.surfcontours import CONTOUR_LINE_WIDTH
    win.basePopup.setCurrentIndex(4)
    win.basePopup.activated.emit(4)                    # tseries volume
    iv = win.imageView
    qtbot.waitUntil(lambda: win.stackA.currentIndex() == 0 and iv._shape != (361, 361), timeout=10000)
    qtbot.waitUntil(lambda: len(iv._contours) > 0, timeout=10000)
    out = refresh_display(win.v)
    colours = []
    for _, rgb in out.surfaceContours:
        if tuple(rgb) not in colours:
            colours.append(tuple(rgb))
    assert colours and len(iv._contours) == len(colours)
    for ln, rgb in zip(iv._contours, colours):
        assert ln.width == CONTOUR_LINE_WIDTH and np.allclose(np.ravel(ln.color)[:3], rgb)
        assert len(ln.pos) == sum(len(c) for c, col in out.surfaceContours if tuple(col) == rgb)
        assert int(np.sum(~np.asarray(ln.connect))) == sum(1 for _, col in out.surfaceContours
                                                            if tuple(col) == rgb)
    kids = iv.view.scene.children
    if iv._lines:                                      # (an ROI on this slice)
        assert max(kids.index(c) for c in iv._contours) < min(kids.index(x) for x in iv._lines)
    win._do_set("baseMultiAxis", 1)
    qtbot.waitUntil(lambda: iv.multi_scene() is not None, timeout=20000)
    assert sum(len(c) for c in iv.multi._contours.values()) >= 1
    win._do_set("baseMultiAxis", 0)
    qtbot.waitUntil(lambda: iv.stack.currentIndex() == 0, timeout=10000)
    assert len(iv._contours) == len(colours)


# ---------------- the mlrAnatomy plugin: its docked panel and the File menu sections (2026-11-28)
PANEL = "Multiple base display"


def _load_mlr_anatomy():
    """Load the mlrAnatomy plugin before a window is made, as gui/app.py loads the plugins of the
    selectedPlugins preference (the tests run with MATLAB's default preferences, which name none
    of ours). A module is imported once per process and tests/conftest.py undoes registrations
    after each test: register again. Returns the module."""
    from mrpytools.plugins.registry import load_plugins
    (anat,) = load_plugins(["mlrAnatomy"])
    anat.register()
    return anat


def _record_error_dialogs(monkeypatch, dialogs):
    monkeypatch.setattr(QtUI, "_exec_error_dialog",
                        lambda self, box: dialogs.append((box.windowTitle(), box.text(), box.detailedText())))


def _new_window(qtbot, read_only=True):
    """A main window shown on the open session (the win fixture's steps)."""
    from mrpytools.gui.mainwindow import MainWindow
    w = MainWindow(read_only=read_only)
    qtbot.addWidget(w)
    w.show()
    w.open_view()
    return w


@pytest.fixture
def anat_win(qtbot, session_dir, monkeypatch):
    """The win fixture's window with the mlrAnatomy plugin loaded: its panel 'Multiple base
    display' docked right of the image, Make plane in File > Base anatomy and Import Freesurfer
    Label in File > ROI."""
    from mrpytools.core.mlr import mlr, open_session
    _load_mlr_anatomy()
    dialogs = []
    _record_error_dialogs(monkeypatch, dialogs)
    open_session(session_dir)
    w = _new_window(qtbot)
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    w.error_dialogs = dialogs
    yield w
    w.v = None
    mlr.reset()
    if dialogs:
        pytest.fail("error dialog(s) shown during the test:\n\n"
                    + "\n\n".join(f"[{t}] {x}\n{d}" for t, x, d in dialogs), pytrace=False)


def _panel_items(win):
    """The View menu's items after Remove All Overlays: the panels' (mlrAdjustGUI addPanel)."""
    acts = _top_menu(win, "View").actions()
    i = next(k for k, a in enumerate(acts) if a.text() == "Remove All Overlays")
    return acts[i + 1:]


def _panel_shown(win, qtbot):
    """The frame of mlrAnatomy's panel, once it is laid out in the column."""
    frame = win.panel_frame(PANEL)
    assert frame is not None
    qtbot.waitUntil(lambda: frame.isVisible() and frame.height() > 100, timeout=5000)
    return frame


@pytest.mark.session
def test_without_a_plugin_panel_the_image_keeps_the_width(win):
    """No plugin with a panel (MATLAB's default preferences): no column, no panel items in the
    View menu -- the window as it was."""
    assert not win.panelColumn.isVisible() and win.panelColumn.frames() == []
    assert win.panel_frame(PANEL) is None and _panel_items(win) == []


@pytest.mark.session
def test_mlranatomy_panel_is_docked_right_of_the_image(anat_win, qtbot, session_dir):
    """mlrAnatomy's panel as MATLAB shows it: in a column right of the image, 0.25 of the window
    wide, at its top and 0.49 of its height (size 0.5 less MATLAB's margins), each control a
    native widget at its normalized Position (y from the panel's bottom); the popup lists the
    session's surfaces, the first selected; the plane controls are hidden for a surface."""
    from PySide6 import QtWidgets
    from mrpytools.core import panels as P
    w = anat_win
    (panel,) = P.view_panels(w.v)
    assert panel.name == PANEL and panel.visible
    frame = _panel_shown(w, qtbot)
    col = w.panelColumn
    width = max(200, int(0.25 * w.width() + 0.5))
    qtbot.waitUntil(lambda: col.width() == width and frame.width() < width, timeout=5000)
    assert col.isVisible() and w.right.geometry().right() < col.geometry().left()
    assert frame.x() == 0 and col.width() - frame.width() == int(0.01 * w.width() + 0.5)
    assert frame.y() <= 0.03 * col.height() and abs(frame.height() / col.height() - 0.49) < 0.01
    kinds = {"multiBaseListbox": QtWidgets.QComboBox, "multiBaseCheckbox": QtWidgets.QCheckBox,
             "multiBaseAlphaText": QtWidgets.QLabel, "multiBaseAlphaSlider": QtWidgets.QSlider,
             "multiBaseAlphaEdit": QtWidgets.QLineEdit,
             "mlrAnatomyRotateAroundX": QtWidgets.QRadioButton}
    for tag, cls in kinds.items():
        assert isinstance(frame.widget(tag), cls), tag
    assert not frame.widget("mlrAnatomyRotateAroundX").autoExclusive()     # independent toggles
    inner = frame.contentsRect()
    for tag in ("multiBaseListbox", "multiBaseContoursCheckbox", "multiBaseAlphaSlider",
                "multiBaseOverlayAlphaEdit", "mlrAnatomyCenterZ"):
        x, y, wd, ht = panel.controls[tag].get("Position")
        g = frame.widget(tag).geometry()
        assert abs((g.x() - inner.x()) / inner.width() - x) < 0.01, tag
        assert abs(g.width() / inner.width() - wd) < 0.01, tag
        assert abs((inner.y() + inner.height() - g.y() - g.height()) / inner.height() - y) < 0.01, tag
        assert abs(g.height() / inner.height() - ht) < 0.01, tag
    combo = frame.widget("multiBaseListbox")
    assert [combo.itemText(i) for i in range(combo.count())] == \
        [_example_anatomy_name(session_dir, f"*_{h}_WM.hdr") for h in ("left", "right")]
    assert combo.currentIndex() == 0
    assert frame.widget("multiBaseAlphaSlider").isVisible()
    assert not frame.widget("mlrAnatomyRotateAroundSlider").isVisible()
    assert not frame.widget("mlrAnatomyCenterEdit").isVisible()


@pytest.mark.session
def test_mlranatomy_panel_controls_set_the_selected_surface(anat_win, qtbot, session_dir):
    """The panel's widgets run the plugin's callbacks (core/panels.py user_edit) on the surface
    the popup selects (the left white-matter surface, base 1): ticking MultiDisplay sets its
    baseMultiDisplay -- with the other surface current it is drawn with it, a second mesh --; 0.5
    typed in the Alpha box (Return) sets baseAlpha and moves the slider; the Overlay popup sets
    baseOverlay."""
    from PySide6 import QtCore
    from mrpytools.core.view import view_get
    from mrpytools.gui.sceneview import SurfaceMesh
    left = _example_anatomy_name(session_dir, "*_left_WM.hdr")
    w = anat_win
    frame = _panel_shown(w, qtbot)
    box = frame.widget("multiBaseCheckbox")
    before = bool(view_get(w.v, "baseMultiDisplay", 1))
    assert box.isChecked() is before
    box.click()
    assert bool(view_get(w.v, "baseMultiDisplay", 1)) is (not before)
    assert box.isChecked() is (not before)
    if before:
        box.click()
    assert view_get(w.v, "baseMultiDisplay", 1) and box.isChecked()
    drawer = _show_surface(w, qtbot, base=2)
    tags = [d.item.tag for d in drawer._drawn if isinstance(d.visual, SurfaceMesh)]
    assert tags[0] == "surface" and "altBase:" + left in tags
    assert frame.widget("multiBaseListbox").currentText() == left               # (kept)
    edit, slider = frame.widget("multiBaseAlphaEdit"), frame.widget("multiBaseAlphaSlider")
    edit.setText("0.5")
    qtbot.keyClick(edit, QtCore.Qt.Key.Key_Return)
    assert view_get(w.v, "baseAlpha", 1) == 0.5
    assert edit.text() == "0.5" and slider.value() == slider.maximum() // 2
    overlay = frame.widget("multiBaseOverlay")
    i = overlay.findText("red")
    overlay.setCurrentIndex(i)
    overlay.activated.emit(i)
    assert view_get(w.v, "baseOverlay", 1) == "red" and overlay.currentText() == "red"


@pytest.mark.session
def test_view_menu_item_hides_and_shows_the_panel(anat_win, qtbot):
    """View > Multiple base display -- after Remove All Overlays, a separator above it (MATLAB's
    addPanel) -- is checked while the panel shows; choosing it hides the panel (the column goes,
    the image widens) and shows it again. Hidden or shown by the model (a plugin, a script,
    mrLastView.mat), the check follows."""
    from mrpytools.core import panels as P
    w = anat_win
    frame = _panel_shown(w, qtbot)
    items = _panel_items(w)
    assert len(items) == 2 and items[0].isSeparator() and items[1].text() == PANEL
    item = items[1]
    assert item.isCheckable() and item.isChecked()
    (panel,) = P.view_panels(w.v)
    narrow = w.right.width()
    item.trigger()
    assert not panel.visible and not item.isChecked()
    assert not w.panelColumn.isVisible() and not frame.isVisible()
    qtbot.waitUntil(lambda: w.right.width() > narrow, timeout=5000)
    item.trigger()
    assert panel.visible and item.isChecked() and w.panelColumn.isVisible()
    qtbot.waitUntil(lambda: w.right.width() == narrow, timeout=5000)
    P.hide_panel(w.v, PANEL)
    assert not item.isChecked() and not w.panelColumn.isVisible()
    P.disp_panel(w.v, PANEL)
    assert item.isChecked() and w.panelColumn.isVisible() and frame.isVisible()


@pytest.mark.session
def test_file_menus_hold_the_registry_sections_with_the_plugins_items(anat_win, monkeypatch):
    """File > Base anatomy and File > ROI: the window's Load and Save items around the registry's
    sections, where the plugin's Make plane (after the imports, a separator above it) and Import
    Freesurfer Label (after Import) appear -- the window's former hard-coded items come from the
    registry now (Use current scan, Export surface -- enabled for a surface base only, as
    MATLAB's viewSet curBase sets it -- and File > ROI's two items ported since); opening a
    submenu applies the registry's rules; Import Freesurfer Label runs roi/fslabel.py's command
    with the view."""
    from mrpytools.core.view import view_get, view_set
    from mrpytools.plugins.registry import menu_description, menu_outline
    from mrpytools.roi import fslabel
    w = anat_win
    file_menu = _top_menu(w, "File")
    base_menu, roi_menu = _submenu(file_menu, "Base anatomy"), _submenu(file_menu, "ROI")
    base_menu.aboutToShow.emit()
    roi_menu.aboutToShow.emit()
    sep = (0, "separator", "", True, "")
    surface = view_get(w.v, "baseType") == 2
    ruled = [r if r[2] != "Export surface" else r[:3] + (surface,) + r[4:]
             for r in menu_outline(menu_description("/File/Base anatomy"))]
    base = _outline(base_menu.actions())
    assert base == [(0, "item", "Load", True, ""), (0, "item", "Load from volume directory", True, "")] \
        + ruled + [sep, (0, "item", "Save", True, ""), (0, "item", "Save As...", True, "")]
    assert [(r[2], r[3]) for r in base if r[1] == "item"][2:-2] == [
        ("Use current scan", True), ("Export surface", surface), ("Import flat", True),
        ("Import surface", True), ("Import FreeSurfer subject...", True), ("Make plane", True)]
    assert base[-5:-3] == [sep, (0, "item", "Make plane", True, "")]
    roi = _outline(roi_menu.actions())
    assert roi == [(0, "item", "Load", True, "")] + menu_outline(menu_description("/File/ROI")) \
        + [sep, (0, "item", "Save selected ROI(s)", True, ""), (0, "item", "Save Many", True, ""),
           (0, "item", "Save All", True, "")]
    assert [(r[2], r[3]) for r in roi if r[1] == "item"][1:-3] == [
        ("Load from volume directory", True), ("Import", True),
        ("Import Freesurfer Label", True)]
    # Export surface follows the base: on for a surface, off for a flat or a volume
    types = [view_get(w.v, "baseType", b) for b in range(1, view_get(w.v, "numBase") + 1)]
    for b, t in enumerate(types, start=1):
        view_set(w.v, "curBase", b)
        base_menu.aboutToShow.emit()
        assert w._registered_actions["mlrExportSurface"].isEnabled() == (t == 2), (b, t)
    calls = []
    monkeypatch.setattr(fslabel, "import_freesurfer_label_command",
                        lambda v, *a, **k: calls.append(v))
    w._registered_actions["mlrAnatomyImportFreesurferLabel"].trigger()
    assert calls == [w.v]


@pytest.mark.session
def test_make_plane_and_the_plane_controls(anat_win, qtbot, monkeypatch, session_dir):
    """File > Base anatomy > Make plane with one volume base (the tseries base): no dialog, the
    plane base '<name>Plane' installed and current; chosen in the popup, it shows the plane
    controls (X selected, 0.0). A click in the rotate slider's trough (+15 degrees: MATLAB's
    SliderStep(2) of 0..360), an arrow (+1) and a drag released at 90 degrees recompute the plane
    and redraw; nothing is set while the thumb is dragged. A radio button selects the axis."""
    from PySide6 import QtWidgets
    import mrpytools.plugins.mlrAnatomy as anat
    from mrpytools.core.view import view_get
    tseries = os.path.splitext(_example_tseries_file(session_dir))[0]
    surfaces = [_example_anatomy_name(session_dir, f"*_{h}_WM.hdr") for h in ("left", "right")]
    w = anat_win
    frame = _panel_shown(w, qtbot)
    assert anat.plane_dialog_list(w.v) == [tseries]
    asked = []
    monkeypatch.setattr(w._ui, "params_dialog", lambda *a, **k: asked.append(a))
    n = int(view_get(w.v, "numBase"))
    w._update_registered_actions()
    w._registered_actions["mlrAnatomyMakePlaneBase"].trigger()
    name = tseries + "Plane"
    assert asked == [] and int(view_get(w.v, "numBase")) == n + 1
    assert view_get(w.v, "baseName") == name and int(view_get(w.v, "baseType")) == 2
    assert w.statusBar().currentMessage() == f"Made plane base: {name}"
    qtbot.waitUntil(lambda: w.basePopup.currentText() == name, timeout=5000)
    combo = frame.widget("multiBaseListbox")
    assert [combo.itemText(i) for i in range(combo.count())] == surfaces + [name]
    assert combo.currentIndex() == 0                     # (the selection stays: MATLAB's)
    assert not frame.widget("mlrAnatomyRotateAroundSlider").isVisible()
    combo.setCurrentIndex(2)
    combo.activated.emit(2)
    for tag in anat.ROTATE_CONTROLS + anat.CENTER_CONTROLS:
        assert frame.widget(tag).isVisible(), tag
    radios = [frame.widget(t) for t in ("mlrAnatomyRotateAroundX", "mlrAnatomyRotateAroundY",
                                        "mlrAnatomyRotateAroundZ")]
    assert [r.isChecked() for r in radios] == [True, False, False]
    rot_edit = frame.widget("mlrAnatomyRotateAroundEdit")
    assert rot_edit.text() == "0.0"
    plane_num = int(view_get(w.v, "baseNum", name))

    def base():
        return view_get(w.v, "base", plane_num)
    vertices = np.array(base().coordMap.innerVtcs)
    redraws = []
    w._refresh_timer.timeout.connect(lambda: redraws.append(1))
    sl = frame.widget("mlrAnatomyRotateAroundSlider")
    action = QtWidgets.QAbstractSlider.SliderAction
    sl.triggerAction(action.SliderPageStepAdd)           # a click in the trough
    assert base().plane.xRot == 15.0 and rot_edit.text() == "15.0"
    assert sl.value() == sl.maximum() * 15 // 360
    assert not np.allclose(base().coordMap.innerVtcs, vertices)
    qtbot.waitUntil(lambda: bool(redraws), timeout=5000)
    sl.triggerAction(action.SliderSingleStepAdd)         # an arrow
    assert base().plane.xRot == 16.0 and rot_edit.text() == "16.0"
    sl.setSliderDown(True)                               # the thumb dragged ...
    sl.setSliderPosition(sl.maximum() // 4)
    assert base().plane.xRot == 16.0
    sl.setSliderDown(False)                              # ... and released at 90 degrees
    assert base().plane.xRot == 90.0 and rot_edit.text() == "90.0"
    radios[1].click()                                    # Y: its angle, MATLAB's '%i'
    assert [r.isChecked() for r in radios] == [False, True, False] and rot_edit.text() == "0"
    assert sl.value() == 0


def test_a_panel_hidden_when_the_window_closes_comes_back_hidden(qtbot, tmp_path, monkeypatch):
    """mrLastView.mat keeps which panels were hidden (viewSettings.panels): the panel hidden with
    View > Multiple base display before the window closes (a session in tmp_path) is hidden again
    in the next window -- the column away, the item unchecked -- and the item shows it again."""
    from _session_factory import make_session
    from mrpytools.core import panels as P
    from mrpytools.core.mlr import mlr, open_session
    from mrpytools.core.view import from_cell
    from mrpytools.io import session as session_io
    _load_mlr_anatomy()
    dialogs = []
    _record_error_dialogs(monkeypatch, dialogs)
    rng = np.random.default_rng(0)
    make_session(str(tmp_path), [rng.normal(100, 5, (4, 5, 3, 8)).astype(np.float32)],
                 monkeypatch=monkeypatch)
    w = _new_window(qtbot, read_only=False)      # (a synthetic session: mrLastView.mat is written)
    (item,) = [a for a in _panel_items(w) if not a.isSeparator()]
    assert item.text() == PANEL and item.isChecked() and w.panelColumn.isVisible()
    item.trigger()
    assert not item.isChecked() and not w.panelColumn.isVisible()
    w.close()
    assert not mlr.is_open
    _, settings = session_io.load_last_view(str(tmp_path))
    (saved,) = [from_cell(p) for p in from_cell(settings.panels)]
    assert str(saved[0]) == PANEL and not np.any(np.asarray(saved[3]))
    open_session(str(tmp_path))
    w2 = _new_window(qtbot)
    (panel,) = P.view_panels(w2.v)
    (item2,) = [a for a in _panel_items(w2) if not a.isSeparator()]
    assert not panel.visible and not item2.isChecked()
    assert not w2.panelColumn.isVisible() and not w2.panel_frame(PANEL).isVisible()
    item2.trigger()
    assert panel.visible and item2.isChecked() and w2.panelColumn.isVisible()
    w2.close()
    assert not dialogs, dialogs


@pytest.mark.session
def test_a_closed_window_gets_no_panel_events(anat_win, session_dir):
    """Closing the window removes its listener from core/panels.py's global list (tests open
    several windows in one process) and drops its panels: a later session's panel -- even of a
    view that names the closed window as its figure -- reaches it no more."""
    from mrpytools.core import panels as P
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.core.view import new_view
    w = anat_win
    assert w._panel_listener in P._LISTENERS
    w.close()
    assert w._panel_listener not in P._LISTENERS
    assert w.panelColumn.frames() == [] and _panel_items(w) == []
    assert not w.panelColumn.isVisible()
    open_session(session_dir)
    try:
        v = new_view()
        v.s.figure = w
        assert P.add_panel(v, "Late panel", 0.25) is not None
        assert w.panelColumn.frames() == [] and _panel_items(w) == []
    finally:
        close_session()


# ------------------- the scene renderer's mouse, picking and uploads: review fixes (2026-11-28)
def _send_mouse(native, kind, pos, button, buttons):
    """A Qt mouse event of ``kind`` at canvas position ``pos`` sent to the canvas widget as the
    window system would: through its event filters (the scene renderer) to vispy (its camera)."""
    from PySide6 import QtCore, QtGui, QtWidgets
    p = QtCore.QPointF(float(pos[0]), float(pos[1]))
    QtWidgets.QApplication.sendEvent(native, QtGui.QMouseEvent(
        kind, p, p, button, buttons, QtCore.Qt.KeyboardModifier.NoModifier))


def _drag(qtbot, native, points):
    """A press at ``points[0]``, moves with the left button held to the others and the release
    at the last one (a click when there is one point). vispy drops a move that comes within
    10 ms of the last one: the events are 30 ms apart."""
    from PySide6 import QtCore
    E, B = QtCore.QEvent.Type, QtCore.Qt.MouseButton
    _send_mouse(native, E.MouseButtonPress, points[0], B.LeftButton, B.LeftButton)
    qtbot.wait(30)
    for p in points[1:]:
        _send_mouse(native, E.MouseMove, p, B.NoButton, B.LeftButton)
        qtbot.wait(30)
    _send_mouse(native, E.MouseButtonRelease, points[-1], B.LeftButton, B.NoButton)
    qtbot.wait(50)


def _send_wheel(native, pos, steps=1, pixels=0):
    """``steps`` notches of a mouse wheel at canvas position ``pos`` (``pixels``: the distance
    macOS gives with a notch)."""
    from PySide6 import QtCore, QtGui, QtWidgets
    p = QtCore.QPointF(float(pos[0]), float(pos[1]))
    QtWidgets.QApplication.sendEvent(native, QtGui.QWheelEvent(
        p, p, QtCore.QPoint(0, int(pixels)), QtCore.QPoint(0, 120 * steps), QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.NoModifier, QtCore.Qt.ScrollPhase.NoScrollPhase, False))


def _record_turns(win, monkeypatch):
    """The (rotate, tilt) of every turn the 3-D views report (the scenes' on_turn: the window's
    _scene_turned, which still moves the sliders). Before the scene is built."""
    turns, real = [], win._scene_turned
    monkeypatch.setattr(win, "_scene_turned", lambda r, t: (turns.append((r, t)), real(r, t)))
    return turns


@pytest.mark.session
def test_surface_display_mouse_click_drag_and_wheel(win, qtbot, monkeypatch):
    """Real mouse events on the surface display's canvas (sent to the canvas widget): with
    Interrogate Overlay on, a press and release in place runs the interrogator on the vertex
    under the pointer, and the wheel does not zoom (rotate3d off: the view stays). Off, the
    wheel zooms; a 20 px drag turns the camera -- no click, and the turn sets Rotate / Tilt
    (mlrSetRotate3d) --; a drag that comes back to where it started is a turn too, not a click
    (it used to count as one: the surface ROI tool got a vertex, the turn was lost)."""
    from mrpytools.core.view import view_get
    turns = _record_turns(win, monkeypatch)
    drawer = _show_surface(win, qtbot)
    native = win.imageView.surface.canvas.native
    x, y = native.width() // 2, native.height() // 2
    vertex = win.imageView.pick_surface_vertex((x, y))
    assert vertex >= 0
    seen, presses = [], []
    monkeypatch.setattr(win, "_interrogate_coords", lambda c: seen.append(c))
    win.imageView.surface_pointer.connect(
        lambda kind, vx, button: presses.append(vx) if kind == "press" else None)
    win._interrogate_action.trigger()                  # Interrogate Overlay on
    assert not drawer.cam.interactive
    _drag(qtbot, native, [(x, y)])                     # a click
    assert presses == [vertex] and seen and seen[-1]["vertex"] == vertex
    zoom = drawer.cam.scale_factor
    _send_wheel(native, (x, y))
    qtbot.wait(50)
    assert drawer.cam.scale_factor == zoom             # swallowed: a fixed view does not zoom
    win._interrogate_action.trigger()                  # off: rotate3d again
    assert drawer.cam.interactive
    _send_wheel(native, (x, y))
    qtbot.wait(50)
    assert drawer.cam.scale_factor != zoom             # (the same wheel zooms a turning view)
    presses.clear()
    az, el = drawer.cam.azimuth, drawer.cam.elevation
    _drag(qtbot, native, [(x, y), (x + 10, y), (x + 20, y)])
    assert presses == [] and turns                     # no click; the turn reported
    assert abs((drawer.cam.azimuth - az + 180.0) % 360.0 - 180.0) > 5.0   # (vispy: 0.5 deg/px)
    assert drawer.cam.elevation == pytest.approx(el)
    rot, tilt = turns[-1]
    assert float(view_get(win.v, "rotateSurface")) == rot and float(view_get(win.v, "baseTilt")) == tilt
    assert win.rotateSE.value() == rot and win.tiltSE.value() == tilt
    n = len(turns)
    _drag(qtbot, native, [(x, y), (x + 20, y), (x + 1, y)])      # out and back: a turn
    assert presses == [] and len(turns) == n + 1
    _drag(qtbot, native, [(x, y), (x + 2, y + 1)])               # within the slop: a click
    assert len(presses) == 1


@pytest.mark.session
def test_surface_roi_tool_preview_and_a_double_click(win, qtbot, monkeypatch):
    """The surface ROI tool on real mouse events: a double click on the surface adds one vertex
    (its second click is not another); the tool's feedback -- the clicked vertices (tag
    'roiPreview:vertices') and the path between them ('roiPreview') -- are items the scene
    renderer draws, and Escape takes them away. The ROI patch shown (lV1) keeps its visual
    throughout and is never taken off the scene graph (re-adding a visual re-links its
    program), and it draws from the surface's own vertex buffer."""
    from PySide6 import QtCore
    from mrpytools.gui.surfpick import PREVIEW_TAG
    monkeypatch.setattr(win, "_tool_modifiers", lambda: (False, False))   # (see the ROI test)
    drawer = _show_surface(win, qtbot)
    native = win.imageView.surface.canvas.native
    x, y = native.width() // 2, native.height() // 2
    vertex = win.imageView.pick_surface_vertex((x, y))
    assert vertex >= 0
    patches = [d for d in drawer._drawn if getattr(d.item, "tag", "").startswith("roiPatch:")]
    assert patches, "the restored view shows ROI lV1 on the surface"
    surface = drawer._drawn[0]
    assert all(d.visual.shared_vertices is surface.visual.shared_vertices and d.points is None
               for d in patches)
    readded = []
    for d in patches:
        d.visual.events.parent_change.connect(lambda e: readded.append(e))
    win._start_tool("polygon", 1)                      # ROI > Add > Polygon on lV1 (current)
    assert win._tool is not None and win._tool.descriptor == "surface polygon"
    E, B = QtCore.QEvent.Type, QtCore.Qt.MouseButton
    for kind, button, buttons in ((E.MouseButtonPress, B.LeftButton, B.LeftButton),
                                  (E.MouseButtonRelease, B.LeftButton, B.NoButton),
                                  (E.MouseButtonDblClick, B.LeftButton, B.LeftButton),
                                  (E.MouseButtonRelease, B.LeftButton, B.NoButton)):
        _send_mouse(native, kind, (x, y), button, buttons)
    qtbot.wait(50)
    assert win._tool.vertices == [vertex]

    def tags():
        return [getattr(d.item, "tag", "") for d in drawer._drawn]
    qtbot.waitUntil(lambda: PREVIEW_TAG + ":vertices" in tags(), timeout=5000)
    win._surface_pointer("press", vertex + 1, 1)       # a second vertex: a path to it
    qtbot.waitUntil(lambda: PREVIEW_TAG in tags(), timeout=5000)
    dots = next(d for d in drawer._drawn if getattr(d.item, "tag", "") == PREVIEW_TAG + ":vertices")
    assert len(dots.item.points) == 2 and dots.item.on_top
    assert all(any(d is p for d in drawer._drawn) for p in patches) and not readded
    win._tool_key("escape")
    assert win._tool is None
    qtbot.waitUntil(lambda: not [t for t in tags() if t.startswith(PREVIEW_TAG)], timeout=5000)
    assert not readded


@pytest.mark.session
def test_multi_axis_panels_map_the_pointer_to_their_slice(win, qtbot):
    """The multi-axis display's 2-D panels: the middle of each panel's ViewBox, in the canvas's
    coordinates, is a pixel of that panel's slice orientation (1 sagittal, 2 coronal, 3 axial;
    over the 3-D panel none), and a hover there shows that voxel in the readout."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.gui import logic as L
    win.basePopup.setCurrentIndex(4)
    win.basePopup.activated.emit(4)                    # tseries volume
    qtbot.waitUntil(lambda: win.stackA.currentIndex() == 0, timeout=5000)
    win._do_set("baseMultiAxis", 1)
    iv = win.imageView
    qtbot.waitUntil(lambda: iv.multi_scene() is not None, timeout=20000)
    qtbot.wait(100)                                    # (the grid laid out)
    mv = iv.multi
    centres = {}
    for key, vb in mv._views.items():
        cx, cy = (float(c) for c in
                  mv.canvas.scene.node_transform(vb).imap([vb.size[0] / 2, vb.size[1] / 2])[:2])
        centres[key] = (cx, cy)
        k, row, col = mv._pixel((cx, cy))
        if key == "3d":
            assert (k, row, col) == (0, 0, 0) and mv._inside(vb, (cx, cy))
        else:
            assert k == key and row >= 1 and col >= 1, (key, k, row, col)
    k, row, col = mv._pixel(centres[3])
    expect = L.format_coords(L.multi_mouse_coords(win.v, 3, win._multi_shapes[3], row, col))
    win._show_coords(None)
    QtWidgets.QApplication.sendEvent(mv.canvas.native, _mouse(QtCore.QEvent.Type.MouseMove, centres[3]))
    assert win._readouts["base"][1].text() == expect["base"] != ""
    win._do_set("baseMultiAxis", 0)
    qtbot.waitUntil(lambda: iv.stack.currentIndex() == 0, timeout=10000)


@pytest.mark.session
def test_multi_axis_translucent_surface_frames(win, qtbot, session_dir):
    """A translucent multiDisplay surface (baseAlpha 0.5) in the multi-axis display: frame after
    frame the same picture (the depth buffer clears although the surface writes no depth), and
    the surface changes the bottom-right (3-D) panel only."""
    from mrpytools.core.view import view_set
    from mrpytools.gui.sceneview import visual_gl_states
    alt_tag = "altBase:" + _example_anatomy_name(session_dir, "*_left_WM.hdr")    # base 1
    view_set(win.v, "baseMultiDisplay", 1, 1)
    view_set(win.v, "baseAlpha", 0.5, 1)
    win.basePopup.setCurrentIndex(4)
    win.basePopup.activated.emit(4)                    # tseries volume
    qtbot.waitUntil(lambda: win.stackA.currentIndex() == 0, timeout=5000)
    win._do_set("baseMultiAxis", 1)
    iv = win.imageView
    qtbot.waitUntil(lambda: iv.multi_scene() is not None, timeout=20000)
    qtbot.wait(100)
    mv = iv.multi
    alt = next(d for d in mv.drawer._drawn if getattr(d.item, "tag", "") == alt_tag)
    assert alt.item.translucent and visual_gl_states(alt.visual)[0]["depth_mask"] is False
    a, b = mv.canvas.render(), mv.canvas.render()
    assert np.array_equal(a, b)
    alt.visual.visible = False
    try:
        c = mv.canvas.render()
    finally:
        alt.visual.visible = True
    hh, ww = a.shape[0] // 2, a.shape[1] // 2
    quads = {"TL": np.s_[:hh, :ww], "TR": np.s_[:hh, ww:], "BL": np.s_[hh:, :ww],
             "BR": np.s_[hh:, ww:]}
    changed = {q: int(np.any(a[s] != c[s], axis=-1).sum()) for q, s in quads.items()}
    assert changed["BR"] > 0 and changed["TL"] == changed["TR"] == changed["BL"] == 0, changed
    win._do_set("baseMultiAxis", 0)
    qtbot.waitUntil(lambda: iv.stack.currentIndex() == 0, timeout=10000)


@pytest.mark.session
def test_multi_axis_3d_only_drag_back_reports_the_turn(win, qtbot, monkeypatch):
    """The 3-D-only multi-axis display (rotate3d on): a drag that comes back near where it
    started is a turn -- reported (Rotate / Tilt set) -- as any other drag."""
    from mrpytools.core.view import view_get
    turns = _record_turns(win, monkeypatch)
    win.basePopup.setCurrentIndex(4)
    win.basePopup.activated.emit(4)                    # tseries volume
    qtbot.waitUntil(lambda: win.stackA.currentIndex() == 0, timeout=5000)
    win._do_set("baseMultiAxis", 2)
    iv = win.imageView
    qtbot.waitUntil(lambda: iv.multi_scene() is not None and iv.multi.drawer.cam.interactive,
                    timeout=20000)
    qtbot.wait(100)
    native = iv.multi.canvas.native
    x, y = native.width() // 2, native.height() // 2
    _drag(qtbot, native, [(x, y), (x + 20, y), (x + 1, y)])
    assert turns
    assert float(view_get(win.v, "rotateSurface")) == turns[-1][0]
    assert float(view_get(win.v, "baseTilt")) == turns[-1][1]
    win._do_set("baseMultiAxis", 0)
    qtbot.waitUntil(lambda: iv.stack.currentIndex() == 0, timeout=10000)


@pytest.mark.session
def test_scene_window_drag_back_is_a_turn_not_a_click(win, qtbot):
    """A scene window (the viewers, the 3D Viewer) on real mouse events: a drag out and back to
    its start turns the camera and reports it (on_camera), no click; a press and release in
    place is a click."""
    from mrpytools.plot.scene3d import Camera, Mesh, Scene
    v = np.array([[-10.0, 0, -10], [10, 0, -10], [10, 0, 10], [-10, 0, 10]])
    clicks, turns = [], []
    scene = Scene("drag test", [Mesh(v, [[0, 1, 2], [0, 2, 3]])],
                  camera=Camera(0, 0, interactive=True),
                  on_click=lambda hit, mods: clicks.append(hit),
                  on_camera=lambda az, el, up: turns.append((az, el)))
    win._ui.show_scene(scene, name="drag test")
    h, w = _scene_window(win, "drag test")
    qtbot.waitUntil(w.isVisible, timeout=10000)
    qtbot.wait(100)
    native = w.canvas.native
    x, y = native.width() // 2, native.height() // 2
    _drag(qtbot, native, [(x, y), (x + 20, y), (x + 1, y)])
    assert not clicks and len(turns) == 1
    _drag(qtbot, native, [(x, y)])
    assert len(clicks) == 1 and len(turns) == 1
    w.close()
    assert h.closed


@pytest.mark.session
def test_scene_mesh_vispy_draws_with_vispys_mesh(win, qtbot, monkeypatch, session_dir):
    """The safety valve MRPY_SCENE_MESH=vispy (gui/sceneview.py SCENE_MESH, set here on the
    module): the surface display draws every mesh -- the surface, the translucent multiDisplay
    surface, the ROI patch -- with vispy's own MeshVisual, and the canvas shows the surface;
    picking still finds its vertices, a recolour keeps the visual, a turn of the translucent
    surface (new faces) draws it anew."""
    from vispy import scene as vscene
    from mrpytools.core.view import view_get, view_set
    from mrpytools.gui import sceneview
    from mrpytools.plot.scene3d import Mesh
    alt_tag = "altBase:" + _example_anatomy_name(session_dir, "*_right_WM.hdr")   # base 2
    monkeypatch.setattr(sceneview, "SCENE_MESH", "vispy")
    view_set(win.v, "baseMultiDisplay", 1, 2)
    view_set(win.v, "baseAlpha", 0.5, 2)
    drawer = _show_surface(win, qtbot)
    meshes = [d for d in drawer._drawn if isinstance(d.item, Mesh)]
    assert len(meshes) >= 2 and all(type(d.visual) is vscene.visuals.Mesh for d in meshes)
    assert not any(isinstance(d.visual, sceneview.SurfaceMesh) for d in drawer._drawn)
    canvas = win.imageView.surface.canvas
    img = canvas.render()
    bg = np.asarray(win.imageView.bgcolor, float) * 255
    assert np.any(np.abs(img[..., :3].astype(float) - bg) > 12, axis=-1).mean() > 0.05
    native = canvas.native
    centre = (native.width() / 2, native.height() / 2)
    assert win.imageView.pick_surface_vertex(centre) >= 0
    surface = drawer._drawn[0]
    visual = surface.visual
    clip = np.ravel(np.asarray(view_get(win.v, "overlayClip"), dtype=float))
    view_set(win.v, "overlayMax", (clip[0] + clip[1]) / 2)
    win.refresh()
    assert drawer._drawn[0].visual is visual             # recoloured (vispy uploads it again)
    alt = next(d for d in drawer._drawn if getattr(d.item, "tag", "") == alt_tag)
    old = alt.visual
    turned = (float(view_get(win.v, "rotateSurface")) + 90.0) % 360.0
    win.rotateSE.committed.emit(turned, False)           # the translucent surface's faces
    assert next(d for d in drawer._drawn
                if getattr(d.item, "tag", "") == alt_tag).visual is not old
    assert drawer._drawn[0].visual is visual


# --------------------- the plugin panel's widgets and layout: review fixes (2026-11-28, later)
def _make_plane(w, qtbot, monkeypatch):
    """File > Base anatomy > Make plane on the tseries volume (one volume base: no dialog), then
    the plane chosen in the panel's popup, which shows its controls (X selected, 0 degrees).
    Returns the panel's frame and a function giving the plane base."""
    from mrpytools.core.view import view_get
    frame = _panel_shown(w, qtbot)
    monkeypatch.setattr(w._ui, "params_dialog", lambda *a, **k: None)
    name = os.path.splitext(_example_tseries_file(view_get(w.v, "homeDir")))[0] + "Plane"
    w._update_registered_actions()
    w._registered_actions["mlrAnatomyMakePlaneBase"].trigger()
    num = int(view_get(w.v, "baseNum", name))
    combo = frame.widget("multiBaseListbox")
    i = combo.findText(name)
    combo.setCurrentIndex(i)
    combo.activated.emit(i)
    qtbot.waitUntil(lambda: frame.widget("mlrAnatomyRotateAroundSlider").isVisible(),
                    timeout=5000)
    return frame, (lambda: view_get(w.v, "base", num))


def _count_callbacks(w, tags):
    """Wrap the Callback of the view's controls ``tags`` (core/panels.py Control.set): returns
    the list each run of one of them appends its tag to."""
    from mrpytools.core import panels as P
    runs = []
    for tag in tags:
        c = P.find_control(w.v, tag)
        cb = c.get("Callback")
        fn, extra = (cb[0], tuple(cb[1:])) if isinstance(cb, tuple) else (cb, ())

        def wrapped(v, control, *ex, _fn=fn, _tag=tag):
            runs.append(_tag)
            return _fn(v, control, *ex)
        c.set("Callback", (wrapped,) + extra)
    return runs


def _slider_handle(sl):
    """The rectangle of a slider's thumb, as its style draws it (in the slider's pixels)."""
    from PySide6 import QtWidgets
    opt = QtWidgets.QStyleOptionSlider()
    sl.initStyleOption(opt)
    return sl.style().subControlRect(QtWidgets.QStyle.ComplexControl.CC_Slider, opt,
                                     QtWidgets.QStyle.SubControl.SC_SliderHandle, sl)


@pytest.mark.session
def test_panel_slider_mouse_clicks_step_as_matlab(anat_win, qtbot, monkeypatch):
    """The rotate slider under real mouse clicks: a left click in the trough away from the thumb
    moves it by MATLAB's SliderStep(2) -- 15 degrees of 0..360 -- on every platform (macOS's
    own style would put the thumb under the click: the panel's sliders have PanelSliderStyle),
    also a click beside the thin bar; a press and release on the thumb's centre, or above it,
    changes nothing. Each click runs the callback once, a press without a move never (Qt
    reported a style's absolute-set click twice, and a click on the thumb as a move)."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.gui.paneldock import PanelSliderStyle
    w = anat_win
    frame, base = _make_plane(w, qtbot, monkeypatch)
    sl = frame.widget("mlrAnatomyRotateAroundSlider")
    st = sl.style()
    assert isinstance(st, PanelSliderStyle)
    hint = QtWidgets.QStyle.StyleHint
    assert st.styleHint(hint.SH_Slider_AbsoluteSetButtons) == 0
    assert st.styleHint(hint.SH_Slider_PageSetButtons) == QtCore.Qt.MouseButton.LeftButton.value
    runs = _count_callbacks(w, ["mlrAnatomyRotateAroundSlider"])
    assert base().plane.xRot == 0.0 and sl.value() == 0
    left = QtCore.Qt.MouseButton.LeftButton
    handle = _slider_handle(sl)
    x = sl.width() - 6
    assert x > handle.right() + 10                       # (the thumb is at the left end)
    qtbot.mouseClick(sl, left, pos=QtCore.QPoint(x, sl.height() // 2))
    assert base().plane.xRot == 15.0 and len(runs) == 1
    assert sl.value() == sl.maximum() * 15 // 360
    qtbot.mouseClick(sl, left, pos=QtCore.QPoint(x, 1))  # beside the thin bar: the trough too
    assert base().plane.xRot == 30.0 and len(runs) == 2
    handle = _slider_handle(sl)
    qtbot.mouseClick(sl, left, pos=handle.center())      # the thumb: a drag that never moved
    assert base().plane.xRot == 30.0 and len(runs) == 2
    qtbot.mouseClick(sl, left, pos=QtCore.QPoint(handle.center().x(), 1))     # above it
    assert base().plane.xRot == 30.0 and len(runs) == 2
    assert sl.value() == sl.maximum() * 30 // 360
    assert handle.left() >= 4
    qtbot.mouseClick(sl, left, pos=QtCore.QPoint(handle.left() // 2, sl.height() // 2))
    assert base().plane.xRot == 15.0 and len(runs) == 3  # (left of the thumb: a step back)
    qtbot.mouseClick(sl, QtCore.Qt.MouseButton.MiddleButton, pos=QtCore.QPoint(x, 1))
    assert base().plane.xRot == 15.0 and len(runs) == 3  # (no button sets the value directly)


@pytest.mark.session
def test_panel_controls_run_their_callback_once_per_action(anat_win, qtbot, monkeypatch):
    """Each of the user's actions on a panel control runs its callback once: Return in an edit
    box (also with the text unchanged, as MATLAB), leaving the box after typing -- and nothing
    when it is left unchanged --, Page Up and an arrow key on the slider, a drag of the thumb
    (on the release: nothing while it moves), a click on a radio button and on a checkbox."""
    from PySide6 import QtCore, QtGui, QtWidgets
    w = anat_win
    frame, base = _make_plane(w, qtbot, monkeypatch)
    edit_tag, slider_tag = "mlrAnatomyRotateAroundEdit", "mlrAnatomyRotateAroundSlider"
    runs = _count_callbacks(w, [edit_tag, slider_tag, "mlrAnatomyRotateAroundX",
                                "mlrAnatomyRotateAroundY", "multiBaseCheckbox"])
    K = QtCore.Qt.Key
    edit = frame.widget(edit_tag)
    edit.setText("30")
    qtbot.keyClick(edit, K.Key_Return)
    assert runs == [edit_tag] and base().plane.xRot == 30.0 and edit.text() == "30.0"
    qtbot.keyClick(edit, K.Key_Return)                   # unchanged: MATLAB runs it again
    assert runs == [edit_tag] * 2 and base().plane.xRot == 30.0

    def focus_out():
        QtWidgets.QApplication.sendEvent(edit, QtGui.QFocusEvent(
            QtCore.QEvent.Type.FocusOut, QtCore.Qt.FocusReason.TabFocusReason))
    runs.clear()
    edit.selectAll()
    qtbot.keyClicks(edit, "45")
    assert runs == [] and edit.text() == "45"            # (typing edits nothing yet)
    focus_out()
    assert runs == [edit_tag] and base().plane.xRot == 45.0 and edit.text() == "45.0"
    focus_out()                                          # left again, unchanged: nothing
    assert runs == [edit_tag]
    runs.clear()
    sl = frame.widget(slider_tag)
    qtbot.keyClick(sl, K.Key_PageUp)
    assert runs == [slider_tag] and base().plane.xRot == 60.0
    qtbot.keyClick(sl, K.Key_Right)
    assert runs == [slider_tag] * 2 and base().plane.xRot == 61.0
    runs.clear()
    handle = _slider_handle(sl)
    x0, y = handle.center().x(), handle.center().y()
    _drag(qtbot, sl, [(x0, y), (x0 + 15, y), (x0 + 30, y)])
    assert runs == [slider_tag] and base().plane.xRot > 61.0
    runs.clear()
    frame.widget("mlrAnatomyRotateAroundY").click()
    assert runs == ["mlrAnatomyRotateAroundY"]           # (the plugin's set of X's Value: none)
    frame.widget("multiBaseCheckbox").click()
    assert runs == ["mlrAnatomyRotateAroundY", "multiBaseCheckbox"]


@pytest.mark.session
def test_a_panel_control_ends_an_roi_tool_and_getpts(anat_win, qtbot):
    """A panel's control is a command like the others: operating it ends an ROI tool being drawn
    and getpts' point picking (pick_points returns None) before its callback runs (the column's
    before_edit hook: the window's _cancel_tool)."""
    from PySide6 import QtCore
    w = anat_win
    frame = _panel_shown(w, qtbot)
    box = frame.widget("multiBaseCheckbox")
    w._start_tool("rectangle", 1)                        # ROI > Add > Rectangle on lV1
    assert w._tool is not None and w.imageView.tool_active
    box.click()
    assert w._tool is None and not w.imageView.tool_active
    seen = []

    def click():
        seen.append(w._picking is not None)
        box.click()
        seen.append(w._tool is None)
    QtCore.QTimer.singleShot(0, click)
    guard = QtCore.QTimer(w)                             # (a safety net: never wait for ever)
    guard.setSingleShot(True)
    guard.timeout.connect(w._cancel_tool)
    guard.start(10000)
    try:
        assert w.pick_points("Pick points") is None
    finally:
        guard.stop()
    assert seen == [True, True] and w._picking is None and w._tool is None


@pytest.mark.session
def test_import_group_cancelled_keeps_the_panel(anat_win, qtbot, monkeypatch, session_dir):
    """File > Import > Group reads the chosen session before its dialog (here the example session
    itself: reading only); cancelling the dialog leaves the panel as it was -- its frame docked,
    its View menu item checked, the window still following it (closing the session it read
    used to remove the open session's panels: the column and the item went for good). (Import
    Group writes into the session: the read-only window's session is made writable for the test,
    whose dialog is cancelled -- _allow_session_writes.)"""
    from mrpytools.core import panels as P
    w = anat_win
    _allow_session_writes()
    frame = _panel_shown(w, qtbot)
    (panel,) = P.view_panels(w.v)
    asked = []
    monkeypatch.setattr(w._ui, "get_directory", lambda *a, **k: str(session_dir))
    monkeypatch.setattr(w._ui, "params_dialog",
                        lambda title, *a, **k: asked.append(title))      # (None: Cancel)
    w._update_registered_actions()
    w._registered_actions["importGroupMenuItem"].trigger()
    assert asked == ["Set parameters"]
    assert w.panel_frame(PANEL) is frame and frame.isVisible() and w.panelColumn.isVisible()
    (item,) = [a for a in _panel_items(w) if not a.isSeparator()]
    assert item.text() == PANEL and item.isChecked()
    assert not panel._removed and P.view_panels(w.v) == [panel]
    P.hide_panel(w.v, PANEL)                             # the window still follows the model
    assert not item.isChecked() and not w.panelColumn.isVisible()
    P.disp_panel(w.v, PANEL)
    assert item.isChecked() and w.panelColumn.isVisible() and frame.isVisible()


@pytest.mark.session
def test_the_window_does_not_grow_with_the_panel_column(anat_win, qtbot):
    """The column's 0.25 of the window is a preferred width, not a fixed one, and the readouts
    take the room the row gives them: with Interrogate Overlay on and long readouts the window
    keeps its width and its least width stays the same -- also after a resize -- while the
    column narrows if it must (to 200 pixels at least); a wider window widens the column back to
    0.25 of it. (A fixed share made Qt widen the window to fit, which widened the column, and so
    on: the window only ever grew.)"""
    from mrpytools.gui import panellayout as PL
    w = anat_win
    _panel_shown(w, qtbot)
    col = w.panelColumn
    width = w.width()                                    # (1180: MainWindow's default)
    w._interrogate_action.trigger()                      # Plots > Interrogate Overlay: popup, edit
    assert w._interrogate and w.interrogatorPopup.isVisible()
    qtbot.wait(100)
    least = w.minimumSizeHint().width()
    assert w.width() == width, (width, w.width(), least)
    long_text = "[-1234.5678 -1234.5678 -1234.5678]"
    for key in ("scan", "base", "third", "overlay"):
        w._readouts[key][1].setText(long_text)
    w._readouts["overlay"][0].setText("a very long overlay name, longer than its readout")
    for _ in range(5):                                   # (layout requests are posted events)
        qtbot.wait(30)
    assert w.width() == width and w.minimumSizeHint().width() == least
    assert PL.COLUMN_MIN_WIDTH <= col.width() <= PL.column_width(w.width())
    w.resize(width + 300, w.height())
    qtbot.waitUntil(lambda: col.width() == PL.column_width(w.width()), timeout=5000)
    assert w.minimumSizeHint().width() == least
    w.resize(width, w.height())
    qtbot.waitUntil(lambda: w.width() == width, timeout=5000)
    qtbot.wait(100)
    assert w.width() == width and w.minimumSizeHint().width() == least
    assert PL.COLUMN_MIN_WIDTH <= col.width() <= PL.column_width(w.width())
    w._interrogate_action.trigger()


# ------------------------------------------- GLM_v2's dialogs: new kinds of rows (2026-11-28)
def _glmv2_dialog(qtbot, info, title="GLM_v2 rows", **kwargs):
    from mrpytools.gui.paramsdialog import ParamsDialog
    dlg = ParamsDialog(title, info, modal=False, **kwargs)
    qtbot.addWidget(dlg)
    dlg.show()
    return dlg


def _grid_field(dlg, name, r, c):
    """The text field (or label) at row r, column c of an array / string array row."""
    from PySide6 import QtWidgets
    w = dlg._rows[name].layout().itemAtPosition(r, c).widget()
    if isinstance(w, (QtWidgets.QLineEdit, QtWidgets.QLabel)):
        return w
    return w.findChild(QtWidgets.QLineEdit) or w.findChild(QtWidgets.QLabel)


def _grid_button(dlg, name, r, c, text):
    from PySide6 import QtWidgets
    box = dlg._rows[name].layout().itemAtPosition(r, c).widget()
    return [b for b in box.findChildren(QtWidgets.QToolButton) if b.text() == text][0]


def test_params_dialog_array_is_a_grid_with_plus_minus_buttons(qtbot):
    """An array row (the contrasts matrix) is a grid of fields of the array's shape, each with
    '+' above '−' ('incdecType=plusMinus'); a field takes a number, puts the old one back for
    text or a number outside minmax (MATLAB does not clamp), and its buttons step it and grey out
    at the limits."""
    import numpy as np
    from PySide6 import QtWidgets
    dlg = _glmv2_dialog(qtbot, [["contrasts", np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -1.0]]),
                                 "incdec=[-1 1]", "incdecType=plusMinus", "minmax=[-1 1]"]])
    grid = dlg._rows["contrasts"].layout()
    assert isinstance(grid, QtWidgets.QGridLayout) and grid.rowCount() == 2 and grid.columnCount() == 3
    f = _grid_field(dlg, "contrasts", 1, 2)
    assert f.text() == "-1"
    f.setText("0.5")
    f.editingFinished.emit()
    assert dlg.values()["contrasts"].tolist() == [[1, 0, 0], [0, 1, 0.5]]
    f.setText("7")
    f.editingFinished.emit()
    assert f.text() == "0.5" and dlg.values()["contrasts"][1, 2] == 0.5
    plus, minus = _grid_button(dlg, "contrasts", 1, 2, "+"), _grid_button(dlg, "contrasts", 1, 2, "−")
    assert not plus.isEnabled() and minus.isEnabled()        # 0.5 + 1 > 1
    minus.click()
    assert dlg.values()["contrasts"][1, 2] == -0.5 and f.text() == "-0.5"
    assert not minus.isEnabled() and plus.isEnabled()
    first = _grid_field(dlg, "contrasts", 0, 0)
    assert not _grid_button(dlg, "contrasts", 0, 0, "+").isEnabled()     # 1 is the max
    first.setText("x")
    first.editingFinished.emit()
    assert first.text() == "1"
    dlg.set_values({"contrasts": np.zeros((2, 3))})
    assert first.text() == "0" and _grid_button(dlg, "contrasts", 0, 0, "+").isEnabled()


def test_params_dialog_string_array_and_editable_0(qtbot):
    """A string array (EVnames) is a row of text fields; with 'editable=0' (the statistics menu's
    EVnames) the names are labels."""
    from PySide6 import QtWidgets
    dlg = _glmv2_dialog(qtbot, [["EVnames", ["left", "right"], "type=stringarray"],
                                ["shown", ["a", "b", "c"], "type=stringarray", "editable=0"]])
    f = _grid_field(dlg, "EVnames", 0, 1)
    assert isinstance(f, QtWidgets.QLineEdit) and f.text() == "right"
    f.setText("both")
    f.editingFinished.emit()
    assert dlg.values()["EVnames"] == ["left", "both"]
    labels = [_grid_field(dlg, "shown", 0, c) for c in range(3)]
    assert all(isinstance(w, QtWidgets.QLabel) for w in labels)
    assert [w.text() for w in labels] == ["a", "b", "c"]
    dlg.set_values({"EVnames": ["p", "q"]})
    assert _grid_field(dlg, "EVnames", 0, 0).text() == "p"


def test_params_dialog_enable_contingent_and_popup_lists(qtbot):
    """'enable=0' greys a row out (TFCE without FSL); a row contingent on a checkbox follows it;
    a popup contingent on another switches its entries with it (phaseNum by taskNum); a number
    field's '+' / '−' buttons ('incdecType=plusMinus') grey out at minmax."""
    import numpy as np
    from PySide6 import QtWidgets
    phases = np.array([np.array([1.0], dtype=object), np.array([1.0, 2.0, 3.0], dtype=object)],
                      dtype=object)
    dlg = _glmv2_dialog(qtbot, [["TFCE", 0, "enable=0", "type=checkbox"],
                                ["covCorrection", 0, "type=checkbox"],
                                ["covEstimationAreaSize", 20.0, "contingent=covCorrection"],
                                ["taskNum", np.array([1.0, 2.0], dtype=object)],
                                ["phaseNum", phases, "contingent=taskNum"],
                                ["numberEVs", 4.0, "minmax=[0 4]", "incdec=[-1 1]",
                                 "incdecType=plusMinus"]])
    assert not dlg._rows["TFCE"].isEnabled()
    assert not dlg._rows["covEstimationAreaSize"].isEnabled()
    dlg._rows["covCorrection"].setChecked(True)
    assert dlg._rows["covEstimationAreaSize"].isEnabled()
    task, phase = dlg._rows["taskNum"], dlg._rows["phaseNum"]
    assert [phase.itemText(i) for i in range(phase.count())] == ["1"]
    task.setCurrentIndex(1)
    task.activated.emit(1)
    assert [phase.itemText(i) for i in range(phase.count())] == ["1", "2", "3"]
    assert dlg.values()["taskNum"] == "2" and dlg.values()["phaseNum"] == "1"
    buttons = {b.text(): b for b in dlg._rows["numberEVs"].findChildren(QtWidgets.QToolButton)}
    assert set(buttons) == {"+", "−"} and not buttons["+"].isEnabled()
    buttons["−"].click()
    assert dlg.values()["numberEVs"] == 3.0 and buttons["+"].isEnabled()


def test_params_dialog_notes_how_it_ended(qtbot):
    """OK, Cancel (or Esc) and the window's close button are told apart (MATLAB's mrParamsDialog:
    params, [] and zeros(0,1)): core/paramsinfo.py last_dialog_end. (Esc cancels a modal dialog
    only: a modeless one has no key handler, test_params_dialog_modeless_keeps_return_and_esc.)"""
    from PySide6 import QtCore
    from mrpytools.core import paramsinfo as P
    from mrpytools.gui.paramsdialog import ParamsDialog
    for how, end in (("accept", "ok"), ("reject", "cancel"), ("close", "window"), ("esc", "cancel")):
        if how == "esc":
            dlg = ParamsDialog(f"end {how}", [["a", 1.0]], modal=True)
            qtbot.addWidget(dlg)
            dlg.show()                                   # (modal, without exec's loop)
        else:
            dlg = _glmv2_dialog(qtbot, [["a", 1.0]], title=f"end {how}")
        P.reset_dialog_end()
        if how == "esc":
            qtbot.keyClick(dlg, QtCore.Qt.Key.Key_Escape)
        else:
            getattr(dlg, how)()
        assert P.last_dialog_end() == end, how


def test_params_dialog_modeless_keeps_return_and_esc(qtbot):
    """A modeless dialog has no key handler, as MATLAB's (mrParamsDialog.m:434-435): Return in
    any text field -- a lone number field (with arrows), a string field, an array's cell, a
    string array's cell -- commits the text and runs the callback, and the dialog stays open
    (neither OK nor its callback); Return with the focus on a checkbox and Esc do not close it
    either. A modal dialog keeps Return = OK in a plain field (and Esc = Cancel, above)."""
    import numpy as np
    from PySide6 import QtCore, QtWidgets
    from mrpytools.gui.paramsdialog import ParamsDialog
    K = QtCore.Qt.Key
    seen, ended = [], []
    info = [["x", 3.0, "incdec=[-1 1]"], ["name", "a", "type=string"],
            ["m", np.array([[1.0, 2.0]])], ["names", ["p", "q"], "type=stringarray"],
            ["flag", 0, "type=checkbox"]]
    dlg = ParamsDialog("modeless keys", info, modal=False, callback=lambda v: seen.append(v),
                       ok_callback=lambda v=None: ended.append("ok"),
                       cancel_callback=lambda: ended.append("cancel"))
    qtbot.addWidget(dlg)
    dlg.show()
    qtbot.waitUntil(dlg.isVisible, timeout=5000)

    def open_():
        return dlg.isVisible() and not dlg._finished and not ended
    x = dlg._rows["x"].findChild(QtWidgets.QLineEdit)
    x.selectAll()
    qtbot.keyClicks(x, "7")
    qtbot.keyClick(x, K.Key_Return)
    assert open_() and seen and seen[-1]["x"] == 7.0
    name = dlg._rows["name"]
    name.selectAll()
    qtbot.keyClicks(name, "b")
    qtbot.keyClick(name, K.Key_Return)
    assert open_() and seen[-1]["name"] == "b"
    cell = _grid_field(dlg, "m", 0, 1)
    cell.selectAll()
    qtbot.keyClicks(cell, "5")
    qtbot.keyClick(cell, K.Key_Enter)
    assert open_() and np.array_equal(seen[-1]["m"], [[1.0, 5.0]])
    word = _grid_field(dlg, "names", 0, 0)
    word.selectAll()
    qtbot.keyClicks(word, "r")
    qtbot.keyClick(word, K.Key_Return)
    assert open_() and seen[-1]["names"][0] == "r"
    for target in (x, dlg._rows["flag"], dlg):
        qtbot.keyClick(target, K.Key_Escape)
        qtbot.keyClick(target, K.Key_Return)
        assert open_(), target
    # a modal dialog: Return in a plain field is still OK
    modal = ParamsDialog("modal keys", [["x", 3.0]], modal=True)
    qtbot.addWidget(modal)
    modal.show()
    qtbot.keyClick(modal._rows["x"], K.Key_Return)
    assert modal._finished and modal.result() == QtWidgets.QDialog.DialogCode.Accepted


def test_params_dialog_scrolls_when_taller_than_the_screen(qtbot):
    """A dialog taller than most of the screen (a big contrasts matrix) scrolls; a small one
    does not. (An array taller than the maxArrayHeightForParamsDialog preference -- 50 rows by
    default -- is shown as the text 'Array too large to display', as mrParamsParse.m does, so
    the preference is raised for the big one.)"""
    import numpy as np
    from PySide6 import QtWidgets
    from mrpytools.core.prefs import get_pref, set_pref
    old = get_pref("maxArrayHeightForParamsDialog")
    set_pref("maxArrayHeightForParamsDialog", 200)
    try:
        big = _glmv2_dialog(qtbot, [["contrasts", np.zeros((150, 4))]], title="big")
        assert big.findChild(QtWidgets.QScrollArea) is not None
    finally:
        set_pref("maxArrayHeightForParamsDialog", old)
    small = _glmv2_dialog(qtbot, [["contrasts", np.zeros((2, 4))]], title="small")
    assert small.findChild(QtWidgets.QScrollArea) is None


def _close_dialog_soon(title, how):
    """Close (or cancel, or OK) the visible parameter dialog titled ``title`` once it is up."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.gui.paramsdialog import ParamsDialog

    def act():
        for w in QtWidgets.QApplication.topLevelWidgets():
            if isinstance(w, ParamsDialog) and w.isVisible() and w.windowTitle() == title:
                getattr(w, how)()
                return
        QtCore.QTimer.singleShot(20, act)
    QtCore.QTimer.singleShot(0, act)


def test_qtui_modal_dialog_close_button_is_not_cancel(qtbot):
    """Through QtUI: a modal dialog closed with its window's close button answers None and notes
    'window' (GLM_v2's dialogs then abandon the analysis: analysis/glmv2/dialogs.py CLOSED);
    Cancel notes 'cancel' (they go back one step); OK gives the values."""
    from mrpytools.analysis.glmv2 import dialogs as D
    from mrpytools.core import paramsinfo as P
    from mrpytools.core.ui import use_ui
    ui = QtUI(None)
    info = [["x", 2.0], ["names", ["a", "b"], "type=stringarray"]]
    with use_ui(ui):
        _close_dialog_soon("closed", "close")
        assert ui.params_dialog("closed", info) is None and P.last_dialog_end() == "window"
        _close_dialog_soon("cancelled", "reject")
        assert ui.params_dialog("cancelled", info) is None and P.last_dialog_end() == "cancel"
        _close_dialog_soon("ok", "accept")
        assert ui.params_dialog("ok", info)["names"] == ["a", "b"]
        _close_dialog_soon("ask", "close")
        assert D._ask(info, "ask", False) is D.CLOSED
        _close_dialog_soon("ask", "reject")
        assert D._ask(info, "ask", False) is None
        _close_dialog_soon("ask", "accept")
        assert D._ask(info, "ask", False).names == ["a", "b"]


@pytest.mark.session
def test_glm_analysis_dialogs_in_qt(qtbot, er_session_dir):
    """GLM_v2's whole dialog sequence on the 7T session with the real dialogs (OK pressed on
    each; the statistics menu asks for the advanced one): the titles in MATLAB's order, the
    design dialog's rows (EV names as text fields, a row of numbers per condition with '+' /
    '−'), the statistics menu's contrasts grid and non-editable EV names, TFCE disabled; and the
    params they give are those of the defaults."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.analysis.glmv2 import dialogs as D
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.core.ui import use_ui
    from mrpytools.core.view import new_view, view_get, view_set
    from mrpytools.gui.paramsdialog import ParamsDialog
    open_session(er_session_dir)
    try:
        v = new_view()
        view_set(v, "curGroup", view_get(v, "groupNum", "Concatenation"))
        seen, handled, problems = [], set(), []

        def check(ok, what):
            if not ok:
                problems.append(what)

        def robot():
            for w in QtWidgets.QApplication.topLevelWidgets():
                if isinstance(w, ParamsDialog) and w.isVisible() and id(w) not in handled:
                    handled.add(id(w))
                    title = w.windowTitle()
                    seen.append((title, w))          # (kept: no id is reused)
                    try:
                        if title.startswith("Statistics Menu"):
                            w._rows["showAdvancedStatisticMenu"].setChecked(True)
                            check(isinstance(_grid_field(w, "EVnames", 0, 0), QtWidgets.QLabel),
                                  "EVnames not labels")
                            check(w._rows["contrasts"].layout().rowCount() == 2,
                                  "contrasts not 2 rows")
                        if title == "Set design parameters":
                            check(isinstance(_grid_field(w, "EVnames", 0, 1), QtWidgets.QLineEdit),
                                  "EVnames not fields")
                            check(w._rows["location_eq__9"].layout().columnCount() == 2,
                                  "condition row not 2 wide")
                            check(any(b.text() == "+" for b in w._rows["location_eq__9"]
                                      .findChildren(QtWidgets.QToolButton)), "no '+' buttons")
                        if title == "Advanced Statistics Menu":
                            check(not w._rows["TFCE"].isEnabled(), "TFCE enabled")
                    except Exception as e:  # noqa: BLE001  (never leave a dialog open)
                        problems.append(f"{title}: {type(e).__name__}: {e}")
                    w.accept()
                    break
        timer = QtCore.QTimer()
        timer.timeout.connect(robot)
        timer.start(50)
        try:
            with use_ui(QtUI(None)):
                p = D.glm_analysis_gui(v)
        finally:
            timer.stop()
        assert [t for t, _ in seen] == ["GLM parameters", "Set model HRF parameters",
                                        "Set Scan Parameters", "Set design parameters",
                                        "Statistics Menu (Contrasts, parametricT-tests and "
                                        "F-tests)", "Advanced Statistics Menu"]
        want = D.glm_analysis_gui(v, default_params=True)
        assert p.EVnames == want.EVnames and p.numberEVs == want.numberEVs
        assert p.contrasts.tolist() == want.contrasts.tolist() and p.fweMethod is None
        assert p.showAdvancedStatisticMenu == 1.0 and not problems, problems
    finally:
        close_session()


# ------------------------------- GLM_v2's dialogs: review fixes of the shared dialog (2026-11-28)
def test_params_dialog_phase_popup_starts_on_the_stored_task_and_phase(qtbot):
    """getGlmScanParamsGUI's taskNum / phaseNum with stored task 2 and phase 2 (the stored task on
    top of taskNum's list, the stored phase on top of task 2's): the phase popup shows task 2's
    list with phase 2 selected and the dialog answers 2 (it selected phase 1). Switching tasks
    keeps each task's choice, put on top of its list, as MATLAB's buttonHandler does."""
    from mrpytools.core import paramsinfo as P
    from mrpytools.mlab import cell_row
    info = [["taskNum", cell_row([2.0, 1.0]), "The task you want to use"],
            ["phaseNum", cell_row([cell_row([1.0, 2.0, 3.0]), cell_row([2.0, 1.0])]),
             "The phase of the task you want to use", "contingent=taskNum"]]
    dlg = _glmv2_dialog(qtbot, info, title="Set Scan Parameters")
    task, phase = dlg._rows["taskNum"], dlg._rows["phaseNum"]

    def items(w):
        return [w.itemText(i) for i in range(w.count())]

    def choose(w, i):
        w.setCurrentIndex(i)
        w.activated.emit(i)
    assert items(task) == ["2", "1"] and task.currentText() == "2"
    assert items(phase) == ["2", "1"] and phase.currentText() == "2"
    assert P.mr_params_get(info, dlg.values()).phaseNum == 2.0
    choose(phase, 1)                                   # phase 1 of task 2
    choose(task, 1)                                    # task 1: its list, the first selected
    assert items(phase) == ["1", "2", "3"] and phase.currentText() == "1"
    choose(phase, 2)                                   # phase 3 of task 1
    choose(task, 0)                                    # back to task 2: phase 1 again, on top
    assert items(phase) == ["1", "2"] and phase.currentText() == "1"
    assert dlg.values()["phaseNum"] == "1"
    choose(task, 1)                                    # back to task 1: phase 3 again
    assert items(phase) == ["3", "1", "2"] and phase.currentText() == "3"
    p = P.mr_params_get(info, dlg.values())
    assert p.taskNum == 1.0 and p.phaseNum == 3.0


def test_params_dialog_editable_0_rows_stay_greyed(qtbot):
    """mrInit's group dialog (core/mrinit.py): its 'group=scanNum' rows are contingent on scanNum,
    and the 'editable=0' ones (name, totalFrames) stay greyed when scanNum enables its rows --
    also after a step of scanNum (GLM_v2's change of the dialog let the user edit them); a row
    with 'editable=0' contingent on a checkbox stays greyed when the box is ticked."""
    from PySide6 import QtWidgets
    info = [["scanNum", 1, "incdec=[-1 1]", "minmax=[1 3]", "The scanNumber", "editable=0"],
            ["name", ["a.nii", "b.nii", "c.nii"], "group=scanNum", "type=string", "editable=0",
             "Names of scans"],
            ["totalFrames", [10.0, 20.0, 30.0], "group=scanNum", "type=numeric",
             "Number of frames in scan", "editable=0"],
            ["description", ["", "", ""], "group=scanNum", "type=string", "Description of scans"],
            ["nFrames", [10.0, 20.0, 30.0], "group=scanNum", "type=numeric",
             "Number of frames to use in scan"]]
    dlg = _glmv2_dialog(qtbot, info, title="Choose group parameters")
    scan_field = dlg._rows["scanNum"].findChild(QtWidgets.QLineEdit)
    assert not dlg._rows["name"].isEnabled() and not dlg._rows["totalFrames"].isEnabled()
    assert dlg._rows["description"].isEnabled() and dlg._rows["nFrames"].isEnabled()
    assert not scan_field.isEnabled()
    up = [b for b in dlg._rows["scanNum"].findChildren(QtWidgets.QToolButton) if b.text() == "▲"]
    up[0].click()
    assert dlg.values()["scanNum"] == 2.0
    assert not dlg._rows["name"].isEnabled() and not dlg._rows["totalFrames"].isEnabled()
    assert dlg._rows["description"].isEnabled() and not scan_field.isEnabled()
    box = _glmv2_dialog(qtbot, [["flag", 0, "type=checkbox"],
                                ["shown", "x", "contingent=flag", "editable=0"],
                                ["typed", "y", "contingent=flag"]], title="contingent text")
    assert not box._rows["shown"].isEnabled() and not box._rows["typed"].isEnabled()
    box._rows["flag"].setChecked(True)
    assert not box._rows["shown"].isEnabled() and box._rows["typed"].isEnabled()


def test_params_dialog_steps_nothing_in_an_empty_number_field(qtbot):
    """The design dialog's stimDuration starts empty, its row visible for every canonical HRF:
    its '+' and '−' do nothing there (the dialog raised TypeError: MATLAB's [] + incdec is []);
    with a number they step it."""
    from PySide6 import QtWidgets
    dlg = _glmv2_dialog(qtbot, [["stimDuration", None, "type=numeric", "incdec=[-1.5 1.5]",
                                 "minmax=[.05 inf]", "incdecType=plusMinus"]],
                        title="Set design parameters")
    buttons = {b.text(): b for b in dlg._rows["stimDuration"].findChildren(QtWidgets.QToolButton)}
    field = dlg._rows["stimDuration"].findChild(QtWidgets.QLineEdit)
    buttons["+"].click()
    buttons["−"].click()
    assert field.text() == "" and dlg.values()["stimDuration"] is None
    field.setText("3")
    field.editingFinished.emit()
    buttons["+"].click()
    assert dlg.values()["stimDuration"] == 4.5 and field.text() == "4.5"


def test_params_dialog_array_too_large_to_display_is_text(qtbot):
    """An array wider than maxArrayWidthForParamsDialog (25: a contrasts matrix of 26 EVs) is the
    greyed text 'Array too large to display' with MATLAB's message as its tooltip, no buttons,
    and the dialog answers with the array (it drew an editable grid whose edits mrParamsGet
    then ignored); an array within the limits is still a grid."""
    from PySide6 import QtWidgets
    wide = np.eye(2, 26)
    dlg = _glmv2_dialog(qtbot, [["contrasts", wide, "incdec=[-1 1]", "incdecType=plusMinus"],
                                ["small", np.eye(2, 3)]], title="too large")
    w = dlg._rows["contrasts"]
    assert isinstance(w, QtWidgets.QLineEdit) and w.text() == "Array too large to display"
    assert not w.isEnabled() and "maximum displayable width is set to 25" in w.toolTip()
    assert not w.findChildren(QtWidgets.QToolButton)
    assert np.array_equal(dlg.values()["contrasts"], wide)
    assert dlg._rows["small"].layout().columnCount() == 3


def _list_dialog_soon(how, rows=()):
    """Act on QtUI's selectInList dialog once it is up: 'close' (the window's close button),
    'reject' (Cancel) or 'accept' (OK with the 0-based ``rows`` chosen)."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.gui.dialogs import _ListDialog

    def act():
        for w in QtWidgets.QApplication.topLevelWidgets():
            if isinstance(w, _ListDialog) and w.isVisible():
                if how == "accept":
                    lst = w.findChild(QtWidgets.QListWidget)
                    lst.clearSelection()
                    for r in rows:
                        lst.item(r).setSelected(True)
                getattr(w, how)()
                return
        QtCore.QTimer.singleShot(20, act)
    QtCore.QTimer.singleShot(0, act)


def test_qtui_select_from_list_close_button_is_not_cancel(qtbot):
    """selectInList through QtUI notes how it ended: the window's close button 'window' --
    glmAnalysisGUI then abandons the analysis, as for buttondlg's 0 x 1 (it went back like
    Cancel) --, Cancel 'cancel' (back one step), OK 'ok' with the rows chosen (None for none)."""
    from mrpytools.core import paramsinfo as P
    from mrpytools.core.ui import use_ui
    ui = QtUI(None)
    items = ["1:a (a.nii)", "2:b (b.nii)", "3:c (c.nii)", "All"]
    with use_ui(ui):
        for how, end, rows, want in (("close", "window", (), None), ("reject", "cancel", (), None),
                                     ("accept", "ok", (0, 2), [1, 3]), ("accept", "ok", (), None)):
            P.reset_dialog_end()
            _list_dialog_soon(how, rows)
            assert ui.select_from_list("Select scans to analyse", items, [2]) == want, how
            assert P.last_dialog_end() == end, how


# ------------------------------------- filled polygons and rotated text in graph windows (GLM_v2)
@pytest.fixture
def bare_ui(qtbot, monkeypatch):
    """A QtUI without a main window (graph windows need no session), installed as mlr.ui; its
    error dialogs are recorded -- a test that leaves any fails -- and its windows closed."""
    from mrpytools.core.ui import use_ui
    dialogs = []
    monkeypatch.setattr(QtUI, "_exec_error_dialog",
                        lambda self, box: dialogs.append((box.windowTitle(), box.text(),
                                                          box.detailedText())))
    ui = QtUI(None)
    with use_ui(ui):
        try:
            yield ui
        finally:
            for w in ui.figure_windows():
                w.close()
    if dialogs:
        pytest.fail("error dialog(s) shown during the test:\n\n"
                    + "\n\n".join(f"[{t}] {x}\n{d}" for t, x, d in dialogs), pytrace=False)


def _shown_rgb(w, plot, x, y):
    """The colour (r, g, b) the graph window ``w`` shows at the data point (x, y) of ``plot``."""
    from PySide6 import QtCore
    view = w.layout_widget
    img = view.grab().toImage()
    at = view.viewport().mapTo(view, view.mapFromScene(
        plot.getViewBox().mapViewToScene(QtCore.QPointF(x, y))))
    r = img.devicePixelRatio()
    c = img.pixelColor(int(round(at.x() * r)), int(round(at.y() * r)))
    return c.red(), c.green(), c.blue()


def _near(rgb, want, tol=4):
    return all(abs(a - b) <= tol for a, b in zip(rgb, want))


def test_graph_window_fill_traces(bare_ui, qtbot):
    """Trace(style='fill') -- MATLAB's fill / patch -- drawn as a FillItem: the NaN-separated
    polygons in one path, each closed (given with or without the first vertex repeated), filled
    with the non-zero winding rule after turning them the same way: two overlapping polygons
    fill their union once (not a hole, as the even-odd rule leaves, nor a darker overlap); the
    face at the trace's alpha, the edge (edgecolor, width pixels) opaque or none; in the
    traces' order under a later (dashed: linestyle '--') line; a filled box as the legend entry;
    a translucent line; a fill as a cursor replaced in place."""
    import pyqtgraph as pg
    from PySide6 import QtCore
    from mrpytools.gui.graphwindow import FillItem, FillSample
    from mrpytools.plot.figure import FigureSpec, Panel, Trace, with_cursors
    nan = np.nan
    boxes = Trace(np.array([1, 3, 3, 1, 1, nan, 5, 7, 7, 5, nan, 6, 6, 8, 8], float),     # 3rd:
                  np.array([1, 1, 3, 3, 1, nan, 1, 1, 3, 3, nan, 2, 4, 4, 2], float),     # (CW)
                  "fill", (1, 0, 0), alpha=0.5, label="A")
    tri = Trace(np.array([1.0, 4.0, 2.5]), np.array([6.0, 6.0, 9.0]), "fill", (0, 0, 1),
                width=3.0, edgecolor=(0, 0, 0), label="B")
    line = Trace(np.array([0.0, 10.0]), np.array([5.0, 5.0]), "line", (0, 0, 0), label="C",
                 linestyle="--")
    faint = Trace(np.array([0.0, 10.0]), np.array([0.5, 0.5]), "line", (0, 1, 0), alpha=0.5)
    panel = Panel(0, 0, xlim=(0.0, 10.0), ylim=(0.0, 10.0), traces=[boxes, tri, line, faint],
                  legend=True)
    h = bare_ui.show_figure(FigureSpec("fills", 1, 1, [panel]), name="fillTest")
    w = h.window
    qtbot.waitUntil(w.isVisible, timeout=5000)
    qtbot.wait(200)                                       # (the layout settles)
    plot = w.plots[0]
    fills = [it for it in plot.items if isinstance(it, FillItem)]
    assert len(fills) == 2
    polys = fills[0].path().toSubpathPolygons()
    assert len(polys) == 3 and all(p.isClosed() for p in polys)
    assert fills[0].path().fillRule() == QtCore.Qt.FillRule.WindingFill
    assert fills[0].brush.color().getRgb() == (255, 0, 0, 128) and fills[0].pen is None
    assert fills[1].brush.color().getRgb() == (0, 0, 255, 255)
    assert fills[1].pen.color().getRgb() == (0, 0, 0, 255) and fills[1].pen.widthF() == 3.0
    assert fills[1].pen.isCosmetic()
    assert fills[0].dataBounds(0) == (1.0, 8.0) and fills[0].dataBounds(1) == (1.0, 4.0)
    lines = [it for it in plot.items if isinstance(it, pg.PlotDataItem)]
    assert plot.items.index(fills[0]) < plot.items.index(fills[1]) < plot.items.index(lines[0])
    assert lines[1].opts["pen"].color().getRgb() == (0, 255, 0, 128)
    assert lines[0].opts["pen"].style() == QtCore.Qt.PenStyle.DashLine          # '--'
    assert lines[1].opts["pen"].style() == QtCore.Qt.PenStyle.SolidLine
    entries = [(type(s).__name__, label.text) for s, label in plot.legend.items]
    assert entries == [("FillSample", "A"), ("FillSample", "B"), ("ItemSample", "C")]
    assert plot.legend.items[0][0].item is fills[0]
    assert isinstance(plot.legend.items[1][0], FillSample)
    # what the window shows: red at alpha .5 over white, the overlap filled once, the gaps white
    half = (255, 128, 128)
    assert _near(_shown_rgb(w, plot, 2.0, 2.0), half)                # the first box
    assert _near(_shown_rgb(w, plot, 6.5, 2.5), half)                # boxes 2 and 3 overlap
    assert _near(_shown_rgb(w, plot, 7.5, 3.5), half)                # only the (clockwise) 3rd
    assert _near(_shown_rgb(w, plot, 4.0, 2.0), (255, 255, 255))     # between the boxes
    assert _near(_shown_rgb(w, plot, 2.5, 7.0), (0, 0, 255))         # the opaque triangle
    # a fill as a cursor: replaced in place, the panel not redrawn
    cursor = Trace(np.array([8.0, 9.0, 9.0, 8.0]), np.array([6.0, 6.0, 7.0, 7.0]), "fill",
                   (0, 1, 0))
    base = with_cursors(panel, [])
    h.update(FigureSpec("fills", 1, 1, [base]))
    kept = w.plots[0]
    h.update(FigureSpec("fills", 1, 1, [with_cursors(base, [cursor])]))
    (first,) = w._cursor_items[0]
    assert w.plots[0] is kept and isinstance(first, FillItem) and first in kept.items
    h.update(FigureSpec("fills", 1, 1, [with_cursors(base, [cursor])]))
    assert w.plots[0] is kept and first not in kept.items and len(w._cursor_items[0]) == 1
    h.close()


def test_graph_window_rotated_text_is_not_clipped(bare_ui, qtbot):
    """Show Design's design-matrix figure as dialogs.py builds it (design_matrix_panel,
    design_matrix_legend, design_matrix_figure; getGlmEVParamsGUI.m:398-441). Its column labels
    are Text(rotation=45, halign='right', valign='top'): a TextItem turned 45 degrees
    counter-clockwise about (x, y), its top right corner there -- it hangs down to the left,
    below the axes, where MATLAB draws it (text has Clipping 'off'); the ViewBox clips its
    children, so the text is the PlotItem's child (still one of its items) and follows (x, y)
    when the window is resized. The ticks' own labels are blank (MATLAB's XTickLabel ''), the
    axes take the top seven rows of eight -- the eighth is left for the labels -- and the run
    transitions' legend, a dashed red line, sits in that eighth row in a panel of its own."""
    import pyqtgraph as pg
    from PySide6 import QtCore, QtWidgets
    from mrpytools.analysis.glmv2.dialogs import (design_matrix_figure, design_matrix_legend,
                                                  design_matrix_panel)
    panel = design_matrix_panel(np.arange(12.0).reshape(3, 4), ["EV1", "EV2", "EV3", "EV4"], 1,
                                np.array([[1.0, 2.0], [3.0, 3.0]]), 1.0, 0, colorbar=True,
                                tag="matrix1")
    spec = design_matrix_figure([panel, design_matrix_legend(0)], 1)
    assert (spec.nrows, spec.ncols, panel.rowspan) == (8, 1, 7)
    h = bare_ui.show_figure(spec, name="rotatedTextTest")
    w = h.window
    qtbot.waitUntil(w.isVisible, timeout=5000)
    qtbot.wait(200)
    plot = w.plots[0]
    vb = plot.getViewBox()
    texts = [it for it in plot.items if isinstance(it, pg.TextItem)]
    assert len(texts) == 4 and all(t.angle == 45.0 for t in texts)
    assert texts[0].toPlainText() == "EV1 - Component 1"
    flag = QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemClipsChildrenToShape
    assert all(t.parentItem() is plot for t in texts) and not plot.flags() & flag
    assert vb.flags() & flag                              # (why: the ViewBox clips)

    def where(t):
        p = vb.mapSceneToView(t.scenePos())
        return p.x(), p.y()
    for k, t in enumerate(texts, start=1):
        assert abs(where(t)[0] - k) < 1e-3 and abs(where(t)[1] - 3.5) < 1e-3
    a, r = texts[0].scenePos(), texts[0].sceneBoundingRect()
    assert r.top() >= a.y() - 2 and r.bottom() > a.y() + 10       # hangs down from (x, y)
    assert a.x() - r.left() > 3 * (r.right() - a.x())             # to the left
    assert r.bottom() > vb.sceneBoundingRect().bottom() + 5       # below the axes
    # the ticks at the columns, their own labels blank (MATLAB's set(...,'XTickLabel',''))
    ticks = plot.getAxis("bottom")._tickLevels[0]
    assert [v for v, _ in ticks] == [1, 2, 3, 4] and [s for _, s in ticks] == [""] * 4
    # the axes in the top seven rows of eight; the legend panel in the eighth, below them
    whole = w.layout_widget.ci.sceneBoundingRect()
    assert whole.bottom() - plot.sceneBoundingRect().bottom() > 0.05 * whole.height()
    legend_plot = w.plots[1]
    assert legend_plot.sceneBoundingRect().top() >= plot.sceneBoundingRect().bottom() - 2
    entries = legend_plot.legend.items
    assert [label.text for _, label in entries] == ["Run transitions"]
    assert entries[0][0].item.opts["pen"].style() == QtCore.Qt.PenStyle.DashLine   # '--r'
    w.resize(w.width() - 150, w.height() - 100)
    qtbot.wait(300)
    for k, t in enumerate(texts, start=1):
        assert abs(where(t)[0] - k) < 1e-3 and abs(where(t)[1] - 3.5) < 1e-3
    h.close()


def test_graph_window_draws_plotstims_filled(bare_ui, qtbot):
    """plotStims' patches in a window (analysis/glmv2/plotstims.py stims_panel): one opaque,
    edgeless FillItem per stimulus drawn, in its colour; the legend has a filled box per
    stimulus, then 'Run Transitions'; inside a box its colour, between boxes white."""
    from mrpytools.analysis.glmv2.plotstims import plot_stims, stims_panel
    from mrpytools.gui.graphwindow import FillItem, FillSample
    from mrpytools.plot.figure import FigureSpec
    m = np.zeros((20, 3))
    m[2:6, 0] = 1
    m[10:14, 1] = 1
    colors = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])
    sp = plot_stims(m, None, 1.0, colors, (0.0, 1.0), np.array([[1, 10], [11, 20]]))
    panel = stims_panel(sp, legend=["A", "B", "C"])
    h = bare_ui.show_figure(FigureSpec("plotExperimentalDesign", 1, 1, [panel]), name="stimsTest")
    w = h.window
    qtbot.waitUntil(w.isVisible, timeout=5000)
    qtbot.wait(200)
    plot = w.plots[0]
    fills = [it for it in plot.items if isinstance(it, FillItem)]
    assert [f.brush.color().getRgb() for f in fills] == [(255, 0, 0, 255), (0, 0, 255, 255)]
    assert all(f.pen is None for f in fills)
    entries = [(isinstance(s, FillSample), label.text) for s, label in plot.legend.items]
    assert entries == [(True, "A"), (True, "B"), (False, "Run Transitions")]
    assert _near(_shown_rgb(w, plot, 4.0, 0.5), (255, 0, 0))          # frames 3-6: 2 .. 6 s
    assert _near(_shown_rgb(w, plot, 12.0, 0.5), (0, 0, 255))
    assert _near(_shown_rgb(w, plot, 8.0, 0.5), (255, 255, 255))
    h.close()


# ---------------------------------------------- GLM_v2's GLM analysis: Analysis > GLM analysis (v2)
@pytest.fixture
def glm_win(qtbot, tmp_path, monkeypatch):
    """A window on a synthetic session in tmp_path (GLM_v2's analysis saves its file there): two
    scans of 4 x 5 x 3 voxels, 40 frames after a junk frame, linked to a stimvol stimfile with
    two conditions (A, B). A writable window: a read-only one refuses the analysis."""
    from _session_factory import make_session
    from mrpytools.core.mlr import mlr
    from mrpytools.core.view import view_set
    from mrpytools.gui.mainwindow import MainWindow
    from mrpytools.io import matfile
    dialogs = []
    monkeypatch.setattr(QtUI, "_exec_error_dialog",
                        lambda self, box: dialogs.append((box.windowTitle(), box.text(),
                                                          box.detailedText())))
    rng = np.random.default_rng(3)
    v = make_session(str(tmp_path), [(1000 + rng.normal(0, 2, (4, 5, 3, 41))).astype(np.float32)
                                     for _ in range(2)], junk=1, monkeypatch=monkeypatch)
    stimvol = np.empty((1, 2), dtype=object)
    stimvol[0, 0] = np.array([[3.0, 13.0, 23.0, 33.0]])
    stimvol[0, 1] = np.array([[8.0, 18.0, 28.0, 38.0]])
    names = np.empty((1, 2), dtype=object)
    names[0, 0], names[0, 1] = "A", "B"
    (tmp_path / "Etc").mkdir(exist_ok=True)
    matfile.savemat(str(tmp_path / "Etc" / "stim.mat"), {"stimvol": stimvol, "stimNames": names})
    for s in (1, 2):
        view_set(v, "curScan", s)
        view_set(v, "stimfilename", "stim.mat")
    w = MainWindow(read_only=False)                 # (the analysis saves into tmp_path)
    qtbot.addWidget(w)
    w.show()
    w.open_view()
    yield w, tmp_path
    w.v = None
    mlr.reset()
    if dialogs:
        pytest.fail("error dialog(s) shown during the test:\n\n"
                    + "\n\n".join(f"[{t}] {x}\n{d}" for t, x, d in dialogs), pytrace=False)


def test_fill_items_leave_no_seam_between_them(qtbot):
    """gui/graphwindow.py FillItem fills an opaque face antialiased, then once more aliased:
    where two items share an edge -- plotStims' diagonal stripes and its abutting boxes of
    different stimuli, one item per stimulus -- no background shows between them (antialiasing
    alone composited each edge pixel with its coverage: up to a quarter of the white showed
    through as a light seam, which MATLAB does not draw). The faces are pure red and pure blue,
    so a pixel's green is background showing through: none in the pixels inside the square the
    two triangles tile, nor in the rectangle the two boxes tile (a scale and offset that put no
    pixel centre on an edge). A translucent face is filled once (its inside at half the colour,
    not three quarters); the legend box (FillSample) is drawn as the face."""
    import pyqtgraph as pg
    from PySide6 import QtGui
    from mrpytools.gui.graphwindow import FillItem, FillSample
    old = pg.getConfigOption("antialias")
    pg.setConfigOptions(antialias=True)              # (as every graph window sets it)
    try:
        def item(xs, ys, rgba):
            return FillItem([(np.array(xs, float), np.array(ys, float))], pg.mkBrush(rgba))
        red, blue = (255, 0, 0), (0, 0, 255)
        items = [item([0, 10, 0], [0, 0, 10], red), item([10, 10, 0], [0, 10, 10], blue),
                 item([0, 4.4, 4.4, 0], [12, 12, 20, 20], red),
                 item([4.4, 10, 10, 4.4], [12, 12, 20, 20], blue),
                 item([0, 10, 10, 0], [22, 22, 26, 26], (255, 0, 0, 128))]
        img = QtGui.QImage(64, 150, QtGui.QImage.Format.Format_RGB32)
        img.fill(QtGui.QColor(255, 255, 255))
        scale, ox, oy = 5.37, 3.21, 2.87                 # pixel = scale * data + offset
        p = QtGui.QPainter(img)
        p.setTransform(QtGui.QTransform(scale, 0, 0, scale, ox, oy))
        for it in items:
            it.paint(p)
        p.end()

        def pixels_inside(y_lo, y_hi):
            """(col, row) of the pixels whose square lies inside data [0, 10] x [y_lo, y_hi]."""
            cols = range(int(np.ceil(ox)), int(np.floor(ox + 10 * scale)))
            rows = range(int(np.ceil(oy + y_lo * scale)), int(np.floor(oy + y_hi * scale)))
            return [(c, r) for r in rows for c in cols]
        for (y_lo, y_hi), what in (((0, 10), "stripes"), ((12, 20), "boxes")):
            inside = pixels_inside(y_lo, y_hi)
            seam = [(c, r, img.pixelColor(c, r).green()) for c, r in inside
                    if img.pixelColor(c, r).green() > 0]
            assert len(inside) > 1000 and not seam, f"background between the {what}: {seam[:5]}"
            # (the edges did cross pixels: some are a blend of both faces)
            assert any(0 < img.pixelColor(c, r).red() < 255 for c, r in inside), what
        half = img.pixelColor(int(ox + 5 * scale), int(oy + 24 * scale))
        assert half.red() == 255 and abs(half.green() - 128) <= 2, half.getRgb()
        sample = FillSample(items[0])
        box = QtGui.QImage(20, 20, QtGui.QImage.Format.Format_RGB32)
        box.fill(QtGui.QColor(255, 255, 255))
        p = QtGui.QPainter(box)
        sample.paint(p)
        p.end()
        assert box.pixelColor(10, 10).getRgb()[:3] == red
        assert box.pixelColor(10, 2).getRgb()[:3] == (255, 255, 255)
    finally:
        pg.setConfigOptions(antialias=old)


# --------------------------- ROI > Convert and ROI > Show > Set Group (roi/convert.py, groups.py)
def _answer_dialogs_soon(win, steps, tries=300):
    """Answer the modal parameter dialogs titled as ``steps`` says, in turn: ``steps`` is a list
    of (title, fn); each fn(dialog) is called once that dialog is up (and must close it, or open
    another dialog whose step comes next: the polls go on in its event loop). ``win``: the main
    window whose dialogs they are, or None for top-level dialogs (QtUI without a window). Gives
    up after ``tries`` polls (30 ms apart) and then, for a while, cancels any parameter dialog
    still open, so that the test fails instead of hanging; returns the steps not answered (a
    list emptied as they are)."""
    from PySide6 import QtCore, QtWidgets
    from shiboken6 import isValid
    from mrpytools.gui.paramsdialog import ParamsDialog
    pending = list(steps)
    left = [tries]

    def dialogs_titled(title):
        if win is not None:
            if not isValid(win):
                return []
            found = win.findChildren(ParamsDialog)
        else:
            found = QtWidgets.QApplication.topLevelWidgets()
        return [w for w in found if isinstance(w, ParamsDialog) and w.isVisible()
                and (title is None or w.windowTitle() == title)]

    def poll():
        if not pending or left[0] <= -100 or (win is not None and not isValid(win)):
            return
        left[0] -= 1
        QtCore.QTimer.singleShot(30, poll)       # (first: fn may open a dialog of its own)
        if left[0] < 0:                          # (given up)
            for dlg in dialogs_titled(None):
                dlg.reject()
            return
        title, fn = pending[0]
        dialogs = dialogs_titled(title)
        if dialogs:
            pending.pop(0)
            try:
                fn(dialogs[0])
            except BaseException:
                # (an answer that fails -- an assertion about the dialog -- must not leave it
                #  open: the modal exec() would wait for ever. Every parameter dialog still open
                #  is cancelled, the steps left are dropped, and the error goes on to Qt, which
                #  pytest-qt reports as the test's failure)
                pending.clear()
                for dlg in dialogs_titled(None):
                    dlg.reject()
                raise
    QtCore.QTimer.singleShot(0, poll)
    return pending


@pytest.mark.session
def test_roi_menu_convert_cortical_depth(win, qtbot):
    """ROI > Convert: Convert coordinates and Convert cortical depth, enabled -- the latter only
    on a flat or surface (mlrGuiSet 'baseType': off on the tseries volume), set when the submenu
    opens. Convert cortical depth: the dialog 'ROI cortical depth conversion' (reference depth
    0.5, the restored base's) -- a real Return in its referenceDepth field, a row without a
    callback of its own, is OK --, then the ROI list; OK with lV1 ticked projects lV1 through
    every depth (1379 -> 3801 voxels); ROI > Undo puts it back."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.core.view import view_get, view_set
    from mrpytools.roi import convert as RCV
    cv = _submenu(_top_menu(win, "ROI"), "Convert")
    acts = {a.text(): a for a in cv.actions()}
    assert list(acts) == ["Convert coordinates", "Convert cortical depth"]
    cv.aboutToShow.emit()
    assert acts["Convert coordinates"].isEnabled() and acts["Convert cortical depth"].isEnabled()
    view_set(win.v, "curBase", 5)
    cv.aboutToShow.emit()
    assert acts["Convert coordinates"].isEnabled()
    assert not acts["Convert cortical depth"].isEnabled()
    view_set(win.v, "curBase", 1)                        # the left surface
    cv.aboutToShow.emit()
    assert acts["Convert cortical depth"].isEnabled()
    view_set(win.v, "curBase", 3)
    seen = {}

    def first(dlg):
        seen["values"] = dlg.values()
        edit = dlg._rows["referenceDepth"].findChild(QtWidgets.QLineEdit)
        qtbot.keyClick(edit, QtCore.Qt.Key.Key_Return)
        seen["accepted by Return"] = dlg._finished
        if not dlg._finished:
            dlg.accept()

    def rois(dlg):
        seen["rows"] = sorted(dlg._rows)
        dlg._rows["lV1"].setChecked(True)
        dlg.accept()
    pending = _answer_dialogs_soon(win, [(RCV.DEPTH_TITLE, first), (RCV.DEPTH_ROIS_TITLE, rois)])
    acts["Convert cortical depth"].trigger()
    assert not pending
    assert seen["accepted by Return"]
    assert seen["values"]["conversionType"] == "Project through depth"
    assert (seen["values"]["referenceDepth"], seen["values"]["depthStep"]) == (0.5, 0.1)
    assert seen["rows"] == ["all", "lV1"]
    assert view_get(win.v, "roiCoords", 1).shape[1] == 3801
    win._undo_action.trigger()
    assert view_get(win.v, "roiCoords", 1).shape[1] == 1379


@pytest.mark.session
def test_roi_menu_convert_coordinates(win, qtbot, monkeypatch, session_dir):
    """ROI > Convert > Convert coordinates: 'Select ROIs to convert' -- destinationSpace lists
    the five bases and 'current scan', lV1's space reads 'Current Base (<the left flat's name>)'
    as greyed text --; OK with 'current scan' and lV1 ticked: a copy, named in newROI's dialog
    (answered lV1_scan), in the scan's voxels."""
    from mrpytools.core.roi_coords import get_roi_coordinates
    from mrpytools.core.view import view_get
    from mrpytools.roi import convert as RCV
    flat = _example_anatomy_name(session_dir, "*_left_WM_Flat_77_44_114_Rad45.hdr")
    monkeypatch.setattr(QtUI, "ask_params",
                        lambda self, t, i, d=None: {"roiName": "lV1_scan", "replace": 0})
    seen = {}

    def answer(dlg):
        combo = dlg._rows["destinationSpace"]
        seen["spaces"] = [combo.itemText(i) for i in range(combo.count())]
        seen["space"] = (dlg._rows["lV1_space"].text(), dlg._rows["lV1_space"].isEnabled())
        _choose(dlg, "destinationSpace", "current scan")
        dlg._rows["lV1"].setChecked(True)
        dlg.accept()
    pending = _answer_dialogs_soon(win, [(RCV.COORDINATES_TITLE, answer)])
    act = next(a for a in _submenu(_top_menu(win, "ROI"), "Convert").actions()
               if a.text() == "Convert coordinates")
    act.trigger()
    assert not pending
    assert seen["spaces"] == view_get(win.v, "baseNames") + ["current scan"]
    assert seen["space"] == (f"Current Base ({flat})", False)
    assert view_get(win.v, "roiNames") == ["lV1", "lV1_scan"]
    want, _ = get_roi_coordinates(win.v, 1, None)
    np.testing.assert_array_equal(view_get(win.v, "roiCoords", 2)[:3], want)
    np.testing.assert_array_equal(view_get(win.v, "roi", 2).xform, view_get(win.v, "scanXform"))
    assert view_get(win.v, "currentROI") == 1


@pytest.mark.session
def test_roi_menu_set_group(win, qtbot):
    """ROI > Show > Set Group: 'Choose ROIs in group' -- lV1's checkbox ticked (the restored
    group), the buttons 'all' and 'none', the fields 'begins' and 'contains'. 'none' unticks lV1
    and 'all' ticks it (the buttons' callbacks set the dialog: mlrParamsSet, QtUI.params_set);
    'x' typed into 'contains' and Return unticks it, 'lV' into 'begins' and Return ticks it
    again -- and the dialog stays open, as MATLAB's (a plain text field gives Return to the
    default button, OK: gui/paramsdialog.py _LiveLineEdit); OK: the group is lV1, shown as
    'group perimeter' (it was 'all perimeter'), checked in the Show menu. Cancel changes
    nothing."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.core.view import view_get, view_set
    from mrpytools.roi import groups as RGR
    sh = _submenu(_top_menu(win, "ROI"), "Show")
    item = next(a for a in sh.actions() if a.text() == "Set Group")
    texts = [a.text() for a in sh.actions() if not a.isSeparator()]
    assert texts.index("Set Group") == texts.index("Group") - 1 and item.isEnabled()
    assert view_get(win.v, "showROIs") == "all perimeter"
    seen = {}

    def answer(dlg):
        box = dlg._rows["lV1"]
        seen["start"] = box.isChecked()
        buttons = {b.text(): b for b in dlg.findChildren(QtWidgets.QPushButton)}
        buttons["none"].click()
        seen["none"] = box.isChecked()
        buttons["all"].click()
        seen["all"] = box.isChecked()
        for name, text in (("contains", "x"), ("begins", "lV")):
            edit = dlg._rows[name]
            qtbot.keyClicks(edit, text)
            seen[name, "typed"] = box.isChecked()        # (typing alone runs nothing)
            qtbot.keyClick(edit, QtCore.Qt.Key.Key_Return)
            seen[name] = box.isChecked()
            seen[name, "open"] = dlg.isVisible() and not dlg._finished
        if not dlg._finished:
            dlg.accept()
    pending = _answer_dialogs_soon(win, [(RGR.TITLE, answer)])
    item.trigger()
    assert not pending
    assert seen == {"start": True, "none": False, "all": True,
                    ("contains", "typed"): True, "contains": False, ("contains", "open"): True,
                    ("begins", "typed"): False, "begins": True, ("begins", "open"): True}
    assert view_get(win.v, "roiGroupNames") == ["lV1"]
    assert view_get(win.v, "showROIs") == "group perimeter"
    win.sync()
    assert win._roi_show_actions["group perimeter"].isChecked()
    view_set(win.v, "showROIs", "all")
    pending = _answer_dialogs_soon(win, [(RGR.TITLE, lambda dlg: dlg.reject())])
    item.trigger()
    assert not pending and view_get(win.v, "showROIs") == "all"


def test_params_set_reaches_the_dialog_whose_callback_runs(bare_ui, qtbot):
    """mrParamsSet from a callback (QtUI.params_set) sets the dialog whose callback runs --
    the innermost, when a callback of one dialog opens another (gui/paramsdialog.py
    active_dialog): A's push button opens B; B's push button, and B's text field (its callback
    run by a real Return, which leaves B open), set B's 'x', not A's; once B is closed, A's
    callback, still running, sets A's 'x'. Outside the callbacks no dialog is active, and
    mrParamsSet sets nothing."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.core.mlr import mlr
    from mrpytools.gui.paramsdialog import active_dialog
    log, seen, dialogs = [], {}, {}

    def buttons(dlg):
        return {b.text(): b for b in dlg.findChildren(QtWidgets.QPushButton)}

    def b_button(params):
        log.append(("B button", active_dialog().windowTitle()))
        mlr.ui.params_set({"x": "B button"})

    def b_field(params):
        log.append(("B field", active_dialog().windowTitle(), params["typed"]))
        mlr.ui.params_set({"x": "B field " + params["typed"]})

    def a_button(params):
        answer = mlr.ui.params_dialog("B", [
            ["x", "b0", "type=string"],
            ["typed", "", "type=string", "callback", b_field, "passParams=1"],
            ["set", 0, "type=pushbutton", "buttonString=set B", "callback", b_button,
             "passParams=1"]])
        log.append(("B answered", None if answer is None else answer["x"],
                    active_dialog().windowTitle()))
        mlr.ui.params_set({"x": "A after B"})
        return 0

    def open_b(dlg):
        dialogs["A"] = dlg
        seen["active outside"] = active_dialog()
        buttons(dlg)["open B"].click()                   # (returns once B is closed)

    def answer_b(dlg):
        buttons(dlg)["set B"].click()
        seen["B after its button"] = dlg.values()["x"]
        edit = dlg._rows["typed"]
        qtbot.keyClicks(edit, "q")
        qtbot.keyClick(edit, QtCore.Qt.Key.Key_Return)
        seen["B open after Return"] = dlg.isVisible() and not dlg._finished
        seen["B after its field"] = dlg.values()["x"]
        seen["A meanwhile"] = dialogs["A"].values()["x"]
        dlg.accept()

    def close_a(dlg):
        if not any(entry[0] == "B answered" for entry in log):     # (B's loop not left yet)
            QtCore.QTimer.singleShot(30, lambda: close_a(dlg))
            return
        seen["A shows"] = dlg._rows["x"].text()
        dlg.accept()
    # (A has a field callback of its own, as B: both float beside, as Set Group's dialog does,
    # rather than one application-modal dialog blocking the other)
    pending = _answer_dialogs_soon(None, [("A", open_b), ("B", answer_b), ("A", close_a)])
    out = mlr.ui.params_dialog("A", [
        ["x", "a0", "type=string"],
        ["other", "", "type=string", "callback", lambda params: None, "passParams=1"],
        ["open", 0, "type=pushbutton", "buttonString=open B", "callback", a_button,
         "passParams=1"]])
    assert not pending
    assert out is not None and out["x"] == "A after B"
    assert seen == {"active outside": None, "B after its button": "B button",
                    "B open after Return": True, "B after its field": "B field q",
                    "A meanwhile": "a0", "A shows": "A after B"}
    assert log == [("B button", "B"), ("B field", "B", "q"), ("B answered", "B field q", "A")]
    assert active_dialog() is None
    mlr.ui.params_set({"x": "nowhere"})                   # (no dialog: nothing happens)


# --------------------------------------- Window > New Window: several windows on one session
def _new_window_from_menu(win):
    """Window > New Window in ``win``: the window it opened (not registered with qtbot: it is
    deleted when it closes -- WA_DeleteOnClose --, which pytest-qt's own close would trip on)."""
    before = list(win._ui.windows)
    item = next(a for a in _top_menu(win, "Window").actions() if a.text() == "New Window")
    assert item.isEnabled()
    item.trigger()
    (w2,) = [w for w in win._ui.windows if all(w is not b for b in before)]
    return w2


@pytest.fixture
def win2(win):
    """The win fixture's window and the one its Window > New Window opened. At the test's end
    pytest-qt closes ``win`` first -- one of two windows: its view deleted --, then this closes
    the new window if the test did not (the last: the session closes, mlr.ui is put back)."""
    from shiboken6 import isValid
    w2 = _new_window_from_menu(win)
    yield win, w2
    if isValid(w2) and not w2._closed:
        w2.close()


@pytest.mark.session
def test_new_window_opens_a_second_view_of_the_session(win2, qtbot, session_dir):
    """Window > New Window is mrOpenWindow('',[]) (mrLoadRetGUI.m:1777): a second window with a
    view of its own on the same session -- the first Anatomy/*.img (the left WM surface), the
    last group (Retinotopy), no analyses or ROIs -- sharing the first window's user interface,
    job runner and --read-only; the first window's view is untouched. A view's mlrGuiSet and
    refreshMLRDisplay reach its own window, dialogs belong to the window whose command asks, and
    each window keeps its own widget values for viewGet's GUI branches."""
    from mrpytools.core.mlr import mlr
    from mrpytools.core.view import view_get
    from mrpytools.gui import logic as L
    win, w2 = win2
    v1, v2 = win.v, w2.v
    assert w2 is not win and w2.isVisible() and w2.read_only
    assert mlr.ui is win._ui and w2._ui is win._ui and list(win._ui.windows) == [win, w2]
    assert w2._jobs is win._jobs and w2.gui_state is not win.gui_state
    assert v2 is not v1 and v2.s.figure is w2 and v2.view_num == len(mlr.views) > v1.view_num
    assert view_get(v2, "baseNames") == [_example_anatomy_name(session_dir, "*_left_WM.hdr")]
    assert view_get(v2, "groupName") == "Retinotopy" == w2.groupPopup.currentText()
    assert view_get(v2, "numberofAnalyses") == 0 and view_get(v2, "numberofROIs") == 0
    assert w2.overlayList.count() == 0 and w2.roiList.count() == 0
    qtbot.waitUntil(lambda: w2.imageView.surface_scene() is not None, timeout=20000)
    assert win.groupPopup.currentText() == "Averages" and win.imageView._shape == (361, 361)
    assert [win.overlayList.item(i).text() for i in range(win.overlayList.count())] == \
        ["co", "amp", "ph"]
    # a view's calls reach its own window
    for w in (win, w2):
        w._sync_timer.stop()
        w._refresh_timer.stop()
    mlr.gui_set(v2, "nScans", 1)
    mlr.refresh_display(v1.view_num)
    assert w2._sync_timer.isActive() and not win._sync_timer.isActive()
    assert win._refresh_timer.isActive() and not w2._refresh_timer.isActive()
    assert mlr.ui.view_gui_state(v1) is win.gui_state
    assert mlr.ui.view_gui_state(v2) is w2.gui_state
    # each window's commands act on its view, with that window asking; the other follows
    seen = []
    w2._roi_command(lambda v: seen.append((v, mlr.ui.window)))
    win._roi_command(lambda v: seen.append((v, mlr.ui.window)))
    assert seen == [(v2, w2), (v1, win)]
    w2._do(L.on_group, 3)                                # the second window to Averages
    assert view_get(v2, "groupName") == "Averages" and view_get(v1, "groupName") == "Averages"
    w2._do(L.on_group, 4)
    assert view_get(v2, "groupName") == "Retinotopy" and view_get(v1, "groupName") == "Averages"
    win._interrogate_action.trigger()                    # Interrogate Overlay: the first only
    assert win._interrogate and not w2._interrogate
    assert v1.view_num in mlr.interrogator and v2.view_num not in mlr.interrogator
    win._interrogate_action.trigger()
    win.sync()
    w2.sync()
    assert win.gui_state.get("clippingOverlaysListbox")             # (co, amp, ph: its own)
    assert w2.gui_state.get("clippingOverlaysListbox", []) == []


@pytest.mark.session
def test_closing_one_of_two_windows_deletes_only_its_view(win2, qtbot):
    """Closing one of two windows (Close Window, its close button) is MATLAB's figure DeleteFcn
    (deleteView): its view goes, the session and the other window stay -- mlr.ui is still their
    QtUI --, nothing is saved, it follows the panel model no more, and a dialog it parented goes
    on with the other window."""
    from PySide6 import QtWidgets
    from shiboken6 import isValid
    from mrpytools.core import panels as P
    from mrpytools.core.mlr import mlr
    win, w2 = win2
    n2, listener = w2.v.view_num, w2._panel_listener
    with w2._acting():
        w2._ui.text_window("one line", title="Handed over")
    (dlg,) = [d for d in w2.findChildren(QtWidgets.QDialog) if d.windowTitle() == "Handed over"]
    assert listener in P._LISTENERS
    item = next(a for a in _top_menu(w2, "Window").actions() if a.text() == "Close Window")
    item.trigger()
    assert mlr.is_open and mlr.views[n2 - 1] is None and win.v is not None
    assert list(win._ui.windows) == [win] and mlr.ui is win._ui
    assert listener not in P._LISTENERS
    assert isValid(dlg) and dlg.isVisible() and dlg.parent() is win
    dlg.close()
    win.sync()
    win.refresh()
    assert win.groupPopup.currentText() == "Averages" and win.imageView._shape == (361, 361)
    assert not win.error_dialogs


@pytest.mark.session
def test_one_analysis_at_a_time_across_windows(win2, qtbot, monkeypatch):
    """The windows share the job runner: while the first window's analysis computes, the second
    window's Analysis items are disabled and refuse; closing the first window -- one of two --
    cancels its job (its view goes; nothing installed or saved), the second window's status bar
    says so (the closing window's would be gone), and its items come back."""
    import threading
    from mrpytools.core.mlr import mlr
    win, w2 = win2
    started = threading.Event()
    saved, _, _ = _background_tsstats(win, monkeypatch, compute=_polling_compute(started))
    win._registered_actions["timeSeriesStats"].trigger()
    qtbot.waitUntil(started.is_set, timeout=10000)
    job = win._jobs.job
    assert w2._jobs is win._jobs and w2._jobs.busy and job.task.view is win.v
    assert not w2._registered_actions["timeSeriesStats"].isEnabled()
    assert not w2._registered_actions["corAnal"].isEnabled()
    w2._run_registered("corAnal")
    assert "is still running" in w2.statusBar().currentMessage()
    win.close()
    assert job.cancel_requested and not job.running and job.outcome == "cancelled"
    assert w2.statusBar().currentMessage() == f"{job.task.title} cancelled"
    assert saved == [] and not w2._jobs.busy and mlr.is_open and w2.v is not None
    assert w2._registered_actions["timeSeriesStats"].isEnabled()
    qtbot.wait(100)                                      # what the worker posted is ignored


def test_quit_in_one_window_saves_its_view_and_closes_every_window(qtbot, tmp_path, monkeypatch):
    """File > Quit is mrQuit(1,v) with the window's own view (mrLoadRetGUI.m:1012-1017): the
    other window closes too, mrLastView.mat holds the view of the window whose Quit was chosen,
    and the session closes. On a synthetic session (no anatomy: New Window's view stays on group
    1, as mrOpenWindow's loadAnatomy changes the group only with an anatomy). A group added in
    one window shows in the other's popup (viewSet's mlrGuiSet for every view)."""
    from _session_factory import make_session
    from mrpytools.core.mlr import mlr, open_session
    from mrpytools.core.view import view_get, view_set
    from mrpytools.io import session as session_io
    dialogs = []
    _record_error_dialogs(monkeypatch, dialogs)
    rng = np.random.default_rng(0)
    v = make_session(str(tmp_path), [rng.normal(100, 5, (4, 5, 3, 8)).astype(np.float32)
                                     for _ in range(2)], monkeypatch=monkeypatch)
    view_set(v, "newGroup", "Averages")
    open_session(str(tmp_path))                          # (no view)
    w = _new_window(qtbot, read_only=False)              # (a synthetic session: writes allowed)
    view_set(w.v, "curGroup", 2)
    w2 = w._new_window()
    assert w2 is not None and not w2.read_only and w2.v.view_num == 2
    assert view_get(w2.v, "curGroup") == 1
    view_set(w2.v, "curScan", 2)
    w._roi_command(lambda v: view_set(v, "newGroup", "Concatenation"))
    w2.sync()
    assert [w2.groupPopup.itemText(i) for i in range(w2.groupPopup.count())] == \
        ["Raw", "Averages", "Concatenation"]
    assert w2._refresh_timer.isActive()                  # (the other window follows a command)
    item = next(a for a in _top_menu(w2, "File").actions() if a.text() == "Quit")
    item.trigger()
    assert not mlr.is_open and w._closed and not w.isVisible() and w2._closed
    assert not isinstance(mlr.ui, QtUI)
    saved, _ = session_io.load_last_view(str(tmp_path))
    assert saved.viewNum == 2.0 and saved.curGroup == 1.0 and saved.curScan == 2.0
    assert not dialogs, dialogs


@pytest.mark.session
def test_new_window_has_its_own_plugin_panel(anat_win, qtbot):
    """The plugins install their part for each window's view (mlrPlugin from mrOpenWindow):
    the new window has its own 'Multiple base display' panel and View menu item, the first
    window's stays its own, and closing the new window takes only its panel away."""
    from shiboken6 import isValid
    from mrpytools.core import panels as P
    w = anat_win
    w2 = _new_window_from_menu(w)
    try:
        (p1,) = P.view_panels(w.v)
        (p2,) = P.view_panels(w2.v)
        assert p1 is not p2 and p1.name == p2.name == PANEL
        assert w.panelColumn.frame(p1) is not None and w2.panelColumn.frame(p2) is not None
        assert w.panelColumn.frame(p2) is None and w2.panelColumn.frame(p1) is None
        assert [a.text() for a in _panel_items(w2) if not a.isSeparator()] == [PANEL]
        assert [a.text() for a in _panel_items(w) if not a.isSeparator()] == [PANEL]
        w2.close()
        assert P.view_panels(w.v) == [p1] and not any(p is p2 for p in P.mlr.panels)
        assert w.panelColumn.frame(p1) is not None and w.panelColumn.isVisible()
    finally:
        if isValid(w2) and not w2._closed:
            w2.close()


@pytest.mark.session
def test_new_window_failing_half_way_leaves_the_session_as_it_was(anat_win, qtbot, monkeypatch):
    """Window > New Window failing after mr_open_window made the view (here loadAnatomy
    raises): the error dialog belongs to the asking window, the half-made window closes -- its
    view deleted, the panel the plugin's install gave it removed, its panel listener gone --,
    and the session, the asking window, its view and its panel are as they were."""
    import mrpytools.core.lastview as LV
    from mrpytools.core import panels as P
    from mrpytools.core.mlr import mlr
    w = anat_win
    n_views, v1 = len(mlr.views), w.v
    (p1,) = P.view_panels(v1)
    listeners = list(P._LISTENERS)
    errors, titles = [], []
    monkeypatch.setattr(QtUI, "_exec_error_dialog",
                        lambda self, box: errors.append(box.parent()))
    real_box = QtUI._error_box
    # the title the code asks for (macOS ignores a QMessageBox's window title: windowTitle()
    # reads '' there -- his run of 2026-11-30)
    monkeypatch.setattr(QtUI, "_error_box", lambda self, title, text, details:
                        titles.append(title) or real_box(self, title, text, details))

    def fail(v):
        raise RuntimeError("no anatomy here")
    monkeypatch.setattr(LV, "load_first_anatomy", fail)
    item = next(a for a in _top_menu(w, "Window").actions() if a.text() == "New Window")
    item.trigger()
    assert titles == ["New Window"] and errors == [w]
    assert list(w._ui.windows) == [w] and mlr.ui is w._ui and mlr.is_open and w.v is v1
    assert len(mlr.views) == n_views + 1 and mlr.views[-1] is None     # (made, then deleted)
    assert P.view_panels(v1) == [p1] and len(mlr.panels) == 1 and mlr.panels[0] is p1
    assert list(P._LISTENERS) == listeners
    assert w.panelColumn.frame(p1) is not None and w.isEnabled()


def test_quit_cancelled_at_the_unsaved_changes_question_closes_nothing(qtbot, tmp_path,
                                                                         monkeypatch):
    """File > Quit with two windows after a save of mrSession.mat was declined: the question
    (core/mlr.py confirm_quit) comes once, before anything closes; Cancel leaves both windows,
    their views and the session as they were, and writes no mrLastView.mat."""
    from _session_factory import make_session
    from mrpytools.core.mlr import CANCEL, SessionChangedError, mlr, open_session
    from mrpytools.core.view import view_set
    from mrpytools.io import matfile
    dialogs = []
    _record_error_dialogs(monkeypatch, dialogs)
    rng = np.random.default_rng(0)
    make_session(str(tmp_path), [rng.normal(100, 5, (4, 5, 3, 8)).astype(np.float32)],
                 monkeypatch=monkeypatch)
    open_session(str(tmp_path))                          # (no view)
    w = _new_window(qtbot, read_only=False)              # (a synthetic session: writes allowed)
    w2 = w._new_window()
    try:
        path = tmp_path / "mrSession.mat"
        d = matfile.loadmat(str(path))                   # "MATLAB" saves the session meanwhile
        d["session"].description = "saved by MATLAB"
        matfile.savemat(str(path), d, header_text="MATLAB 5.0 MAT-file, Platform: MACA64, "
                                                  "Created on: Wed Nov 25 10:41:17 2026")
        answers = []
        monkeypatch.setattr(w._ui, "ask_question",
                            lambda q, c, default=None: answers.append(list(c)) or CANCEL)
        with pytest.raises(SessionChangedError):
            view_set(w.v, "newGroup", "Averages")        # the save is declined
        assert mlr.unsaved_change is not None and len(answers) == 1
        v1, v2 = w.v, w2.v
        item = next(a for a in _top_menu(w2, "File").actions() if a.text() == "Quit")
        item.trigger()                                   # asked once: Cancel
        assert len(answers) == 2 and CANCEL in answers[1]
        assert w.isVisible() and w2.isVisible() and not w._closed and not w2._closed
        assert list(w._ui.windows) == [w, w2] and mlr.is_open and w.v is v1 and w2.v is v2
        assert mlr.views[v2.view_num - 1] is v2
        assert not (tmp_path / "mrLastView.mat").exists()
    finally:
        mlr.unsaved_change = None
        if not w2._closed:
            w2.close()
    assert not dialogs, dialogs


@pytest.mark.session
def test_a_dialog_floating_beside_a_window_stops_quit_close_and_the_others_commands(
        win2, qtbot, monkeypatch):
    """While a dialog floats beside the first window (gui/dialogs.py _exec_floating: GLM_v2's
    scan dialog, Set Group, the imports' previews) the command that opened it waits half-way in
    a nested event loop, under which everything else runs (core/windows.py busy_window): File >
    Quit in the second window refuses -- nothing closes --, so does the application's Quit event
    (ignored), the first window does not close, and the second window's commands that change the
    session refuse (Edit > Group > Delete Group asks nothing, deletes nothing). File > Print...
    in the second window asks as the second window, an enabled parent (the first is disabled:
    its dialog would be too), and a progress bar is application-modal with two windows open.
    Once the dialog is answered all is as before."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.core.mlr import mlr
    from mrpytools.edit import objects as EO
    from mrpytools.gui.dialogs import _exec_floating
    from mrpytools.plot import mrprint as MP
    win, w2 = win2
    n_groups = len(mlr.groups)
    asked, printed, seen = [], [], {}
    monkeypatch.setattr(w2._ui, "ask_question",
                        lambda q, c, default=None: asked.append(q) or default)
    monkeypatch.setattr(MP, "mr_print",
                        lambda v: printed.append((mlr.ui.window, mlr.ui.window.isEnabled())))
    dlg = QtWidgets.QDialog(win)

    def inside():
        try:
            seen["busy"] = win._ui.busy_window(exclude=w2) is win and not win.isEnabled()
            seen["quit"] = w2._quit()
            seen["quit message"] = w2.statusBar().currentMessage()
            ev = QtCore.QEvent(QtCore.QEvent.Type.Quit)
            QtCore.QCoreApplication.sendEvent(QtWidgets.QApplication.instance(), ev)
            seen["quit event accepted"] = ev.isAccepted()
            win.close()
            seen["win open"] = win.isVisible() and win in win._ui.windows
            w2._roi_command(EO.delete_group)
            seen["delete group"] = w2.statusBar().currentMessage()
            next(a for a in _top_menu(w2, "File").actions() if a.text() == "Print...").trigger()
            bar = win._ui.progress("Averaging")
            seen["bar"] = bar._dlg.windowModality()
            bar.close()
        finally:
            dlg.accept()
    QtCore.QTimer.singleShot(100, inside)
    QtCore.QTimer.singleShot(30000, dlg.reject)          # (never hang the run)
    with win._acting():                                  # (as the command that floats it)
        code = _exec_floating(dlg, win, win._ui)
    assert code == QtWidgets.QDialog.DialogCode.Accepted
    assert seen["busy"] and seen["quit"] is False and "Quit stopped" in seen["quit message"]
    assert seen["quit event accepted"] is False and seen["win open"]
    assert "middle of a command" in seen["delete group"] and asked == []
    assert len(mlr.groups) == n_groups
    assert printed == [(w2, True)]
    assert seen["bar"] == QtCore.Qt.WindowModality.ApplicationModal
    assert win.isEnabled() and win._ui.busy_window() is None and mlr.is_open
    assert list(win._ui.windows) == [win, w2] and win.isVisible() and w2.isVisible()


@pytest.mark.session
def test_closing_a_busy_window_is_refused(win2, qtbot):
    """A window whose command is half-way -- counted in _commands_running (its progress bar,
    a dialog floating beside it) or picking points (getpts' local event loop) -- does not close
    (the close button, Window > Close Window, another window's File > Quit): the command would
    go on with its view deleted. The status bar says why; once the command is over it closes.
    With one window left the synchronous progress bar is window-modal again (a sheet on macOS)."""
    from PySide6 import QtCore
    from mrpytools.core.mlr import mlr
    win, w2 = win2
    w2._commands_running += 1
    try:
        w2.close()
        assert w2.isVisible() and not w2._closed and w2 in win._ui.windows
        assert "Close stopped" in w2.statusBar().currentMessage()
        assert win._quit() is False and win.isVisible() and w2.isVisible()
        assert "Quit stopped" in win.statusBar().currentMessage()
    finally:
        w2._commands_running -= 1
    w2._picking = {"tool": None, "loop": None, "points": None}
    try:
        next(a for a in _top_menu(w2, "Window").actions() if a.text() == "Close Window").trigger()
        assert w2.isVisible() and not w2._closed
    finally:
        w2._picking = None
    n2 = w2.v.view_num
    w2.close()
    assert w2._closed and mlr.views[n2 - 1] is None and win.isVisible() and mlr.is_open
    bar = win._ui.progress("Averaging")
    assert bar._dlg.windowModality() == QtCore.Qt.WindowModality.WindowModal
    bar.close()


@pytest.mark.session
def test_the_applications_quit_is_file_quit_of_the_asking_window(win2, qtbot, monkeypatch):
    """The application's Quit event -- the Dock's Quit, logging out, Cmd-Q while a window
    without a Quit item of its own is in front -- is taken by the main windows' application-wide
    event filter, once however many windows are open, and runs File > Quit of the asking window
    (here the second: activated last): every window closes, the session too, the event is
    accepted. (Qt's own answer would close the windows in no particular order, each but the last
    as one of several.)"""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.core.mlr import mlr
    win, w2 = win2
    calls = []
    real = type(w2)._quit
    for w in (win, w2):
        monkeypatch.setattr(w, "_quit", lambda w=w: calls.append(w) or real(w))
    monkeypatch.setattr(QtUI, "_active_window", lambda self: None)
    win._ui.windows.activated(w2)
    ev = QtCore.QEvent(QtCore.QEvent.Type.Quit)
    QtCore.QCoreApplication.sendEvent(QtWidgets.QApplication.instance(), ev)
    assert calls == [w2] and ev.isAccepted()
    assert win._closed and w2._closed and not mlr.is_open and not isinstance(mlr.ui, QtUI)


@pytest.mark.session
def test_graph_and_scene_windows_quit_through_the_asking_window(win, qtbot, monkeypatch):
    """A graph window's and a scene window's File menu has Quit (Cmd-Q; on macOS in the
    application menu while the window is in front): the application's Quit, File > Quit of the
    asking main window (gui/dialogs.py request_quit). Here that Quit is cancelled: nothing
    closes. The scene window's File menu has Close Window too."""
    from PySide6 import QtGui
    from mrpytools.plot.figure import FigureSpec
    from mrpytools.plot.scene3d import Points, Scene
    calls = []
    monkeypatch.setattr(win, "_quit", lambda: calls.append(win) or False)
    h = win._ui.show_figure(FigureSpec("Graph", 1, 1), new=True)
    g = h.window
    assert g.quit_action.menuRole() == QtGui.QAction.MenuRole.QuitRole
    assert g.quit_action.shortcut() == QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Quit)
    g.quit_action.trigger()
    assert calls == [win] and g.isVisible() and win.isVisible() and not h.closed
    s = win._ui.show_scene(Scene("quit test", [Points(np.zeros((1, 3)))]), name="quit test")
    sw = s.window
    qtbot.waitUntil(sw.isVisible, timeout=10000)
    menu = next(a.menu() for a in sw.menuBar().actions() if a.text() == "File")
    assert [a.text() for a in menu.actions() if not a.isSeparator()] == ["Close Window", "Quit"]
    assert sw.quit_action.menuRole() == QtGui.QAction.MenuRole.QuitRole
    sw.quit_action.trigger()
    assert calls == [win, win] and sw.isVisible() and not s.closed
    sw.close_action.trigger()
    assert s.closed
    h.close()


@pytest.mark.session
def test_a_worker_outliving_its_windows_stop_keeps_the_runner(win2, qtbot, monkeypatch):
    """One of two windows closes while its view's analysis computes, and the worker does not
    stop within the wait (JobRunner.stop): the runner -- the other window goes on with it -- is
    kept in gui/jobs.py's _ORPHANS, so that the worker never holds the last reference to the
    runner's QObject (the last window's shutdown finds no job: stop forgot it). The 'cancelled'
    message is the other window's."""
    import threading
    from mrpytools.core.jobs import check_cancelled
    from mrpytools.gui import jobs as GJ
    from mrpytools.gui import mainwindow as M
    win, w2 = win2
    started, release = threading.Event(), threading.Event()

    def stubborn(job, progress, cancelled):
        started.set()
        release.wait(30)                                 # (deaf to Cancel until released)
        check_cancelled(cancelled)
    saved, _, _ = _background_tsstats(win, monkeypatch, compute=stubborn)
    monkeypatch.setattr(M, "JOB_SHUTDOWN_SECONDS", 0.3)
    orphans = list(GJ._ORPHANS)
    win._registered_actions["timeSeriesStats"].trigger()
    qtbot.waitUntil(started.is_set, timeout=10000)
    runner, job = win._jobs, win._jobs.job
    try:
        win.close()
        assert job.cancel_requested and job.running and not runner.busy
        assert any(r is runner for r in GJ._ORPHANS) and w2._jobs is runner
        assert w2.statusBar().currentMessage().endswith("cancelled")
    finally:
        release.set()
        qtbot.waitUntil(lambda: not job.running, timeout=10000)
        GJ._ORPHANS[:] = orphans
    assert saved == [] and job.outcome == "cancelled"
    qtbot.wait(100)                                      # what the worker posted is ignored


def test_glm_analysis_v2_menu_item_installs_the_analysis(glm_win, qtbot, monkeypatch):
    """Analysis > GLM analysis (v2) is GLM_v2's glmAnalysis -- next to mrLoadRet's GLM Analysis,
    both enabled -- and runs in the background: the dialogs (answered here with their defaults:
    the analysis dialog, the HRF model's, the scans, the scan, design and statistics dialogs)
    in the GUI thread, then the computation; the analysis is installed and saved, the status
    bar says so. View/Modify Params & Recompute reruns it through the same dialogs."""
    from mrpytools.core.mlr import mlr
    from mrpytools.core.paramsinfo import defaults_of, note_dialog_end, parse_params_info
    from mrpytools.core.view import view_get
    from mrpytools.plugins import registry as R
    w, root = glm_win
    rows = _outline(_top_menu(w, "Analysis").actions())
    i = rows.index((0, "item", "GLM Analysis", True, ""))
    assert rows[i + 1] == (0, "item", "GLM analysis (v2)", True, "")
    w._update_registered_actions()
    act = w._registered_actions["glmAnalysis"]
    assert act.isEnabled() and act.text().replace("&&", "&") == "GLM analysis (v2)"
    titles = []

    def params_dialog(title, params_info, defaults=None, **kwargs):
        titles.append(title)
        values = defaults_of(parse_params_info(params_info))
        values.update(defaults or {})
        note_dialog_end("ok")
        return values

    def select_from_list(title, items, preselected=None, **kwargs):
        titles.append(title)
        note_dialog_end("ok")
        return [1, 2]
    monkeypatch.setattr(mlr.ui, "params_dialog", params_dialog)
    monkeypatch.setattr(mlr.ui, "select_from_list", select_from_list)
    act.trigger()
    assert titles[:3] == ["GLM parameters", "Set model HRF parameters", "Select scans to analyse"]
    assert "Statistics Menu (Contrasts, parametricT-tests and F-tests)" in titles
    qtbot.waitUntil(lambda: not w._jobs.busy, timeout=60000)
    assert w.statusBar().currentMessage() == "GLM analysis (v2) done"
    a = view_get(w.v, "analysis")
    assert (a.name, a.type, a.function, a.guiFunction) == \
        ("GLM", "glmAnalStats", "glmAnalysis", "glmAnalysisGUI")
    assert R.check_analysis_struct(a) == []
    assert [o.name for o in a.overlays][:3] == ["r2", "A", "B"]
    assert (root / "Raw" / "glmAnalStats" / "GLM.mat").is_file()
    assert np.isfinite(np.asarray(a.overlays[0].data[0, 1], dtype=float)).all()
    # View/Modify Params & Recompute: GLM_v2's, through the registry, in the background too
    titles.clear()
    w._update_registered_actions()
    w._registered_actions["recomputeAnalysis"].trigger()
    assert titles[0] == "GLM parameters"
    qtbot.waitUntil(lambda: not w._jobs.busy, timeout=60000)
    assert w.statusBar().currentMessage() == "GLM analysis (v2) done"
    assert view_get(w.v, "numberofAnalyses") == 1
    assert view_get(w.v, "analysis").function == "glmAnalysis"


# ------------------------------------------------- glmPlot in a graph window (GLM_v2's interrogator)
def test_graph_window_draws_glm_plot_markers_and_legends(bare_ui, qtbot, tmp_path, monkeypatch):
    """glmPlot's figure (plot/glmplot.py) in a graph window: each HDR line one PlotDataItem with
    its markers -- the line in its colour (MATLAB's SeriesIndex colour), 2 px wide, the markers
    filled in the EV's colour and outlined in black, 2 px (Trace.markerfacecolor / edgecolor:
    plotEhdr's MarkerFaceColor / MarkerEdgeColor) -- and the legend's samples painted from
    items that look the same (pyqtgraph's ItemSample paints its item's pen and its scatter's
    pen and brush), so legend and curves agree; a marked trace without those fields keeps its
    colour for line, face and edge, as every other figure draws it."""
    import pyqtgraph as pg
    import test_glmplot as TG
    from _session_factory import make_session
    from mrpytools.core.mlr import close_session
    from mrpytools.plot import glmplot as GP
    from mrpytools.plot.figure import FigureSpec, Panel, Trace

    def rgb(c):
        return tuple(int(round(255 * float(x))) for x in c)
    rng = np.random.default_rng(7)
    _, hrf = TG.hrf_double_gamma(None, TG.TR, TG.TR / 2, True)
    dm = TG._design(hrf)
    x = np.asarray(dm.scm)
    betas = rng.uniform(-2, 3, TG.DIMS + (3,))
    base = 100 + 40 * rng.random(TG.DIMS)
    y = np.einsum("tk,xyzk->xyzt", x, betas) + 0.6 * rng.standard_normal(TG.DIMS + (TG.NFR,))
    series = np.concatenate([base[..., None] + 500 + rng.random(TG.DIMS + (TG.JUNK,)),
                             base[..., None] * (1 + y / 100)], axis=3).astype(np.float32)
    try:
        v = make_session(str(tmp_path / "s"), [series], junk=TG.JUNK, tr=TG.TR,
                         monkeypatch=monkeypatch)
        TG._analysis(v, dm, np.asarray(series[..., TG.JUNK:], dtype=float), TG._params())
        gp = GP.glm_plot(v, 1, 1, 2, 3, 2, [], show=False)
        spec = gp.spec()
        h = bare_ui.show_figure(spec, name="glmPlotTest")
        w = h.window
        qtbot.waitUntil(w.isVisible, timeout=5000)
        qtbot.wait(200)
        tags = [p.tag for p in spec.panels]
        hdr = w.plots[tags.index("hdr:0")]
        marked = [it for it in hdr.items
                  if isinstance(it, pg.PlotDataItem) and it.opts["symbol"] is not None]
        lines = [o for o in gp.columns[0].axes["hdr"].objects
                 if o.kind == "line" and not o.reference]
        assert len(marked) == len(lines) == 3
        for it, o in zip(marked, lines):
            assert it.opts["pen"].color().getRgb()[:3] == rgb(o.color)
            assert it.opts["pen"].widthF() == GP.LINE_WIDTH
            scatter = it.scatter.opts
            assert scatter["brush"].color().getRgb()[:3] == rgb(o.marker_face)
            assert scatter["pen"].color().getRgb()[:3] == (0, 0, 0)
            assert scatter["pen"].widthF() == GP.LINE_WIDTH
        assert [rgb(o.color) for o in lines] != [rgb(o.marker_face) for o in lines]  # (shifted)
        leg = w.plots[tags.index("legend:hdr")]
        samples = [(s.item, label.text) for s, label in leg.legend.items]
        assert [t for _, t in samples] == gp.ev_names
        for (item, _), o in zip(samples, lines):
            assert item.opts["pen"].color().getRgb()[:3] == rgb(o.color)
            assert item.scatter.opts["brush"].color().getRgb()[:3] == rgb(o.marker_face)
            assert item.scatter.opts["pen"].color().getRgb()[:3] == (0, 0, 0)
        h.close()
    finally:
        close_session()
    # a marked trace without face and edge colours (every other figure): its colour for all
    plain = Trace(np.arange(3.0), np.array([1.0, 2.0, 1.0]), "linepoints", (0, 0, 1), symbol="s",
                  label="plain")
    dots = Trace(np.arange(3.0), np.array([2.0, 3.0, 2.0]), "points", (1, 0, 0), label="dots")
    h = bare_ui.show_figure(FigureSpec("plain", 1, 1, [Panel(0, 0, traces=[plain, dots],
                                                             legend=True)]), name="plainTest")
    w = h.window
    qtbot.waitUntil(w.isVisible, timeout=5000)
    items = [it for it in w.plots[0].items if isinstance(it, pg.PlotDataItem)]
    for it, want in zip(items, [(0, 0, 255), (255, 0, 0)]):
        assert it.scatter.opts["brush"].color().getRgb()[:3] == want
        assert it.scatter.opts["pen"].color().getRgb()[:3] == want
        assert it.scatter.opts["pen"].widthF() in (0.0, 1.0)          # (mkPen's default)
    h.close()


# ------------------------- File > Base anatomy / ROI, Edit > Scan > Dicom Info, Copy / Paste sform
@pytest.mark.session
def test_use_current_scan_and_export_surface_items(win, qtbot, monkeypatch, tmp_path):
    """File > Base anatomy > Use current scan: the frame dialog (answered: frame 1), then the
    current scan's time series is a new current base; Export surface (enabled on the surface
    base) writes the surface with its colours into the file the dialog gives (tmp_path)."""
    from mrpytools.core.view import view_get, view_set
    acts = win._registered_actions
    asked = []
    unique = "Non unique Base name, please change"

    def ask(title, info, default=None):
        asked.append(title)
        if title == unique:          # viewSet newBase: a base of that name is loaded
            return {"baseName": name + "_scan", "replace": 0.0}
        return {"frameNum": 1.0}
    monkeypatch.setattr(win._ui, "ask_params", ask)
    name = os.path.splitext(view_get(win.v, "tSeriesFile", view_get(win.v, "curScan")))[0]
    n = view_get(win.v, "numBase")
    loaded = name in [view_get(win.v, "baseName", b) for b in range(1, n + 1)]
    acts["useCurrentScanMenuItem"].trigger()
    # the example session's views hold a base made from that time series already (mrLastView:
    # the tseries base), so MATLAB's newBase asks for another name
    assert asked == ["Choose which frame of 4D file. 0 for mean"] + ([unique] if loaded else [])
    new_name = name + "_scan" if loaded else name
    assert view_get(win.v, "numBase") == n + 1 and view_get(win.v, "baseName") == new_name
    assert win.statusBar().currentMessage() == f"Loaded the current scan as base anatomy {new_name}"
    surf = next(b for b in range(1, n + 1) if view_get(win.v, "baseType", b) == 2)
    view_set(win.v, "curBase", surf)
    win._update_registered_actions()
    assert acts["mlrExportSurface"].isEnabled()
    monkeypatch.setattr(win._ui, "put_file", lambda *a, **k: str(tmp_path / "surf.obj"))
    acts["mlrExportSurface"].trigger()
    text = open(tmp_path / "surf.obj").read().splitlines()
    nv = len(view_get(win.v, "baseSurface").vtcs)
    assert sum(t.startswith("v ") for t in text) == nv and len(text[0].split()) == 7
    assert win.statusBar().currentMessage() == "Exported the surface to surf.obj"


@pytest.mark.session
def test_load_from_volume_directory_and_import_roi_items(win, monkeypatch, tmp_path):
    """File > ROI > Load from volume directory (the volumeDirectory preference, the file dialog
    answered) and Import (an old mrLoadRet ROI, onto the current base): new current ROIs, the
    status bar says so; nothing is written but the test's files in tmp_path."""
    from mrpytools.core import prefs
    from mrpytools.core.view import view_get
    from mrpytools.io import matfile
    from mrpytools.io.matfile import MatStruct
    from mrpytools.io.session import save_roi_file
    prefs.set_pref("verbose", "No")
    prefs.set_pref("volumeDirectory", str(tmp_path))
    roi = view_get(win.v, "roi", 1).copy()
    roi.name = "lV1copy"
    path = save_roi_file(roi, str(tmp_path))
    starts = []
    monkeypatch.setattr(win._ui, "get_file", lambda title, start_path=None, *a, **k:
                        starts.append(start_path) or [path])
    n = view_get(win.v, "numROIs")
    win._registered_actions["loadFromVolumeDirectoryROIMenuItem"].trigger()
    assert starts == [str(tmp_path)] and view_get(win.v, "numROIs") == n + 1
    assert view_get(win.v, "roiName") == "lV1copy"
    assert win.statusBar().currentMessage() == "Loaded 1 ROI"
    old = MatStruct(name="oldROI", viewType="Inplane", color="g",
                    coords=np.array([[10.0, 11.0], [20.0, 20.0], [5.0, 5.0]]))
    matfile.savemat(str(tmp_path / "old.mat"), {"ROI": old})
    monkeypatch.setattr(win._ui, "get_file", lambda *a, **k: [str(tmp_path / "old.mat")])
    win._registered_actions["importROIMenuItem"].trigger()
    assert view_get(win.v, "roiName") == "oldROI"
    np.testing.assert_array_equal(view_get(win.v, "roiCoords")[:3],
                                  [[20, 20], [10, 11], [5, 5]])
    assert win.statusBar().currentMessage() == "Imported 1 ROI: oldROI"


@pytest.mark.session
def test_dicom_info_item(win, monkeypatch):
    """Edit > Scan > Dicom Info (Ctrl-D): the averaged scan's header through its originals
    (dicominfo's struct: Stanford's layout) in a read-only 'Dicom parameters' dialog; a group
    without dicom information: MATLAB's message in the status bar, no dialog."""
    from mrpytools.core.view import view_get, view_set
    act = win._registered_actions["dicomInfoMenuItem"]
    assert act.shortcut().toString() == "Ctrl+D" and act.isEnabled()
    shown = []
    monkeypatch.setattr(win._ui, "params_dialog",
                        lambda title, info, defaults=None, **k: shown.append((title, info)))
    act.trigger()
    title, info = shown[-1]
    assert title == "Dicom parameters"
    rows = {r[0]: r for r in info}
    assert rows["RepetitionTime"][1:] == ["1500", "editable=0"]
    view_set(win.v, "curGroup", view_get(win.v, "groupNum", "Retinotopy"))
    act.trigger()
    assert len(shown) == 1
    assert win.statusBar().currentMessage() == \
        "(dicomInfo) No dicom info for scan: %i in group: Retinotopy" % view_get(win.v, "curScan")


def test_dicom_info_dialog_switches_the_header_shown(qtbot):
    """The header dump's rows (a value per header, contingent on dicomFileNum): the dialog shows
    the first header's, the dicomFileNum arrow the second's, and back."""
    from PySide6 import QtWidgets
    from mrpytools.edit.dicominfo import dicom_info_display
    from mrpytools.gui.paramsdialog import ParamsDialog
    from mrpytools.mlab import cell_row
    opts = ["editable=0", "contingent=dicomFileNum", "type=string"]
    info = [["dicomFileNum", 1, "round=1", "incdec=[-1 1]", "minmax=[1 2]"],
            ["original", cell_row(["Raw: run01.nii", "Raw: run02.nii"]), *opts],
            ["Repetition_Time", cell_row([1500.0, 2000.0]), *opts]]
    dlg = ParamsDialog("Dicom parameters", dicom_info_display(info), {}, modal=False)
    qtbot.addWidget(dlg)
    dlg.show()
    edits = {n: w for n, w in dlg._rows.items() if isinstance(w, QtWidgets.QLineEdit)}
    assert edits["original"].text() == "Raw: run01.nii" and edits["Repetition_Time"].text() == "1500"
    assert not edits["Repetition_Time"].isEnabled()                 # (editable=0)
    (_, dec, inc), = dlg._arrows["dicomFileNum"]
    assert not dec.isEnabled() and inc.isEnabled()
    inc.click()
    assert edits["original"].text() == "Raw: run02.nii" and edits["Repetition_Time"].text() == "2000"
    assert dlg.values()["dicomFileNum"] == 2 and not inc.isEnabled()
    dec.click()
    assert edits["Repetition_Time"].text() == "1500"
    dlg.close()


@pytest.mark.session
def test_copy_and_paste_sform_items(win, qtbot, monkeypatch):
    """Edit > Base Anatomy > Transforms: GLM_v2's Paste sform and Copy sform above sform and
    base2scan; Copy sform on one base, Paste sform on another gives it that sform (in memory)
    and the voxel size the matrix implies -- with a warning that it changed --, and the window
    redraws with the new alignment: the overlay on the surface now comes from other scan voxels
    (the display keeps no stale overlay images, as MATLAB's caches do); a clipboard without one:
    MATLAB's error in an error dialog."""
    from mrpytools.core.mlr import mlr
    from mrpytools.core.view import view_get, view_set
    from mrpytools.core.viewset_session import implied_voxel_size
    from mrpytools.render.display import refresh_display
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)        # (the fixture silences warnings)
    xf = _submenu(_submenu(_top_menu(win, "Edit"), "Base Anatomy"), "Transforms")
    by_text = {a.text(): a for a in xf.actions()}
    assert [a.text() for a in xf.actions()] == ["Paste sform", "Copy sform", "sform", "base2scan"]
    vols = [b for b in range(1, view_get(win.v, "numBase") + 1)
            if view_get(win.v, "baseType", b) == 0]
    view_set(win.v, "curBase", vols[0])
    want = np.array(view_get(win.v, "baseSform"), dtype=float)
    by_text["Copy sform"].trigger()
    np.testing.assert_array_equal(mlr.clipboard[0], want)
    other = next(b for b in range(1, view_get(win.v, "numBase") + 1)
                 if b != vols[0] and not np.array_equal(view_get(win.v, "baseSform", b), want))
    view_set(win.v, "curBase", other)
    assert view_get(win.v, "baseSformCode", other) == 1                 # (the sform is used)
    before = np.asarray(refresh_display(win.v).img, dtype=float).copy()
    win._refresh_timer.stop()
    redraws = []
    win._refresh_timer.timeout.connect(lambda: redraws.append(1))
    by_text["Paste sform"].trigger()
    np.testing.assert_array_equal(view_get(win.v, "baseSform", other), want)
    np.testing.assert_allclose(np.ravel(view_get(win.v, "baseVoxelSize", other)),
                               np.ravel(implied_voxel_size(want)))
    assert warned and "the pasted sform implies voxels of" in warned[-1]
    assert warned[-1].endswith("its voxel size is reset to the pasted sform's")
    qtbot.waitUntil(lambda: bool(redraws), timeout=5000)
    after = np.asarray(refresh_display(win.v).img, dtype=float)
    assert after.shape == before.shape and not np.array_equal(after, before)
    assert not win.error_dialogs
    mlr.clipboard = []
    by_text["Paste sform"].trigger()
    assert len(win.error_dialogs) == 1
    title, text, details = win.error_dialogs[0]
    assert "Clipboard does not contain a valid transformation matrix" in text + details
    win.error_dialogs.clear()


def test_transforms_dialogs_items(scan_win, qtbot, monkeypatch):
    """Edit > Base Anatomy > Transforms > sform / base2scan (the window's items) and Edit > Scan
    > Transforms > sform / scan2base (the registry's): MATLAB's editable dialogs, answered here
    -- 'No' to the question changes nothing; 'Yes' changes the transform, saves mrSession.mat
    (the test session's, in tmp_path), says so in the status bar and redraws the window."""
    from mrpytools.core.validate import isbase
    from mrpytools.core.view import view_get, view_set
    from mrpytools.edit import transforms as TR
    from mrpytools.io.matfile import MatStruct
    w, root = scan_win
    s = np.diag([2.0, 2.0, 2.0, 1.0])
    pd = np.ones((8, 1))
    pd[1:4, 0] = 2.0
    hdr = MatStruct(sform44=s, qform44=s.copy(), sform_code=1.0, qform_code=1.0, pixdim=pd,
                    srow_x=s[0:1].copy(), srow_y=s[1:2].copy(), srow_z=s[2:3].copy())
    # curCoords as loadAnat gives every base (loadAnat.m:167-170: ceil(dims/2)); without it
    # viewSet curBase's sliceOrientation fails, in MATLAB too (coords(sliceOrientation))
    view_set(w.v, "newBase", isbase(MatStruct(data=np.zeros((8, 10, 6)), hdr=hdr, name="vol",
                                              permutationMatrix=np.eye(3), type=0.0,
                                              curCoords=np.array([[4.0, 5.0, 3.0]])))[1])
    saved = []
    real_save = TR.save_session
    monkeypatch.setattr(TR, "save_session", lambda *a, **k: (saved.append(1), real_save())[1])
    answers = {"answer": "Yes"}
    titles = []

    def dialog(title, info, defaults=None, **k):
        titles.append(title)
        values = {r[0]: r[1] for r in info}
        values.update(answers.get(title, {}))
        return values
    monkeypatch.setattr(w._ui, "params_dialog", dialog)
    monkeypatch.setattr(w._ui, "ask_question",
                        lambda question, choices, default=None: answers["answer"])
    xf = _submenu(_submenu(_top_menu(w, "Edit"), "Base Anatomy"), "Transforms")
    by_text = {a.text(): a for a in xf.actions()}
    new = np.diag([1.5, 1.5, 1.5, 1.0])
    new[:3, 3] = [3, 2, 1]
    answers["baseSform"] = {"sform": new}
    answers["answer"] = "No"
    by_text["sform"].trigger()
    np.testing.assert_array_equal(view_get(w.v, "baseSform"), s)
    assert not saved
    answers["answer"] = "Yes"
    w._refresh_timer.stop()
    by_text["sform"].trigger()
    np.testing.assert_array_equal(view_get(w.v, "baseSform"), new)
    np.testing.assert_allclose(view_get(w.v, "baseVoxelSize"), [[1.5, 1.5, 1.5]])
    assert w.statusBar().currentMessage().startswith("Changed the sform of vol (sform code 1; "
                                                     "in memory: File > Base anatomy > Save")
    assert saved == [1] and w._refresh_timer.isActive()
    b2s = np.diag([0.5, 0.5, 0.5, 1.0])
    answers["base2scan transformation"] = {"base2scan": b2s}
    by_text["base2scan"].trigger()
    np.testing.assert_allclose(view_get(w.v, "base2scan"), b2s, atol=1e-12)
    acts = w._registered_actions
    w._update_registered_actions()
    assert acts["sformScanMenuItem"].isEnabled() and acts["scan2BaseMenuItem"].isEnabled()
    ss = np.diag([3.0, 3.0, 3.0, 1.0])
    answers["scanSform"] = {"sform": ss}
    acts["sformScanMenuItem"].trigger()
    np.testing.assert_array_equal(view_get(w.v, "scanSform"), ss)
    np.testing.assert_allclose(view_get(w.v, "scanVoxelSize"), [[3.0, 3.0, 3.0]])
    assert w.statusBar().currentMessage() == ("Changed the sform of scan 1 of Raw (sform code 1); "
                                              "mrSession.mat saved")
    s2b = np.diag([2.0, 2.0, 2.0, 1.0])
    answers["scan2base transformation"] = {"scan2base": s2b}
    acts["scan2BaseMenuItem"].trigger()
    np.testing.assert_allclose(np.linalg.inv(view_get(w.v, "base2scan")), s2b, atol=1e-12)
    assert titles == ["baseSform", "baseSform", "base2scan transformation", "scanSform",
                      "scan2base transformation"]
    assert saved == [1, 1, 1, 1]


@pytest.mark.session
def test_file_roi_load_item_goes_through_load_roi(win, monkeypatch, tmp_path):
    """File > ROI > Load is MATLAB's loadROI (roi/ops.py load_roi): its file dialog ('Choose one
    or more ROIs'); a file named like a loaded ROI asks 'Some ROIs are already loaded' ('Replace
    all' here); the ROI loaded is current; the status bar says how many were loaded. Nothing is
    written but the test's file."""
    from mrpytools.core.view import view_get
    from mrpytools.io.session import save_roi_file
    path = save_roi_file(view_get(win.v, "roi", 1).copy(), str(tmp_path))        # lV1.mat
    name = view_get(win.v, "roiName", 1)
    asked, titles = [], []
    monkeypatch.setattr(win._ui, "get_file", lambda title, *a, **k: titles.append(title) or [path])
    monkeypatch.setattr(win._ui, "params_dialog", lambda title, info, defaults=None, **k:
                        asked.append(title) or {"nameCollision": "Replace all"})
    n = view_get(win.v, "numROIs")
    load = next(a for a in _submenu(_top_menu(win, "File"), "ROI").actions() if a.text() == "Load")
    load.trigger()
    assert titles == ["Choose one or more ROIs"] and asked == ["Some ROIs are already loaded"]
    assert view_get(win.v, "numROIs") == n and view_get(win.v, "roiName") == name
    assert win.statusBar().currentMessage() == "Loaded 1 ROI"


def test_put_file_adds_the_extension_of_the_filter(bare_ui, monkeypatch, tmp_path):
    """uiputfile's dialog adds the chosen filter's extension to a name typed without one -- before
    Qt's own dialog checks for a file to overwrite (Export surface writes '<name>.obj', which the
    check on '<name>' would not have seen) --, and follows the filter the user picks."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.gui.dialogs import default_suffix
    spec = "Wavefront obj (*.obj);;STL (*.stl)"
    assert default_suffix(spec) == "obj" and default_suffix("*.mat") == "mat"
    assert default_suffix("Nifti files (*.img *.nii)") == "img"
    assert default_suffix("") == default_suffix("*") == default_suffix("*.*") == ""
    app = QtCore.QCoreApplication
    attr = QtCore.Qt.ApplicationAttribute.AA_DontUseNativeDialogs   # (Qt's own dialog: the case)
    was = app.testAttribute(attr)
    app.setAttribute(attr, True)
    try:
        dlg = bare_ui._save_dialog("Export surface to Wavefront obj file", str(tmp_path / "s.obj"),
                                   spec)
        assert dlg.defaultSuffix() == "obj"
        assert dlg.acceptMode() == QtWidgets.QFileDialog.AcceptMode.AcceptSave
        dlg.filterSelected.emit("STL (*.stl)")
        assert dlg.defaultSuffix() == "stl"
        dlg.deleteLater()
        monkeypatch.setattr(type(bare_ui), "_exec_save_dialog",
                            lambda self, d: (d.selectFile(str(tmp_path / "mysurf")), True)[1])
        out = bare_ui.put_file("Export surface to Wavefront obj file", str(tmp_path / "s.obj"),
                               spec)
        assert os.path.realpath(out) == os.path.realpath(str(tmp_path / "mysurf.obj"))
        monkeypatch.setattr(type(bare_ui), "_exec_save_dialog", lambda self, d: False)
        assert bare_ui.put_file("Export", str(tmp_path), spec) is None          # (cancelled)
    finally:
        app.setAttribute(attr, was)


@pytest.mark.session
def test_import_roi_note_does_not_wait(win, qtbot, monkeypatch):
    """File > ROI > Import with the verbose preference 'Yes': MATLAB's note in a message box that
    stays up -- not modal, as mrMsgBox's msgbox -- while the import goes on to its file dialog
    (cancelled here: 'No ROI selected')."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.core import prefs
    from mrpytools.roi import importold as IO
    prefs.set_pref("verbose", "Yes")
    seen = []

    def get_file(*a, **k):
        seen.append([b.informativeText() for b in getattr(win._ui, "_info_boxes", [])
                     if b.isVisible()])
        return None
    monkeypatch.setattr(win._ui, "get_file", get_file)
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec",
                        lambda self: pytest.fail("the importROI note must not be modal"))
    win._registered_actions["importROIMenuItem"].trigger()
    assert seen == [[IO.IMPORT_NOTE]]
    box = win._ui._info_boxes[-1]
    assert box.windowModality() == QtCore.Qt.WindowModality.NonModal
    box.close()


# ------------------------------------- File > Print... (mrPrint) and printing / saving figures
def _print_like_figure():
    """A figure as mrPrint builds it: a true-colour image (axis equal, off), a horizontal colour
    bar with a colormap of its own over 0..1, its own ticks and labels, a title above it, white
    on a black figure; a boxed label; one ROI line."""
    from mrpytools.plot.figure import Colorbar, FigureSpec, Image, Panel, Text, Trace
    img = np.zeros((40, 60, 3))
    img[:, :30, 0] = 1.0                                   # red left half, blue right half
    img[:, 30:, 2] = 1.0
    cb = Colorbar("southoutside", cmap=np.linspace(0, 1, 30).reshape(10, 3), limits=(0, 1),
                  ticks=[0, 0.5, 1, 1.5], ticklabels=["0", "3.14", "6.28", "out"],
                  title="ph", title_size=14, color=(1, 1, 1))
    label = Text(20, 15, "lV1", color=(1, 1, 1), halign="center", edgecolor=(1, 1, 0),
                 backgroundcolor=(0, 0, 0), fontsize=10)
    line = Trace(np.array([5.5, 5.5, np.nan, 5.5, 15.5]), np.array([5.5, 15.5, np.nan, 15.5, 15.5]),
                 "line", (1, 1, 0), width=2)
    panel = Panel(0, 0, title="s0123: print", title_color=(1, 1, 1), image=Image(img),
                  equal=True, axis_off=True, traces=[line], texts=[label], colorbar=cb)
    return FigureSpec("Print figure", 1, 1, [panel], font_size=16, bgcolor=(0, 0, 0))


def test_graph_window_draws_the_print_figure_and_saves_it(bare_ui, qtbot, tmp_path):
    """The print figure's pieces in a graph window: the figure's colour as the background, the
    title in its colour, the colour bar's own colormap, ticks (one beyond the bar not drawn),
    title and colour, the boxed label; the window's File menu (Save As..., Print..., Close
    Window); Save As as PDF, SVG and PNG (twice the window's pixels, the figure's colour)."""
    import pyqtgraph as pg
    from PySide6 import QtGui
    spec = _print_like_figure()
    h = bare_ui.show_figure(spec)
    w = h.window
    qtbot.waitUntil(w.isVisible, timeout=5000)
    qtbot.wait(200)
    assert w.layout_widget.backgroundBrush().color().getRgb()[:3] == (0, 0, 0)
    plot = w.plots[0]
    assert plot.titleLabel.text == "s0123: print"
    assert plot.titleLabel.opts["color"] == (255, 255, 255)
    bars = [it for it in w._items[0].items if isinstance(it, pg.PlotItem) and it is not plot]
    assert len(bars) == 1
    bar = bars[0]
    assert bar.titleLabel.text == "ph"
    ticks = bar.getAxis("bottom")._tickLevels
    assert [lab for _, lab in ticks[0]] == ["0", "3.14", "6.28"]          # 1.5 is off the bar
    assert bar.getAxis("bottom").textPen().color().getRgb()[:3] == (255, 255, 255)
    texts = [it for it in plot.items if isinstance(it, pg.TextItem)]
    assert len(texts) == 1
    t = texts[0]
    assert t.border.color().getRgb()[:3] == (255, 255, 0)
    assert t.fill.color().getRgb()[:3] == (0, 0, 0)
    assert t.textItem.font().pointSizeF() == 10.0
    # the File menu (and Quit, the application's: fixer FB2's)
    menu = next(a.menu() for a in w.menuBar().actions() if a.text() == "File")
    names = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert names[:3] == ["Save As...", "Print...", "Close Window"] and set(names[3:]) <= {"Quit"}
    assert w.print_action.shortcut() == QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Print)
    # saving
    pdf = w.save_figure(str(tmp_path / "fig.pdf"))
    assert open(pdf, "rb").read(5) == b"%PDF-"
    svg = w.save_figure(str(tmp_path / "fig.svg"))
    assert "<svg" in open(svg, encoding="utf-8", errors="replace").read()
    png = w.save_figure(str(tmp_path / "fig.png"))
    img = QtGui.QImage(png)
    vw, vh = w.layout_widget.width(), w.layout_widget.height()
    assert (img.width(), img.height()) == (2 * vw, 2 * vh)
    assert img.pixelColor(2, 2).getRgb()[:3] == (0, 0, 0)               # the figure's colour
    with pytest.raises(ValueError):
        w.save_figure(str(tmp_path / "fig.xyz"))
    h.close()


def test_graph_window_print_and_save_dialogs(bare_ui, qtbot, tmp_path, monkeypatch):
    """File > Print...: Qt's print dialog (replaced here by one that accepts, printing to a PDF
    file), then the figure on the page; Cancel prints nothing. File > Save As...: the file
    dialog (replaced), a name without an extension takes the chosen type's, and the next dialog
    starts in that folder."""
    from PySide6 import QtPrintSupport, QtWidgets
    from mrpytools.gui import graphwindow as G
    h = bare_ui.show_figure(_print_like_figure())
    w = h.window
    qtbot.waitUntil(w.isVisible, timeout=5000)
    out = tmp_path / "printed.pdf"
    answers = []

    class FakePrintDialog:
        def __init__(self, printer, parent=None):
            self.printer = printer

        def setWindowTitle(self, title):  # noqa: N802
            answers.append(title)

        def exec(self):
            if len(answers) > 1:
                return QtWidgets.QDialog.DialogCode.Rejected
            self.printer.setOutputFormat(QtPrintSupport.QPrinter.OutputFormat.PdfFormat)
            self.printer.setOutputFileName(str(out))
            return QtWidgets.QDialog.DialogCode.Accepted
    monkeypatch.setattr(QtPrintSupport, "QPrintDialog", FakePrintDialog)
    assert w.print_dialog() is True and answers == ["Print figure"]
    assert out.exists() and open(out, "rb").read(5) == b"%PDF-"
    assert w.print_dialog() is False                      # (the dialog cancelled)
    monkeypatch.setattr(G.GraphWindow, "last_save_dir", None)
    starts = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda parent, title, start, filters: (
                            starts.append(start), (str(tmp_path / "saved"), "PNG image (*.png)"))[1])
    path = w.save_dialog()
    assert path == str(tmp_path / "saved.png") and os.path.isfile(path)
    assert starts[0].endswith("Print figure.pdf")
    w.save_dialog()
    assert os.path.dirname(starts[1]) == str(tmp_path)
    h.close()


def test_save_figure_without_a_window(bare_ui, tmp_path):
    """gui/graphwindow.py save_figure: a FigureSpec drawn in a window that is never shown, and
    a shown figure's handle through its window."""
    from PySide6 import QtGui
    from mrpytools.gui.graphwindow import save_figure
    path = save_figure(_print_like_figure(), str(tmp_path / "off.png"), size=(400, 300))
    img = QtGui.QImage(path)
    assert img.width() == 800 and 500 < img.height() <= 600      # (a menu bar off macOS)
    h = bare_ui.show_figure(_print_like_figure())
    assert open(save_figure(h, str(tmp_path / "h.pdf")), "rb").read(5) == b"%PDF-"
    h.close()
    with pytest.raises(TypeError):
        save_figure(object(), str(tmp_path / "x.png"))


@pytest.mark.session
def test_file_print_item(win, qtbot, monkeypatch):
    """File > Print... (no shortcut: Cmd-P is ROI > Create > Polygon): mrPrint's dialog -- its
    rows for the flat map --, then the 'Print figure' in a graph window, a status message;
    Cancel shows nothing."""
    from mrpytools.core.paramsinfo import mr_params_default
    from mrpytools.plot import mrprint as MP
    file_menu = _top_menu(win, "File")
    act = next(a for a in file_menu.actions() if a.text() == "Print...")
    assert act.isEnabled() and act.shortcut().isEmpty()
    seen = []

    def dialog(title, info, defaults=None, **kw):
        seen.append((title, [r[0] for r in info]))
        return None if len(seen) > 1 else mr_params_default(info)
    monkeypatch.setattr(win._ui, "params_dialog", dialog)
    MP.reset_print_warning()
    act.trigger()
    qtbot.waitUntil(lambda: win._graph_win is not None and win._graph_win.isVisible(),
                    timeout=10000)
    assert seen[0][0] == "Print figure options" and "maskType" in seen[0][1]
    g = win._graph_win
    assert g.windowTitle() == "Print figure"
    assert g.spec.panels[0].image.data.shape == (361, 361, 3)
    assert win.statusBar().currentMessage().startswith("Print figure:")
    first = g.spec
    act.trigger()                                          # Cancel: nothing new
    assert win._graph_win.spec is first
    g.close()


def test_print_draws_at_the_printers_resolution(bare_ui, qtbot, tmp_path, monkeypatch):
    """print_view asks for 72 dpi (one window pixel a point) only when the printer is not at
    it, and draws at the resolution the printer has -- QPrinter.setResolution is a request,
    which macOS's print engine answers with the printer's nearest resolution --: pyqtgraph's
    symbols scaled by resolution/72. The print dialog's printer starts at the screen's
    resolution (ScreenResolution), not at the printer's highest."""
    from PySide6 import QtPrintSupport, QtWidgets
    from mrpytools.gui import graphwindow as G
    P = QtPrintSupport.QPrinter
    h = bare_ui.show_figure(_print_like_figure())
    w = h.window
    qtbot.waitUntil(w.isVisible, timeout=5000)
    scales = []
    real = G.render_view

    def spy(view, painter, target, bgcolor=None, *, scale=1.0):
        scales.append(scale)
        return real(view, painter, target, bgcolor, scale=scale)
    monkeypatch.setattr(G, "render_view", spy)

    class Stubborn(P):
        """A printer that keeps its own resolution (300 dpi) whatever it is asked."""
        def __init__(self, path, dpi):
            super().__init__(P.PrinterMode.HighResolution)
            self.setOutputFormat(P.OutputFormat.PdfFormat)
            self.setOutputFileName(path)
            P.setResolution(self, dpi)
            self.asked = []

        def setResolution(self, dpi):  # noqa: N802
            self.asked.append(dpi)
    stubborn = Stubborn(str(tmp_path / "p300.pdf"), 300)
    w.print_to(stubborn)
    assert stubborn.asked == [72] and scales[-1] == pytest.approx(300 / 72)
    assert open(tmp_path / "p300.pdf", "rb").read(5) == b"%PDF-"
    at72 = Stubborn(str(tmp_path / "p72.pdf"), 72)
    w.print_to(at72)
    assert at72.asked == [] and scales[-1] == 1.0          # (not asked again at 72)
    willing = P(P.PrinterMode.HighResolution)               # Qt's PDF engine takes the request
    willing.setOutputFormat(P.OutputFormat.PdfFormat)
    willing.setOutputFileName(str(tmp_path / "w.pdf"))
    w.print_to(willing)
    assert willing.resolution() == 72 and scales[-1] == 1.0
    seen = []

    class Dialog:
        def __init__(self, printer, parent=None):
            seen.append(printer.resolution())

        def setWindowTitle(self, title):  # noqa: N802
            pass

        def exec(self):
            return QtWidgets.QDialog.DialogCode.Rejected
    monkeypatch.setattr(QtPrintSupport, "QPrintDialog", Dialog)
    assert w.print_dialog() is False
    assert len(seen) == 1 and seen[0] <= 150                # (HighResolution: 600 or 1200)
    h.close()


def test_print_dialog_number_fields_refuse_values_out_of_range(qtbot):
    """mrPrint's rows in the parameter dialog, as mrParamsDialog's buttonHandler treats a
    number outside minmax (mrParamsDialog.m:575-597: the old value back, not clamped): Return
    in upSampleFactor (default 0, minmax [1 inf]) keeps 0 -- it became 1, upsampling the
    figure --; -1 typed in roiLineWidth gives the old 1 back -- it became 0, no ROIs --; in
    range a number is taken; upSampleFactor's up button steps to 1, its down button is greyed
    (a step below 1)."""
    from PySide6 import QtWidgets
    info = [["roiLineWidth", 1, "incdec=[-1 1]", "minmax=[0 inf]",
             "Line width for drawing ROIs. Set to 0 if you don't want to display ROIs."],
            ["upSampleFactor", 0, "type=numeric", "round=1", "incdec=[-1 1]", "minmax=[1 inf]",
             "How many to upsample image by."]]
    dlg = _glmv2_dialog(qtbot, info, title="Print figure options")
    up = dlg._rows["upSampleFactor"].findChild(QtWidgets.QLineEdit)
    width = dlg._rows["roiLineWidth"].findChild(QtWidgets.QLineEdit)
    assert up.text() == "0"
    up.editingFinished.emit()
    assert up.text() == "0" and dlg.values()["upSampleFactor"] == 0
    width.setText("-1")
    width.editingFinished.emit()
    assert width.text() == "1" and dlg.values()["roiLineWidth"] == 1
    width.setText("2.5")
    width.editingFinished.emit()
    assert dlg.values()["roiLineWidth"] == 2.5
    buttons = {b.text(): b for b in dlg._rows["upSampleFactor"].findChildren(QtWidgets.QToolButton)}
    assert not buttons["▼"].isEnabled() and buttons["▲"].isEnabled()
    buttons["▲"].click()
    assert dlg.values()["upSampleFactor"] == 1 and up.text() == "1"
    assert not buttons["▼"].isEnabled()
    up.setText("-2")
    up.editingFinished.emit()
    assert up.text() == "1" and dlg.values()["upSampleFactor"] == 1


# ==============================================================================================
# Edit > Scan > Edit Stimfile (plot/editstimfile.py; agent C1)
# ==============================================================================================
def _edit_stimfile_window(scan_win):
    """scan_win's session with the hand-worked stimfile of tests/test_editstimfile.py linked to
    scan 1 (Etc/s1.mat, in tmp_path), and the menu item triggered."""
    from test_editstimfile import write_tiny
    from mrpytools.core.view import view_set
    from mrpytools.plot import editstimfile as ES
    w, root = scan_win
    (root / "Etc").mkdir(exist_ok=True)
    write_tiny(root / "Etc" / "s1.mat")
    view_set(w.v, "auxParam", "stimFileName", "s1.mat", 1, 1)
    w._update_registered_actions()
    act = w._registered_actions["editStimfileMenuItem"]
    assert act.isEnabled()
    act.trigger()
    h = w._ui.current_figure(ES.WINDOW)
    assert h is not None and not h.closed
    dialogs = _visible_params_dialogs(w, "Edit Stimfile")
    assert len(dialogs) == 1
    ed = ES._OPEN
    assert ed is not None and ed.handle is h and ed.dialog is dialogs[0]
    return w, root, h, dialogs[0], ed


def test_edit_stimfile_window_and_dialog(scan_win, qtbot, monkeypatch):
    """Edit > Scan > Edit Stimfile: the 'editStimfile' window -- the volume row titled with the
    stimfile's description, its volumes numbered and volume 1 in red, the segment row -- and the
    modeless 'Edit Stimfile' dialog (the stimfile popup, volnum, three buttons). volnum 2 moves
    the red line; Delete volume redraws with one volume fewer; a click zooms every row (a double
    click shows the whole run again); Save answered No writes nothing, Yes renames the original
    to its backup and writes the edited stimfile; Export saves the variable to the file named;
    closing the window closes the dialog."""
    from PySide6 import QtWidgets
    from mrpytools.io.matfile import loadmat
    w, root, h, dlg, ed = _edit_stimfile_window(scan_win)
    gw = h.window
    qtbot.waitUntil(gw.isVisible, timeout=10000)
    assert len(gw.plots) == 2
    assert _title(gw.plots[0]).startswith("s1 (aTask.m, zTask.m) nVols: 2 (")
    assert _title(gw.plots[1]) == "Segment trace"
    assert [dlg._rows["stimFilename"].itemText(i)
            for i in range(dlg._rows["stimFilename"].count())] == ["s1"]
    assert [dlg._rows[n].text() for n in ("remove", "export", "save")] == [
        "Delete volume", "Export to base workspace", "Save stimfile"]
    edit = dlg._rows["volnum"].findChild(QtWidgets.QLineEdit)
    assert edit.text() == "1"
    edit.setText("2")
    edit.editingFinished.emit()
    assert ed.volnum == 2.0
    np.testing.assert_allclose(h.spec.panels[0].traces[1].x, [2.5, 2.5])
    dlg._rows["remove"].click()
    assert ed.stimfile[0].myscreen.volnum == 1.0
    qtbot.waitUntil(lambda: "nVols: 1 (" in _title(gw.plots[0]), timeout=5000)
    h.click(1, 4.0, 1.0)
    qtbot.waitUntil(lambda: abs(gw.plots[0].getViewBox().viewRange()[0][0] - 2.75) < 0.05,
                    timeout=5000)
    assert h.spec.panels[1].xlim == (2.75, 5.25)
    h.click(0, 4.0, 1.0, frozenset({"double"}))
    assert h.spec.panels[0].xlim == (0.0, 5.0)
    path = root / "Etc" / "s1.mat"
    before = path.read_bytes()
    monkeypatch.setattr(w._ui, "ask_question", lambda *a, **k: "No")
    dlg._rows["save"].click()
    assert path.read_bytes() == before and not list((root / "Etc").glob("s1_backup_*.mat"))
    monkeypatch.setattr(w._ui, "ask_question", lambda *a, **k: "Yes")
    dlg._rows["save"].click()
    backups = list((root / "Etc").glob("s1_backup_*.mat"))
    assert len(backups) == 1 and backups[0].read_bytes() == before
    assert loadmat(str(path))["myscreen"].volnum == 1.0
    out = root / "exported.mat"
    monkeypatch.setattr(w._ui, "put_file", lambda *a, **k: str(out))
    dlg._rows["export"].click()
    assert loadmat(str(out))["stimfile"].filename == str(path)
    gw.close()
    qtbot.waitUntil(lambda: not _visible_params_dialogs(w, "Edit Stimfile"), timeout=5000)
    assert ed.closed and h.closed


def test_edit_stimfile_ok_closes_and_no_stimfile_message(scan_win, qtbot):
    """The dialog's OK closes the window too (nothing saved); on a scan without a stimfile the
    item says MATLAB's '(editStimfile) No stimfiles to load' in the status bar and opens
    nothing."""
    from PySide6 import QtWidgets
    from mrpytools.core.view import view_set
    from mrpytools.plot import editstimfile as ES
    w, root, h, dlg, ed = _edit_stimfile_window(scan_win)
    bb = dlg.findChild(QtWidgets.QDialogButtonBox)
    bb.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
    qtbot.waitUntil(lambda: h.closed, timeout=5000)
    assert ed.closed and not _visible_params_dialogs(w, "Edit Stimfile")
    view_set(w.v, "curScan", 2)
    w._registered_actions["editStimfileMenuItem"].trigger()
    assert w.statusBar().currentMessage() == "(editStimfile) No stimfiles to load"
    assert ES._OPEN is None and w._ui.current_figure(ES.WINDOW) is None


# ==============================================================================================
# Edit > Scan > View in mlrVol (plot/mlrvol.py; agent C2)
# ==============================================================================================
def _mlrvol_dialog(parent, title):
    """The visible parameter dialog titled ``title`` -- or ``title: <file>``, as the viewer's
    dialogs are named after the image -- (parented to ``parent``, or any top-level one when
    ``parent`` is None)."""
    from PySide6 import QtWidgets
    from mrpytools.gui.paramsdialog import ParamsDialog
    pool = parent.findChildren(ParamsDialog) if parent is not None else [
        w for w in QtWidgets.QApplication.topLevelWidgets() if isinstance(w, ParamsDialog)]
    found = [d for d in pool if d.isVisible() and (d.windowTitle() == title
                                                   or d.windowTitle().startswith(title + ": "))]
    return found[0] if found else None


def _field(dlg, name):
    from PySide6 import QtWidgets
    w = dlg._rows[name]
    return w if isinstance(w, QtWidgets.QLineEdit) else w.findChild(QtWidgets.QLineEdit)


@pytest.mark.session
def test_view_in_mlrvol_item(win, qtbot, monkeypatch, session_dir):
    """Edit > Scan > View in mlrVol on the restored Averages scan: the figure -- three views of
    the middle voxel, titled '<file>: Sagittal (54x204)' ..., labelled by the qform's directions
    -- and the 'mlrVol coordinates' dialog (X, Y, Z, Volume, Value, the 'Mag' extra fields, the
    Animate buttons, Controls, Close). The mouse over a view fills the fields without moving the
    cursor; a click moves it; a frame typed redraws; Controls opens 'mlrVol Controls', whose Swap
    XY transforms the volume (the labels follow); Close closes everything. Nothing is written
    into the session."""
    pytest.importorskip("pyqtgraph")
    from pyqtgraph import ImageItem
    from mrpytools.plot import mlrvol as MV
    tseries = _example_tseries_file(session_dir)          # the restored Averages scan's file
    win._update_registered_actions()
    act = win._registered_actions["scanViewInMlrVolMenuItem"]
    assert act.isEnabled() and act.text() == "View in mlrVol"
    act.trigger()
    disp = MV.open_displays()[-1]
    h = disp.handle
    gw = h.window
    qtbot.waitUntil(gw.isVisible, timeout=10000)
    assert gw.windowTitle() == f"mlrVol: {tseries}"
    assert [_title(p) for p in gw.plots] == [
        f"{tseries}: Sagittal (54x204)",
        f"{tseries}: Coronal (168x204)",
        f"{tseries}: Axial (168x54)"]
    imgs = [[it for it in p.items if isinstance(it, ImageItem)][0].image for p in gw.plots]
    assert [i.shape for i in imgs] == [(204, 54, 3), (204, 168, 3), (54, 168, 3)]
    import html
    assert [html.unescape(gw.plots[1].getAxis(a).labelText) for a in ("bottom", "left")] == [
        "left <- X -> right", "inferior <- Y -> superior"]
    dlg = _mlrvol_dialog(win, "mlrVol coordinates")
    assert dlg is not None and dlg is disp.coord_dialog
    assert dlg.windowTitle() == f"mlrVol coordinates: {tseries}"
    assert [_field(dlg, n).text() for n in ("X", "Y", "Z", "Volume")] == ["84", "102", "27", "80"]
    assert _field(dlg, "Value").text() == "" and not _field(dlg, "Value").isEnabled()
    assert "Mag X" in dlg._rows and dlg._rows["animateVolume"].text() == "Animate Volume"
    # the mouse over the axial view: the fields follow, the cursor stays
    h.move(2, 40.0, 10.0)
    coord = disp.get_mouse_coord(3, 40.0, 10.0)
    assert _field(dlg, "X").text() == "%d" % coord[0] and _field(dlg, "Value").text() != ""
    assert disp.vol.coord[:3] == [84.0, 102.0, 27.0]
    h.click(2, 40.0, 10.0)
    assert disp.vol.coord[:3] == coord[:3]
    vol = _field(dlg, "Volume")
    vol.setText("5")
    vol.editingFinished.emit()
    assert disp.vol.coord[3] == 5.0 and len(disp.vol.data._kept) <= MV.FRAMES_KEPT
    # Controls, Swap XY
    dlg._rows["controls"].click()
    ctl = _mlrvol_dialog(win, "mlrVol Controls")
    assert ctl is not None and disp.controls_up
    labels = list(disp.vol.disp_axis_labels)
    ctl._rows["swapXY"].click()
    qtbot.waitUntil(lambda: disp.vol.data.shape[:2] == [204, 168], timeout=5000)
    assert disp.vol.disp_axis_labels != labels
    dlg._rows["close"].click()
    qtbot.waitUntil(lambda: h.closed, timeout=5000)
    assert disp.closed and _mlrvol_dialog(win, "mlrVol coordinates") is None
    assert _mlrvol_dialog(win, "mlrVol Controls") is None


def test_view_in_mlrvol_animation_and_window_close(scan_win, qtbot):
    """On a synthetic session: 'Animate Volume' steps the frame (drawn with drawnow, so a second
    press stops it); closing the figure's window closes its dialogs; a missing file says so in
    the status bar and opens nothing."""
    import os
    import time
    from PySide6 import QtCore
    from mrpytools.core.view import view_get
    from mrpytools.plot import mlrvol as MV
    w, root = scan_win
    w._registered_actions["scanViewInMlrVolMenuItem"].trigger()
    disp = MV.open_displays()[-1]
    gw = disp.handle.window
    qtbot.waitUntil(gw.isVisible, timeout=10000)
    dlg = _mlrvol_dialog(w, "mlrVol coordinates")
    steps = []
    disp.pause = lambda: steps.append(disp.vol.coord[3])
    button = dlg._rows["animateVolume"]
    t0 = time.monotonic()
    QtCore.QTimer.singleShot(400, button.click)                  # pressed again: stops
    QtCore.QTimer.singleShot(8000, lambda: setattr(disp, "animating", 0))   # (safety)
    button.click()
    assert time.monotonic() - t0 < 6, "the button did not stop the animation"
    assert disp.animating == 0 and steps and steps[-1] == disp.vol.coord[3]
    assert _field(dlg, "Volume").text() == "%d" % disp.vol.coord[3]
    gw.close()
    qtbot.waitUntil(lambda: disp.closed, timeout=5000)
    assert _mlrvol_dialog(w, "mlrVol coordinates") is None
    os.remove(view_get(w.v, "tseriesPathStr"))
    w._registered_actions["scanViewInMlrVolMenuItem"].trigger()
    assert w.statusBar().currentMessage().startswith("(mlrVol) Could not load")
    assert not MV.open_displays()


def test_mlrvol_two_volumes_window(bare_ui, qtbot):
    """mlrVol(d1, h1, d2, h2) (no menu item: from a script): two rows of views, the first with
    the second volume's hot overlay blended in (true colour), and the alignment Controls --
    Swap XY changes the vol2vol fields; Toggle overlay takes the overlay off."""
    pytest.importorskip("pyqtgraph")
    from pyqtgraph import ImageItem
    from mrpytools.io import mlrimage as mi
    from mrpytools.io.matfile import MatStruct
    from mrpytools.plot import mlrvol as MV

    def header(dim, q):
        h = MatStruct()
        h.dim = np.array([dim], dtype=float)
        h.qform, h.sform = q, q
        h.pixdim = np.array([[2.0, 2.0, 3.0]])
        return mi.is_header(h)[1]
    rng = np.random.default_rng(2)
    q1 = np.array([[-2., 0, 0, 10], [0, 2, 0, -20], [0, 0, 3, -30], [0, 0, 0, 1]])
    q2 = np.array([[-2., 0, 0, 12], [0, 2, 0, -18], [0, 0, 3, -30], [0, 0, 0, 1]])
    disp = MV.mlr_vol(rng.normal(100, 9, (12, 11, 7)), header([12, 11, 7], q1),
                      rng.normal(50, 5, (10, 9, 6)), header([10, 9, 6], q2), verbose=0,
                      showControls=1)
    gw = disp.handle.window
    qtbot.waitUntil(gw.isVisible, timeout=10000)
    assert len(gw.plots) == 6
    first = [it for it in gw.plots[0].items if isinstance(it, ImageItem)][0].image
    assert first.ndim == 3 and not np.all(first[..., 0] == first[..., 2])   # hot blended in
    ctl = _mlrvol_dialog(None, "mlrVol Controls")
    assert ctl is not None and "vol2vol" in ctl._rows and "toggleOverlay" in ctl._rows
    before = disp.vols[1].xform.copy()
    ctl._rows["swapXY"].click()
    assert not np.array_equal(disp.vols[1].xform, before)
    np.testing.assert_allclose(ctl.values()["vol2vol"], disp.vols[1].xform)
    ctl._rows["toggleOverlay"].click()
    assert disp.overlay_toggle_state == 0
    disp.close()
    assert disp.handle is None and _mlrvol_dialog(None, "mlrVol Controls") is None


def test_mlrvol_keys_and_arrows_in_its_dialogs(bare_ui, qtbot, tmp_path):
    """Real key presses in the viewer's modeless dialogs (MATLAB: Return in an edit box runs its
    callback only; a modeless mrParamsDialog has no key handler, mrParamsDialog.m:434-435): a
    coordinate typed into X with Return moves the cursor and the viewer stays open (Return used
    to click the dialog's OK, which closes the viewer); Esc in the field or on the dialog closes
    nothing; in 'mlrVol Controls' a clipPercent typed with Return applies and the Controls stay
    (Esc too). The X field's '▲' at the edge of the volume does nothing and the field keeps its
    number (incdecHandler's range check, mlrVol.m:213), also with matlab=True; '▼' steps. Two
    displays' dialogs are titled with their files."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.io import nifti
    from mrpytools.plot import mlrvol as MV
    K = QtCore.Qt.Key
    d = np.random.default_rng(5).normal(500, 60, (10, 12, 6)).astype(np.float32)
    q = np.array([[-2., 0, 0, 10], [0, 2, 0, -20], [0, 0, 3, -30], [0, 0, 0, 1]])
    paths = []
    for name in ("first.nii", "second.nii"):
        hdr = nifti.create_header(None, d)
        nifti.set_qform(hdr, q)
        hdr.qform_code = 1.0
        nifti.write_nifti(str(tmp_path / name), d, hdr)
        paths.append(str(tmp_path / name))

    def arrow(dlg, text):
        return [b for b in dlg._rows["X"].findChildren(QtWidgets.QToolButton)
                if b.text() == text][0]
    for matlab in (False, True):
        disp = MV.mlr_vol(paths[0], verbose=0, showControls=0, matlab=matlab)
        qtbot.waitUntil(disp.handle.window.isVisible, timeout=10000)
        dlg = disp.coord_dialog
        assert dlg.windowTitle() == "mlrVol coordinates: first.nii"
        x = _field(dlg, "X")
        x.selectAll()
        qtbot.keyClicks(x, "3")
        qtbot.keyClick(x, K.Key_Return)
        assert not disp.closed and dlg.isVisible() and disp.vol.coord[0] == 3.0, matlab
        for target in (x, dlg):
            qtbot.keyClick(target, K.Key_Escape)
            qtbot.keyClick(target, K.Key_Return)
            assert not disp.closed and dlg.isVisible(), (matlab, target)
        disp.set_coordinate(1, 10)
        arrow(dlg, "▲").click()                            # beyond X = 10: nothing
        assert disp.vol.coord[0] == 10.0 and x.text() == "10", matlab
        arrow(dlg, "▼").click()
        assert disp.vol.coord[0] == 9.0 and x.text() == "9", matlab
        dlg._rows["controls"].click()
        ctl = disp.controls_dialog
        assert ctl.windowTitle() == "mlrVol Controls: first.nii" and ctl.isVisible()
        clip = _field(ctl, "clipPercent")
        clip.selectAll()
        qtbot.keyClicks(clip, "2")
        qtbot.keyClick(clip, K.Key_Return)
        assert disp.clip_percent == 2.0 and ctl.isVisible() and disp.controls_up, matlab
        qtbot.keyClick(ctl, K.Key_Escape)
        assert ctl.isVisible() and disp.controls_dialog is ctl and not disp.closed
        disp.close()
        assert disp.closed and _mlrvol_dialog(None, "mlrVol coordinates") is None
        assert _mlrvol_dialog(None, "mlrVol Controls") is None
    a = MV.mlr_vol(paths[0], verbose=0, showControls=1)
    b = MV.mlr_vol(paths[1], verbose=0, showControls=1)
    titles = sorted(w.windowTitle() for w in (a.coord_dialog, a.controls_dialog,
                                              b.coord_dialog, b.controls_dialog))
    assert titles == ["mlrVol Controls: first.nii", "mlrVol Controls: second.nii",
                      "mlrVol coordinates: first.nii", "mlrVol coordinates: second.nii"]
    a.close()
    b.close()


# ---- makeFlat's 3-D viewer ----
def _radius_dialog(win):
    """makeFlat's open dialog 'Set parameters for flat patch' (mrFlatViewer's), or None."""
    from mrpytools.plot import viewers as VW
    dialogs = _params_dialogs(win, VW.RADIUS_DIALOG_TITLE)
    return dialogs[0] if dialogs else None


def _type_into(dlg, name, text):
    """Type ``text`` into the dialog's field ``name`` and commit it (editingFinished, as Return
    or leaving the field does: the field's callback runs)."""
    from PySide6 import QtWidgets
    w = dlg._rows[name]
    edit = w if isinstance(w, QtWidgets.QLineEdit) else w.findChild(QtWidgets.QLineEdit)
    edit.setText(text)
    edit.editingFinished.emit()
    return edit


def _example_flat_with_local_surfaces(win):
    """The restored flat base, its coordMap path set to the example subject's local surfRelax
    folder (in memory: the window is read-only). Returns the folder, or skips."""
    from mrpytools.core.view import view_get, view_set
    sr = _local_surfrelax()
    if sr is None:
        pytest.skip(NO_SURFRELAX)
    assert view_get(win.v, "baseName") == _example_anatomy_name(
        view_get(win.v, "homeDir"), "*_left_WM_Flat_77_44_114_Rad45.hdr")
    view_set(win.v, "baseCoordMapPath", sr)
    return sr


@pytest.mark.session
def test_make_flat_click_shows_mrflatviewer_beside_its_dialog(win, qtbot):
    """A click with makeFlat as the interrogator: mrFlatViewer's 3-D view of the patch opens
    beside the dialog 'Set parameters for flat patch', which floats (not Qt-modal) while the main
    window is disabled and the view stays usable; a radius typed renames the patch and cuts it
    again, an x typed snaps to the surface (integers, the name following), whichSurface 'Patch'
    shows the patch turned (switchToFlat: view(0, 0)); Cancel closes both and ends makeFlat --
    no job, no file."""
    from PySide6 import QtCore
    from mrpytools.plot import viewers as VW
    sr = _example_flat_with_local_surfaces(win)
    patch = _surfrelax_prefix(sr) + "_left_WM_Flat_%d_%d_%d_Rad45.off"   # makeFlat's name
    before = sorted(os.listdir(sr))
    row, col = _choose_make_flat(win)
    seen = {}

    def answer():
        dlg = _radius_dialog(win)
        if dlg is None:
            QtCore.QTimer.singleShot(200, answer)
            return
        try:
            h = win._ui.current_scene(VW.RADIUS_WINDOW)
            seen["shown"] = h is not None and h.window is not None and h.window.isVisible()
            seen["floating"] = (dlg.windowModality() == QtCore.Qt.WindowModality.NonModal,
                                win.isEnabled(), h.window.isEnabled())
            seen["outer"] = h.scene.items[0].vertices.shape == (140663, 3)
            _type_into(dlg, "radius", "45")
            v = dlg.values()
            seen["renamed"] = v["flatFileName"] == patch % (v["x"], v["y"], v["z"])
            _choose(dlg, "whichSurface", "Patch")
            cam = h.scene.camera
            n45 = h.scene.items[0].vertices.shape[0]
            seen["patch"] = (0 < n45 < 140663, cam.azimuth == 0.0, cam.elevation == 0.0,
                             cam.interactive, h.window.cam.interactive)
            typed = v["x"] + 10.4
            _type_into(dlg, "x", "%g" % typed)
            w = dlg.values()
            seen["snapped"] = (w["x"] != typed and w["x"] == round(w["x"]),
                               w["flatFileName"] == patch % (w["x"], w["y"], w["z"]))
            seen["scene"] = h.scene.items[0].vertices.shape[0] > 0
        finally:
            dlg.reject()
    QtCore.QTimer.singleShot(200, answer)
    win._mouse_clicked(row, col)
    assert seen == {"shown": True, "floating": (True, False, True), "outer": True,
                    "renamed": True, "patch": (True, True, True, True, True),
                    "snapped": (True, True), "scene": True}
    assert not win._jobs.busy and win._ui.current_scene(VW.RADIUS_WINDOW) is None
    assert win.isEnabled() and win._commands_running == 0
    assert sorted(os.listdir(sr)) == before


@pytest.mark.session
def test_make_flat_viewer_values_and_the_second_dialog(win, qtbot):
    """makeFlat on the restored flat base at MATLAB's click (78, 45, 115): the dialog opens with
    MATLAB's name and start point; radius 45 gives MATLAB's patch name (x<subject>_..._Rad45
    after fixBadChars); OK closes the viewer before makeFlat's second dialog, whose Cancel ends
    makeFlat (nothing written)."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.analysis import makeflat as MF
    from mrpytools.plot import viewers as VW
    sr = _example_flat_with_local_surfaces(win)
    prefix = _surfrelax_prefix(sr)                       # the subject's, in its file names
    before = sorted(os.listdir(sr))
    seen = {}

    def second():
        dialogs = _params_dialogs(win, "makeFlat")
        if not dialogs:
            QtCore.QTimer.singleShot(200, second)
            return
        seen["viewer closed"] = win._ui.current_scene(VW.RADIUS_WINDOW) is None
        dialogs[0].reject()

    def first():
        dlg = _radius_dialog(win)
        if dlg is None:
            QtCore.QTimer.singleShot(200, first)
            return
        v = dlg.values()
        seen["start"] = (v["x"], v["y"], v["z"], v["radius"], v["flatFileName"])
        _type_into(dlg, "radius", "45")
        seen["name"] = dlg.values()["flatFileName"]
        QtCore.QTimer.singleShot(200, second)
        dlg.findChild(QtWidgets.QDialogButtonBox).button(
            QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
    QtCore.QTimer.singleShot(200, first)
    assert MF.prepare_make_flat(win.v, base_coords=[78.0, 45.0, 115.0]) is None
    assert seen == {"start": (77.0, 44.0, 114.0, 75.0,
                              prefix + "_left_WM_Flat_77_44_114_Rad75.off"),
                    "name": prefix + "_left_WM_Flat_77_44_114_Rad45.off", "viewer closed": True}
    assert sorted(os.listdir(sr)) == before and win.isEnabled()


@pytest.mark.session
def test_make_flat_viewer_sliders_mouse_and_colourings(win, qtbot):
    """The rotate / tilt rows (MATLAB's sliders) turn the radius patch; a turn with the mouse
    moves them at the next edit; a new colouring shows the patch from above, y down (dispSurface's
    imagesc(0); MATLAB's View [0 90], YDir 'reverse', CameraUpVector [0 -1 0] in flatviewer_check
    part B: the same picture) until a slider moves; the 3-D anatomy and the ROIs draw; the window
    can be closed and comes back at the next edit (a port fix: MATLAB's figure(f) errors on the
    deleted figure)."""
    from PySide6 import QtCore
    from mrpytools.plot import viewers as VW
    _example_flat_with_local_surfaces(win)
    from mrpytools.analysis import makeflat as MF
    seen = {}

    def answer():
        dlg = _radius_dialog(win)
        if dlg is None:
            QtCore.QTimer.singleShot(200, answer)
            return
        try:
            h = win._ui.current_scene(VW.RADIUS_WINDOW)
            w = h.window
            _choose(dlg, "whichSurface", "Patch")
            _type_into(dlg, "rotate", "30")
            seen["rotated"] = (w.cam.azimuth, h.scene.camera.azimuth)
            w.cam.azimuth, w.cam.elevation = 10.0, 20.0     # as a drag with the mouse leaves it
            w._camera_released()
            _type_into(dlg, "tilt", "5")                    # the next edit shows the turn
            seen["after turn"] = (dlg.values()["rotate"], dlg.values()["tilt"],
                                  h.scene.camera.azimuth, h.scene.camera.elevation)
            _choose(dlg, "patchColoring", "Rostral in red")
            seen["top"] = (h.scene.camera.is_top_view, h.scene.ydir)
            _type_into(dlg, "rotate", "15")
            seen["turned again"] = (h.scene.camera.azimuth, h.scene.ydir)
            _choose(dlg, "whichSurface", "3D Anatomy")
            seen["anatomy"] = type(w._drawn[0].item).__name__
            dlg._rows["displayROIs"].click()
            _choose(dlg, "whichSurface", "Inner (White matter) surface")
            seen["rois"] = h.scene.items[0].vertices.shape == (140663, 3)
            w.close()
            _choose(dlg, "patchColoring", "Uniform")
            h2 = win._ui.current_scene(VW.RADIUS_WINDOW)
            seen["back"] = h2 is not None and h2 is not h and h2.window.isVisible()
        finally:
            dlg.reject()
    QtCore.QTimer.singleShot(200, answer)
    assert MF.prepare_make_flat(win.v, base_coords=[78.0, 45.0, 115.0]) is None
    assert seen == {"rotated": (-30.0, -30.0), "after turn": (-10.0, 5.0, 10.0, -5.0),
                    "top": (True, "reverse"), "turned again": (-15.0, "normal"),
                    "anatomy": "ImagePlane", "rois": True, "back": True}
    assert win._ui.current_scene(VW.RADIUS_WINDOW) is None


# ---- Concatenate: projectOutMeanVector ----
def _projection_rois(v):
    """Two ROIs in the scan's own voxels (the scan's xform): 'src' and 'tgt'."""
    from mrpytools.core.validate import isroi
    from mrpytools.core.view import view_get, view_set
    from mrpytools.io.matfile import MatStruct
    for name, vox in (("src", [(1, 1, 1), (2, 1, 1), (2, 2, 2)]), ("tgt", [(3, 4, 2), (4, 5, 3)])):
        c = np.array([[float(p[i]) for p in vox] for i in range(3)] + [[1.0] * len(vox)])
        roi = isroi(MatStruct(name=name, coords=c, color="red", sformCode=1.0,
                              voxelSize=np.asarray(view_get(v, "scanVoxelSize", 1),
                                                   float).reshape(1, 3),
                              xform=np.asarray(view_get(v, "scanXform", 1), float)))[1]
        view_set(v, "newROI", roi)


def _answer_lists(answers):
    """Answer QtUI's selectInList dialogs one after the other once each is up: ``answers`` a
    list of ('accept', rows) -- the 0-based rows chosen --, ('reject', ()) or ('close', ()).
    Returns the list of the titles seen, filled as the dialogs come."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.gui.dialogs import _ListDialog
    titles, done = [], set()

    def act():
        for w in QtWidgets.QApplication.topLevelWidgets():
            if isinstance(w, _ListDialog) and w.isVisible() and id(w) not in done:
                done.add(id(w))
                how, rows = answers.pop(0)
                titles.append(w.windowTitle())
                if how == "accept":
                    lst = w.findChild(QtWidgets.QListWidget)
                    lst.clearSelection()
                    for r in rows:
                        lst.item(r).setSelected(True)
                getattr(w, how)()
                if answers:
                    QtCore.QTimer.singleShot(20, act)
                return
        QtCore.QTimer.singleShot(20, act)
    QtCore.QTimer.singleShot(0, act)
    return titles


def test_concatenate_dialog_has_the_projection_checkbox(qtbot, tmp_path, monkeypatch):
    """The Concatenate dialog's last row: MATLAB's projectOutMeanVector checkbox (concatTSeries.m
    :74), unticked, with its help as tooltip; ticked, the dialog gives 1."""
    from PySide6 import QtWidgets
    from _session_factory import make_session
    from mrpytools.analysis.concat import concat_params_info
    from mrpytools.core.mlr import mlr
    from mrpytools.gui.paramsdialog import ParamsDialog
    rng = np.random.default_rng(1)
    v = make_session(str(tmp_path), [rng.normal(100, 5, (4, 5, 3, 8)).astype(np.float32)
                                     for _ in range(2)], monkeypatch=monkeypatch)
    try:
        info, defaults, _ = concat_params_info(v)
        dlg = ParamsDialog("Concatenate time series", info, defaults)
        qtbot.addWidget(dlg)
        box = dlg._rows["projectOutMeanVector"]
        assert isinstance(box, QtWidgets.QCheckBox) and not box.isChecked()
        assert box.toolTip().startswith("Project out a mean vector defined from one roi out of "
                                        "the data.")
        assert dlg.values()["projectOutMeanVector"] == 0
        box.setChecked(True)
        assert dlg.values()["projectOutMeanVector"] == 1
        dlg.reject()
    finally:
        mlr.reset()


def test_projection_lists_in_qt(qtbot, tmp_path, monkeypatch):
    """projectOutMeanVectorParams' two lists through QtUI: MATLAB's titles, 'Whole scan' first,
    nothing chosen at first; Cancel, the close button or OK with nothing chosen end it."""
    from PySide6 import QtWidgets
    from _session_factory import make_session
    from mrpytools.analysis import projection as P
    from mrpytools.core.mlr import mlr
    from mrpytools.core.ui import use_ui
    rng = np.random.default_rng(2)
    v = make_session(str(tmp_path), [rng.normal(100, 5, (4, 5, 3, 8)).astype(np.float32)],
                     monkeypatch=monkeypatch)
    try:
        _projection_rois(v)
        ui = QtUI(None)
        with use_ui(ui):
            titles = _answer_lists([("accept", (1,)), ("accept", (0, 2))])
            p = P.project_out_mean_vector_params(v)
            assert titles == [P.SOURCE_TITLE, P.TARGET_TITLE]
            assert list(np.ravel(p.sourceROI)) == ["src"] and p.targetROI is None
            for answers in ([("reject", ())], [("close", ())], [("accept", ())],
                            [("accept", (2,)), ("reject", ())]):
                _answer_lists(list(answers))
                assert P.project_out_mean_vector_params(v) is None, answers
        # the list's entries: 'Whole scan', then the view's ROIs, nothing chosen
        from mrpytools.gui.dialogs import _ListDialog
        seen = []

        def fake_exec(self):
            lst = self.findChild(QtWidgets.QListWidget)
            seen.append(([lst.item(i).text() for i in range(lst.count())],
                         [it.text() for it in lst.selectedItems()]))
            return 0
        monkeypatch.setattr(_ListDialog, "exec", fake_exec)
        with use_ui(ui):
            assert P.project_out_mean_vector_params(v) is None
        assert seen == [(["Whole scan", "src", "tgt"], [])]
    finally:
        mlr.reset()


def test_concatenate_item_projects_out_and_the_interrogator_draws(scan_win, qtbot, monkeypatch):
    """Analysis > Concatenate Time Series with the checkbox ticked: the scans' list, then the
    source and target lists (answered: src, Whole scan); the concatenation is made with
    concatInfo.projection, projectionAnal saved in its group; loaded there, its interrogator's
    figure (projectOutMeanVectorPlot) is drawn in a graph window with its legend."""
    from mrpytools.core.mlr import mlr
    from mrpytools.core.paramsinfo import defaults_of, note_dialog_end, parse_params_info
    from mrpytools.core.view import view_get, view_set
    from mrpytools.io.session import load_analysis_file
    from mrpytools.plot.interrogators import run_interrogator
    w, root = scan_win
    _projection_rois(w.v)
    asked = []

    def params_dialog(title, params_info, defaults=None, **kwargs):
        asked.append(title)
        values = defaults_of(parse_params_info(params_info))
        values.update(defaults or {})
        if title == "Set parameters":                  # (concatTSeries' dialog: MATLAB's title)
            values["projectOutMeanVector"] = 1
        note_dialog_end("ok")
        return values

    def select_from_list(title, items, preselected=None, **kwargs):
        asked.append(title)
        note_dialog_end("ok")
        return {"Select source roi(s) from which mean vector will be computed": [2],
                "Select target roi(s) from which mean vector will be projected out": [1]}.get(
                    title, [1, 2])
    monkeypatch.setattr(mlr.ui, "params_dialog", params_dialog)
    monkeypatch.setattr(mlr.ui, "select_from_list", select_from_list)
    w._update_registered_actions()
    act = w._registered_actions["concatTSeries"]
    assert act.isEnabled()
    act.trigger()
    assert asked == ["Set parameters", "Select Scans",
                     "Select source roi(s) from which mean vector will be computed",
                     "Select target roi(s) from which mean vector will be projected out"]
    assert w.statusBar().currentMessage() == "Concatenate time series done"
    path = root / "Concatenation" / "projectionAnal" / "projectionAnal.mat"
    assert path.is_file()
    g = view_get(w.v, "groupNum", "Concatenation")
    ci = view_get(w.v, "concatInfo", 1, g)
    assert ci.projection.shape == (1, 2) and ci.projection[0, 0].sourceName == "src"
    qtbot.waitUntil(lambda: "Concatenation" in [w.groupPopup.itemText(i)
                                                 for i in range(w.groupPopup.count())],
                    timeout=5000)
    # projectionAnal in the concatenation group, its interrogator in a graph window
    view_set(w.v, "curGroup", g)
    view_set(w.v, "newAnalysis", load_analysis_file(str(path)))
    view_set(w.v, "curOverlay", 1)
    spec = run_interrogator(w.v, "projectOutMeanVectorPlot", [2, 2, 2])
    assert spec.name == "projectOutMeanVectorPlot"
    h = w._ui.show_figure(spec)
    qtbot.waitUntil(lambda: h.window.isVisible(), timeout=5000)
    assert h.window.windowTitle() == "projectOutMeanVectorPlot"
    leg = h.window.plots[0].legend
    assert [label.text for _, label in leg.items] == ["tSeries (Scan 1)",
                                                      "Projection vector (Scan 1)",
                                                      "tSeries before projection (Scan 1)"]
    h.close()


# ------------- Motion Compensation's crop region and per-scan rows, Average Time Series' figure
# (analysis/averagegui.py, analysis/motioncompgui.py, plot/cropregion.py, gui/mcdialogs.py).
# Nothing here runs an analysis (the example session is not written): the commands are run with
# just_get_params, which shows the dialogs and returns what an analysis would be given.
def _answer_widgets_soon(win, cls, fn, tries=300):
    """Call ``fn(widget)`` once a visible ``cls`` widget (a child of ``win``) is up: the polls run
    in the event loop of the modal dialog that is waiting. Gives up after ``tries`` polls (30 ms)
    and then rejects any such widget, so that a test fails rather than hangs. Returns a list that
    holds one item once ``fn`` was called."""
    from PySide6 import QtCore
    from shiboken6 import isValid
    left, done = [tries], []

    def poll():
        if done or left[0] <= -100 or not isValid(win):
            return
        left[0] -= 1
        QtCore.QTimer.singleShot(30, poll)
        found = [w for w in win.findChildren(cls) if w.isVisible()]
        if left[0] < 0:
            for w in found:
                w.reject()
            return
        if found:
            done.append(1)
            fn(found[0])
    QtCore.QTimer.singleShot(0, poll)
    return done


def _use_raw_group(win):
    from mrpytools.core.view import view_get, view_set
    view_set(win.v, "curGroup", view_get(win.v, "groupNum", "Raw"))


@pytest.mark.session
def test_average_time_series_dialog_is_averagetseriesguis_figure(win, qtbot):
    """gui/mcdialogs.py AverageTSeriesDialog over AverageGuiModel (averageTSeriesGUI.fig): the
    controls top to bottom, the per-scan include / shift / reverse boxes follow the scan in the
    Scan box, '<' '>' step it (kept between 1 and nScans), Copy copies to every scan, a number
    typed and not committed is committed by the next button, Return commits and keeps the dialog
    open, Esc does nothing, 'New' in the group popup asks for a name (Cancel keeps the group),
    OK returns the params, Cancel and the close button return none."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.analysis.averagegui import AverageGuiModel
    from mrpytools.gui.mcdialogs import AverageTSeriesDialog
    model = AverageGuiModel("Raw")
    assert model.n_scans > 2
    names = []
    dlg = AverageTSeriesDialog(model, win, ask_name=lambda: names.pop(0) if names else None)
    qtbot.addWidget(dlg)
    dlg.show()
    assert dlg.windowTitle() == "averageTSeries" and dlg.isModal()
    labels = [w.text() for w in dlg.findChildren(QtWidgets.QLabel)]
    assert labels[:3] == ["ave group", "interpolation method", "base scan"] and "shift" in labels
    assert [dlg.ave_group_popup.itemText(i) for i in range(dlg.ave_group_popup.count())] == model.ave_groups
    assert dlg.ave_group_popup.currentText() == "Averages" and model.ave_groups[0] == "New"
    assert dlg.interp_popup.currentText() == "nearest"
    assert dlg.base_scan_popup.count() == model.n_scans and dlg.base_scan_popup.currentText() == "1"
    assert dlg.scan_edit.text() == "1" and dlg.include_box.isChecked() and dlg.shift_edit.text() == "0"
    assert not dlg.reverse_box.isChecked() and dlg.description_label.text() == model.description_text
    # scan 1: stepping back stays at 1; '>' goes to scan 2, whose boxes are its own
    dlg.back_button.click()
    assert dlg.scan_edit.text() == "1"
    dlg.forward_button.click()
    assert dlg.scan_edit.text() == "2"
    dlg.include_box.setChecked(False)
    dlg.reverse_box.setChecked(True)
    assert model.include[1] == 0 and model.reverse[1] == 1 and model.include[0] == 1
    # a shift typed and not committed (no Return): the '>' button commits it for scan 2
    dlg.shift_edit.selectAll()
    qtbot.keyClicks(dlg.shift_edit, "5")
    assert model.shift[1] == 0
    dlg.forward_button.click()
    assert model.shift[1] == 5 and dlg.scan_edit.text() == "3" and dlg.shift_edit.text() == "0"
    # Return in a number box commits it and the dialog stays; Esc does nothing
    dlg.shift_edit.selectAll()
    qtbot.keyClicks(dlg.shift_edit, "-2.6")
    qtbot.keyClick(dlg.shift_edit, QtCore.Qt.Key.Key_Return)
    assert dlg.isVisible() and model.shift[2] == -3 and dlg.shift_edit.text() == "-3"
    qtbot.keyClick(dlg, QtCore.Qt.Key.Key_Escape)
    assert dlg.isVisible() and not model.cancelled
    # a shift that is no number goes back to the old one
    dlg.shift_edit.selectAll()
    qtbot.keyClicks(dlg.shift_edit, "x")
    qtbot.keyClick(dlg.shift_edit, QtCore.Qt.Key.Key_Return)
    assert dlg.shift_edit.text() == "-3" and model.shift[2] == -3
    # the scan box: 99 is the last scan, text that is no number is scan 1
    dlg.scan_edit.selectAll()
    qtbot.keyClicks(dlg.scan_edit, "99")
    qtbot.keyClick(dlg.scan_edit, QtCore.Qt.Key.Key_Return)
    assert dlg.scan_edit.text() == str(model.n_scans) and dlg.isVisible()
    dlg.scan_edit.selectAll()
    qtbot.keyClicks(dlg.scan_edit, "abc")
    qtbot.keyClick(dlg.scan_edit, QtCore.Qt.Key.Key_Return)
    assert dlg.scan_edit.text() == "1"
    # the popups; 'New' with Cancel keeps the group, with a name adds and selects it
    dlg.interp_popup.setCurrentIndex(1)
    dlg.interp_popup.activated.emit(1)
    dlg.base_scan_popup.setCurrentIndex(2)
    dlg.base_scan_popup.activated.emit(2)
    dlg.ave_group_popup.setCurrentIndex(0)
    dlg.ave_group_popup.activated.emit(0)                   # (no name: Cancel)
    assert dlg.ave_group_popup.currentText() == "Averages"
    names.append("MyAverage")
    dlg.ave_group_popup.setCurrentIndex(0)
    dlg.ave_group_popup.activated.emit(0)
    assert dlg.ave_group_popup.currentText() == "MyAverage" and dlg.ave_group_popup.itemText(0) == "New"
    # Copy: scan 1's settings (included, no shift, no reverse) for every scan
    dlg.copy_button.click()
    assert model.include.tolist() == [1.0] * model.n_scans and model.shift.tolist() == [0.0] * model.n_scans
    dlg.include_box.setChecked(False)                          # scan 1 out of the average
    dlg.ok_button.click()
    p = model.params()
    assert dlg.result() == QtWidgets.QDialog.DialogCode.Accepted
    assert p.aveGroupName == "MyAverage" and p.interpMethod == model.interp_methods[1]
    assert p.baseScan == 3 and list(np.ravel(p.scanList)) == list(range(2, model.n_scans + 1))
    # Cancel, and the window's close button, give none
    for end in ("cancel", "close"):
        m2 = AverageGuiModel("Raw")
        d2 = AverageTSeriesDialog(m2, win)
        qtbot.addWidget(d2)
        d2.show()
        if end == "cancel":
            d2.cancel_button.click()
        else:
            d2.close()
        assert m2.cancelled and m2.params() is None and not d2.isVisible()


@pytest.mark.session
def test_average_time_series_command_shows_the_figure_modally(win, qtbot):
    """average_tseries (Analysis > Average Time Series asks for its params so) shows the figure
    through QtUI.average_gui and returns what the user set (just_get_params: nothing computed or
    written); Cancel gives none."""
    from mrpytools.analysis.average import average_tseries
    from mrpytools.gui.mcdialogs import AverageTSeriesDialog
    _use_raw_group(win)

    def set_scans(dlg):
        dlg.forward_button.click()
        dlg.include_box.setChecked(False)               # scan 2 out
        dlg.reverse_box.setChecked(True)                # (scan 2 only: it is not in the average)
        dlg.ok_button.click()
    done = _answer_widgets_soon(win, AverageTSeriesDialog, set_scans)
    p = average_tseries(win.v, just_get_params=True)
    assert done and 2 not in list(np.ravel(p.scanList)) and p.scanList[0, 0] == 1
    assert p.groupName == "Raw" and p.aveGroupName == "Averages"
    n = np.size(p.scanList)
    assert np.shape(p.shiftList) == (1, n) and np.shape(p.reverseList) == (1, n)
    assert not np.ravel(p.reverseList).any()
    done = _answer_widgets_soon(win, AverageTSeriesDialog, lambda dlg: dlg.cancel_button.click())
    assert average_tseries(win.v, just_get_params=True) is None and done


def _tile_centre(sel, k):
    geo = sel._geo
    r, c = divmod(k - 1, geo["n"])
    return c * geo["cell_w"] + (geo["tw"] + 1) / 2, r * geo["cell_h"] + (geo["th"] + 1) / 2


def _use_group_with_data(win, min_scans=2):
    """Put the window on the first group whose first ``min_scans`` scans have their files (the crop
    button reads the base scan's first frame): the example session's Raw and MotionComp groups list
    16 scans whose files are not in the work Mac's copy (only Averages and Retinotopy hold data;
    found 2026-12-01: the motion-comp tests failed on Raw with "File .../Raw/TSeries/... not
    found"). Returns the group's name; skips when no group qualifies."""
    import os
    from mrpytools.core.view import view_get, view_set
    for name in ("Raw", *[n for n in view_get(win.v, "groupNames") if n != "Raw"]):
        g = view_get(win.v, "groupNum", name)
        if g is None or view_get(win.v, "nScans", g) < min_scans:
            continue
        if all(os.path.isfile(view_get(None, "tseriesPath", s, g)) for s in range(1, min_scans + 1)):
            view_set(win.v, "curGroup", g)
            return name
    pytest.skip(f"no group of the example session has {min_scans} scans with their files")


@pytest.mark.session
def test_motion_comp_dialog_has_per_scan_rows_and_a_crop_region_button(win, qtbot):
    """motionCompGUImrParams in the real parameter dialog: 'Set crop region' (greyed until
    gradIntensityCorrection is ticked) opens the picker window beside the dialog, which stays
    usable; the scan selector shows each scan's include box, file name and description (the
    callbacks of analysis/motioncompgui.py through QtUI's field callbacks and params_set); the
    returned params hold the scans left ticked and the crop picked by clicks."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.analysis import motioncomp as mc
    from mrpytools.core.view import view_get
    from mrpytools.plot.cropregion import WINDOW_NAME
    group = _use_group_with_data(win)
    g = view_get(win.v, "groupNum", group)
    seen = {}

    def answer(dlg):
        rows = dlg._rows
        seen["order"] = [n for n in ("crop", "robust", "include", "scanNum", "tseriesfiles", "descriptions")
                         if n in rows]
        seen["main window disabled"] = not win.isEnabled()
        rows["gradIntensityCorrection"].setChecked(False)
        seen["crop off"] = not rows["crop"].isEnabled() and not rows["robust"].isEnabled()
        rows["gradIntensityCorrection"].setChecked(True)
        seen["crop on"] = rows["crop"].isEnabled() and rows["robust"].isEnabled()
        # scan 1 is shown; scan 2 next: its own file and description, its include box ticked
        seen["file 1"] = rows["tseriesfiles"].text()
        edit = rows["scanNum"].findChild(QtWidgets.QLineEdit)
        edit.selectAll()
        qtbot.keyClicks(edit, "2")
        qtbot.keyClick(edit, QtCore.Qt.Key.Key_Return)
        seen["file 2"] = rows["tseriesfiles"].text()
        seen["desc 2"] = rows["descriptions"].text()
        seen["include 2"] = rows["include"].isChecked()
        rows["include"].click()                              # scan 2 out
        seen["include 2 cleared"] = not rows["include"].isChecked()
        edit.selectAll()
        qtbot.keyClicks(edit, "1")
        qtbot.keyClick(edit, QtCore.Qt.Key.Key_Return)
        seen["include 1"] = rows["include"].isChecked() and rows["tseriesfiles"].text() == seen["file 1"]
        # the crop button: the picker opens (the dialog stays open), click through its steps
        rows["crop"].click()
        h = win._ui.current_figure(WINDOW_NAME)
        seen["picker"] = h is not None and h.spec.name == "Click on the first slice."
        seen["dialog open"] = dlg.isVisible() and not dlg._finished
        sel = h.spec.on_click.__self__
        n = sel.n_images
        seen["slice dim"], seen["n"] = sel.slice_dim, n
        h.click(0, *_tile_centre(sel, 2))
        h.click(0, *_tile_centre(sel, min(n, 4)))
        h.click(0, *_tile_centre(sel, 3))
        rows_, cols = sel.a_size
        h.click(0, 2.0, 3.0)
        h.click(0, float(cols - 1), float(rows_ - 2))
        seen["confirm"] = h.spec.name == "Confirm crop"
        h.click(1, 0.5, 0.5)                                  # Yes
        seen["picker closed"] = h.closed
        dlg.accept()
    pending = _answer_dialogs_soon(win, [("Set motionComp parameters", answer)])
    p = mc.motion_comp(win.v, just_get_params=True)
    assert not pending
    assert seen["order"] == ["crop", "robust", "include", "scanNum", "tseriesfiles", "descriptions"]
    assert seen["main window disabled"] and seen["crop off"] and seen["crop on"]
    assert seen["file 1"] == view_get(None, "tseriesFile", 1, g)
    assert seen["file 2"] == view_get(None, "tseriesFile", 2, g)
    assert seen["desc 2"].startswith(f"motion comp of {group} scan 2")
    assert seen["include 2"] and seen["include 2 cleared"] and seen["include 1"]
    assert seen["picker"] and seen["dialog open"] and seen["confirm"] and seen["picker closed"]
    assert 2 not in list(np.ravel(p.targetScans)) and 1 in list(np.ravel(p.targetScans))
    assert p.crop.shape == (2, 3) and p.gradIntensityCorrection == 1
    assert p.crop[:, seen["slice dim"]].tolist() == [2, min(4, seen["n"])]
    assert len(np.ravel(p.tseriesfiles)) == np.size(p.targetScans)


@pytest.mark.session
def test_motion_comp_dialog_cancel_closes_the_picker(win, qtbot):
    """Cancel with the crop picker still open ends the command and closes the picker window; so
    does OK (the crop it had is kept)."""
    from mrpytools.analysis import motioncomp as mc
    from mrpytools.plot.cropregion import WINDOW_NAME
    _use_group_with_data(win, min_scans=1)
    seen = {}

    def open_picker(dlg, end):
        dlg._rows["gradIntensityCorrection"].setChecked(True)
        dlg._rows["crop"].click()
        seen["h"] = win._ui.current_figure(WINDOW_NAME)
        getattr(dlg, end)()
    pending = _answer_dialogs_soon(win, [("Set motionComp parameters",
                                          lambda dlg: open_picker(dlg, "reject"))])
    assert mc.motion_comp(win.v, just_get_params=True) is None
    assert not pending and seen["h"] is not None and seen["h"].closed
    pending = _answer_dialogs_soon(win, [("Set motionComp parameters",
                                          lambda dlg: open_picker(dlg, "accept"))])
    p = mc.motion_comp(win.v, just_get_params=True)
    assert not pending and seen["h"].closed and p.crop is None


def test_crop_picker_window_clicks_reach_the_selector(bare_ui, qtbot):
    """plot/cropregion.py CropSelector in a real graph window: every step's window title (MATLAB's
    figure name), the clicks (through the handle; the graph window's own mouse mapping is
    tested with the graph windows), Yes ends and closes the window, and the window's close button
    ends the selection with no result."""
    from mrpytools.plot.cropregion import CropSelector, WINDOW_NAME
    vol = np.random.default_rng(0).random((12, 10, 6)) + 1.0
    done = []
    sel = CropSelector(vol, on_done=done.append)
    h = sel.start()
    qtbot.waitUntil(lambda: h.window.isVisible(), timeout=5000)
    w = h.window
    qtbot.waitUntil(lambda: w.windowTitle() == "Click on the first slice.", timeout=5000)
    h.click(0, *_tile_centre(sel, 2))
    h.click(0, *_tile_centre(sel, 5))
    qtbot.waitUntil(lambda: w.windowTitle() == "Click on an image to crop.", timeout=5000)
    h.click(0, *_tile_centre(sel, 3))
    qtbot.waitUntil(lambda: w.windowTitle() == "Crop the image.", timeout=5000)
    h.click(0, 3.0, 2.0)
    h.click(0, 8.0, 9.0)
    qtbot.waitUntil(lambda: w.windowTitle() == "Confirm crop", timeout=5000)
    h.click(1, 0.5, 0.5)
    assert h.closed and done and done[0].tolist() == [[2, 3, 2], [9, 8, 5]]
    sel2 = CropSelector(vol, on_done=done.append)
    h2 = sel2.start()
    qtbot.waitUntil(lambda: h2.window.isVisible(), timeout=5000)
    h2.window.close()
    assert done[-1] is None and sel2.finished
    assert bare_ui.current_figure(WINDOW_NAME) is None


# ------------- pRF analysis (v2): the plugin's menu item, the analysis in the background, the
# interrogator's figure, Display HDR (analysis/prf, plot/prfplot.py, plugins/pRFv2.py). The
# window is on a mini session cut from the 7T retinotopy session into tmp_path (the real session
# is only read; the analysis saves into the copy, so the window is a writable one: a read-only
# window refuses the analysis -- test_prf_refused_in_a_read_only_window).
@pytest.fixture
def prf_win(qtbot, tmp_path, prf_session_dir, monkeypatch):
    """A writable window on 12 voxels of the 7T session's Raw scan 1 with its stimfile, copied
    into tmp_path, the pRFv2 plugin registered before the window is built (as the GUI loads
    selected plugins at start), two worker processes."""
    from test_prf_driver import make_mini_session
    from mrpytools.core.mlr import mlr
    from mrpytools.core.prefs import set_pref
    from mrpytools.gui.mainwindow import MainWindow
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    set_pref("pRFNumWorkers", 2.0)
    dialogs = []
    monkeypatch.setattr(QtUI, "_exec_error_dialog",
                        lambda self, box: dialogs.append((box.windowTitle(), box.text(),
                                                          box.detailedText())))
    make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1,))
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    w.open_view()
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    yield w, tmp_path / "s"
    w.v = None
    mlr.reset()
    if dialogs:
        pytest.fail("error dialog(s) shown during the test:\n\n"
                    + "\n\n".join(f"[{t}] {x}\n{d}" for t, x, d in dialogs), pytrace=False)


def _run_prf_from_the_menu(w, qtbot, monkeypatch):
    """Analysis > pRF Analysis (v2) with the dialog answered (its defaults -- the HRF rows
    contingent on diffOfGamma [] as MATLAB's dialog gives them --, a quick prefit, quiet) and
    scan 1 chosen; waits until the analysis is installed."""
    from mrpytools.core.mlr import mlr
    from mrpytools.core.paramsinfo import defaults_of, note_dialog_end, parse_params_info
    from mrpytools.core.view import view_get
    asked = []

    def params_dialog(title, params_info, defaults=None, **kwargs):
        asked.append(title)
        values = defaults_of(parse_params_info(params_info))
        values.update(quickPrefit=1, verbose=0)
        note_dialog_end("ok")
        return values

    def select_from_list(title, items, preselected=None, **kwargs):
        asked.append(title)
        note_dialog_end("ok")
        return [1]
    monkeypatch.setattr(mlr.ui, "params_dialog", params_dialog)
    monkeypatch.setattr(mlr.ui, "select_from_list", select_from_list)
    w._update_registered_actions()
    act = w._registered_actions["pRF"]
    assert act.isEnabled() and act.text() == "pRF Analysis (v2)"
    act.trigger()
    qtbot.waitUntil(lambda: "pRF" in (view_get(w.v, "analysisNames") or []), timeout=120000)
    return asked


def test_prf_menu_item_runs_the_analysis(prf_win, qtbot, monkeypatch):
    """The plugin's item sits right after Correlation Analysis; it asks with 'Set pRF parameters'
    and selectScans' list, fits in the background (two worker processes) and installs the four
    overlays, saved into the session (its copy)."""
    w, root = prf_win
    labels = [a.text() for a in _top_menu(w, "Analysis").actions() if not a.isSeparator()]
    assert labels[labels.index("Correlation Analysis") + 1] == "pRF Analysis (v2)"
    asked = _run_prf_from_the_menu(w, qtbot, monkeypatch)
    assert asked == ["Set pRF parameters", "Choose scans"]
    qtbot.waitUntil(lambda: w.statusBar().currentMessage() == "pRF analysis (v2) done",
                    timeout=30000)
    qtbot.waitUntil(lambda: [w.overlayList.item(i).text()
                             for i in range(w.overlayList.count())]
                    == ["r2", "polarAngle", "eccentricity", "rfHalfWidth"], timeout=10000)
    assert (root / "Raw" / "pRFAnal" / "pRF.mat").is_file()


def test_prf_plot_interrogator_window(prf_win, qtbot, monkeypatch):
    """pRFPlot on a fitted voxel in a graph window: the time series, the RF, the HRF and five
    stimulus panels; a mouse move over the time series redraws the five panels. The RF and the
    stimulus panels right side up with the stimulus' y as labels (2026-12-09): their y axes not
    inverted, each image's first row (the lowest y) at stimY's first value -- at the bottom --,
    also in the five panels the mouse redraws (MATLAB's flipud in axis ij with matlab=True:
    tests/test_prf_gui_logic.py)."""
    from PySide6 import QtCore
    from pyqtgraph import ImageItem
    from mrpytools.core.view import view_get
    from mrpytools.plot.interrogators import run_interrogator
    w, _root = prf_win
    _run_prf_from_the_menu(w, qtbot, monkeypatch)
    d = view_get(w.v, "analysis").d[0, 0]
    dims = [int(q) for q in np.ravel(view_get(w.v, "scanDims", 1))[:3]]
    lin = int(np.ravel(d.linearCoords)[0]) - 1
    x, y, z = lin % dims[0] + 1, (lin // dims[0]) % dims[1] + 1, lin // (dims[0] * dims[1]) + 1
    spec = run_interrogator(w.v, "pRFPlot", [x, y, z])
    assert spec is not None and spec.name == "pRFPlot" and len(spec.panels) == 8
    h = w._ui.show_figure(spec)
    qtbot.waitUntil(lambda: h.window.isVisible(), timeout=5000)
    assert h.window.windowTitle() == "pRFPlot"
    sy = np.asarray(d.stimY, dtype=float)

    def check_upright(window):
        for k in [1] + list(range(3, 8)):                 # (the RF, the five stimulus panels)
            plot = window.plots[k]
            assert not plot.getViewBox().yInverted(), k
            (item,) = [it for it in plot.items if isinstance(it, ImageItem)]
            first_row = item.mapToView(QtCore.QPointF(0.5, 0.5))       # (row 1's centre)
            assert abs(first_row.y() - sy[0, 0]) < 1e-4 * max(1.0, abs(sy[0, 0])), k
    qtbot.wait(200)                                       # (the layout settles)
    check_upright(h.window)
    h.move(0, 90.0, float(np.mean(spec.panels[0].traces[1].y)))
    qtbot.waitUntil(lambda: h.spec.panels[-1].title == "t=90", timeout=5000)
    qtbot.waitUntil(lambda: h.window.spec is not None and h.window.spec.panels[-1].title
                    == "t=90", timeout=5000)
    check_upright(h.window)
    h.close()


def test_prf_display_hdr_window(bare_ui, qtbot):
    """pRFGUI's Display HDR: the named window 'pRFGUIDispHDR' with the normalised gamma."""
    from mrpytools.analysis.prf.gui import disp_hdr
    disp_hdr({"timelag": 1, "tau": 0.6, "exponent": 6, "diffOfGamma": 0})
    h = bare_ui.current_figure("pRFGUIDispHDR")
    qtbot.waitUntil(lambda: h is not None and h.window.isVisible(), timeout=5000)
    assert h.window.windowTitle() == "pRFGUIDispHDR"
    h.close()


def test_prf_dialog_lists_the_elliptical_rftype(qtbot):
    """pRFGUI's rfType popup: MATLAB's seven choices in its order, then mrPyTools' own
    'gaussian-elliptical' (2026-12-03) and 'divNorm-neural' (2026-12-04); 'gaussian' selected at
    first; the row's help (its tooltip) says what the extra choices are (gui.ELLIPTICAL_HELP:
    noise elongates its fits with every algorithm, the threshold from
    tools/prf_elliptical_recovery.py; gui.DIVNORM_NEURAL_HELP); choosing one sets the field."""
    from PySide6 import QtWidgets
    from mrpytools.analysis.prf import gui as G
    from mrpytools.gui.paramsdialog import ParamsDialog
    dlg = ParamsDialog(G.DIALOG_TITLE, G.fit_params_info(None), modal=False)
    qtbot.addWidget(dlg)
    dlg.show()
    combo = dlg._rows["rfType"]
    assert isinstance(combo, QtWidgets.QComboBox)
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "gaussian", "gaussian-hdr", "gaussian-css", "gaussian-diffs", "gaussian-divs",
        "gaussian-DoG-CSS", "divNorm", "gaussian-elliptical", "divNorm-neural"]
    assert combo.currentText() == "gaussian" and dlg.values()["rfType"] == "gaussian"
    assert G.ELLIPTICAL_HELP in combo.toolTip()
    assert "tools/prf_elliptical_recovery.py" in combo.toolTip()
    assert G.DIVNORM_NEURAL_HELP in combo.toolTip()
    for k, name in ((combo.count() - 2, "gaussian-elliptical"),
                    (combo.count() - 1, "divNorm-neural")):
        combo.setCurrentIndex(k)
        combo.activated.emit(k)
        assert dlg.values()["rfType"] == name
    dlg.close()


def test_prf_dialog_has_the_hrf_type_row(qtbot):
    """pRFGUI's port-only row hrfType (2026-12-03): a popup of 'canonical' (selected at first)
    and 'GLMsingle library', among pRFFit's rows right before the HDR's timelag (after
    timeShiftStimulus without a view); its tooltip is its help (gui.HRF_TYPE_HELP: GLMsingle's
    library, the choice per voxel); choosing the library sets the field."""
    from PySide6 import QtWidgets
    from mrpytools.analysis.prf import gui as G
    from mrpytools.gui.paramsdialog import ParamsDialog
    dlg = ParamsDialog(G.DIALOG_TITLE, G.fit_params_info(None), modal=False)
    qtbot.addWidget(dlg)
    dlg.show()
    names = list(dlg._rows)
    assert names.index("hrfType") == names.index("timelag") - 1
    assert names.index("hrfType") == names.index("timeShiftStimulus") + 1
    combo = dlg._rows["hrfType"]
    assert isinstance(combo, QtWidgets.QComboBox)
    assert [combo.itemText(i) for i in range(combo.count())] == ["canonical",
                                                                  "GLMsingle library"]
    assert combo.currentText() == "canonical" and dlg.values()["hrfType"] == "canonical"
    assert G.HRF_TYPE_HELP in combo.toolTip()
    combo.setCurrentIndex(1)
    combo.activated.emit(1)
    assert dlg.values()["hrfType"] == "GLMsingle library"
    dlg.close()


def test_prf_refused_in_a_read_only_window(qtbot, tmp_path, prf_session_dir, monkeypatch):
    """A window opened with --read-only: Analysis > pRF Analysis (v2) refuses before any dialog
    -- the status bar says why -- and nothing is computed or saved (the analysis would save its
    file into the session)."""
    from test_prf_driver import make_mini_session
    from mrpytools.analysis.prf.driver import READ_ONLY_MESSAGE
    from mrpytools.core.mlr import mlr
    from mrpytools.core.view import view_get
    from mrpytools.gui.mainwindow import MainWindow
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    dialogs = []
    monkeypatch.setattr(QtUI, "_exec_error_dialog",
                        lambda self, box: dialogs.append((box.windowTitle(), box.text())))
    root = tmp_path / "s"
    make_mini_session(str(root), prf_session_dir, scans=(1,))
    w = MainWindow(read_only=True)
    qtbot.addWidget(w)
    w.show()
    w.open_view()
    asked = []
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda title, *a, **k: asked.append(title))
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda title, *a, **k: asked.append(title))
    try:
        w._update_registered_actions()
        act = w._registered_actions["pRF"]
        assert act.isEnabled()
        act.trigger()
        qtbot.waitUntil(lambda: w.statusBar().currentMessage() == READ_ONLY_MESSAGE,
                        timeout=5000)
        assert asked == [] and dialogs == []
        assert "pRF" not in (view_get(w.v, "analysisNames") or [])
        assert not (root / "Raw" / "pRFAnal").exists()
    finally:
        w.v = None
        mlr.reset()


# ------------------------------------------------- --read-only: nothing is written (2026-12-02)
# A window opened read-only makes the session read-only (core/mlr.py mlr.read_only): the commands
# that would write refuse before they run -- no dialog, the status bar says why -- and the writers
# below them refuse whatever calls them (io/writeguard.py; tests/test_read_only.py). The win
# fixture's window is such a window, on the example session: every saver these tests could reach
# is replaced by a recorder too, so that nothing could be written even if a refusal failed.
def _allow_session_writes():
    """The read-only window of a test that runs a command which writes -- with every saver it
    reaches replaced by the test, or its dialog cancelled -- makes the session writable for that
    test (core/mlr.py ``mlr.read_only``, which the window set when it opened its view); the window
    keeps its own read_only, so closing it still saves no mrLastView.mat. The fixtures' close of
    the session clears the flag anyway (mlr.reset)."""
    from mrpytools.core.mlr import mlr
    mlr.read_only = False


def _record_dialogs(monkeypatch):
    """Every dialog the window's user interface could open, recorded instead (QtUI's services):
    the list of (service, title)."""
    asked = []
    for service in ("params_dialog", "select_from_list", "ask_question", "ask_params",
                    "get_file", "put_file", "get_directory", "info_dialog", "text_window"):
        monkeypatch.setattr(QtUI, service,
                            lambda self, *a, _s=service, **k: asked.append((_s, a[0] if a else None)))
    return asked


@pytest.mark.session
def test_read_only_window_refuses_the_analyses_before_any_dialog(win, qtbot, monkeypatch):
    """--read-only: Analysis > Correlation Analysis, GLM Analysis, GLM analysis (v2), Average
    Time Series, Time Series Statistics, Motion Compensation, Concatenate -- and pRF Analysis
    (v2) -- refuse before anything runs: no dialog, no driver called, nothing written, the status
    bar '<title>: not run -- the session is open read-only (--read-only) ...'; the items stay
    enabled (choosing one says why). Spike detection refuses only to compute (it saves); the
    items that only read run; a second window (New Window) of the session refuses too."""
    import importlib
    from mrpytools.core.mlr import mlr, read_only_message
    from mrpytools.plugins import pRFv2
    from mrpytools.plugins.builtin import spike_detection_writes
    from mrpytools.plugins.registry import menu_entry
    assert win.read_only and mlr.read_only                # (the window made the session so)
    ran = []
    for module, fn in (("analysis.coranal", "cor_anal"), ("analysis.glm", "event_related_glm"),
                       ("analysis.glmv2.analysis", "glm_analysis"),
                       ("analysis.average", "average_tseries"),
                       ("analysis.tsstats", "time_series_stats"),
                       ("analysis.motioncomp", "motion_comp"),
                       ("analysis.concat", "concat_tseries"),
                       ("analysis.eventrelated", "event_related"),
                       ("analysis.prf.driver", "pRF"),
                       ("plot.spikes", "spike_detection_command")):
        monkeypatch.setattr(importlib.import_module("mrpytools." + module), fn,
                            lambda *a, _n=fn, **k: ran.append(_n))
    monkeypatch.setattr("mrpytools.edit.filesave.save_analysis",
                        lambda *a, **k: ran.append("save_analysis"))
    monkeypatch.setattr("mrpytools.core.mlr.save_session", lambda *a, **k: ran.append("save"))
    asked = _record_dialogs(monkeypatch)
    win._update_registered_actions()
    for name in ("corAnal", "eventRelatedGlm", "glmAnalysis", "averageTSeries",
                 "timeSeriesStats", "motionComp", "concatTSeries", "eventRelated"):
        action = win._registered_actions[name]
        assert action.isEnabled(), name
        action.trigger()
        assert win.statusBar().currentMessage() == read_only_message(menu_entry(name).title), name
    pRFv2.register()                                       # (no item in this window: by name)
    win._run_registered("pRF")
    assert win.statusBar().currentMessage() == read_only_message("pRF analysis (v2)")
    assert ran == [] and asked == [] and not win._jobs.busy
    computes = spike_detection_writes(win.v)
    win._registered_actions["plotSpikeDetection"].trigger()
    if computes:
        assert ran == [] and win.statusBar().currentMessage() == \
            read_only_message("Spike detection")
    else:
        assert ran == ["spike_detection_command"]          # (a stored one is only shown)
    win._registered_actions["infoScanMenuItem"].trigger()  # (only reads: it runs)
    assert asked == [("params_dialog", "Scan info")]
    w2 = _new_window_from_menu(win)
    try:
        assert w2.read_only and mlr.read_only
        w2._run_registered("corAnal")
        assert w2.statusBar().currentMessage() == read_only_message("Correlation analysis")
        assert "cor_anal" not in ran
    finally:
        w2.close()


@pytest.mark.session
def test_read_only_window_refuses_its_own_writing_items_and_makeflat(win, qtbot, monkeypatch):
    """--read-only: every one of the window's own items that write into the session (the
    window's record of them, ``_session_actions``: File > Base anatomy / Analysis / Overlay /
    ROI > Save items, Write Readme.txt, Save mrSession, Edit > Edit mrSession, Edit > Group >
    New / Delete / Edit Group) refuses before its dialog -- the status bar says why, nothing
    runs; a click with the makeFlat interrogator refuses too (no job, no file). What they would
    run -- the window's command methods and the savers -- are recorders: nothing could be written
    even if a refusal failed. (Edit > Base Anatomy > Transforms > sform / base2scan are no longer
    among them: they change the base in memory, test_read_only_window_base_transforms_in_memory.)"""
    from mrpytools.core.mlr import mlr, read_only_message
    ran = []
    for target in ("mrpytools.edit.filesave.save_analysis", "mrpytools.edit.filesave.save_base",
                   "mrpytools.roi.commands.cmd_save_rois", "mrpytools.core.mlr.save_session",
                   "mrpytools.core.mrinit.mr_readme", "mrpytools.edit.objects.edit_session",
                   "mrpytools.edit.objects.new_group", "mrpytools.edit.objects.delete_group",
                   "mrpytools.edit.objects.edit_group", "mrpytools.analysis.makeflat.make_flat"):
        monkeypatch.setattr(target, lambda *a, _t=target, **k: ran.append(_t))
    for name in ("_file_command", "_roi_command", "_save_rois", "_save_session"):
        monkeypatch.setattr(win, name, lambda *a, _n=name, **k: ran.append(_n))
    asked = _record_dialogs(monkeypatch)
    titles = sorted(set(win._session_actions.values()))
    assert titles == sorted(["Delete group", "Edit group", "Edit mrSession", "New group",
                             "Save all analyses", "Save all overlays", "Save analysis",
                             "Save base anatomy", "Save mrSession", "Save overlay", "Save ROIs",
                             "Write Readme.txt"])
    assert len(win._session_actions) == 14                 # (Save ROIs: three items)
    for action, title in win._session_actions.items():
        assert action.isEnabled(), title
        win.statusBar().clearMessage()
        action.trigger()
        assert win.statusBar().currentMessage() == read_only_message(title), title
    assert ran == [] and asked == []
    # the makeFlat interrogator: refused at the click (not through _choose_make_flat, which
    # makes the session writable)
    from mrpytools.render.display import refresh_display
    q = refresh_display(win.v).roi[0]
    win._interrogate_action.trigger()
    win.interrogatorEdit.setText("makeFlat")
    win.interrogatorEdit.editingFinished.emit()
    assert win._interrogator == "makeFlat"
    win._mouse_clicked(int(q.x[0]), int(q.y[0]))
    assert win.statusBar().currentMessage() == read_only_message(
        "makeFlat", "it writes a flat patch into the surfaces' folder and installs it as a base")
    assert ran == [] and not win._jobs.busy and mlr.read_only
    win._interrogate_action.trigger()                      # (Interrogate Overlay off again)


@pytest.mark.session
def test_read_only_window_refuses_every_writer_of_the_registry(win, qtbot, monkeypatch):
    """--read-only: every registry entry marked ``writes_session`` (True: the analyses -- pRF
    (v2) too --, motion compensation, Apply MotionComp Transforms, Average, Concatenate, the
    imports that add scans or groups, Edit > Scan's writers) refuses before it runs: no dialog,
    nothing called (every entry's call is a recorder here), the status bar '<title>: not run --
    the session is open read-only ...'; the items stay enabled."""
    from mrpytools.core.mlr import read_only_message
    from mrpytools.plugins import pRFv2
    from mrpytools.plugins import registry as R
    pRFv2.register()                                       # (no item in this window: by name)
    ran = []
    monkeypatch.setattr(R.MenuEntry, "call", lambda self, *a, **k: ran.append(self.name))
    asked = _record_dialogs(monkeypatch)
    win._update_registered_actions()
    writers = [e for e in list(R.analysis_types()) + list(R.commands())
               if e.writes_session is True and e.run is not None]
    assert {e.name for e in writers} >= {"corAnal", "glmAnalysis", "pRF", "motionComp",
                                          "averageTSeries", "concatTSeries", "addScanMenuItem",
                                          "deleteScanMenuItem", "importGroupMenuItem"}
    for e in writers:
        action = win._registered_actions.get(e.name)
        win.statusBar().clearMessage()
        if action is not None:
            assert action.isEnabled(), e.name
            action.trigger()
        else:
            win._run_registered(e.name)
        assert win.statusBar().currentMessage() == read_only_message(e.title), e.name
    assert ran == [] and asked == [] and not win._jobs.busy and win.error_dialogs == []


def _ro_tree(root):
    """Every file and folder under ``root``: {relative path: (size, mtime_ns)} (as
    tests/test_read_only.py's _tree)."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            p = os.path.join(dirpath, name)
            st = os.lstat(p)
            out[os.path.relpath(p, root)] = (st.st_size, st.st_mtime_ns)
    return out


@pytest.fixture
def ro_scan_win(qtbot, tmp_path, monkeypatch):
    """scan_win's small synthetic session in tmp_path, in a read-only window: a refusal that
    failed would write into tmp_path, never into the example data. Error dialogs are recorded
    in ``w.error_dialogs`` (a test that leaves one there fails)."""
    from _session_factory import make_session
    from mrpytools.core.mlr import mlr
    from mrpytools.gui.mainwindow import MainWindow
    dialogs = []
    monkeypatch.setattr(QtUI, "_exec_error_dialog",
                        lambda self, box: dialogs.append((box.windowTitle(), box.text(), box.detailedText())))
    rng = np.random.default_rng(0)
    make_session(str(tmp_path), [rng.normal(100, 5, (4, 5, 3, 8)).astype(np.float32)
                                 for _ in range(2)], monkeypatch=monkeypatch)
    w = MainWindow(read_only=True)
    qtbot.addWidget(w)
    w.show()
    w.open_view()
    w.error_dialogs = dialogs
    yield w, tmp_path
    w.v = None
    mlr.reset()
    if dialogs:
        pytest.fail("error dialog(s) shown during the test:\n\n"
                    + "\n\n".join(f"[{t}] {x}\n{d}" for t, x, d in dialogs), pytrace=False)


def test_read_only_writer_refusal_is_a_status_bar_warning(ro_scan_win, qtbot, monkeypatch):
    """A refusal below the commands -- mlrVol's Save volume (Edit > Scan > View in mlrVol,
    Controls) aimed at a file inside the read-only session's folder: io/writeguard.py refuses
    in mlrImageSave -- arrives as a warning in the status bar ('saved.nii: not written -- the
    session is open read-only ...', no '(uncaught exception)'), not as an error dialog, and
    nothing is written."""
    from mrpytools.core.mlr import mlr
    from mrpytools.plot import mlrvol as MV
    w, root = ro_scan_win
    assert w.read_only and mlr.read_only
    target = root / "Raw" / "TSeries" / "saved.nii"
    monkeypatch.setattr(w._ui, "put_file", lambda *a, **k: str(target))
    w._update_registered_actions()
    w._registered_actions["scanViewInMlrVolMenuItem"].trigger()
    disp = MV.open_displays()[-1]
    qtbot.waitUntil(disp.handle.window.isVisible, timeout=10000)
    dlg = _mlrvol_dialog(w, "mlrVol coordinates")
    assert dlg is not None
    try:
        dlg._rows["controls"].click()
        ctl = _mlrvol_dialog(w, "mlrVol Controls")
        assert ctl is not None
        before = _ro_tree(root)
        w.statusBar().clearMessage()
        ctl._rows["save"].click()
        qtbot.waitUntil(lambda: w.statusBar().currentMessage().startswith(
            "saved.nii: not written -- the session is open read-only (--read-only)"),
            timeout=5000)
        assert "uncaught" not in w.statusBar().currentMessage()
        assert w.error_dialogs == [] and not target.exists() and _ro_tree(root) == before
    finally:
        dlg._rows["close"].click()
    qtbot.waitUntil(lambda: disp.closed, timeout=5000)


@pytest.mark.session
def test_read_only_window_view_modify_params_shows_and_refuses_recompute(win, qtbot,
                                                                         monkeypatch):
    """--read-only, View/Modify Params & Recompute on the restored corAnal (the main session's
    call of 2026-12-02, open to the user's veto): the corAnal dialog opens with the analysis'
    parameters; OK is refused before anything is computed -- the status bar 'View/Modify Params
    & Recompute: Correlation analysis not recomputed -- the session is open read-only ...', no
    job, nothing saved, the analysis unchanged --; Cancel cancels quietly."""
    from mrpytools.core.view import view_get
    from mrpytools.plugins import registry as R
    ran = []
    monkeypatch.setattr("mrpytools.edit.filesave.save_analysis",
                        lambda *a, **k: ran.append("save_analysis"))
    monkeypatch.setattr("mrpytools.core.mlr.save_session", lambda *a, **k: ran.append("save"))
    asked = _record_dialogs(monkeypatch)
    shown = []
    monkeypatch.setattr(QtUI, "coranal_dialog",
                        lambda self, group, params: shown.append(params) or params)
    analysis = view_get(win.v, "analysis")
    assert analysis.type == "corAnal"
    win._update_registered_actions()
    action = win._registered_actions["recomputeAnalysis"]
    assert action.isEnabled()
    win.statusBar().clearMessage()
    action.trigger()
    assert len(shown) == 1 and shown[0].groupName == "Averages"
    assert win.statusBar().currentMessage() == R.recompute_read_only_message(
        "Correlation analysis")
    assert not win._jobs.busy and ran == [] and asked == [] and win.error_dialogs == []
    assert view_get(win.v, "analysis") is analysis
    monkeypatch.setattr(QtUI, "coranal_dialog",
                        lambda self, group, params: shown.append(params))       # (Cancel)
    win.statusBar().clearMessage()
    action.trigger()
    assert len(shown) == 2 and win.statusBar().currentMessage() == ""
    assert not win._jobs.busy and ran == [] and win.error_dialogs == []


@pytest.mark.session
def test_read_only_window_base_transforms_in_memory(win, qtbot, monkeypatch):
    """--read-only, Edit > Base Anatomy > Transforms > sform and base2scan (the main session's
    call of 2026-12-02, open to the user's veto): the dialogs and the question run, the base --
    the view's, not mrSession.mat's -- changes in memory as Paste sform's does, MATLAB's
    incidental save of mrSession.mat is skipped (a recorder here: not called) and the status bar
    says that nothing was saved. (Edit > Scan > Transforms, whose change is mrSession.mat's,
    stays refused: test_read_only_window_refuses_every_writer_of_the_registry.)"""
    from mrpytools.core.view import view_get
    from mrpytools.edit import transforms as TR
    saved = []
    monkeypatch.setattr(TR, "save_session", lambda *a, **k: saved.append(1))
    new = np.array(view_get(win.v, "baseSform"), dtype=float)
    new[:3, 3] += [1.0, 2.0, 3.0]
    b2s = np.array(view_get(win.v, "base2scan"), dtype=float)
    answers = {"baseSform": {"sform": new}, "base2scan transformation": {"base2scan": b2s}}
    titles = []

    def dialog(title, info, defaults=None, **k):
        titles.append(title)
        values = {r[0]: r[1] for r in info}
        values.update(answers.get(title, {}))
        return values
    monkeypatch.setattr(win._ui, "params_dialog", dialog)
    monkeypatch.setattr(win._ui, "ask_question", lambda question, choices, default=None: "Yes")
    xf = _submenu(_submenu(_top_menu(win, "Edit"), "Base Anatomy"), "Transforms")
    by_text = {a.text(): a for a in xf.actions()}
    assert not any(a in win._session_actions for a in by_text.values())
    by_text["sform"].trigger()
    np.testing.assert_array_equal(view_get(win.v, "baseSform"), new)
    message = win.statusBar().currentMessage()
    assert message.startswith("Changed the sform of ") and TR.READ_ONLY_NOT_SAVED in message
    by_text["base2scan"].trigger()
    assert TR.READ_ONLY_NOT_SAVED in win.statusBar().currentMessage()
    assert titles == ["baseSform", "base2scan transformation"] and saved == []
    assert win.error_dialogs == []


# -------------------------------------------- mrInit's dialogs and `mrpytools init` (2026-12-04)
# core/mrinit.py MrInitGroupDialog in the real parameter dialog, gui/paramsdialog.py's commit of
# a text typed and not committed before a button acts, gui/initapp.py end to end. Synthetic
# sessions in tmp_path only (tests/test_mrinit.py _init_session: three scans of 6, 8 and 10
# frames, two mgl stimfiles matched to scans 1 and 2).
def _mrinit_rows(dlg):
    """mrInit's group dialog's widgets: its rows, scanNum's field, scanNum's '▼' and '▲'."""
    from PySide6 import QtWidgets
    [(_, dec, inc)] = dlg._arrows["scanNum"]
    return dict(dlg._rows), dlg._rows["scanNum"].findChild(QtWidgets.QLineEdit), dec, inc


def _key_into(qtbot, edit, text, commit=True):
    """Type ``text`` into ``edit`` as a user does -- the focus in the field, its text replaced --
    and commit it with Return (``commit``), or leave it typed and not committed. (Not
    ``_type_into``: that name is the radius dialog's helper above, which a second definition
    would replace for every test of the module -- tests/test_hygiene.py.)"""
    from PySide6 import QtCore
    edit.setFocus()
    edit.selectAll()
    qtbot.keyClicks(edit, text)
    if commit:
        qtbot.keyClick(edit, QtCore.Qt.Key.Key_Return)


def _choose_in(combo, text):
    """Pick ``text`` in a popup as a user does (the dialog listens to 'activated'). (Not
    ``_choose``: the scene tests' helper of that name takes the dialog and the row.)"""
    i = combo.findText(text)
    assert i >= 0, text
    combo.setCurrentIndex(i)
    combo.activated.emit(i)


def test_mrinit_group_dialog_shows_each_scan_and_runs_mrinits_callbacks(bare_ui, qtbot, tmp_path,
                                                                        monkeypatch):
    """mrInit's 'Choose group parameters' in the real dialog (QtUI.ask_params with core/mrinit.py
    MrInitGroupDialog's rows), reached through mr_init as `mrpytools init` reaches it: scanNum's
    arrows show each scan's name, totalFrames, description, nFrames, junkFrames and stimfile
    (scanNum's field, name and totalFrames greyed; the arrows off at the ends); a description
    typed and committed with Return for scan 1 (the dialog stays open) is there again after
    scans 2 and 3; a junkFrames edit sets nFrames; 'Copy parameters' copies scan 1's description
    and junkFrames to the scan chosen in the list (select_from_list replaced) -- its nFrames from
    its own totalFrames, its stimfile not --; OK gives every scan's values."""
    from mrpytools.core.mrinit import MrInitGroupDialog, SESSION_DIALOG_TITLE, mr_init
    from test_mrinit import S1, S2, _init_session
    root = _init_session(tmp_path / "s")
    chosen = []
    monkeypatch.setattr(bare_ui, "select_from_list",
                        lambda title, items, preselected=None, default=None:
                        chosen.append((title, list(items))) or [3])
    seen = {}

    def answer(dlg):
        rows, scan, dec, inc = _mrinit_rows(dlg)

        def shown():
            return (scan.text(), rows["name"].text(), rows["totalFrames"].text(),
                    rows["description"].text(), rows["nFrames"].text(),
                    rows["junkFrames"].text(), rows["stimFile"].currentText())
        seen["rows"] = list(rows)
        seen["greyed"] = (not scan.isEnabled(), not rows["name"].isEnabled(),
                          not rows["totalFrames"].isEnabled(), rows["description"].isEnabled(),
                          rows["junkFrames"].isEnabled())
        seen["1"] = shown()
        seen["arrows at 1"] = (dec.isEnabled(), inc.isEnabled())
        _key_into(qtbot, rows["description"], "rings")
        seen["open after Return"] = dlg.isVisible() and not dlg._finished
        _key_into(qtbot, rows["junkFrames"], "2")
        seen["1 edited"] = shown()
        inc.click()
        seen["2"] = shown()
        inc.click()
        seen["3"] = shown()
        seen["arrows at 3"] = (dec.isEnabled(), inc.isEnabled())
        dec.click()
        dec.click()
        seen["1 again"] = shown()
        rows["copy"].click()
        inc.click()
        inc.click()
        seen["3 copied"] = shown()
        dlg.accept()
    pending = _answer_dialogs_soon(None, [(SESSION_DIALOG_TITLE, lambda dlg: dlg.accept()),
                                          (MrInitGroupDialog.TITLE, answer)])
    sp, gp = mr_init(home_dir=root, just_get_params=True)
    assert not pending
    assert seen["rows"] == ["scanNum", "name", "totalFrames", "description", "nFrames",
                            "junkFrames", "stimFile", "copy"]
    assert seen["greyed"] == (True, True, True, True, True)
    assert seen["1"] == ("1", "run01.nii", "6", "", "6", "0", S1)
    assert seen["arrows at 1"] == (False, True) and seen["open after Return"]
    assert seen["1 edited"] == ("1", "run01.nii", "6", "rings", "4", "2", S1)
    assert seen["2"] == ("2", "run02.nii", "8", "", "8", "0", S2)
    assert seen["3"] == ("3", "run03.nii", "10", "", "10", "0", "None")
    assert seen["arrows at 3"] == (True, False)
    assert seen["1 again"] == ("1", "run01.nii", "6", "rings", "4", "2", S1)
    assert chosen == [("Copy parameters to scans:", ["run01.nii", "run02.nii", "run03.nii"])]
    assert seen["3 copied"] == ("3", "run03.nii", "10", "rings", "8", "2", "None")
    assert sp["subject"] == "" and gp["scanNum"] == 3.0
    assert gp["description"] == ["rings", "", "rings"] and gp["stimFile"] == [S1, S2, "None"]
    np.testing.assert_array_equal(gp["junkFrames"], [[2, 0, 2]])
    np.testing.assert_array_equal(gp["nFrames"], [[4, 8, 8]])
    np.testing.assert_array_equal(gp["totalFrames"], [[6, 8, 10]])
    assert gp["copy"] == "" and not os.path.exists(os.path.join(root, "mrSession.mat"))


def test_mrinit_group_dialog_keeps_a_description_typed_and_not_committed(bare_ui, qtbot,
                                                                         monkeypatch):
    """A description typed and not committed -- no Return, the field keeps the focus, as when the
    user types and then clicks a button, which on macOS takes no focus -- is committed before
    scanNum's arrow acts (gui/paramsdialog.py _commit_pending), so it stays scan 1's; and before
    'Copy parameters' acts, so it is what is copied."""
    from mrpytools.core.mrinit import MrInitGroupDialog
    from test_mrinit import _group_dialog
    monkeypatch.setattr(bare_ui, "select_from_list",
                        lambda title, items, preselected=None, default=None: [2, 3])
    d = _group_dialog()
    seen = {}

    def answer(dlg):
        rows, scan, dec, inc = _mrinit_rows(dlg)
        desc = rows["description"]
        _key_into(qtbot, desc, "typed for scan 1", commit=False)
        seen["pending"] = (desc.isModified(), dlg.values()["description"],
                           dlg.focusWidget() is desc)
        inc.click()
        seen["2"] = (scan.text(), desc.text())
        dec.click()
        seen["1"] = (scan.text(), desc.text())
        _key_into(qtbot, desc, "copied", commit=False)
        rows["copy"].click()
        seen["after copy"] = (desc.text(), desc.isModified())
        inc.click()
        seen["2 copied"] = desc.text()
        dlg.accept()
    pending = _answer_dialogs_soon(None, [(MrInitGroupDialog.TITLE, answer)])
    out = bare_ui.ask_params(MrInitGroupDialog.TITLE, d.rows(), d.defaults())
    assert not pending and out is not None
    d.finish(out)
    assert seen["pending"] == (True, "", True)
    assert seen["2"] == ("2", "") and seen["1"] == ("1", "typed for scan 1")
    assert seen["after copy"] == ("copied", False) and seen["2 copied"] == "copied"
    assert d.params()["description"] == ["copied", "copied", "copied"]


def test_params_dialog_commits_pending_text_before_ok_and_push_buttons(bare_ui, qtbot):
    """gui/paramsdialog.py _commit_pending in a modeless dialog (a callback: MATLAB's
    mrParamsDialog driving a figure): with nothing typed and not committed, a push button, an
    arrow and OK call nothing more and change nothing (also with the focus in a field showing
    None as ''); text typed and not committed reaches the dialog's callback once before a push
    button reads it, and before OK's callback reads the values (which it did before the dialog's
    hide committed the field); a number typed into a field and not committed is what its own
    arrow steps from (one callback)."""
    from PySide6 import QtWidgets
    from mrpytools.gui.dialogs import _live_widget
    calls, oks, pushed = [], [], []
    dlg = bare_ui.params_dialog("pending edits", [
        ["text", "a", "type=string"],
        ["blank", None, "type=string"],
        ["n", 1.0, "incdec=[-1 1]"],
        ["push", 0, "type=pushbutton", "buttonString=push it", "callback",
         lambda values: pushed.append(values["text"]), "passParams=1"]],
        callback=lambda values: calls.append((values["text"], values["n"])),
        ok_callback=lambda values: oks.append((values["text"], values["n"])))
    try:
        qtbot.waitUntil(dlg.isVisible, timeout=5000)
        edit, blank = dlg._rows["text"], dlg._rows["blank"]
        number = dlg._rows["n"].findChild(QtWidgets.QLineEdit)
        [(_, dec, inc)] = dlg._arrows["n"]
        push = dlg._rows["push"]
        ok = dlg.findChild(QtWidgets.QDialogButtonBox).button(
            QtWidgets.QDialogButtonBox.StandardButton.Ok)
        edit.setFocus()
        push.click()                                  # (nothing pending: nothing more)
        inc.click()
        blank.setFocus()
        push.click()
        assert pushed == ["a", "a"] and calls == [("a", 2.0)]
        assert dlg.values()["blank"] is None
        _key_into(qtbot, edit, "b", commit=False)
        push.click()
        assert pushed == ["a", "a", "b"] and calls == [("a", 2.0), ("b", 2.0)]
        _key_into(qtbot, edit, "c")                   # (committed with Return: nothing pending)
        push.click()
        inc.click()
        assert pushed[-1] == "c" and calls[2:] == [("c", 2.0), ("c", 3.0)]
        _key_into(qtbot, number, "7", commit=False)   # (its own arrow reads the text typed)
        inc.click()
        assert calls[4:] == [("c", 8.0)] and number.text() == "8"
        _key_into(qtbot, edit, "d", commit=False)
        ok.click()
        assert calls[5:] == [("d", 8.0)] and oks == [("d", 8.0)]
    finally:
        if _live_widget(dlg) is not None and dlg.isVisible():
            dlg.reject()


def test_mrpytools_init_end_to_end(qtbot, tmp_path, monkeypatch, capsys):
    """`mrpytools init` (gui/initapp.py main) with both of mrInit's dialogs answered as a user
    would: the session written equals the one the scripted route (mr_init(sp, gp)) writes for the
    same answers, Readme.txt too; the last line on stdout names the file, its 3 scans and the
    command that opens it; exit status 0. Cancel in the group dialog: nothing written,
    'Cancelled', exit status 1."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.core.mrinit import MrInitGroupDialog, SESSION_DIALOG_TITLE, mr_init
    from mrpytools.core.ui import reset_logging
    from mrpytools.gui import initapp
    from mrpytools.io import matfile
    from test_mrinit import S1, S2, _init_session, _mat_diffs
    errors = []
    monkeypatch.setattr(QtUI, "_exec_error_dialog", lambda self, box: errors.append(box.text()))
    monkeypatch.setattr(QtUI, "ask_question",
                        lambda self, question, choices, default=None: default)
    monkeypatch.setattr(QtUI, "select_from_list",
                        lambda self, title, items, preselected=None, default=None: [2])

    def answer_session(dlg):
        for name, text in (("description", "init test"), ("subject", "s01")):
            dlg._rows[name].setText(text)
            dlg._rows[name].editingFinished.emit()
        dlg.accept()

    def answer_group(dlg):
        rows, scan, dec, inc = _mrinit_rows(dlg)
        _key_into(qtbot, rows["description"], "rings")
        _key_into(qtbot, rows["junkFrames"], "2")              # (nFrames 4)
        rows["copy"].click()                                    # -> scan 2: rings, 2, nFrames 6
        inc.click()
        _key_into(qtbot, rows["description"], "wedges")
        _choose_in(rows["stimFile"], "None")
        inc.click()
        _key_into(qtbot, rows["junkFrames"], "4")              # (nFrames 6)
        _choose_in(rows["stimFile"], S2)
        dlg.accept()
    app = QtWidgets.QApplication.instance()
    name = app.applicationName()
    previous = QtCore.qInstallMessageHandler(None)
    try:
        root = _init_session(tmp_path / "s")
        pending = _answer_dialogs_soon(None, [(SESSION_DIALOG_TITLE, answer_session),
                                              (MrInitGroupDialog.TITLE, answer_group)])
        assert initapp.main([root]) == 0
        assert not pending
        assert capsys.readouterr().out.splitlines()[-1] == (
            f"(mrInit) Saved {os.path.join(root, 'mrSession.mat')} with 3 scan(s) in group Raw. "
            f"Open the session with: mrpytools gui {root}")
        cancelled = _init_session(tmp_path / "c")
        pending = _answer_dialogs_soon(None, [(SESSION_DIALOG_TITLE, lambda dlg: dlg.accept()),
                                              (MrInitGroupDialog.TITLE, lambda dlg: dlg.reject())])
        assert initapp.main([cancelled]) == 1
        assert not pending
        assert capsys.readouterr().out.splitlines()[-1] == \
            f"(mrInit) Cancelled: nothing saved in {cancelled}"
        assert sorted(os.listdir(cancelled)) == ["Etc", "Raw"]
    finally:
        QtCore.qInstallMessageHandler(previous)
        reset_logging()
        app.setApplicationName(name)
    assert errors == []
    other = _init_session(tmp_path / "script")
    sp, gp = mr_init(home_dir=other, just_get_params=True, default_params=True)
    sp.update(description="init test", subject="s01")
    gp.update(description=["rings", "wedges", ""], junkFrames=[2, 2, 4], nFrames=[4, 6, 6],
              stimFile=[S1, "None", S2])
    mr_init(sp, gp, home_dir=other)
    a = matfile.loadmat(os.path.join(root, "mrSession.mat"))
    b = matfile.loadmat(os.path.join(other, "mrSession.mat"))
    assert _mat_diffs(a["session"], b["session"], "session") == []
    assert _mat_diffs(a["groups"], b["groups"], "groups") == []

    def readme(folder):
        with open(os.path.join(folder, "Readme.txt")) as f:
            return [x for x in f.read().splitlines() if not x.startswith("** Readme created:")]
    assert readme(root) == readme(other)
    assert sorted(os.listdir(root)) == ["Etc", "Raw", "Readme.txt", "mrSession.mat"]


# ------------------------------- the parameter dialog's commit and `mrpytools init`: review fixes
# (2026-12-05) gui/paramsdialog.py: a text typed and not committed is committed before OK in a
# plain modal dialog, before an array's or a string array's cell is read, before a checkbox and a
# popup act; nothing more happens once the commit's callback ended the dialog; NaN is no edit.
# gui/initapp.py: an error in mr_init, and what main puts back.
def test_modal_params_dialog_ok_takes_the_text_typed_and_not_committed(bare_ui, qtbot):
    """A plain modal dialog -- no field callbacks: QtUI.ask_params runs ParamsDialog.exec(), its
    fields are plain QLineEdits (Return = OK) --: a text typed with the keyboard, no Return, the
    focus still in the field, then OK clicked (a button takes no focus on macOS; click() never
    moves it): the text is in the answer (accept commits it first)."""
    from PySide6 import QtWidgets
    seen = {}

    def answer(dlg):
        edit = dlg._rows["subject"]
        _key_into(qtbot, edit, "s0042", commit=False)
        seen["field"] = type(edit) is QtWidgets.QLineEdit
        seen["pending"] = (edit.isModified(), dlg.values()["subject"], dlg.focusWidget() is edit)
        dlg.findChild(QtWidgets.QDialogButtonBox).button(
            QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
    pending = _answer_dialogs_soon(None, [("plain modal", answer)])
    out = bare_ui.ask_params("plain modal", [["subject", "", "type=string"], ["n", 3.0]],
                             {"subject": "", "n": 3.0, "other": "kept"})
    assert not pending
    assert seen["field"] and seen["pending"] == (True, "", True)
    assert out == {"subject": "s0042", "n": 3.0, "other": "kept"}


def test_params_dialog_commits_a_typed_array_cell_and_string_array_cell(bare_ui, qtbot):
    """The commit with the cells of an array and of a string array (their own handlers,
    _cell_edited / _string_edited): a number typed into an array's cell, no Return, then a push
    button -- its callback reads the new array, after one dialog callback --; a word typed into
    a string array's cell, then OK -- its callback reads the new strings --; a number typed into
    a cell whose own '▲' is then clicked is what the arrow steps from (one callback)."""
    from PySide6 import QtWidgets
    from mrpytools.gui.dialogs import _live_widget
    calls, pushed, oks = [], [], []

    def now(values):
        return np.asarray(values["m"]).tolist(), list(values["names"]), \
            np.asarray(values["a"]).tolist()
    dlg = bare_ui.params_dialog("pending cells", [
        ["m", np.array([[1.0, 2.0]])],
        ["names", ["p", "q"], "type=stringarray"],
        ["a", np.array([[1.0, 2.0]]), "incdec=[-1 1]"],
        ["push", 0, "type=pushbutton", "buttonString=push it", "callback",
         lambda values: pushed.append(now(values)), "passParams=1"]],
        callback=lambda values: calls.append(now(values)),
        ok_callback=lambda values: oks.append(now(values)))
    try:
        qtbot.waitUntil(dlg.isVisible, timeout=5000)
        m_cells = dlg._rows["m"].findChildren(QtWidgets.QLineEdit)
        word = dlg._rows["names"].findChildren(QtWidgets.QLineEdit)[1]
        a_first = dlg._rows["a"].findChildren(QtWidgets.QLineEdit)[0]
        up = {idx: inc for idx, dec, inc in dlg._arrows["a"]}[(0, 0)]
        assert [c.text() for c in m_cells] == ["1", "2"] and word.text() == "q"
        _key_into(qtbot, m_cells[1], "5", commit=False)
        dlg._rows["push"].click()
        assert calls == [([[1.0, 5.0]], ["p", "q"], [[1.0, 2.0]])] and pushed == calls
        _key_into(qtbot, a_first, "7", commit=False)
        up.click()
        assert calls[1:] == [([[1.0, 5.0]], ["p", "q"], [[8.0, 2.0]])] and a_first.text() == "8"
        _key_into(qtbot, word, "r", commit=False)
        dlg.findChild(QtWidgets.QDialogButtonBox).button(
            QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
        assert calls[2:] == [([[1.0, 5.0]], ["p", "r"], [[8.0, 2.0]])] and oks == calls[2:]
    finally:
        if _live_widget(dlg) is not None and dlg.isVisible():
            dlg.reject()


def test_params_dialog_commits_pending_text_before_a_checkbox_and_a_popup(bare_ui, qtbot):
    """A text typed and not committed is committed before a checkbox's click and a popup's choice
    act (on macOS neither takes the focus when clicked): the dialog's callback sees the text with
    the old checkbox / popup value, then the new value (MATLAB: the edit box's callback, then the
    control's); with nothing pending a click calls back once; set_values (mrParamsSet) changes a
    checkbox without a commit or a callback; a field holding NaN committed again is no edit (no
    callback); OK commits the rest."""
    from PySide6 import QtWidgets
    from mrpytools.gui.dialogs import _live_widget
    calls, oks = [], []

    def now(values):
        return values["text"], values["flag"], values["pick"]
    dlg = bare_ui.params_dialog("pending before toggles", [
        ["text", "a", "type=string"],
        ["flag", 0, "type=checkbox"],
        ["pick", ["x", "y", "z"]],
        ["level", float("nan")]],
        callback=lambda values: calls.append(now(values)),
        ok_callback=lambda values: oks.append(now(values)))
    try:
        qtbot.waitUntil(dlg.isVisible, timeout=5000)
        edit, flag, pick, level = (dlg._rows[n] for n in ("text", "flag", "pick", "level"))
        _key_into(qtbot, edit, "b", commit=False)
        flag.click()
        assert calls == [("b", 0, "x"), ("b", 1, "x")] and not edit.isModified()
        _key_into(qtbot, edit, "c", commit=False)
        _choose_in(pick, "z")
        assert calls[2:] == [("c", 1, "x"), ("c", 1, "z")]
        flag.click()                                   # (nothing pending: one callback)
        assert calls[4:] == [("c", 0, "z")]
        assert level.text() == "NaN"
        _key_into(qtbot, level, "nan")                 # (Return in a field holding NaN)
        assert calls[5:] == [] and np.isnan(dlg.values()["level"])
        _key_into(qtbot, edit, "d", commit=False)
        dlg.set_values({"flag": 1})                    # (mrParamsSet: no commit, no callback)
        assert calls[5:] == [] and flag.isChecked() and edit.isModified()
        assert dlg.values()["text"] == "c"
        dlg.findChild(QtWidgets.QDialogButtonBox).button(
            QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
        assert calls[5:] == [("d", 1, "z")] and oks == [("d", 1, "z")]
    finally:
        if _live_widget(dlg) is not None and dlg.isVisible():
            dlg.reject()


def test_params_dialog_popup_choice_after_a_commit_that_switched_its_list(bare_ui, qtbot):
    """A popup with a list per value of a number field ('group=n'): a value typed into that field
    and not committed, then an entry chosen from the list shown -- the commit switches the
    popup's list first (MATLAB's user would have chosen from the new list): an entry in the new
    list is selected there, one that is not is dropped (the popup keeps what the switch
    showed)."""
    from mrpytools.gui.dialogs import _live_widget
    calls = []
    dlg = bare_ui.params_dialog("pending before a popup", [
        ["n", 1.0],
        ["pick", [["a", "b", "c"], ["c", "b", "a"], ["x"]], "group=n"]],
        callback=lambda values: calls.append((values["n"], values["pick"])))
    try:
        qtbot.waitUntil(dlg.isVisible, timeout=5000)
        n, pick = dlg._rows["n"], dlg._rows["pick"]
        assert [pick.itemText(i) for i in range(pick.count())] == ["a", "b", "c"]
        _key_into(qtbot, n, "2", commit=False)
        _choose_in(pick, "a")                          # (from n = 1's list)
        assert calls == [(2.0, "c"), (2.0, "a")] and pick.currentText() == "a"
        assert [pick.itemText(i) for i in range(pick.count())] == ["c", "b", "a"]
        _key_into(qtbot, n, "3", commit=False)
        _choose_in(pick, "b")                          # (not in n = 3's list: dropped)
        assert calls[2:] == [(3.0, "x")] and pick.currentText() == "x"
        assert dlg.values()["pick"] == "x"
    finally:
        if _live_widget(dlg) is not None and dlg.isVisible():
            dlg.reject()


def test_params_dialog_does_nothing_more_once_the_commit_ended_it(bare_ui, qtbot):
    """The commit before a control acts runs the field's callbacks, which may end a modeless
    dialog -- here the text field's own callback (core/ui.py FieldCallbacks, through QtUI)
    cancels it, closes it, or replaces it (QtUI.params_dialog(..., replace=), as
    mlrSpikeDetector's controller rebuilds its dialog): then OK runs no OK callback after the
    cancel callback and notes no OK over the Cancel, and a push button's callback does not run
    on the dialog that went."""
    from PySide6 import QtWidgets
    from mrpytools.core import paramsinfo as P
    from mrpytools.gui.dialogs import _live_widget
    events, box = [], {}

    def text_changed(values):
        events.append(("callback", values["text"]))
        if values["text"] == "cancel":
            box["dlg"].reject()
        elif values["text"] == "close":
            box["dlg"].close()
        elif values["text"] == "replace":
            box["new"] = bare_ui.params_dialog("the replacement", [["text", "", "type=string"]],
                                               callback=lambda v: None, replace=box["dlg"])

    def open_dialog():
        dlg = box["dlg"] = bare_ui.params_dialog("ended by its callback", [
            ["text", "a", "type=string", "callback", text_changed],
            ["push", 0, "type=pushbutton", "callback", lambda: events.append("pushed")]],
            modal=False, ok_callback=lambda values: events.append("ok"),
            cancel_callback=lambda: events.append("cancel"))
        qtbot.waitUntil(dlg.isVisible, timeout=5000)
        ok = dlg.findChild(QtWidgets.QDialogButtonBox).button(
            QtWidgets.QDialogButtonBox.StandardButton.Ok)
        return dlg, ok
    try:
        for typed, end in (("cancel", "cancel"), ("replace", "window")):
            dlg, ok = open_dialog()
            events.clear()
            P.reset_dialog_end()
            _key_into(qtbot, dlg._rows["text"], typed, commit=False)
            ok.click()
            assert events == [("callback", typed), "cancel"], typed
            assert P.last_dialog_end() == end, typed
        assert box["new"].isVisible() and box["new"].windowTitle() == "the replacement"
        dlg, ok = open_dialog()
        events.clear()
        _key_into(qtbot, dlg._rows["text"], "close", commit=False)
        dlg._rows["push"].click()
        assert events == [("callback", "close"), "cancel"]
    finally:
        for name in ("dlg", "new"):
            w = _live_widget(box.get(name))
            if w is not None and w.isVisible():
                w.reject()


def test_mrpytools_init_reports_an_error_and_puts_back_what_it_changed(qtbot, tmp_path,
                                                                       monkeypatch, capsys):
    """`mrpytools init` (gui/initapp.py main) when mr_init raises: the error dialog with the error
    (recorded), the last line '(mrInit) Stopped by an error: nothing saved in <session>', exit
    status 1, nothing written; while mr_init ran SIGINT had its default action (Ctrl-C ends the
    program), and afterwards sys.excepthook, threading.excepthook, the SIGINT handler and Qt's
    message handler are those from before main."""
    import signal
    import threading
    from PySide6 import QtCore, QtWidgets
    from mrpytools.core import mrinit
    from mrpytools.core.ui import reset_logging
    from mrpytools.gui import initapp
    from test_mrinit import _init_session
    errors, inside, messages = [], [], []
    monkeypatch.setattr(QtUI, "_exec_error_dialog", lambda self, box: errors.append(box.text()))

    def failing(home_dir=None, **kwargs):
        inside.append(signal.getsignal(signal.SIGINT))
        raise RuntimeError("disk on fire")
    monkeypatch.setattr(mrinit, "mr_init", failing)
    root = _init_session(tmp_path / "s", stimfiles=False)
    app = QtWidgets.QApplication.instance()
    name = app.applicationName()
    hooks, sigint = (sys.excepthook, threading.excepthook), signal.getsignal(signal.SIGINT)

    def before_main(mode, context, message):
        messages.append(message)
    previous = QtCore.qInstallMessageHandler(before_main)
    try:
        assert initapp.main([root]) == 1
        QtCore.qWarning("after main")                  # (to the handler installed before main)
    finally:
        QtCore.qInstallMessageHandler(previous)
        reset_logging()
        app.setApplicationName(name)
    assert capsys.readouterr().out.splitlines()[-1] == \
        f"(mrInit) Stopped by an error: nothing saved in {root}"
    assert errors == ["(mrInit) RuntimeError: disk on fire"]
    assert inside == [signal.SIG_DFL] and signal.getsignal(signal.SIGINT) is sigint
    assert (sys.excepthook, threading.excepthook) == hooks
    assert "after main" in messages
    assert sorted(os.listdir(root)) == ["Raw"]


def test_mrinit_group_dialog_nan_frames_are_no_edit_at_a_scan_switch(bare_ui, qtbot):
    """In the real dialog: junkFrames typed 'nan' for scan 1 (nFrames follows: NaN), then
    scanNum's '▲': scan 2 shows its own description, nFrames and junkFrames and keeps them (a
    field holding NaN is no edit: core/ui.py FieldCallbacks; before, junkFrames' callback ran in
    that round and showed scan 2's nFrames as NaN); back on scan 1, nFrames can be typed while
    junkFrames is NaN (before, it snapped back to NaN)."""
    from mrpytools.core.mrinit import MrInitGroupDialog
    from test_mrinit import _group_dialog
    d = _group_dialog()
    d.descriptions[1], d.n_frames[1], d.junk_frames[1] = "two", 7.0, 1.0
    seen = {}

    def answer(dlg):
        rows, scan, dec, inc = _mrinit_rows(dlg)
        _key_into(qtbot, rows["description"], "rings")
        _key_into(qtbot, rows["junkFrames"], "nan")
        seen["1"] = (rows["nFrames"].text(), rows["junkFrames"].text())
        inc.click()
        seen["2"] = (scan.text(), rows["description"].text(), rows["nFrames"].text(),
                     rows["junkFrames"].text())
        dec.click()
        _key_into(qtbot, rows["nFrames"], "5")
        seen["1 again"] = (rows["description"].text(), rows["nFrames"].text(),
                           rows["junkFrames"].text())
        dlg.accept()
    pending = _answer_dialogs_soon(None, [(MrInitGroupDialog.TITLE, answer)])
    out = bare_ui.ask_params(MrInitGroupDialog.TITLE, d.rows(), d.defaults())
    assert not pending and out is not None
    d.finish(out)
    assert seen["1"] == ("NaN", "NaN")
    assert seen["2"] == ("2", "two", "7", "1")
    assert seen["1 again"] == ("rings", "5", "NaN")
    p = d.params()
    assert p["description"] == ["rings", "two", ""]
    np.testing.assert_array_equal(p["nFrames"], [[5.0, 7.0, 10.0]])
    np.testing.assert_array_equal(p["junkFrames"], [[np.nan, 1.0, 0.0]])


# ------------------------------------------ Edit > Scan > Set Stimfiles... (port only, 2026-12-05)
# edit/setstimfile.py: MATLAB's setStimfile (the lab's gru/mrTools) as a dialog -- per scan of
# group 1 a text row (description, volumes) and a stimfile popup. Synthetic sessions in tmp_path
# only (tests/test_setstimfile.py make_session: four scans of 10, 12, 8 and 6 frames, the mgl
# stimfiles 261204_stim01-03.mat in Etc); the read-only refusal on the win fixture's window.
SET_STIMFILES_TITLE = "Set stimfiles for the scans of group 1 (Raw)"


@pytest.mark.session
def test_set_stimfiles_item_follows_unlink_and_is_refused_read_only(win, qtbot, monkeypatch):
    """Edit > Scan > Set Stimfiles... comes right after Unlink Stimfile and is enabled; the win
    fixture's window is read-only, so it refuses before its dialog: the status bar says why, no
    dialog opens, the command does not run and nothing is saved."""
    from mrpytools.core.mlr import mlr, read_only_message
    ran = []
    monkeypatch.setattr("mrpytools.core.mlr.save_session", lambda *a, **k: ran.append("save"))
    monkeypatch.setattr("mrpytools.edit.setstimfile.set_stimfiles_command",
                        lambda *a, **k: ran.append("set_stimfiles_command"))
    asked = _record_dialogs(monkeypatch)
    texts = [a.text() for a in _submenu(_top_menu(win, "Edit"), "Scan").actions()]
    assert texts[texts.index("Unlink Stimfile") + 1] == "Set Stimfiles..."
    win._update_registered_actions()
    action = win._registered_actions["setStimfile"]
    assert action.isEnabled() and win.read_only and mlr.read_only
    win.statusBar().clearMessage()
    action.trigger()
    assert win.statusBar().currentMessage() == read_only_message("Set stimfiles")
    assert ran == [] and asked == [] and win.error_dialogs == []


def test_set_stimfiles_dialog_shows_each_scan_and_links_the_choices(bare_ui, qtbot, tmp_path):
    """The dialog in the real parameter dialog (a QtUI without a window, as `mrpytools init`'s):
    per scan of group 1 'ScanNN' (its description and volumes, a text) and 'stimfileNN' (a popup
    of None and the three stimfiles with their volume counts and times -- each flagged '-- fewer
    than the scan's N' / '-- more than the scan's N' where its count is not that scan's N
    volumes, port only since 2026-12-06), preset to setStimfile's start -- scans 1-3 by order,
    scan 4 None; two popups changed (to flagged entries) and OK link the choices (mrSession.mat
    saved); Cancel then changes nothing."""
    from mrpytools.core.mlr import mlr, open_session
    from mrpytools.core.view import new_view, view_get
    from mrpytools.edit.setstimfile import set_stimfiles_command
    from test_setstimfile import S1, S2, S3, links, make_session
    root = make_session(tmp_path / "s")
    open_session(root)
    v = new_view()
    entries = ["None",
               "261204_stim01.mat: [10 vols] 04-Dec-2026 10:00:00 (End: 04-Dec-2026 10:00:16)",
               "261204_stim02.mat: [12 vols] 04-Dec-2026 10:01:00 (End: 04-Dec-2026 10:01:19)",
               "261204_stim03.mat: [8 vols] 04-Dec-2026 10:02:00"]
    # each scan's popup (scans of 10, 12, 8 and 6 volumes; the stimfiles counted 10, 12 and 8)
    popups = [[entries[0], entries[1], entries[2] + " -- more than the scan's 10",
               entries[3] + " -- fewer than the scan's 10"],
              [entries[0], entries[1] + " -- fewer than the scan's 12", entries[2],
               entries[3] + " -- fewer than the scan's 12"],
              [entries[0], entries[1] + " -- more than the scan's 8",
               entries[2] + " -- more than the scan's 8", entries[3]],
              [entries[0], entries[1] + " -- more than the scan's 6",
               entries[2] + " -- more than the scan's 6",
               entries[3] + " -- more than the scan's 6"]]
    seen = {}

    def answer(dlg):
        rows = dict(dlg._rows)
        seen["rows"] = list(rows)
        seen["texts"] = [rows[f"Scan{s:02d}"].text() for s in range(1, 5)]
        combos = [rows[f"stimfile{s:02d}"] for s in range(1, 5)]
        seen["shown"] = [c.currentText() for c in combos]
        seen["entries"] = [[c.itemText(i) for i in range(c.count())] for c in combos]
        _choose_in(combos[0], popups[0][3])
        _choose_in(combos[3], popups[3][1])
        seen["values"] = dlg.values()
        dlg.accept()
    try:
        pending = _answer_dialogs_soon(None, [(SET_STIMFILES_TITLE, answer)])
        names = set_stimfiles_command(v)
        assert not pending
        assert seen["rows"] == ["Scan01", "stimfile01", "Scan02", "stimfile02", "Scan03",
                                "stimfile03", "Scan04", "stimfile04"]
        # (scans 1-3 are not linked now: their presets are guesses by order -- the note since
        # 2026-12-05)
        assert seen["texts"] == ["wedges cw: 10 volumes (not linked now)",
                                 "wedges ccw: 12 volumes (not linked now)",
                                 "rings: 8 volumes (not linked now)", "localizer: 6 volumes"]
        assert seen["shown"] == [entries[1], entries[2], entries[3], "None"]   # (no flag)
        assert seen["entries"] == popups
        assert seen["values"] == {"stimfile01": popups[0][3], "stimfile02": entries[2],
                                  "stimfile03": entries[3], "stimfile04": popups[3][1]}
        assert names == [S3, S2, S3, S1] and links(root) == names
        assert view_get(v, "stimFileName", 4, 1) == [os.path.join(root, "Etc", S1)]
        with open(os.path.join(root, "mrSession.mat"), "rb") as fh:
            before = fh.read()
        pending = _answer_dialogs_soon(None, [(SET_STIMFILES_TITLE, lambda dlg: dlg.reject())])
        assert set_stimfiles_command(v) is None and not pending
        with open(os.path.join(root, "mrSession.mat"), "rb") as fh:
            assert fh.read() == before
    finally:
        mlr.reset()


def test_set_stimfiles_item_in_a_writable_window(scan_win, qtbot):
    """The item in a writable window (scan_win's two scans of 8 frames; two stimfiles written
    into Etc here): its dialog, a child of the window, shows group 1's scans preset by order;
    scan 2's popup set to None and OK: scan 1 linked, scan 2 not, and the status bar says how
    many scans have a stimfile."""
    from mrpytools.core.view import view_get
    from mrpytools.io import matfile
    from mrpytools.io.matfile import MatStruct
    w, root = scan_win
    etc = root / "Etc"
    etc.mkdir(exist_ok=True)
    for k in (1, 2):
        matfile.savemat(str(etc / f"261204_stim0{k}.mat"),
                        {"myscreen": MatStruct(volnum=8.0, starttime=f"04-Dec-2026 10:0{k}:00")})
    seen = {}

    def answer(dlg):
        rows = dlg._rows
        seen["texts"] = [rows["Scan01"].text(), rows["Scan02"].text()]
        seen["shown"] = [rows["stimfile01"].currentText(), rows["stimfile02"].currentText()]
        _choose_in(rows["stimfile02"], "None")
        dlg.accept()
    pending = _answer_dialogs_soon(w, [(SET_STIMFILES_TITLE, answer)])
    w._update_registered_actions()
    w._registered_actions["setStimfile"].trigger()
    assert not pending
    assert seen["texts"] == ["scan1: 8 volumes (not linked now)",
                             "scan2: 8 volumes (not linked now)"]      # (guesses by order)
    assert seen["shown"] == ["261204_stim01.mat: [8 vols] 04-Dec-2026 10:01:00",
                             "261204_stim02.mat: [8 vols] 04-Dec-2026 10:02:00"]
    assert view_get(w.v, "stimFileName", 1, 1) == [str(etc / "261204_stim01.mat")]
    assert view_get(w.v, "stimFileName", 2, 1) == []
    assert w.statusBar().currentMessage() == \
        "Set stimfiles: 1 of the 2 scans of group 1 linked to a stimfile"


def test_set_stimfiles_dialog_keeps_a_link_that_is_no_listed_stimfile(bare_ui, qtbot, tmp_path):
    """A scan linked to an event-times file (no mgl stimfile listed in Etc): in the real
    parameter dialog its popup lists the stimfiles and 'Keep: events_run04.mat' last, preset, the
    other popups the stimfiles only; the scans not linked now, preset by order, say '(not linked
    now)'; OK keeps the link (review fix, 2026-12-05: OK replaced it)."""
    from mrpytools.core.mlr import mlr, open_session
    from mrpytools.core.view import new_view
    from mrpytools.edit.setstimfile import set_stimfiles_command
    from test_setstimfile import S1, S2, S3, links, make_session, set_links, write_events
    root = make_session(tmp_path / "s")
    write_events(os.path.join(root, "Etc"))
    set_links(root, [S1, "", "", "events_run04.mat"])
    open_session(root)
    v = new_view()
    seen = {}

    def answer(dlg):
        rows = dict(dlg._rows)
        seen["texts"] = [rows[f"Scan{s:02d}"].text() for s in range(1, 5)]
        combos = [rows[f"stimfile{s:02d}"] for s in range(1, 5)]
        seen["shown"] = [c.currentText() for c in combos]
        seen["counts"] = [c.count() for c in combos]
        seen["last"] = combos[3].itemText(combos[3].count() - 1)
        dlg.accept()
    try:
        pending = _answer_dialogs_soon(None, [(SET_STIMFILES_TITLE, answer)])
        names = set_stimfiles_command(v)
        assert not pending
        assert seen["texts"] == ["wedges cw: 10 volumes",
                                 "wedges ccw: 12 volumes (not linked now)",
                                 "rings: 8 volumes (not linked now)", "localizer: 6 volumes"]
        assert seen["counts"] == [4, 4, 4, 5]
        assert seen["last"] == seen["shown"][3] == "Keep: events_run04.mat"
        assert seen["shown"][0].startswith(f"{S1}: ")
        assert names == [S1, S2, S3, "events_run04.mat"] and links(root) == names
    finally:
        mlr.reset()


def test_set_stimfiles_dialog_skips_a_stopped_run_and_flags_it(bare_ui, qtbot, tmp_path):
    """Tutorial 4's case, small (tests/test_setstimfile.py tutorial_like: four runs of 20 frames,
    five stimfiles, the third a run stopped after 2 volumes), in the real parameter dialog: the
    guesses by order skip the stopped run's stimfile -- scans 3 and 4 preset to stimfiles 4 and
    5, as mrInit's stimFile list (MATLAB's setStimfile would preset 3 and 4) --, every popup
    shows that stimfile flagged '-- fewer than the scan's 20', and choosing it for scan 3 and OK
    link it (port only, 2026-12-06)."""
    from mrpytools.core.mlr import mlr, open_session
    from mrpytools.core.view import new_view
    from mrpytools.edit.setstimfile import set_stimfiles_command
    from test_setstimfile import links, stim_name, tutorial_like
    root = tutorial_like(tmp_path / "s")
    open_session(root)
    v = new_view()
    entries = ["None"] + [f"{stim_name(k)}: [{n} vols] 11-Dec-2026 10:{10 + 5 * k}:00"
                          for k, n in enumerate((20, 20, 2, 20, 20), 1)]
    popup = entries[:3] + [entries[3] + " -- fewer than the scan's 20"] + entries[4:]
    seen = {}

    def answer(dlg):
        rows = dict(dlg._rows)
        seen["texts"] = [rows[f"Scan{s:02d}"].text() for s in range(1, 5)]
        combos = [rows[f"stimfile{s:02d}"] for s in range(1, 5)]
        seen["shown"] = [c.currentText() for c in combos]
        seen["entries"] = [[c.itemText(i) for i in range(c.count())] for c in combos]
        _choose_in(combos[2], popup[3])
        seen["values"] = dlg.values()
        dlg.accept()
    try:
        pending = _answer_dialogs_soon(None, [(SET_STIMFILES_TITLE, answer)])
        names = set_stimfiles_command(v)
        assert not pending
        assert seen["texts"] == ["wedges cw: 20 volumes (not linked now)",
                                 "wedges ccw: 20 volumes (not linked now)",
                                 "rings: 20 volumes (not linked now)",
                                 "localizer: 20 volumes (not linked now)"]
        assert seen["shown"] == [entries[1], entries[2], entries[4], entries[5]]
        assert seen["entries"] == [popup] * 4
        assert seen["values"] == {"stimfile01": entries[1], "stimfile02": entries[2],
                                  "stimfile03": popup[3], "stimfile04": entries[5]}
        assert names == [stim_name(k) for k in (1, 2, 3, 5)] and links(root) == names
    finally:
        mlr.reset()


# ----------------------------------------------------------------------------------------------
# mrDispOverlay: the mrLoadRet window opened from a script (analysis/dispoverlay.py, gui/show.py)
# ----------------------------------------------------------------------------------------------
DISPOV_DIMS = (4, 5, 3)


def _dispov_session(root, monkeypatch):
    """A synthetic session in ``root``: two scans of 4 x 5 x 3 voxels (2 x 2 x 3 mm) and an
    anatomy of the same grid in Anatomy/ (a window without mrLastView.mat loads it, so overlays
    are drawn); a view on group 1, as a script's. make_session's silencer of mlr.warn is taken
    off again (the tests read the warnings)."""
    from _session_factory import make_session
    from mrpytools.core.mlr import mlr
    from mrpytools.io import nifti
    from mrpytools.io.matfile import MatStruct
    rng = np.random.default_rng(7)
    v = make_session(str(root), [rng.normal(100, 5, DISPOV_DIMS + (6,)).astype(np.float32)
                                 for _ in range(2)], monkeypatch=monkeypatch)
    mlr.reset_hooks()
    pd = np.ones((8, 1))
    pd[1:4, 0] = (2.0, 2.0, 3.0)
    q = np.diag([2.0, 2.0, 3.0, 1.0])
    os.makedirs(os.path.join(str(root), "Anatomy"), exist_ok=True)
    nifti.write_nifti(os.path.join(str(root), "Anatomy", "anat.img"),
                      rng.normal(500, 50, DISPOV_DIMS).astype(np.float32),
                      MatStruct(pixdim=pd, qform44=q, qform_code=1.0, sform44=q, sform_code=1.0),
                      "float32")
    return v


def _dispov_map():
    m = np.zeros(DISPOV_DIMS)
    m[1:3, 1:4, :] = np.arange(1, 19, dtype=float).reshape(2, 3, 3)
    return m


def _dispov_overlay_names(win):
    return [win.overlayList.item(i).text() for i in range(win.overlayList.count())]


def _dispov_close_all():
    from mrpytools.gui.show import session_windows
    for w in session_windows():
        try:
            w.close()
        except RuntimeError:                 # (its Qt object is gone)
            pass


def _dispov_timer(ms, fn):
    """A started single-shot QTimer calling ``fn`` after ``ms`` ms -- an object the test stops in
    its ``finally``: QTimer.singleShot's timers outlive a test that failed and would close a
    later test's windows."""
    from PySide6 import QtCore
    t = QtCore.QTimer()
    t.setSingleShot(True)
    t.timeout.connect(fn)
    t.start(ms)
    return t


def _dispov_stop(*timers):
    for t in timers:
        t.stop()


@pytest.fixture
def dispov(qtbot, tmp_path, monkeypatch):
    """A synthetic session open in the process, as a script opens it; error dialogs recorded (a
    test that leaves any fails); every mrLoadRet window mr_disp_overlay opened is closed
    afterwards (closing the last one is mrQuit: its mrLastView.mat goes into tmp_path)."""
    from mrpytools.core.mlr import mlr
    dialogs = []
    monkeypatch.setattr(QtUI, "_exec_error_dialog",
                        lambda self, box: dialogs.append((box.windowTitle(), box.text(),
                                                          box.detailedText())))
    v = _dispov_session(tmp_path, monkeypatch)
    try:
        yield v, tmp_path
    finally:
        from mrpytools.core.ui import reset_logging
        _dispov_close_all()
        mlr.reset()
        reset_logging()                     # (mrpytools disp-overlay configures the log)
    if dialogs:
        pytest.fail("error dialog(s) shown during the test:\n\n"
                    + "\n\n".join(f"[{t}] {x}\n{d}" for t, x, d in dialogs), pytrace=False)


def test_disp_overlay_opens_the_window_with_the_map(dispov, qtbot):
    """mr_disp_overlay(map, scan, group) without a view: the mrLoadRet window opens on the
    script's session, the map installed as an overlay of a new analysis, the window on the
    group and scan, the overlay drawn over the anatomy; get_mlr_view() is the window's view."""
    from mrpytools.analysis.dispoverlay import get_mlr_view, mr_disp_overlay
    from mrpytools.core.view import view_get
    from mrpytools.gui.mainwindow import MainWindow
    from mrpytools.render.display import refresh_display
    v, root = dispov
    w_view, a = mr_disp_overlay(_dispov_map(), 2, 1, block=False, overlayName="myMap")
    win = view_get(w_view, "fignum")
    assert isinstance(win, MainWindow) and win.isVisible() and win.v is w_view
    assert w_view is not v and not win.read_only
    qtbot.waitUntil(lambda: _dispov_overlay_names(win) == ["myMap"], timeout=10000)
    assert win.analysisPopup.currentText() == "mrDispOverlayAnal" and a.name == "mrDispOverlayAnal"
    assert win.groupPopup.currentText() == "Raw" and view_get(w_view, "curScan") == 2
    qtbot.waitUntil(lambda: win.scanSE.value() == 2, timeout=5000)
    out = refresh_display(w_view)
    alpha = np.asarray(out.overlays.alphaMaps, dtype=float)
    assert out.base is not None and np.nanmax(alpha) > 0           # drawn over the anatomy
    assert get_mlr_view() is w_view


def test_disp_overlay_into_the_open_window_and_a_second_window(dispov, qtbot):
    """get_mlr_view()'s view passed in: the overlay joins that window's analysis, no new window
    (MATLAB's fignum branch); a call without a view opens another window, as MATLAB's mrLoadRet
    does -- getMLRView then returns the last one; closing it leaves the first."""
    from mrpytools.analysis.dispoverlay import get_mlr_view, mr_disp_overlay
    from mrpytools.core.mlr import mlr
    from mrpytools.core.view import view_get
    from mrpytools.gui.show import session_windows
    m = _dispov_map()
    w_view, _ = mr_disp_overlay(m, 1, 1, block=False)
    win = view_get(w_view, "fignum")
    v2, _ = mr_disp_overlay(-m, 1, 1, get_mlr_view(), overlayName="minus")
    assert v2 is w_view and session_windows() == [win]
    qtbot.waitUntil(lambda: _dispov_overlay_names(win) == ["mrDispOverlay", "minus"],
                    timeout=10000)
    v3, _ = mr_disp_overlay(m, 2, 1, block=False, overlayName="other")
    win3 = view_get(v3, "fignum")
    assert win3 is not win and len(session_windows()) == 2
    qtbot.waitUntil(lambda: _dispov_overlay_names(win3) == ["other"], timeout=10000)
    assert get_mlr_view() is v3
    win3.close()
    qtbot.waitUntil(lambda: session_windows() == [win], timeout=5000)
    assert mlr.is_open and get_mlr_view() is w_view


def test_disp_overlay_closing_the_window_is_mrquit(dispov, qtbot):
    """Closing the window is mrQuit: mrLastView.mat saved (with the analysis), the session
    closed, the interface before it (the tests' headless one) back."""
    from mrpytools.analysis.dispoverlay import mr_disp_overlay
    from mrpytools.core.mlr import mlr
    from mrpytools.core.ui import HeadlessUI
    from mrpytools.core.view import view_get
    from mrpytools.gui.show import session_windows
    from mrpytools.io import matfile
    v, root = dispov
    w_view, _ = mr_disp_overlay(_dispov_map(), 1, 1, block=False)
    view_get(w_view, "fignum").close()
    qtbot.waitUntil(lambda: not session_windows(), timeout=5000)
    assert not mlr.is_open and isinstance(mlr.ui, HeadlessUI)
    from mrpytools.mlab import as_cell_items
    last = matfile.loadmat(os.path.join(str(root), "mrLastView.mat"))["view"]
    assert [str(a.name) for a in as_cell_items(last.analyses)] == ["mrDispOverlayAnal"]


def test_disp_overlay_read_only_window(dispov, qtbot):
    """A session made read-only in the script (mlr.read_only = True) gives a read-only window:
    closing it writes no mrLastView.mat."""
    from mrpytools.analysis.dispoverlay import mr_disp_overlay
    from mrpytools.core.mlr import mlr
    from mrpytools.core.view import view_get
    from mrpytools.gui.show import session_windows
    v, root = dispov
    mlr.read_only = True
    w_view, _ = mr_disp_overlay(_dispov_map(), 1, 1, block=False)
    win = view_get(w_view, "fignum")
    assert win.read_only
    qtbot.waitUntil(lambda: _dispov_overlay_names(win) == ["mrDispOverlay"], timeout=10000)
    win.close()
    qtbot.waitUntil(lambda: not session_windows(), timeout=5000)
    assert not os.path.exists(os.path.join(str(root), "mrLastView.mat"))


def test_disp_overlay_read_only_kept_after_the_window_closes(dispov, qtbot, monkeypatch):
    """open_session(read_only=True), a window, closed (mrQuit: the session closed): the next
    call -- which opens the current folder's session itself, as MATLAB's mrGlobals -- gives a
    read-only window again (before: writable, and closing it wrote mrLastView.mat), with the
    warning; closing it writes nothing."""
    from mrpytools.analysis.dispoverlay import mr_disp_overlay
    from mrpytools.core.mlr import mlr, open_session
    from mrpytools.core.view import view_get
    from mrpytools.gui.show import session_windows
    v, root = dispov
    open_session(str(root), read_only=True)
    w_view, _ = mr_disp_overlay(_dispov_map(), 1, 1, block=False)
    view_get(w_view, "fignum").close()
    qtbot.waitUntil(lambda: not session_windows(), timeout=5000)
    assert not mlr.is_open
    monkeypatch.chdir(root)
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    w_view, _ = mr_disp_overlay(_dispov_map(), 1, 1, block=False)
    win = view_get(w_view, "fignum")
    assert win.read_only and mlr.read_only
    assert any("was open read-only in this process: opened read-only again" in w
               for w in warned)
    win.close()
    qtbot.waitUntil(lambda: not session_windows(), timeout=5000)
    assert not os.path.exists(os.path.join(str(root), "mrLastView.mat"))


def test_disp_overlay_window_that_fails_to_open_keeps_the_session(dispov, qtbot, monkeypatch):
    """A window whose view fails to open (here: after the view was made, the worst case) goes
    again without ending the script's session -- its view deleted, mrLastView.mat not written,
    read-only as it was, the interface before it back -- and the error is raised; with a window
    open already, that one stays."""
    from mrpytools.analysis.dispoverlay import mr_disp_overlay
    from mrpytools.core.mlr import mlr
    from mrpytools.core.ui import HeadlessUI
    from mrpytools.gui.mainwindow import MainWindow
    from mrpytools.gui.show import session_windows
    v, root = dispov
    real = MainWindow.open_view

    def failing(self, *args, **kwargs):
        real(self, *args, **kwargs)
        raise RuntimeError("the view failed to open")
    monkeypatch.setattr(MainWindow, "open_view", failing)
    with pytest.raises(RuntimeError, match="the view failed to open"):
        mr_disp_overlay(_dispov_map(), 1, 1, block=False)
    qtbot.wait(50)
    assert mlr.is_open and not mlr.read_only and session_windows() == []
    assert [x for x in mlr.live_views() if x.s.get("figure") is not None] == []
    assert isinstance(mlr.ui, HeadlessUI)
    assert not os.path.exists(os.path.join(str(root), "mrLastView.mat"))
    monkeypatch.setattr(MainWindow, "open_view", real)
    w_view, _ = mr_disp_overlay(_dispov_map(), 1, 1, block=False)       # (a window again)
    (win,) = session_windows()
    monkeypatch.setattr(MainWindow, "open_view", failing)
    with pytest.raises(RuntimeError, match="the view failed to open"):
        mr_disp_overlay(_dispov_map(), 2, 1, block=False)
    qtbot.wait(50)
    assert session_windows() == [win] and mlr.is_open and win.v is w_view


def test_disp_overlay_show_true_with_a_save_name_in_the_window(dispov, qtbot):
    """show=True with a save name, the window restoring an analysis (mrLastView.mat): the save
    is MATLAB's saveName call -- a new analysis, saved as <saveName> in mrDispOverlayAnal --,
    and the window's analysis keeps its name (before: it was renamed and saved)."""
    from mrpytools.analysis.dispoverlay import mr_disp_overlay
    from mrpytools.core.mlr import open_session
    from mrpytools.core.view import view_get
    from mrpytools.gui.show import session_windows
    from mrpytools.io import matfile
    from mrpytools.io.matfile import as_list
    v, root = dispov
    w_view, _ = mr_disp_overlay(np.ones(DISPOV_DIMS), 1, 1, block=False, analName="corAnal",
                                overlayName="co")
    view_get(w_view, "fignum").close()                  # (mrLastView.mat holds corAnal)
    qtbot.waitUntil(lambda: not session_windows(), timeout=5000)
    open_session(str(root))
    w_view, a = mr_disp_overlay(_dispov_map(), 1, 1, saveName="both", show=True, block=False,
                                overlayName="map")
    win = view_get(w_view, "fignum")
    qtbot.waitUntil(lambda: _dispov_overlay_names(win) == ["co", "map"], timeout=10000)
    assert a.name == "corAnal" and win.analysisPopup.currentText() == "corAnal"
    saved = matfile.loadmat(os.path.join(str(root), "Raw", "mrDispOverlayAnal",
                                         "both.mat"))["both"]
    assert [o.name for o in as_list(saved.overlays)] == ["map"]
    assert not os.path.exists(os.path.join(str(root), "Raw", "corAnal", "both.mat"))


def test_disp_overlay_waits_in_a_script_until_the_window_closes(dispov, qtbot):
    """block=True (a plain script's default): the call waits in Qt's event loop until the
    window is closed -- here by a timer --, then returns no view (the session closed with the
    window) and the analysis."""
    from mrpytools.analysis.dispoverlay import mr_disp_overlay
    from mrpytools.core.mlr import mlr
    from mrpytools.gui.show import session_windows
    seen = []

    def close_later():
        seen.append([_dispov_overlay_names(w) for w in session_windows()])
        _dispov_close_all()
    timers = (_dispov_timer(1500, close_later),
              _dispov_timer(30000, _dispov_close_all))       # (never hang the run)
    try:
        w_view, a = mr_disp_overlay(_dispov_map(), 1, 1, block=True, overlayName="waited")
    finally:
        _dispov_stop(*timers)
    assert w_view is None and a is not None and not mlr.is_open
    assert seen == [[["waited"]]]


def test_disp_overlay_block_true_into_the_window_and_wait_for_windows(dispov, qtbot):
    """block=True also waits after a call into a window's view; analysis/dispoverlay.py's
    wait_for_windows (a script's several block=False calls) waits until the windows are closed
    -- and returns at once when none is open."""
    from mrpytools.analysis import dispoverlay as D
    from mrpytools.analysis.dispoverlay import get_mlr_view, mr_disp_overlay
    from mrpytools.core.mlr import mlr, open_session
    from mrpytools.gui.show import session_windows
    v, root = dispov
    m = _dispov_map()
    mr_disp_overlay(m, 1, 1, block=False)
    timers = (_dispov_timer(1500, _dispov_close_all), _dispov_timer(30000, _dispov_close_all))
    try:
        v2, _ = mr_disp_overlay(-m, 1, 1, get_mlr_view(), overlayName="minus", block=True)
    finally:
        _dispov_stop(*timers)
    assert v2 is None and not session_windows() and not mlr.is_open
    open_session(str(root))
    assert D.wait_for_windows() is False                    # (no window: at once)
    mr_disp_overlay(m, 1, 1, block=False)
    mr_disp_overlay(-m, 1, 1, get_mlr_view(), overlayName="minus")
    timers = (_dispov_timer(1500, _dispov_close_all), _dispov_timer(30000, _dispov_close_all))
    try:
        assert D.wait_for_windows() is True
    finally:
        _dispov_stop(*timers)
    assert not session_windows() and not mlr.is_open


def test_disp_overlay_inside_a_running_event_loop_never_waits(dispov, qtbot, monkeypatch):
    """Called while Qt's event loop runs (a plugin's or a timer's code in the mrLoadRet
    program): it returns at once with the window open, whatever block says; IPython with %gui
    qt (a fake shell) returns at once too; IPython without an event loop gets Qt's turned on."""
    import types
    from mrpytools.analysis import dispoverlay as D
    from mrpytools.analysis.dispoverlay import mr_disp_overlay
    from mrpytools.core.mlr import open_session
    from mrpytools.core.view import view_get
    v, root = dispov
    results = []
    timers = (_dispov_timer(0, lambda: results.append(mr_disp_overlay(_dispov_map(), 1, 1,
                                                                      block=True))),
              _dispov_timer(30000, _dispov_close_all))       # (never hang the run)
    try:
        qtbot.waitUntil(lambda: bool(results), timeout=20000)
    finally:
        _dispov_stop(*timers)
    w_view, _ = results[0]
    assert w_view is not None and view_get(w_view, "fignum").isVisible()
    _dispov_close_all()                             # (mrQuit: the session closed with it)
    open_session(str(root))
    calls = []
    shell = types.SimpleNamespace(active_eventloop="qt", parent=None,
                                  enable_gui=lambda gui=None: calls.append(gui))
    fake = types.ModuleType("IPython")
    fake.get_ipython = lambda: shell
    monkeypatch.setitem(sys.modules, "IPython", fake)
    assert D.ipython_state() == "qt"
    w_view, _ = mr_disp_overlay(_dispov_map(), 1, 1)                 # block None: returns
    assert w_view is not None and calls == []
    _dispov_close_all()
    open_session(str(root))

    def enable(gui=None):
        calls.append(gui)
        shell.active_eventloop = gui
    shell.active_eventloop, shell.enable_gui = None, enable
    w_view, _ = mr_disp_overlay(_dispov_map(), 1, 1)                 # (%gui qt turned on)
    assert w_view is not None and calls == ["qt"] and shell.active_eventloop == "qt"


def test_disp_overlay_command_opens_the_window(dispov, qtbot, monkeypatch):
    """`mrpytools disp-overlay <session> <map.nii> --scan 2 --name zmap` (not waited for:
    block=False): the window on the session with the file's map as the overlay so named."""
    import argparse
    from mrpytools import cli
    from mrpytools.core.view import view_get
    from mrpytools.gui.show import session_windows
    from mrpytools.io import nifti
    from mrpytools.io.matfile import MatStruct
    v, root = dispov
    pd = np.ones((8, 1))
    pd[1:4, 0] = (2.0, 2.0, 3.0)
    q = np.diag([2.0, 2.0, 3.0, 1.0])
    f = str(root / "zstat1.nii")
    nifti.write_nifti(f, _dispov_map().astype(np.float32),
                      MatStruct(pixdim=pd, qform44=q, qform_code=1.0, sform44=q, sform_code=1.0),
                      "float32")
    p = argparse.ArgumentParser(prog="mrpytools")
    cli._add_disp_overlay_parser(p.add_subparsers(dest="cmd"))
    args = p.parse_args(["disp-overlay", str(root), f, "--scan", "2", "--range", "0", "18",
                         "--name", "zmap"])
    monkeypatch.chdir(root)                         # (the command goes into the session)
    assert cli.cmd_disp_overlay(args, block=False) == 0
    (win,) = session_windows()
    qtbot.waitUntil(lambda: _dispov_overlay_names(win) == ["zmap"], timeout=10000)
    assert view_get(win.v, "curScan") == 2
    o = view_get(win.v, "overlay")
    np.testing.assert_array_equal(o.range, [[0, 18]])


# ----------------------------------------------------------------------------------------------
# the polygon tool's corners can be moved, added and removed until the polygon is accepted
# (roi/tools.py, "Editing"; gui/imageview.py set_preview's handles)
# ----------------------------------------------------------------------------------------------
def _show_the_tseries_volume(win, qtbot):
    """The tseries volume as the window's base (a single 2-D image), if a flat or surface is
    shown."""
    if win.stackA.currentIndex() != 0:
        win.basePopup.setCurrentIndex(4)
        win.basePopup.activated.emit(4)                         # tseries volume (single axis)
        qtbot.waitUntil(lambda: win.stackA.currentIndex() == 0, timeout=5000)
        qtbot.waitUntil(lambda: win.imageView._shape != (361, 361), timeout=5000)


def _polygon_on_the_volume(win, qtbot, monkeypatch, create=True, tool="polygon", sgn=1):
    """ROI > Create > Polygon (or Add, on the ROI made before; or another ``tool``, or Subtract:
    ``sgn`` 0) on the tseries volume, with the keyboard's modifiers pinned
    (test_draw_roi_rectangle_polygon_and_undo says why). Returns the
    tool, the image view, four corners of a rectangle around the image's centre -- far enough
    apart on the screen for a press on one not to take another --, and 8 screen pixels in the
    image's units across and down (more than a click's slack: a drag)."""
    from mrpytools.core.mlr import mlr
    from mrpytools.roi.tools import CLICK_PX, PICK_PX
    monkeypatch.setattr(win, "_tool_modifiers", lambda: (False, False))
    _show_the_tseries_volume(win, qtbot)
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: d)       # New ROI dialog: defaults
    win._start_tool(tool, sgn, create=create)
    iv = win.imageView
    h, w = iv._shape
    dx, dy = max(4, w // 5), max(4, h // 5)
    x0, y0 = w // 2, h // 2
    corners = [(x0 - dx, y0 - dy), (x0 + dx, y0 - dy), (x0 + dx, y0 + dy), (x0 - dx, y0 + dy)]
    sx, sy = iv.pixels_per_unit()
    assert min(dx * sx, dy * sy) > 2 * PICK_PX and min(sx, sy) >= 1 and CLICK_PX < 8, \
        "the image is too small on the screen for this test"
    return win._tool, iv, corners, (8 / sx, 8 / sy)


def _roi_pixel_count(win):
    from mrpytools.core.view import view_get
    c = view_get(win.v, "roiCoords")
    return 0 if c is None else np.asarray(c).shape[1]


@pytest.mark.session
def test_polygon_corners_are_edited_before_the_polygon_is_accepted(win, qtbot, monkeypatch):
    """ROI > Create > Polygon: until the polygon is accepted its corners are handles -- one is
    dragged (the hand cursor on it), one dragged out of an edge and removed again with Backspace;
    a click on the first corner closes the outline, which the status bar says, Backspace opens it
    again, and Return applies the polygon as it stands then: the voxels of the pixels inside the
    moved outline."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.core.view import view_get
    from mrpytools.roi.draw import poly_mask
    cs = QtCore.Qt.CursorShape
    t, iv, corners, (ux, uy) = _polygon_on_the_volume(win, qtbot, monkeypatch)
    assert t is not None and t.method == "getpts" and t.editable
    h, w = iv._shape
    assert t.bounds == (0.5, 0.5, np.nextafter(w + 0.5, 0), np.nextafter(h + 0.5, 0))
    assert win.statusBar().currentMessage().startswith(
        "New ROI: Click the polygon corners; Return, a double-click or a right-click finishes")

    def click(x, y):
        win._tool_pointer("press", x, y, 1)
        win._tool_pointer("release", x, y, 1)
    for x, y in corners:
        click(x, y)
    assert t.points == [(float(x), float(y)) for x, y in corners] and iv.handle_count() == 4
    (x1, y1), (x2, y2), (x3, y3) = corners[1], corners[2], corners[3]
    win._tool_pointer("move", x1, y1, 1)                        # over the second corner
    assert t.hot_corner == 1 and iv.cursor().shape() == cs.OpenHandCursor
    # the pointer leaving the image is on no corner (Qt's Leave on the canvas)
    QtWidgets.QApplication.sendEvent(iv.canvas.native, QtCore.QEvent(QtCore.QEvent.Type.Leave))
    assert t.hot_corner is None and iv.cursor().shape() == cs.CrossCursor
    win._tool_pointer("move", x1, y1, 1)
    win._tool_pointer("press", x1, y1, 1)
    assert t.dragging and iv.cursor().shape() == cs.ClosedHandCursor and len(t.points) == 4
    nx, ny = x1 - ux, y1 + uy                                   # 8 pixels left and down: into the rectangle
    win._tool_pointer("drag", nx, ny, 1)                        # it follows the pointer
    assert t.points[1] == (nx, ny)
    win._tool_pointer("release", nx, ny, 1)
    assert not t.dragging and t.points[1] == (nx, ny) and iv.cursor().shape() == cs.OpenHandCursor
    win._tool_pointer("move", nx, ny + uy, 1)                   # a move without the button: nothing follows
    assert t.points[1] == (nx, ny)
    # the edge between the third and fourth corners: a drag takes a corner out of it; Backspace
    # with the pointer on that corner removes it
    mx, my = (x2 + x3) / 2, (y2 + y3) / 2
    win._tool_pointer("move", mx, my, 1)
    assert t.hot_corner is None and iv.handle_count() == 5      # the fainter handle on the edge
    assert iv.cursor().shape() == cs.CrossCursor
    win._tool_pointer("press", mx, my, 1)
    assert len(t.points) == 4                                   # (held: a click would add at the end)
    win._tool_pointer("drag", mx, my - uy, 1)                   # 8 pixels up, into the rectangle
    win._tool_pointer("release", mx, my - uy, 1)
    assert len(t.points) == 5 and t.points[3] == (mx, my - uy) and iv.handle_count() == 5
    win._tool_key("backspace")
    assert len(t.points) == 4 and t.hot_corner is None and iv.handle_count() == 4
    # the first corner: the outline closes; Backspace right then opens it again; closed, a click
    # away from it adds nothing, and Backspace there opens it too
    click(*corners[0])
    assert t.closed and win._tool is t
    assert win.statusBar().currentMessage().startswith("New ROI: Outline closed: Return")
    win._tool_key("backspace")
    assert not t.closed and len(t.points) == 4
    assert win.statusBar().currentMessage().startswith("New ROI: Click the polygon corners")
    click(*corners[0])
    assert t.closed
    click((x1 + x3) / 2, (y1 + y3) / 2)                         # (the rectangle's centre)
    assert len(t.points) == 4 and win._tool is t and t.closed
    win._tool_key("backspace")
    assert not t.closed and len(t.points) == 4
    click(*corners[0])
    assert t.closed
    points = np.array(t.points)
    win._tool_key("enter")
    qtbot.waitUntil(lambda: win._tool is None, timeout=5000)
    assert not iv.tool_active and iv.handle_count() == 0 and not iv._preview
    # the pixels inside the outline, one voxel each -- unless the base is shown turned by an
    # angle that is no multiple of 90 degrees (several pixels then show one voxel)
    inside = int(poly_mask(iv._shape, points[:, 0], points[:, 1]).sum())
    n = _roi_pixel_count(win)
    assert 0 < n <= inside
    if float(np.ravel(view_get(win.v, "rotate"))[0]) % 90 == 0:
        assert n == inside


@pytest.mark.session
def test_polygon_tool_on_real_mouse_events(win, qtbot, monkeypatch):
    """The polygon tool on Qt's own mouse events on the image (Qt -> vispy -> the tool): clicks
    add corners; a press on a corner and moves with the button held drag it -- Qt's state of the
    buttons says which move is a drag --, a move without the button drags nothing; a click and
    at once a press-and-drag on the corner just placed, which Qt reports as a double click, moves
    that corner; a double click ends the polygon when its button is released."""
    from PySide6 import QtCore, QtWidgets
    t, iv, corners, (ux, uy) = _polygon_on_the_volume(win, qtbot, monkeypatch)
    native = iv.canvas.native
    E, B = QtCore.QEvent.Type, QtCore.Qt.MouseButton
    unit = 1.5 / min(iv.pixels_per_unit())                      # a pixel and a half: the events' rounding

    def near(p, q):
        return abs(p[0] - q[0]) <= unit and abs(p[1] - q[1]) <= unit
    # the real pointer, if it moves over the image meanwhile, must not reach the tool (a move
    # without a button lets go of a held corner): the window system's events pass the canvas by;
    # the events sent to it here do not
    transparent = QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents
    native.setAttribute(transparent, True)
    try:
        for x, y in corners[:3]:
            _drag(qtbot, native, [iv.canvas_xy(x, y)])          # a click
        assert len(t.points) == 3 and all(near(p, c) for p, c in zip(t.points, corners))
        assert iv.handle_count() == 3 and win._tool is t
        # the second corner dragged 8 pixels left and down, in two moves
        (x1, y1) = corners[1]
        _drag(qtbot, native, [iv.canvas_xy(x1, y1), iv.canvas_xy(x1 - ux / 2, y1 + uy / 2),
                              iv.canvas_xy(x1 - ux, y1 + uy)])
        assert len(t.points) == 3 and near(t.points[1], (x1 - ux, y1 + uy)) and not t.dragging
        QtWidgets.QApplication.sendEvent(native, _mouse(E.MouseMove, iv.canvas_xy(x1 - ux, y1 + 3 * uy)))
        qtbot.wait(30)
        assert near(t.points[1], (x1 - ux, y1 + uy))            # no button: nothing follows
        # a fourth corner placed and taken at once: press, release, double-click press, moves, release
        (x3, y3) = corners[3]
        p, q = iv.canvas_xy(x3, y3), iv.canvas_xy(x3 + ux, y3 - uy)
        _send_mouse(native, E.MouseButtonPress, p, B.LeftButton, B.LeftButton)
        _send_mouse(native, E.MouseButtonRelease, p, B.LeftButton, B.NoButton)
        _send_mouse(native, E.MouseButtonDblClick, p, B.LeftButton, B.LeftButton)
        qtbot.wait(30)
        _send_mouse(native, E.MouseMove, q, B.NoButton, B.LeftButton)
        qtbot.wait(30)
        _send_mouse(native, E.MouseButtonRelease, q, B.LeftButton, B.NoButton)
        qtbot.wait(30)
        assert win._tool is t and len(t.points) == 4 and near(t.points[3], (x3 + ux, y3 - uy))
        # a double click (on the corner just moved, the last one): the polygon is applied at its release
        for kind, button, buttons in ((E.MouseButtonPress, B.LeftButton, B.LeftButton),
                                      (E.MouseButtonRelease, B.LeftButton, B.NoButton),
                                      (E.MouseButtonDblClick, B.LeftButton, B.LeftButton)):
            _send_mouse(native, kind, q, button, buttons)
        assert win._tool is t and t.dragging                    # held until the release
        _send_mouse(native, E.MouseButtonRelease, q, B.LeftButton, B.NoButton)
        qtbot.waitUntil(lambda: win._tool is None, timeout=5000)
        assert _roi_pixel_count(win) > 0 and not iv.tool_active and iv.handle_count() == 0
    finally:
        native.setAttribute(transparent, False)


@pytest.mark.session
def test_polygon_tool_follows_the_roipolygonmethod_preference(win, qtbot, monkeypatch):
    """Edit > Preferences' roiPolygonMethod says what ends a polygon (drawROI.m:268): with
    'roipoly' a double click closes the outline, which stays to be adjusted -- the right button
    does nothing to a closed outline --, and Return applies it; with 'getptsNoDoubleClick' a
    double click is two clicks and only Return ends. (The default, 'getpts', ends with the double
    click: the tests above.)"""
    from mrpytools.core import prefs
    prefs.set_pref("roiPolygonMethod", "roipoly")               # (in memory: nothing is saved)
    t, iv, corners, (ux, uy) = _polygon_on_the_volume(win, qtbot, monkeypatch)
    assert t.method == "roipoly"
    assert "double-click or right-click closes the outline" in win.statusBar().currentMessage()

    def click(x, y, double=False, button=1):
        win._tool_pointer("press", x, y, button)
        win._tool_pointer("release", x, y, button)
        if double:
            win._tool_pointer("double", x, y, button)
            win._tool_pointer("release", x, y, button)
    for x, y in corners[:3]:
        click(x, y)
    click(*corners[3], double=True)
    assert win._tool is t and t.closed and len(t.points) == 4
    assert win.statusBar().currentMessage().startswith("New ROI: Outline closed")
    click(1, 1, double=True, button=2)                          # the right button, away from the outline
    assert win._tool is t and t.closed and len(t.points) == 4
    (x1, y1) = corners[1]
    win._tool_pointer("press", x1, y1, 1)                       # still to be adjusted
    win._tool_pointer("drag", x1 - ux, y1, 1)
    win._tool_pointer("release", x1 - ux, y1, 1)
    assert t.points[1] == (x1 - ux, float(y1)) and win._tool is t
    win._tool_key("enter")
    qtbot.waitUntil(lambda: win._tool is None, timeout=5000)
    n = _roi_pixel_count(win)
    assert n > 0
    prefs.set_pref("roiPolygonMethod", "getptsNoDoubleClick")
    t, iv, corners, (ux, uy) = _polygon_on_the_volume(win, qtbot, monkeypatch, create=False)
    assert t.method == "getptsNoDoubleClick" and win.statusBar().currentMessage().startswith("Add: ")
    for x, y in corners:
        click(x, y, double=True)
    assert win._tool is t and not t.closed and len(t.points) == 4      # no second point per double click
    win._tool_key("escape")
    assert win._tool is None and _roi_pixel_count(win) == n


@pytest.mark.session
def test_closed_polygon_is_dragged_whole_and_nudged_with_the_arrow_keys(win, qtbot, monkeypatch):
    """A closed outline is moved as a whole by a drag that starts inside it (the four-arrows
    cursor there). The arrow keys move the corner under the pointer -- and go on moving it when
    it has left the pointer --, away from the corners the whole outline: a screen pixel a press,
    ten with Shift. They are the tool's only while its outline has a corner. Return applies the
    outline where it then is."""
    from PySide6 import QtCore
    from mrpytools.core.view import view_get
    from mrpytools.roi.draw import poly_mask
    t, iv, corners, (ux, uy) = _polygon_on_the_volume(win, qtbot, monkeypatch)
    native = iv.canvas.native
    E, B, cs = QtCore.QEvent.Type, QtCore.Qt.MouseButton, QtCore.Qt.CursorShape
    keys = {sc.key().toString(): sc for sc in win._nudge_shortcuts}
    assert sorted(keys) == sorted(m + k for m in ("", "Shift+") for k in ("Left", "Right", "Up", "Down"))
    assert not any(sc.isEnabled() for sc in keys.values())      # no corner yet: the arrow keys are the window's
    # (the real pointer: not into this -- the window is this test's own)
    native.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
    for c in corners + corners[:1]:                             # four corners, and the first again: closed
        _drag(qtbot, native, [iv.canvas_xy(*c)])
    assert t.closed and len(t.points) == 4 and all(sc.isEnabled() for sc in keys.values())
    assert "drag inside it to move it all" in win.statusBar().currentMessage()
    # inside it: the four arrows, and a drag moves every corner
    x0, y0 = sum(c[0] for c in corners) / 4, sum(c[1] for c in corners) / 4
    start = iv.canvas_xy(x0, y0)
    _send_mouse(native, E.MouseMove, start, B.NoButton, B.NoButton)
    assert t.hot_inside and iv.cursor().shape() == cs.SizeAllCursor
    _drag(qtbot, native, [start, iv.canvas_xy(x0 + ux, y0 + uy / 2), iv.canvas_xy(x0 + 2 * ux, y0 + uy)])
    moved = [(c[0] + 2 * ux, c[1] + uy) for c in corners]       # 16 pixels to the right, 8 down
    assert [tuple(p) for p in t.points] == [pytest.approx(m, abs=1e-3) for m in moved]
    assert t.closed and not t.dragging and iv.handle_count() == 4
    # the arrow keys, the pointer inside: the whole outline
    sx, sy = iv.pixels_per_unit()
    keys["Right"].activated.emit()
    keys["Shift+Down"].activated.emit()
    moved = [(m[0] + 1 / sx, m[1] + 10 / sy) for m in moved]
    assert [tuple(p) for p in t.points] == [pytest.approx(m, abs=1e-3) for m in moved]
    # the pointer on a corner: that corner, also once it has left the pointer (8 pixels: out of reach)
    _send_mouse(native, E.MouseMove, iv.canvas_xy(*moved[2]), B.NoButton, B.NoButton)
    assert t.hot_corner == 2 and iv.cursor().shape() == cs.OpenHandCursor
    for _ in range(8):
        keys["Left"].activated.emit()
    moved[2] = (moved[2][0] - 8 / sx, moved[2][1])
    assert [tuple(p) for p in t.points] == [pytest.approx(m, abs=1e-3) for m in moved] and t.hot_corner == 2
    points = np.array(t.points)
    win._tool_key("enter")
    qtbot.waitUntil(lambda: win._tool is None, timeout=5000)
    assert not any(sc.isEnabled() for sc in keys.values())      # the arrow keys are the window's again
    inside = int(poly_mask(iv._shape, points[:, 0], points[:, 1]).sum())
    n = _roi_pixel_count(win)
    assert 0 < n <= inside
    if float(np.ravel(view_get(win.v, "rotate"))[0]) % 90 == 0:
        assert n == inside


@pytest.mark.session
def test_roi_tool_tints_the_pixels_it_would_take_and_counts_them(win, qtbot, monkeypatch):
    """While a polygon is drawn the pixels inside its corners -- what Return would apply: the
    rubber band to the pointer is no part of it -- are tinted on the image, and the status bar's
    right end says how many they are. The tint follows a dragged corner; F hides and shows it;
    when the tool ends both go, and the ROI has the voxels of exactly those pixels."""
    from mrpytools.core.view import view_get
    from mrpytools.roi.draw import poly_mask
    t, iv, corners, (ux, uy) = _polygon_on_the_volume(win, qtbot, monkeypatch)
    label = win._count_label
    assert label.isVisible() and label.text() == "0 pixels inside (F hides the tint)"
    assert iv.fill_mask is None and not iv.fill.visible
    toggle = next(sc for sc in win._tool_shortcuts if sc.key().toString() == "F")
    assert toggle.isEnabled()

    def click(x, y):
        win._tool_pointer("press", x, y, 1)
        win._tool_pointer("release", x, y, 1)

    def inside():
        pts = np.array(t.points)
        return poly_mask(iv._shape, pts[:, 0], pts[:, 1])
    for x, y in corners[:2]:
        click(x, y)
    assert iv.fill_mask is None and win._fill_count == 0        # two corners hold nothing
    click(*corners[2])
    n3 = int(inside().sum())
    assert n3 > 0 and np.array_equal(iv.fill_mask, inside()) and iv.fill.visible
    assert label.text() == f"{n3} pixels inside (F hides the tint)"
    win._tool_pointer("move", *corners[3], 1)                   # the rubber band to the pointer: no part of it
    assert np.array_equal(iv.fill_mask, inside()) and win._fill_count == n3
    click(*corners[3])
    n4 = int(inside().sum())
    assert n4 > n3 and np.array_equal(iv.fill_mask, inside()) and win._fill_count == n4
    x1, y1 = corners[1]                                         # a corner dragged: the tint follows
    win._tool_pointer("press", x1, y1, 1)
    win._tool_pointer("drag", x1 - (corners[1][0] - corners[0][0]) / 2, y1, 1)     # half way to the first corner
    n = int(inside().sum())
    assert n < n4 and np.array_equal(iv.fill_mask, inside()) and label.text().startswith(f"{n} pixels inside")
    win._tool_pointer("release", x1 - (corners[1][0] - corners[0][0]) / 2, y1, 1)
    toggle.activated.emit()                                     # F: the tint goes, the number stays
    assert iv.fill_mask is None and not iv.fill.visible and label.text() == f"{n} pixels inside (F shows the tint)"
    toggle.activated.emit()
    assert np.array_equal(iv.fill_mask, inside()) and iv.fill.visible
    mask = inside()
    win._tool_key("enter")
    qtbot.waitUntil(lambda: win._tool is None, timeout=5000)
    assert iv.fill_mask is None and not iv.fill.visible and not label.isVisible() and not toggle.isEnabled()
    assert win._fill_count is None
    count = _roi_pixel_count(win)
    assert 0 < count <= int(mask.sum())
    if float(np.ravel(view_get(win.v, "rotate"))[0]) % 90 == 0:
        assert count == int(mask.sum())


@pytest.mark.session
def test_freehand_tool_traces_an_outline_that_becomes_a_polygon(win, qtbot, monkeypatch):
    """ROI > Create > Freehand: the outline is traced with the button held -- the pixels inside
    the trace are tinted as it grows --, and the release makes it a closed polygon with far fewer
    corners than the trace had points, to be adjusted as any polygon and applied with Return."""
    from PySide6 import QtCore
    from mrpytools.core.view import view_get
    from mrpytools.roi.draw import poly_mask
    roi_menu = _top_menu(win, "ROI")
    for sub in ("Create", "Add", "Subtract"):                   # the port's two tools, after MATLAB's
        assert [a.text() for a in _submenu(roi_menu, sub).actions()][-3:] == ["", "Freehand", "Brush"]
    t, iv, corners, (ux, uy) = _polygon_on_the_volume(win, qtbot, monkeypatch, tool="freehand")
    native = iv.canvas.native
    E, B = QtCore.QEvent.Type, QtCore.Qt.MouseButton
    assert t.descriptor == "freehand" and t.outline is None and t.method == "getpts"
    assert win.statusBar().currentMessage() == "New ROI: Hold the mouse button and trace the outline; let go to " \
                                               "close it (Esc cancels)"
    # (the real pointer: not into this -- the window is this test's own)
    native.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
    x0, y0 = sum(c[0] for c in corners) / 4, sum(c[1] for c in corners) / 4
    rx, ry = corners[1][0] - x0, corners[2][1] - y0             # an ellipse through the rectangle's sides
    angles = np.linspace(0, 2 * np.pi, 97)[:-1]
    path = [iv.canvas_xy(x0 + rx * np.cos(a), y0 + ry * np.sin(a)) for a in angles]
    _send_mouse(native, E.MouseButtonPress, path[0], B.LeftButton, B.LeftButton)
    for p in path[1:49]:
        _send_mouse(native, E.MouseMove, p, B.NoButton, B.LeftButton)
    assert t.outline is None and iv.fill_mask is not None       # half way round: the trace so far, tinted
    half = int(iv.fill_mask.sum())
    assert 0 < half == win._fill_count
    for p in path[49:]:
        _send_mouse(native, E.MouseMove, p, B.NoButton, B.LeftButton)
    _send_mouse(native, E.MouseButtonRelease, path[-1], B.LeftButton, B.NoButton)
    assert t.outline == "polygon" and t.closed and t.editable and win._tool is t
    assert 5 <= len(t.points) <= 48 and iv.handle_count() == len(t.points)      # (the trace: 96 moves)
    assert win.statusBar().currentMessage().startswith("New ROI: Outline closed: Return")
    pts = np.array(t.points)
    inside = poly_mask(iv._shape, pts[:, 0], pts[:, 1])
    assert np.array_equal(iv.fill_mask, inside) and int(inside.sum()) > half
    assert win._count_label.text().startswith(f"{int(inside.sum())} pixels inside")
    # the outline is the polygon tool's now: a drag inside it moves it all
    start = iv.canvas_xy(x0, y0)
    _send_mouse(native, E.MouseMove, start, B.NoButton, B.NoButton)
    assert t.hot_inside
    _drag(qtbot, native, [start, iv.canvas_xy(x0 + ux, y0), iv.canvas_xy(x0 + 2 * ux, y0)])
    assert np.array(t.points) == pytest.approx(pts + (2 * ux, 0), abs=1e-3)
    pts = np.array(t.points)
    mask = poly_mask(iv._shape, pts[:, 0], pts[:, 1])
    win._tool_key("enter")
    qtbot.waitUntil(lambda: win._tool is None, timeout=5000)
    assert iv.fill_mask is None and not win._count_label.isVisible()
    n = _roi_pixel_count(win)
    assert 0 < n <= int(mask.sum())
    if float(np.ravel(view_get(win.v, "rotate"))[0]) % 90 == 0:
        assert n == int(mask.sum())


@pytest.mark.session
def test_brush_paints_and_erases_voxels(win, qtbot, monkeypatch):
    """ROI > Create > Brush paints the pixels within its radius of the pointer's path -- tinted
    and counted as they are painted; [ and ] change its size, a stroke with Alt / Command held
    unpaints, Backspace takes back the last stroke, Return applies. ROI > Subtract > Brush is the
    eraser: its strokes take voxels out of the ROI."""
    from PySide6 import QtCore
    from mrpytools.core.view import view_get
    t, iv, corners, (ux, uy) = _polygon_on_the_volume(win, qtbot, monkeypatch, tool="brush")
    native = iv.canvas.native
    keys = {sc.key().toString(): sc for sc in win._tool_shortcuts}
    assert t.descriptor == "brush" and t.radius == 1.5 and keys["["].isEnabled() and keys["]"].isEnabled()
    assert win.statusBar().currentMessage().startswith("New ROI: Brush, radius 1.5 pixels: paint")
    # (the real pointer: not into this -- the window is this test's own)
    native.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
    h, w = iv._shape
    x0, y0 = w // 2, h // 2                                     # a pixel's centre

    def painted():
        return set() if iv.fill_mask is None else {(int(c) + 1, int(r) + 1) for r, c in zip(*np.nonzero(iv.fill_mask))}

    def block(xs, ys):
        return {(x, y) for x in xs for y in ys}
    _drag(qtbot, native, [iv.canvas_xy(x0, y0)])                # a dab: the pixels within 1.5 of its centre
    assert painted() == block(range(x0 - 1, x0 + 2), range(y0 - 1, y0 + 2)) and win._fill_count == 9
    assert win._count_label.text() == "9 pixels inside (F hides the tint)"
    assert len(t.preview()) == 1 and len(t.preview()[0][0]) == 32      # the brush's reach around the pointer
    # a stroke four pixels to the right, two rows further down
    _drag(qtbot, native, [iv.canvas_xy(x0, y0 + 4), iv.canvas_xy(x0 + 2, y0 + 4), iv.canvas_xy(x0 + 4, y0 + 4)])
    stroke = block(range(x0 - 1, x0 + 6), range(y0 + 3, y0 + 6))
    assert painted() == block(range(x0 - 1, x0 + 2), range(y0 - 1, y0 + 2)) | stroke and win._fill_count == 30
    win._tool_key("backspace")                                  # the last stroke is taken back
    assert win._fill_count == 9
    keys["]"].activated.emit()                                  # a larger brush
    assert t.radius == 2.0 and win.statusBar().currentMessage().startswith("New ROI: Brush, radius 2 pixels")
    _drag(qtbot, native, [iv.canvas_xy(x0, y0)])
    assert win._fill_count == 13 and (x0 + 2, y0) in painted() and (x0 + 2, y0 + 1) not in painted()
    keys["["].activated.emit()
    keys["["].activated.emit()
    assert t.radius == 1.0
    monkeypatch.setattr(win, "_tool_modifiers", lambda: (True, False))     # Alt / Command held: unpaint
    _drag(qtbot, native, [iv.canvas_xy(x0, y0)])
    monkeypatch.setattr(win, "_tool_modifiers", lambda: (False, False))
    assert win._fill_count == 13 - 5 and (x0, y0) not in painted() and (x0 + 1, y0 + 1) in painted()
    # two quick unpainting dabs at one place reach the tool as a click and a double click (Qt
    # sends the second press as one): both unpaint
    monkeypatch.setattr(win, "_tool_modifiers", lambda: (True, False))
    p = iv.canvas_xy(x0 + 1, y0 + 1)
    E, B = QtCore.QEvent.Type, QtCore.Qt.MouseButton
    for kind, button, buttons in ((E.MouseButtonPress, B.LeftButton, B.LeftButton),
                                  (E.MouseButtonRelease, B.LeftButton, B.NoButton),
                                  (E.MouseButtonDblClick, B.LeftButton, B.LeftButton),
                                  (E.MouseButtonRelease, B.LeftButton, B.NoButton)):
        _send_mouse(native, kind, p, button, buttons)
    qtbot.wait(50)
    monkeypatch.setattr(win, "_tool_modifiers", lambda: (False, False))
    assert win._fill_count == 7 and (x0 + 1, y0 + 1) not in painted()
    mask = iv.fill_mask.copy()
    win._tool_key("enter")
    qtbot.waitUntil(lambda: win._tool is None, timeout=5000)
    assert iv.fill_mask is None and not keys["["].isEnabled()
    turned = float(np.ravel(view_get(win.v, "rotate"))[0]) % 90 != 0
    n = _roi_pixel_count(win)
    assert 0 < n <= int(mask.sum()) and (turned or n == 7)
    # the eraser: ROI > Subtract > Brush on the same ROI
    t, iv, corners, _ = _polygon_on_the_volume(win, qtbot, monkeypatch, create=False, tool="brush", sgn=0)
    assert t.sgn == 0 and t.radius == 1.0                       # (the brush's size is the window's to remember)
    assert win.statusBar().currentMessage().startswith("Subtract: Brush, radius 1 pixel:")
    keys["]"].activated.emit()
    assert t.radius == 1.5
    _drag(qtbot, native, [iv.canvas_xy(x0 + 2, y0)])            # over the ring's right side: two of its pixels
    assert painted() == block(range(x0 + 1, x0 + 4), range(y0 - 1, y0 + 2))
    win._tool_key("enter")
    qtbot.waitUntil(lambda: win._tool is None, timeout=5000)
    assert turned or _roi_pixel_count(win) == 7 - 2


@pytest.mark.session
def test_draw_around_other_rois(win, qtbot, monkeypatch):
    """ROI > Draw Around Other ROIs: while it is checked, a polygon drawn over another ROI that is
    shown takes none of that ROI's voxels -- the tint leaves its pixels out, the status bar says
    how many, and the two ROIs share no voxel; unchecked, the next polygon overlaps."""
    from mrpytools.core.view import view_get
    from mrpytools.roi.draw import other_rois_mask, poly_mask

    def click(x, y):
        win._tool_pointer("press", x, y, 1)
        win._tool_pointer("release", x, y, 1)

    def voxels(roi):
        c = view_get(win.v, "roiCoords", roi)
        return set() if c is None else {tuple(col) for col in np.asarray(c)[:3].T.round().astype(int).tolist()}

    def polygon(points):
        """ROI > Create > Polygon through ``points``; its tool, before it is applied."""
        t, iv, _, _ = _polygon_on_the_volume(win, qtbot, monkeypatch)
        for p in points:
            click(*p)
        return t, iv
    win._roi_show_actions["all perimeter"].trigger()            # the ROIs are shown: they count
    t, iv, corners, _ = _polygon_on_the_volume(win, qtbot, monkeypatch)
    for c in corners:
        click(*c)
    first_mask = poly_mask(iv._shape, *np.array(t.points).T)
    turned = float(np.ravel(view_get(win.v, "rotate"))[0]) % 90 != 0
    win._tool_key("enter")
    qtbot.waitUntil(lambda: win._tool is None, timeout=5000)
    qtbot.wait(50)                                              # (the redraw, as in the window's real course)
    first = int(np.ravel(view_get(win.v, "currentROI"))[0])
    assert voxels(first)
    item = win._keep_out_action
    assert item.text() == "Draw Around Other ROIs" and item.isCheckable() and not item.isChecked() and not win._keep_out
    item.trigger()
    assert item.isChecked() and win._keep_out
    assert win.statusBar().currentMessage().startswith("Draw Around Other ROIs: drawing leaves out")
    # a second ROI: the same rectangle half its width further right, over the first one's half
    shift = (corners[1][0] - corners[0][0]) / 2
    moved = [(x + shift, y) for x, y in corners]
    t, iv = polygon(moved)
    second = int(np.ravel(view_get(win.v, "currentROI"))[0])
    assert second != first
    full = poly_mask(iv._shape, *np.array(t.points).T)
    others = other_rois_mask(win.v)                             # the pixels that show other ROIs' voxels
    assert (full & others).sum() > 0 and (others & first_mask).sum() >= (0.9 if turned else 1) * first_mask.sum()
    assert np.array_equal(iv.fill_mask, full & ~others)         # the tint leaves them out
    assert win._count_label.text() == "%d pixels inside, %d of other ROIs left out (F hides the tint)" % (
        (full & ~others).sum(), (full & others).sum())
    win._tool_key("enter")
    qtbot.waitUntil(lambda: win._tool is None, timeout=5000)
    qtbot.wait(50)
    assert voxels(second) and not (voxels(second) & voxels(first))      # a border, no voxel shared
    # an Add tool on the first ROI, given up, and a new ROI at once (no redraw in between): the
    # pixels left out are the new ROI's others -- the first ROI among them
    from mrpytools.core.view import view_set
    view_set(win.v, "currentROI", first)
    win._start_tool("polygon", 1)
    for p in moved[:3]:
        click(*p)
    win._tool_key("escape")
    down = [(x, y + (corners[2][1] - corners[1][1]) / 2) for x, y in corners]    # half its height further down
    t, iv = polygon(down)
    lower = poly_mask(iv._shape, *np.array(t.points).T)
    others = other_rois_mask(win.v)
    assert (others & first_mask).sum() > 0 and (lower & ~others).sum() > 0
    assert np.array_equal(iv.fill_mask, lower & ~others)
    win._tool_key("escape")
    view_set(win.v, "currentROI", second)
    # taking voxels out is not held back: ROI > Subtract > Polygon over both
    t, iv, _, _ = _polygon_on_the_volume(win, qtbot, monkeypatch, create=False, sgn=0)
    for p in moved:
        click(*p)
    assert np.array_equal(iv.fill_mask, full) and "left out" not in win._count_label.text()
    win._tool_key("escape")
    # unchecked: the next ROI overlaps the first
    item.trigger()
    assert not item.isChecked() and not win._keep_out
    t, iv = polygon(moved)
    third = int(np.ravel(view_get(win.v, "currentROI"))[0])
    assert np.array_equal(iv.fill_mask, full) and win._count_label.text().startswith(f"{int(full.sum())} pixels inside (")
    win._tool_key("enter")
    qtbot.waitUntil(lambda: win._tool is None, timeout=5000)
    qtbot.wait(50)
    assert voxels(third) & voxels(first) and voxels(third) >= voxels(second)


@pytest.mark.session
def test_surface_polygon_point_is_picked_up_with_m_and_put_down(win, qtbot, monkeypatch):
    """The polygon tool on a surface: M picks up the boundary point nearest the pointer -- it goes
    with the pointer, the paths to its neighbours with it --, a click puts it down (no new
    point), Esc puts a carried point back; the tool's clicks are otherwise as before."""
    from mrpytools.core.mlr import mlr
    from mrpytools.core.view import view_get
    from mrpytools.gui.surfpick import PREVIEW_TAG
    monkeypatch.setattr(win, "_tool_modifiers", lambda: (False, False))   # (see the ROI test)
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: d)
    drawer = _show_surface(win, qtbot)
    iv = win.imageView
    w, h = iv.surface.canvas.size
    a, b, c, far = (iv.pick_surface_vertex(p) for p in ((w / 2, h / 2), (w / 2 + 40, h / 2),
                                                        (w / 2 + 40, h / 2 + 40), (w / 2 - 30, h / 2 + 30)))
    assert min(a, b, c, far) >= 0 and len({a, b, c, far}) == 4, "four places on the surface, 30-40 pixels apart"
    win._start_tool("polygon", 1, create=True)
    t = win._tool
    assert t is not None and t.descriptor == "surface polygon"
    for v in (a, b, c):
        win._surface_pointer("press", v, 1)
    assert t.vertices == [a, b, c]
    keys = {sc.key().toString(): sc for sc in win._tool_shortcuts}
    assert keys["M"].isEnabled()
    win._surface_pointer("move", b, 1)                          # the pointer on the second point
    assert t.vertices == [a, b, c] and t.held_vertex is None
    keys["M"].activated.emit()                                  # M: it is picked up
    assert t.held_vertex == 1 and win.statusBar().currentMessage().startswith("New ROI: Point picked up")
    win._surface_pointer("move", far, 1)                        # and goes with the pointer
    assert t.vertices == [a, far, c]
    vt = np.asarray(view_get(win.v, "baseSurface").vtcs, dtype=float)

    def dots():
        found = [d for d in drawer._drawn if getattr(d.item, "tag", "") == PREVIEW_TAG + ":vertices"]
        return np.asarray(found[0].item.points, dtype=float) if found else np.zeros((0, 3))
    qtbot.waitUntil(lambda: len(dots()) == 3 and np.allclose(dots()[1], vt[far]), timeout=5000)
    win._surface_pointer("press", far, 1)                       # a click puts it down: no fourth point
    assert t.vertices == [a, far, c] and t.held_vertex is None and win._tool is t
    assert win.statusBar().currentMessage().startswith("New ROI: Click each boundary vertex")
    win._surface_pointer("move", c, 1)                          # the third point picked up, carried,
    keys["M"].activated.emit()                                  # and put back with Esc
    assert t.held_vertex == 2
    win._surface_pointer("move", b, 1)
    assert t.vertices == [a, far, b]
    win._tool_key("escape")
    assert t.vertices == [a, far, c] and t.held_vertex is None and win._tool is t
    win._tool_key("escape")                                     # nothing carried: the tool is cancelled
    assert win._tool is None
    qtbot.waitUntil(lambda: len(dots()) == 0, timeout=5000)


@pytest.mark.session
def test_roi_tool_keys_through_qts_shortcuts(win, qtbot, monkeypatch):
    """The polygon tool's keys the way Qt takes them (the other tests call the shortcuts' slots):
    with View > Arrow Keys on, an arrow key moves the tool's corner and the slice stays; while a
    text field has the keyboard the arrow keys and the tools' letters are the field's. The
    shortcuts serve the active window only: skipped where the desktop does not make this one
    active."""
    from PySide6 import QtCore, QtWidgets
    from mrpytools.core.view import view_get
    t, iv, corners, _ = _polygon_on_the_volume(win, qtbot, monkeypatch)
    native = iv.canvas.native
    for c in corners[:3]:
        win._tool_pointer("press", *c, 1)
        win._tool_pointer("release", *c, 1)
    win._tool_pointer("move", *corners[2], 1)                   # the pointer on the third corner
    assert t.hot_corner == 2 and all(sc.isEnabled() for sc in win._nudge_shortcuts)
    win.raise_()
    win.activateWindow()
    native.setFocus()
    qtbot.wait(200)
    if QtWidgets.QApplication.activeWindow() is not win:
        pytest.skip("the window is not the active one here: Qt's shortcuts do not serve it")
    K, keypad = QtCore.Qt.Key, QtCore.Qt.KeyboardModifier.KeypadModifier     # (the Mac's arrow keys carry it)
    win._arrow_action.trigger()                                 # View > Arrow Keys on: the tool's keys still win
    assert win._arrow_keys
    slice_before, before = view_get(win.v, "curSlice"), np.array(t.points)
    sx, sy = iv.pixels_per_unit()
    qtbot.keyClick(native, K.Key_Right, keypad)
    assert win._tool is t and view_get(win.v, "curSlice") == slice_before
    assert np.array(t.points)[2] == pytest.approx(before[2] + (1 / sx, 0), abs=1e-3)
    assert np.array(t.points)[:2] == pytest.approx(before[:2])
    edit = win.sliceSE.edit                                     # a text field: its keys are its own
    edit.setFocus()
    qtbot.wait(50)
    assert not any(sc.isEnabled() for sc in win._nudge_shortcuts)
    before = np.array(t.points)
    qtbot.keyClick(edit, K.Key_Left, keypad)
    qtbot.keyClicks(edit, "f]m")
    assert np.array_equal(np.array(t.points), before) and win._fill_on and win._tool is t
    edit.setText(str(int(slice_before)))                        # (as it was, for when the field is left)
    win._arrow_action.trigger()
    win._cancel_tool()
    assert win._tool is None and not any(sc.isEnabled() for sc in win._nudge_shortcuts)


# ----------------------------------------------------------------------------------------------
# zoom and pan of the 2-D image (gui/imageview.py, "zoom and pan"; the arithmetic: gui/viewport.py,
# tests/test_viewport.py). The events are made here and sent to the canvas: the tests show how the
# code reads Qt's events and that they reach it through the canvas' filter and the window's key
# filter -- what a wheel, a trackpad or a Magic Mouse really send is the click-through's to see.
# ----------------------------------------------------------------------------------------------
def _send_scroll(native, pos, pixels, modifiers=None):
    """A trackpad's scroll at canvas position ``pos``: Qt's wheel event with a pixel delta and a
    scroll phase (a wheel's notches: _send_wheel)."""
    from PySide6 import QtCore, QtGui, QtWidgets
    p = QtCore.QPointF(float(pos[0]), float(pos[1]))
    QtWidgets.QApplication.sendEvent(native, QtGui.QWheelEvent(
        p, p, QtCore.QPoint(int(pixels[0]), int(pixels[1])), QtCore.QPoint(0, 0), QtCore.Qt.MouseButton.NoButton,
        modifiers or QtCore.Qt.KeyboardModifier.NoModifier, QtCore.Qt.ScrollPhase.ScrollUpdate, False))


def _send_pinch(native, pos, value):
    """A trackpad's pinch at canvas position ``pos``: Qt's native gesture event, magnified by
    ``value`` since the last one."""
    from PySide6 import QtCore, QtGui, QtWidgets
    p = QtCore.QPointF(float(pos[0]), float(pos[1]))
    QtWidgets.QApplication.sendEvent(native, QtGui.QNativeGestureEvent(
        QtCore.Qt.NativeGestureType.ZoomNativeGesture, QtGui.QPointingDevice.primaryPointingDevice(), 2,
        p, p, native.mapToGlobal(p), float(value), QtCore.QPointF()))


@pytest.mark.session
def test_image_zoom_with_the_wheel_and_the_view_menu(win, qtbot):
    """The 2-D image zooms with the mouse wheel and with a pinch about the pointer -- the image's
    point under it stays under it, once the view shows less than the image both ways --, between
    the fitted image and a view 8 image pixels across; View > Zoom In / Zoom Out / Zoom to Fit
    zoom about the middle; the status bar says the zoom. The zoom stays when the slice changes
    and goes when another base is shown. No key changes the view behind the window's back
    (vispy's cameras reset themselves on Backspace)."""
    from PySide6 import QtCore, QtGui, QtWidgets
    from mrpytools.core.view import view_get
    flat = win.basePopup.currentIndex()
    _show_the_tseries_volume(win, qtbot)
    iv = win.imageView
    native, vp = iv.canvas.native, iv.viewport
    assert iv.can_zoom() and iv.zoom == 1.0
    h, w = iv._shape
    fitted, scale = iv.canvas_xy(1, 1), iv.pixels_per_unit()
    p = iv.canvas_xy(0.4 * w, 0.4 * h)                          # the pointer, on the image
    # (the real pointer and wheel: not into this -- the window is this test's own)
    native.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
    _send_wheel(native, p)                                      # a notch, away from the hand
    assert iv.zoom == pytest.approx(1.25)
    assert iv.pixels_per_unit() == pytest.approx((1.25 * scale[0], 1.25 * scale[1]), rel=1e-4)
    assert win.statusBar().currentMessage().startswith("Zoom 1.25")
    _send_wheel(native, p, steps=-1)                            # towards the hand: out
    assert iv.zoom == 1.0 and iv.canvas_xy(1, 1) == pytest.approx(fitted, abs=1e-3)
    _send_wheel(native, p, pixels=20)                           # (macOS gives a wheel's notch a distance
    assert iv.zoom == pytest.approx(1.25)                       #  in pixels too: a wheel all the same --
    _send_wheel(native, p, steps=-1, pixels=-20)                #  what tells a trackpad's scroll is its phase)
    assert iv.zoom == 1.0
    _send_pinch(native, p, 0.25)                                # a trackpad's pinch: Qt's native gesture
    assert iv.zoom == pytest.approx(1.25)
    _send_pinch(native, p, -0.2)
    assert iv.zoom == 1.0 and iv.canvas_xy(1, 1) == pytest.approx(fitted, abs=1e-3)
    # further in, until the view shows less than the image both ways: from there on the image's
    # point under the pointer stays where it is
    for _ in range(60):
        if min(vp.room()) > 0 or iv.zoom == iv.zoom_max():
            break
        _send_wheel(native, p)
    assert min(vp.room()) > 0 and iv.zoom < iv.zoom_max()
    zoom, under = iv.zoom, iv._axes_xy(p)
    _send_wheel(native, p)
    assert iv.zoom > zoom and iv._axes_xy(p) == pytest.approx(under, abs=1e-3)
    # the same zoom and place on another slice
    zoom, centre = iv.zoom, vp.center
    n = int(view_get(win.v, "curSlice"))
    other = n - 1 if n > 1 else n + 1
    win.sliceSE.edit.setText(str(other))
    win.sliceSE.edit.editingFinished.emit()
    qtbot.waitUntil(lambda: view_get(win.v, "curSlice") == other, timeout=5000)
    qtbot.wait(200)                                             # (its redraw)
    assert iv.zoom == zoom and vp.center == centre
    # Backspace reaching the canvas -- a key of the ROI tools, pressed once more after a tool
    # has ended -- changes nothing (vispy's own cameras reset themselves on it: gui/cameras.py)
    under = iv._axes_xy(p)
    QtWidgets.QApplication.sendEvent(native, QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Backspace, QtCore.Qt.KeyboardModifier.NoModifier))
    assert iv._axes_xy(p) == pytest.approx(under, abs=1e-6)
    # the View menu: about the middle of the view
    items = {a.text(): a for a in _top_menu(win, "View").actions()}
    assert [k.toString() for k in items["Zoom In"].shortcuts()] == ["Ctrl+=", "Ctrl++"]
    assert (items["Zoom Out"].shortcut().toString(), items["Zoom to Fit"].shortcut().toString()) == ("Ctrl+-", "Ctrl+0")
    middle = (native.width() / 2, native.height() / 2)
    items["Zoom to Fit"].trigger()
    assert iv.zoom == 1.0 and iv.canvas_xy(1, 1) == pytest.approx(fitted, abs=1e-3)
    assert win.statusBar().currentMessage() == "Zoom: the whole image"
    iv.cam2d.rect = (0, 0, 1, 1)                                # (whatever else changed the camera:
    items["Zoom to Fit"].trigger()                              #  the menu is the way back)
    assert iv.canvas_xy(1, 1) == pytest.approx(fitted, abs=1e-3)
    items["Zoom Out"].trigger()
    assert iv.zoom == 1.0 and win.statusBar().currentMessage() == "Zoom: the whole image is shown"
    at_middle = iv._axes_xy(middle)
    items["Zoom In"].trigger()
    items["Zoom In"].trigger()
    assert iv.zoom == pytest.approx(1.25 ** 2) and iv._axes_xy(middle) == pytest.approx(at_middle, abs=1e-3)
    items["Zoom Out"].trigger()
    assert iv.zoom == pytest.approx(1.25)
    for _ in range(60):                                         # the limit: 8 image pixels along the
        items["Zoom In"].trigger()                              # canvas' smaller side
    sx, sy = iv.pixels_per_unit()
    assert iv.zoom == iv.zoom_max()
    assert min(native.width() / sx, native.height() / sy) == pytest.approx(8, rel=1e-3)
    assert win.statusBar().currentMessage().startswith("Zoom: no closer")
    # another base: its whole image -- and its first notch is said, though the zoom is one the
    # status bar said before
    items["Zoom to Fit"].trigger()
    items["Zoom In"].trigger()
    assert win.statusBar().currentMessage().startswith("Zoom 1.25")
    win.basePopup.setCurrentIndex(flat)
    win.basePopup.activated.emit(flat)
    qtbot.waitUntil(lambda: iv._shape == (361, 361), timeout=10000)
    assert iv.zoom == 1.0
    win.statusBar().clearMessage()
    _send_wheel(native, iv.canvas_xy(100, 100))
    assert iv.zoom == pytest.approx(1.25) and win.statusBar().currentMessage().startswith("Zoom 1.25")


@pytest.mark.session
def test_image_pan_by_dragging_and_scrolling(win, qtbot, monkeypatch):
    """The zoomed image moves with a drag of the middle button, with a drag of the left button
    while Space is held (the hand cursor; no click reaches the window then) and with a
    trackpad's scroll, as far as its edges; with Command held the scroll zooms, and on the
    fitted image, where there is nothing to move, the status bar says how to zoom. Space's hold
    ends when the window is left."""
    from PySide6 import QtCore, QtGui, QtWidgets
    _show_the_tseries_volume(win, qtbot)
    iv = win.imageView
    native, vp = iv.canvas.native, iv.viewport
    E, B, cs = QtCore.QEvent.Type, QtCore.Qt.MouseButton, QtCore.Qt.CursorShape
    clicks = []
    iv.clicked.connect(lambda row, col: clicks.append((row, col)))
    # (the real pointer: not into this -- the window is this test's own)
    native.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
    p = (native.width() / 2, native.height() / 2)
    q = (p[0] + 20, p[1] - 10)
    _send_scroll(native, p, (0, 12))                            # fitted: nothing to move
    assert iv.zoom == 1.0 and win.statusBar().currentMessage().startswith("Zoom: a pinch")
    while iv.zoom_at(2.0):                                      # as close as it goes, about the middle
        pass
    unit = vp.unit()
    assert min(vp.room()) > 160, "the image cannot be moved 80 pixels both ways at its closest here"

    def moved(c, dx, dy):                                       # the view's centre after the image moved
        return pytest.approx((c[0] - dx * unit, c[1] - dy * unit), abs=1e-6)
    # the middle button
    c, under = vp.center, iv._axes_xy(p)
    _send_mouse(native, E.MouseButtonPress, p, B.MiddleButton, B.MiddleButton)
    assert native.cursor().shape() == cs.ClosedHandCursor
    _send_mouse(native, E.MouseMove, q, B.NoButton, B.MiddleButton)
    assert vp.center == moved(c, 20, -10)
    assert iv._axes_xy(q) == pytest.approx(under, abs=1e-3)     # the image went with the pointer
    _send_mouse(native, E.MouseButtonRelease, q, B.MiddleButton, B.NoButton)
    c = vp.center
    _send_mouse(native, E.MouseMove, p, B.NoButton, B.NoButton)
    assert vp.center == c and clicks == []
    # Space and the left button (the window active, no text field with the keyboard, no dialog,
    # no popup: pinned, whatever the desktop is doing meanwhile)
    win.isActiveWindow = lambda: True
    for name in ("focusWidget", "activeModalWidget", "activePopupWidget"):
        monkeypatch.setattr(QtWidgets.QApplication, name, staticmethod(lambda: None))
    no, space = QtCore.Qt.KeyboardModifier.NoModifier, QtCore.Qt.Key.Key_Space
    QtWidgets.QApplication.sendEvent(win, QtGui.QKeyEvent(E.KeyPress, space, no, " ", False))
    assert iv.pan_key and native.cursor().shape() == cs.OpenHandCursor
    _send_mouse(native, E.MouseButtonPress, p, B.LeftButton, B.LeftButton)
    _send_mouse(native, E.MouseMove, q, B.NoButton, B.LeftButton)
    _send_mouse(native, E.MouseButtonRelease, q, B.LeftButton, B.NoButton)
    assert vp.center == moved(c, 20, -10) and clicks == []
    # a second such button during the drag: used up too, and the drag goes on
    c = vp.center
    _send_mouse(native, E.MouseButtonPress, p, B.MiddleButton, B.MiddleButton)
    _send_mouse(native, E.MouseButtonPress, p, B.LeftButton, B.MiddleButton | B.LeftButton)
    _send_mouse(native, E.MouseButtonRelease, p, B.LeftButton, B.MiddleButton)
    _send_mouse(native, E.MouseMove, q, B.NoButton, B.MiddleButton)
    _send_mouse(native, E.MouseButtonRelease, q, B.MiddleButton, B.NoButton)
    assert vp.center == moved(c, 20, -10) and clicks == []
    QtWidgets.QApplication.sendEvent(win, QtGui.QKeyEvent(E.KeyRelease, space, no, " ", False))
    assert not iv.pan_key and native.cursor().shape() not in (cs.OpenHandCursor, cs.ClosedHandCursor)
    c = vp.center
    _send_mouse(native, E.MouseButtonPress, p, B.LeftButton, B.LeftButton)     # without Space: a click
    _send_mouse(native, E.MouseButtonRelease, p, B.LeftButton, B.NoButton)
    assert vp.center == c and len(clicks) == 1
    # a trackpad's scroll moves it, as far as the image's corner
    _send_scroll(native, p, (12, -7))
    assert vp.center == moved(c, 12, -7)
    for _ in range(400):
        _send_scroll(native, p, (500, 500))
    corner = iv.canvas.scene.node_transform(iv.view.scene).map((0, 0))[:2]
    assert tuple(float(v) for v in corner) == pytest.approx((-0.1, -0.1), abs=1e-3)    # (the fit's border)
    c = vp.center
    _send_scroll(native, p, (500, 500))
    assert vp.center == c
    # with Command held the scroll zooms
    iv.zoom_fit()
    c = vp.center
    _send_scroll(native, p, (0, 40), QtCore.Qt.KeyboardModifier.ControlModifier)
    assert iv.zoom == pytest.approx(np.exp(0.2)) and vp.center == pytest.approx(c, abs=1e-6)
    # Space still held when the window is left: its release goes elsewhere, the hold ends here
    _send_mouse(native, E.MouseMove, p, B.NoButton, B.NoButton)
    QtWidgets.QApplication.sendEvent(win, QtGui.QKeyEvent(E.KeyPress, space, no, " ", False))
    assert iv.pan_key
    win.isActiveWindow = lambda: False
    win.changeEvent(QtCore.QEvent(E.ActivationChange))
    assert not iv.pan_key and native.cursor().shape() != cs.OpenHandCursor


@pytest.mark.session
def test_roi_polygon_in_a_zoomed_view(win, qtbot, monkeypatch):
    """An ROI polygon drawn while the image is zoomed: the tool's distances are the screen's (its
    scale follows the zoom), its corners stay on the image when the view is zoomed or moved, a
    click lands on the image's point under the pointer, the rubber band ends at what is under
    the pointer after the menu zoomed the image under it, and the ROI takes the pixels inside."""
    from PySide6 import QtCore
    from mrpytools.core.view import view_get
    from mrpytools.roi.draw import poly_mask
    t, iv, corners, (ux, uy) = _polygon_on_the_volume(win, qtbot, monkeypatch)
    native, vp = iv.canvas.native, iv.viewport
    E, B = QtCore.QEvent.Type, QtCore.Qt.MouseButton
    h, w = iv._shape
    # (the real pointer: not into this -- the window is this test's own)
    native.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
    _drag(qtbot, native, [iv.canvas_xy(*corners[0])])           # a corner by a click, fitted
    scale = t.scale
    _send_wheel(native, iv.canvas_xy(w / 2, h / 2), steps=2)    # zoomed about the image's middle
    assert iv.zoom == pytest.approx(1.25 ** 2)
    assert t.scale == pytest.approx((scale[0] * 1.25 ** 2, scale[1] * 1.25 ** 2), rel=1e-4)
    assert t.points == [pytest.approx(corners[0], abs=1e-3)]
    for x, y in corners[1:]:
        _drag(qtbot, native, [iv.canvas_xy(x, y)])              # the others in the zoomed view
    assert [tuple(p) for p in t.points] == [pytest.approx(c, abs=1e-3) for c in corners]
    # the pointer inside the outline: the rubber band from the last corner ends there; the menu
    # zooms about the middle of the view, and the band ends at what is under the pointer now
    (x0, y0), (x2, y2) = corners[0], corners[2]
    inside = iv.canvas_xy(0.25 * x0 + 0.75 * x2, 0.25 * y0 + 0.75 * y2)
    _send_mouse(native, E.MouseMove, inside, B.NoButton, B.NoButton)
    before = iv._axes_xy(inside)
    assert tuple(t.preview()[0][0][-1]) == pytest.approx(before, abs=1e-3)
    items = {a.text(): a for a in _top_menu(win, "View").actions()}
    items["Zoom In"].trigger()
    after = iv._axes_xy(inside)
    assert max(abs(after[0] - before[0]), abs(after[1] - before[1])) > 0.05
    assert tuple(t.preview()[0][0][-1]) == pytest.approx(after, abs=1e-3)
    items["Zoom Out"].trigger()
    assert iv.zoom == pytest.approx(1.25 ** 2)
    centre = vp.center
    start = iv.canvas_xy(*corners[1])                           # the middle button on a corner: the image
    _send_mouse(native, E.MouseButtonPress, start, B.MiddleButton, B.MiddleButton)     # moves, not it
    _send_mouse(native, E.MouseMove, (start[0] + 16, start[1] + 16), B.NoButton, B.MiddleButton)
    _send_mouse(native, E.MouseButtonRelease, (start[0] + 16, start[1] + 16), B.MiddleButton, B.NoButton)
    assert vp.center != centre and not t.dragging
    assert [tuple(p) for p in t.points] == [pytest.approx(c, abs=1e-3) for c in corners]
    points = np.array(t.points)
    win._tool_key("enter")
    qtbot.waitUntil(lambda: win._tool is None, timeout=5000)
    assert iv.zoom == pytest.approx(1.25 ** 2)                  # the zoom stays after the tool
    inside = int(poly_mask(iv._shape, points[:, 0], points[:, 1]).sum())
    n = _roi_pixel_count(win)
    assert 0 < n <= inside
    if float(np.ravel(view_get(win.v, "rotate"))[0]) % 90 == 0:
        assert n == inside
