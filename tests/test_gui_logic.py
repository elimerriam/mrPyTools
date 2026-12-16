"""Tests for gui/logic.py (no Qt): widget state, callbacks, mouse coordinates, formatting."""

import numpy as np
import pytest

from mrpytools.gui import logic as L


def test_this_num2str_and_num2str():
    """The overlay Min / Max boxes write their values with mlrGuiSet's thisNum2str
    (mlrGuiSet.m:754-760: num2str(value,'%.6f') for a value that is no whole number -- NaN and
    Inf too, rem(NaN, 1) and rem(Inf, 1) being NaN --, num2str(value) for one): core/
    paramsinfo.py this_num2str, the one copy. The window's own copy (num2str6, until 2026-12-16)
    wrote NaN 'nan', Inf 'inf', -Inf '-inf' and 1e16 '10000000000000000'."""
    from mrpytools.core import paramsinfo as P
    assert L.this_num2str is P.this_num2str
    for value, text in [(0.2, "0.200000"), (1.0, "1"), (6.2831853, "6.283185"),
                        (-2.5, "-2.500000"), (1e-7, "0.000000"), (-0.0, "0"),
                        (np.nan, "NaN"), (np.inf, "Inf"), (-np.inf, "-Inf"),
                        (1e16, "1e+16"), (-1e16, "-1e+16"), (1e15, "1000000000000000"),
                        (123456789.5, "123456789.500000")]:
        assert L.this_num2str(value) == text, value
    assert L.num2str(73.2558) == "73.2558" and L.num2str(90.0) == "90" and L.num2str(0.5) == "0.5"
    # the edit boxes' default text is MATLAB's num2str (mlrGuiSet: scan, slice, cortical depths,
    # rotate, tilt): five significant digits below 1 -- '0.12346', not the old copy's '0.1235',
    # which an edit read back as another value (a depth of 1/6 came back as 0.1667)
    from mrpytools import mlab
    assert L.num2str is mlab.num2str
    assert L.num2str(0.123456) == "0.12346" and L.num2str(1 / 6) == "0.16667"
    assert L.num2str(-0.123456) == "-0.12346" and L.num2str(359.99999) == "360"


def test_overlay_minmax_text(monkeypatch):
    """mlrGuiSet 'overlayMin' / 'overlayMax': the clip floored (min) / ceiled (max) to 1e-6 when
    it is no whole number, clipped to the slider's range (clipToSlider: a NaN passes, as no
    comparison holds), then written with thisNum2str -- a NaN clip shows 'NaN' (it showed 'nan'),
    a whole number beyond 1e15 num2str's '1e+16'."""
    def state(rng, clip):
        values = {"overlayRange": np.array([rng], dtype=float),
                  "overlayClip": np.array([clip], dtype=float)}
        monkeypatch.setattr(L, "_vg", lambda v, what, o: values[what])
        return L.overlay_minmax_state(None, 1)
    rng, lo, hi, lo_s, hi_s = state([0, 1], [0.1234567, 0.7654321])
    assert (lo, hi, lo_s, hi_s) == (0.123456, 0.765433, "0.123456", "0.765433")
    assert state([0, 1], [np.nan, np.nan])[3:] == ("NaN", "NaN")
    assert state([0, 1], [np.nan, 0.5])[3:] == ("NaN", "0.500000")
    assert state([0, 1e17], [0, 1e16])[3:] == ("0", "1e+16")
    assert state([-5, 5], [-9.5, 9.25])[3:] == ("-5", "5")                  # (clipped)


def test_format_coords_empty_and_values():
    assert L.format_coords(None)["scan"] == ""
    f = L.format_coords({"base": np.array([86.9, 49.51, 126.6]), "scan": np.array([96, 85, 38]),
                         "tal": None, "magnet": np.array([-2.1, -52.3, -24.8]),
                         "overlayName": "ph", "overlayValue": 0.342954})
    assert f == {"scan": "[96 85 38]", "base": "[86.9 49.51 126.6]", "thirdLabel": "Magnet",
                 "third": "[-2.1 -52.3 -24.8]", "overlayLabel": "ph", "overlay": "[0.342954]"}


@pytest.fixture
def sview(session_dir, monkeypatch):
    from mrpytools.core.lastview import mr_open_window
    from mrpytools.core.mlr import mlr, open_session
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    mlr.gui_state = {}                    # (this test's HeadlessUI: conftest headless_ui)
    v = mr_open_window(figure=1.0)
    yield v
    mlr.reset()


@pytest.mark.session
def test_widget_state_rows_swap_with_base_type(sview):
    from mrpytools.core.view import view_set
    v = sview
    L.update_gui_state(v, True, 1)
    s = L.widget_state(v)                                        # flat (restored)
    assert s["baseType"] == 1 and s["showDepth"] and s["showGyrus"] and not s["showSlice"]
    assert s["groups"][s["group"] - 1] == "Averages" and s["nScans"] == 1
    assert s["overlays"] == ["co", "amp", "ph"] and s["curOverlay"] == [3] and s["clipAcross"]
    assert s["displayMode"] == 5 and s["rois"] == ["lV1"]
    view_set(v, "curBase", 5)
    s = L.widget_state(v)                                        # volume
    assert s["showSlice"] and not s["showDepth"] and not s["showTilt"] and s["nSlices"] == 204
    view_set(v, "curBase", 1)
    s = L.widget_state(v)                                        # surface
    assert s["showTilt"] and s["rotate"] == 215 and s["tilt"] == 23


@pytest.mark.session
def test_clipping_list_and_minmax(sview):
    from mrpytools.core.mlr import mlr
    from mrpytools.core.view import view_get
    v = sview
    gs = L.update_gui_state(v, True, 3)
    assert gs["clippingOverlaysListbox"] == ["* co", "  amp", "  ph"]
    assert view_get(v, "curClippingOverlay") == 3
    rng, lo, hi, lo_s, hi_s = L.overlay_minmax_state(v, 1)
    assert rng == [0.0, 1.0] and lo == pytest.approx(0.2) and (lo_s, hi_s) == ("0.200000", "1")
    gs = L.update_gui_state(v, False, 1)                          # clip across off: current overlay only
    assert gs["clippingOverlaysListbox"] == ["  ph"]


@pytest.mark.session
def test_callbacks(sview):
    from mrpytools.core.view import view_get
    v = sview
    L.update_gui_state(v, True, 3)
    assert L.on_depth(v, "max", 0.7, True, 0.5, 0.5)
    np.testing.assert_allclose(view_get(v, "corticalDepth"), [[0.7, 0.7]])
    assert L.on_depth(v, "min", 0.2, True, 0.7, 0.7)               # both move to 0.2
    np.testing.assert_allclose(view_get(v, "corticalDepth"), [[0.2, 0.2]])
    assert L.on_depth(v, "max", 0.9, False, 0.2, 0.2)              # unlinked: only max
    np.testing.assert_allclose(view_get(v, "corticalDepth"), [[0.2, 0.9]])
    assert L.on_depth(v, "max", 1.0, True, 0.2, 0.9)               # min -> 0.3: accepted
    np.testing.assert_allclose(view_get(v, "corticalDepth"), [[0.3, 1.0]])
    assert not L.on_depth(v, "min", 0.5, True, 0.3, 1.0)           # max would be 1.2: rejected
    np.testing.assert_allclose(view_get(v, "corticalDepth"), [[0.3, 1.0]])
    L.on_display_mode(v, 1)
    assert view_get(v, "showROIs") == "selected perimeter"
    L.on_overlay_selection(v, [1, 3])
    assert list(np.ravel(view_get(v, "curOverlay"))) == [1, 3]
    assert not L.widget_state(v)["overlayControlsEnabled"]
    L.on_overlay_selection(v, [1])
    L.update_gui_state(v, False, 1)                               # clipping overlay = co
    L.on_overlay_max(v, 1.5, (0.0, 1.0), from_text=True)          # beyond the range: widens it
    np.testing.assert_allclose(view_get(v, "overlayRange", 1), [[0.0, 1.5]])
    np.testing.assert_allclose(view_get(v, "overlayClip", 1), [[0.2, 1.5]])
    L.on_overlay_min(v, -1.0, (0.0, 1.5), from_text=False)        # slider: no widening
    np.testing.assert_allclose(view_get(v, "overlayRange", 1), [[0.0, 1.5]])


@pytest.mark.session
def test_mouse_coords_on_roi_voxel(sview):
    from mrpytools.render.display import refresh_display
    v = sview
    out = refresh_display(v)
    q = out.roi[0]
    r, c = int(q.x[len(q.x) // 2]), int(q.y[len(q.y) // 2])
    m = L.mouse_coords(v, r, c)
    assert m["scan"] is not None and len(m["scan"]) == 3 and m["magnet"] is not None
    assert m["overlayName"] == "ph" and m["overlayValue"] is not None
    assert L.mouse_coords(v, 1, 1)["scan"] is None                # outside the flat (coords 0)
    assert L.mouse_coords(v, 0, 5) is None


@pytest.mark.session
def test_multi_axis_click_moves_cur_coords(sview):
    from mrpytools.core.view import view_get, view_set
    from mrpytools.render.display import refresh_display
    v = sview
    view_set(v, "curBase", 5)                                    # tseries volume
    assert L.multi_axis_mode(v) == 0
    view_set(v, "baseMultiAxis", 1)
    assert L.multi_axis_mode(v) == 1
    out = refresh_display(v)
    assert len(out.parts) == 3 and [p.sliceIndex for p in out.parts] == [1, 2, 3]
    cur = np.ravel(view_get(v, "curCoords")).copy()
    shape = np.asarray(out.parts[2].img).shape[:2]               # axial: rows = dim 1, columns = dim 2
    row, col = 10, 20                                            # displayed (rotated) pixel
    c = L.multi_mouse_coords(v, 3, shape, row, col)
    np.testing.assert_array_equal(c["base"], [col, shape[1] - row + 1, cur[2]])
    assert L.on_multi_click(v, 3, shape, row, col)
    np.testing.assert_array_equal(np.ravel(view_get(v, "curCoords")), [col, shape[1] - row + 1, cur[2]])
    assert view_get(v, "curSlice") == np.ravel(view_get(v, "curCoords"))[int(view_get(v, "baseSliceIndex")) - 1]
    assert not L.on_multi_click(v, 3, shape, 0, 5)               # outside the image
    view_set(v, "baseMultiAxis", 2)
    assert L.multi_axis_mode(v) == 2
    view_set(v, "baseMultiAxis", 0)


@pytest.mark.session
def test_arrow_keys_change_slice_and_scan(sview):
    from mrpytools.core.view import view_get, view_set
    v = sview
    view_set(v, "curBase", 5)                                    # tseries volume
    L.update_gui_state(v, True, 1)
    n = L.widget_state(v)["nSlices"]
    view_set(v, "curSlice", 10)
    assert L.on_arrow_key(v, "right") and view_get(v, "curSlice") == 11
    assert L.on_arrow_key(v, "left") and L.on_arrow_key(v, "left") and view_get(v, "curSlice") == 9
    view_set(v, "curSlice", 1)
    assert not L.on_arrow_key(v, "left") and view_get(v, "curSlice") == 1          # clipped
    view_set(v, "curSlice", n)
    assert not L.on_arrow_key(v, "right")
    assert not L.on_arrow_key(v, "up") and not L.on_arrow_key(v, "down")            # one scan only
    assert not L.on_arrow_key(v, "other")


@pytest.mark.session
def test_registry_actions_follow_the_base_type_and_jobs(sview):
    """What the registry menus show when they open (MainWindow._update_registered_actions):
    Calculate Distance only on a flat; Flat Viewer named Surface Viewer on a surface; while an analysis computes only the plots stay enabled."""
    from mrpytools.core.view import view_set
    names = ["calcDistMenuItemSeg", "flatViewerMenuItem", "plotMeanTseriesCurrentCurrent",
             "corAnal", "infoScanMenuItem", "viewIn3DMenuItem", "addScanMenuItem",
             "selectPluginMenuItem", "noSuchItem"]
    s = L.registry_actions_state(sview, names)                    # the flat base
    assert s == {"calcDistMenuItemSeg": (True, "Calculate Distance (segments)"),
                 "flatViewerMenuItem": (True, "Flat Viewer"),
                 "plotMeanTseriesCurrentCurrent": (True, "Current ROI, Current Scan"),
                 "corAnal": (True, "Correlation Analysis"),
                 "infoScanMenuItem": (True, "Info"),
                 "viewIn3DMenuItem": (True, "3D Viewer"),
                 "addScanMenuItem": (True, "Add Scan"),
                 "selectPluginMenuItem": (True, "Select Plugins")}
    view_set(sview, "curBase", 1)                                 # a surface
    s = L.registry_actions_state(sview, names)
    assert s["calcDistMenuItemSeg"][0] is False and s["flatViewerMenuItem"][1] == "Surface Viewer"
    view_set(sview, "curBase", 5)                                 # a volume
    assert L.registry_actions_state(sview, names)["calcDistMenuItemSeg"][0] is False
    view_set(sview, "curBase", 3)
    busy = L.registry_actions_state(sview, names, busy=True)
    assert busy["plotMeanTseriesCurrentCurrent"][0] and busy["calcDistMenuItemSeg"][0]
    assert busy["infoScanMenuItem"][0]                            # (it only reads)
    assert busy["selectPluginMenuItem"][0]                        # (only preferences)
    assert not busy["corAnal"][0] and not busy["addScanMenuItem"][0]   # (changes the scans)


# --------------------------------------- an interrogator's marks and mouse functions (step 2B)
def test_mouse_functions_and_marks(monkeypatch, headless_ui):
    """What the window asks when the pointer moves or clicks over the main image, and when it
    redraws (plot/mainimage.py state, which searchForVoxel sets)."""
    from mrpytools.core.mlr import mlr
    from mrpytools.plot import mainimage as MI
    monkeypatch.setattr("mrpytools.core.view.view_get", lambda v, name, *a: 3)
    monkeypatch.setattr(mlr, "interrogator", {})
    v = object()
    assert not L.mouse_moved(v, {"base": [1, 2, 3]}) and not L.mouse_pressed(v, None)
    assert not L.mouse_moved(None, None) and L.image_marks(None) is None
    seen = []
    MI.set_mouse_functions(v, move=seen.append, down=lambda c: seen.append(("down", c)))
    assert L.mouse_moved(v, {"base": [1, 2, 3]}) and seen[-1] == {"base": [1, 2, 3]}
    assert L.mouse_moved(v, None) and seen[-1] is None
    assert L.mouse_pressed(v, "c") and seen[-1] == ("down", "c")
    # a failing move function is logged once, quietly (every move); a failing click is reported
    MI.set_mouse_functions(v, move=lambda c: 1 / 0, down=lambda c: 1 / 0)
    assert L.mouse_moved(v, None) and not headless_ui.errors
    assert L.mouse_pressed(v, None) and "ZeroDivisionError" in headless_ui.errors[-1].text
    headless_ui.errors.clear()
    # marks: drawn by the next redraw, dropped by the one after
    m = MI.mark_image(v, points=[[2, 3]])
    assert L.image_marks(v) is m and L.image_marks(v) is None


@pytest.mark.session
def test_search_for_voxel_marks_reach_the_redraw(sview, headless_ui):
    """searchForVoxel on the example session leaves its dots for the window's next redraw."""
    from mrpytools.plot.interrogators import run_interrogator
    res = run_interrogator(sview, "searchForVoxel", [50, 60, 20], None)
    marks = L.image_marks(sview)
    assert marks is not None and np.array_equal(marks.points, res.points)
    assert L.image_marks(sview) is None
