"""Tests for plot/searchvoxel.py (the searchForVoxel interrogator) and plot/mainimage.py (marks on
the main image, the window's mouse functions).

The voxel search is checked on the example session (read-only: nothing is saved) against an
independent computation: scan2base from the scan's and the base's sforms (MATLAB's
shiftOriginXform convention), MATLAB's rounding, and a brute-force distance over every pixel of
the displayed slice's base coordinates (a surface: over every vertex)."""

import numpy as np
import pytest

from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.plot import mainimage as MI
from mrpytools.plot import searchvoxel as SV

S = np.eye(4)
S[:3, 3] = -1                               # shiftOriginXform: 1-based voxels


def _round(x):
    """MATLAB's round, written out (halves away from zero)."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


@pytest.fixture
def ex(session_dir, monkeypatch):
    """The example session as mrLoadRet opens it (Averages, the left flat), nothing saved."""
    from mrpytools.core.lastview import mr_open_window
    from mrpytools.core.mlr import open_session
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    v = mr_open_window(figure=1.0)
    mlr.reset_hooks()
    yield v
    SV.continuous_mode_end()
    mlr.reset()


def _base_num(v, name):
    return int(np.ravel(view_get(v, "baseNum", name))[0])


def _independent_scan2base(v, base_num):
    """inv(base2scan) from the files' sforms (both magnet coordinates: sform_code 1)."""
    sp = view_get(v, "scanParams", view_get(v, "curScan"))
    base = view_get(v, "base", base_num)
    assert float(np.ravel(sp.niftiHdr.sform_code)[0]) == 1
    assert float(np.ravel(base.hdr.sform_code)[0]) == 1
    base2mag = np.asarray(base.hdr.sform44, dtype=float) @ S
    scan2mag = np.asarray(sp.niftiHdr.sform44, dtype=float) @ S
    return np.linalg.inv(base2mag) @ scan2mag


def _brute_force(coords, bv):
    """Every pixel's distance with loops; the minimum; the pixels at it in column-major order."""
    rows, cols = coords.shape[:2]
    d = np.full((rows, cols), np.nan)
    for r in range(rows):
        for c in range(cols):
            p = coords[r, c, :3]
            if not np.any(np.isnan(p)):
                d[r, c] = np.sqrt(sum((_round(p[k]) - bv[k]) ** 2 for k in range(3)))
    dmin = np.nanmin(d)
    pts = [(c + 1, r + 1) for c in range(cols) for r in range(rows) if d[r, c] == dmin]
    return dmin, np.array(pts, dtype=float).reshape(-1, 2)


# ------------------------------------------------------------------------------- arithmetic
@pytest.mark.session
def test_scan_to_base_voxel_matches_the_sforms(ex):
    v = ex
    vol = _base_num(v, "tseries-180216-092303")
    view_set(v, "curBase", vol)
    s2b = _independent_scan2base(v, vol)
    for xyz in ((50, 60, 20), (1, 1, 1), (168, 204, 54), (84, 102, 27)):
        want = _round(s2b @ np.r_[xyz, 1.0])[:3]
        assert np.array_equal(SV.scan_to_base_voxel(v, *xyz), want), xyz


@pytest.mark.session
@pytest.mark.parametrize("orientation, slice_index", [("default", 3), ("axial", 3),
                                                      ("coronal", 2), ("sagittal", 1)])
def test_search_on_the_volume(ex, headless_ui, orientation, slice_index):
    """The volume base: the slice through the voxel in the orientation asked for, and the
    pixels nearest it -- the voxel itself, at distance 0."""
    v = ex
    _, defaults, start = SV.search_params_info(v, 50, 60, 20)
    vol = _base_num(v, "tseries-180216-092303")
    assert start == vol and defaults["baseName"] == "tseries-180216-092303"
    res = SV.search_for_voxel_apply(v, dict(defaults, baseOrientation=orientation))
    assert view_get(v, "curBase") == vol and view_get(v, "baseSliceIndex") == slice_index
    bv = _round(_independent_scan2base(v, vol) @ np.array([50, 60, 20, 1.0]))[:3]
    assert res.base_voxel == tuple(int(c) for c in bv)
    assert view_get(v, "curSlice") == bv[slice_index - 1]
    coords = view_get(v, "cursliceBaseCoords")                # what refreshMLRDisplay left
    dmin, pts = _brute_force(coords, bv)
    assert res.distance == dmin == 0 and res.marked
    assert np.array_equal(res.points, pts) and len(pts) == 1
    # the marked pixel is the voxel: row/column of the displayed slice
    x, y = (int(c) for c in res.points[0])
    assert np.array_equal(_round(coords[y - 1, x - 1]), bv)
    marks = MI.current_marks(v)
    assert np.array_equal(marks.points, res.points) and marks.color == (1.0, 1.0, 0.0)
    assert headless_ui.calls_to("refresh_display")
    assert headless_ui.messages[-1] == (
        "(searchForVoxel) Scan voxel [50 60 20] projects to [%i %i %i] in tseries-180216-092303. "
        "Displaying 1 voxels within a radius of 0.000000." % tuple(bv))


@pytest.mark.session
def test_orientations_act_as_named(ex):
    """MATLAB sets sliceOrientation to the list position minus 1 -- 'axial' gives 1, which is
    sagittal in viewSet. Fixed: each name sets its own orientation."""
    v = ex
    _, defaults, _ = SV.search_params_info(v, 50, 60, 20)
    for name, number in (("axial", 3), ("coronal", 2), ("sagittal", 1)):
        SV.search_for_voxel_apply(v, dict(defaults, baseOrientation=name))
        assert view_get(v, "sliceOrientation") == number, name


@pytest.mark.session
def test_search_on_the_flat(ex, headless_ui):
    """A flat: the scan voxel of a pixel on the patch, searched for, is marked where the brute
    force puts it; maxSearchRadius below the distance found: MATLAB's warning, no marks."""
    from mrpytools.render.display import refresh_display
    v = ex
    flat = view_get(v, "curBase")
    name = view_get(v, "baseName")
    assert view_get(v, "baseType") == 1
    refresh_display(v)
    coords = np.asarray(view_get(v, "cursliceBaseCoords"))
    r, c = 200, 160
    assert not np.any(np.isnan(coords[r - 1, c - 1]))
    b2s = np.asarray(view_get(v, "base2scan"), dtype=float)
    xyz = [int(k) for k in _round(b2s @ np.r_[coords[r - 1, c - 1], 1.0])[:3]]
    _, defaults, _ = SV.search_params_info(v, *xyz)
    res = SV.search_for_voxel_apply(v, dict(defaults, baseName=name, maxSearchRadius=5.0))
    assert view_get(v, "curBase") == flat
    bv = _round(np.linalg.inv(b2s) @ np.r_[xyz, 1.0])[:3]
    dmin, pts = _brute_force(np.asarray(view_get(v, "cursliceBaseCoords")), bv)
    assert res.base_voxel == tuple(int(k) for k in bv)
    assert res.distance == pytest.approx(dmin) and dmin <= 2
    assert np.array_equal(res.points, pts) and res.marked
    # the clicked pixel is among the closest few (a scan voxel spans several base voxels)
    assert np.min(np.hypot(pts[:, 0] - c, pts[:, 1] - r)) < 10
    # a radius below what was found: nothing marked
    MI.clear_marks(v)
    res = SV.search_for_voxel_apply(v, dict(defaults, baseName=name, maxSearchRadius=-1.0))
    assert not res.marked and res.points is None and MI.current_marks(v) is None
    assert headless_ui.warnings[-1] == (
        "(searchForVoxel) No voxel within -1.000000 of searched for voxel. Closest voxel is "
        "within a radius of %f" % dmin)


@pytest.mark.session
def test_search_on_a_surface_marks_the_nearest_vertex(ex, headless_ui):
    """A surface: the vertex whose rounded base coordinates at the displayed depth are nearest
    the voxel (MATLAB plots at the base coordinates in axes whose x and y are swapped)."""
    v = ex
    surf = _base_num(v, "0017b_left_WM")
    view_set(v, "curBase", surf)
    cm = view_get(v, "baseCoordMap")
    coords = np.asarray(cm.coords, dtype=float)
    coords = coords.reshape(coords.shape + (1,) * (5 - coords.ndim), order="F")
    k = int(np.ceil(np.mean(np.ravel(view_get(v, "corticalDepth"))) * coords.shape[4]))
    layer = coords[0, :, 0, :, k - 1]
    b2s = np.asarray(view_get(v, "base2scan"), dtype=float)
    xyz = [int(c) for c in _round(b2s @ np.r_[layer[5000], 1.0])[:3]]
    _, defaults, _ = SV.search_params_info(v, *xyz)
    res = SV.search_for_voxel_apply(v, dict(defaults, baseName="0017b_left_WM"))
    bv = _round(np.linalg.inv(b2s) @ np.r_[xyz, 1.0])[:3]
    d = np.sqrt(((_round(layer) - bv) ** 2).sum(axis=1))
    assert res.vertex == int(np.argmin(d)) and res.distance == pytest.approx(d.min())
    assert res.marked and res.points is None and d.min() <= 2
    assert MI.current_marks(v).vertices == (res.vertex,)
    # the other hemisphere's surface is far from it: the radius applies, nothing is marked
    res = SV.search_for_voxel_apply(v, dict(defaults, baseName="0017b_right_WM"))
    assert not res.marked and res.distance > 5
    assert headless_ui.warnings[-1].startswith("(searchForVoxel) No voxel within 5.000000")


def test_nearest_matches_ties_and_nans():
    d = np.array([[2.0, 1.0, np.nan], [1.0, 3.0, 1.0]])
    dmin, pts = SV.nearest_matches(d)
    assert dmin == 1.0
    assert pts.tolist() == [[1.0, 2.0], [2.0, 1.0], [3.0, 2.0]]     # column-major, (x, y)
    dmin, pts = SV.nearest_matches(np.full((2, 2), np.nan))
    assert np.isnan(dmin) and pts.shape == (0, 2)
    coords = np.zeros((1, 2, 3))
    coords[0, 0] = [1.5, 2.49, -0.5]
    coords[0, 1] = [2.0, 2.0, -1.0]
    # MATLAB's round: 1.5 -> 2, -0.5 -> -1 (Python's round would give 2 and -0)
    assert SV.match_distance(coords, [2, 2, -1]).tolist() == [[0.0, 0.0]]


# ---------------------------------------------------------------------------------- dialog
@pytest.mark.session
def test_dialog_parameters(ex):
    v = ex
    info, defaults, start = SV.search_params_info(v, 50, 60, 20)
    names = [e[0] for e in info]
    assert names == ["baseName", "baseOrientation", "x", "y", "s", "color", "maxSearchRadius",
                     "continuousMode", "dispOverlay", "overlayAlpha"]     # an overlay shows
    d = {e[0]: e for e in info}
    assert d["baseName"][1][0] == "tseries-180216-092303"                # the first volume
    assert sorted(d["baseName"][1]) == sorted(view_get(v, "baseNames"))
    assert d["baseOrientation"][1] == ["default", "axial", "coronal", "sagittal"]
    assert "minmax=[1 168]" in d["x"] and "minmax=[1 204]" in d["y"] and "minmax=[1 54]" in d["s"]
    assert "round=1" in d["x"] and "incdec=[-1 1]" in d["s"]
    assert d["color"][1][:3] == ["yellow", "magenta", "cyan"]
    assert "contingent=continuousMode" in d["dispOverlay"]
    assert defaults == {"baseName": "tseries-180216-092303", "baseOrientation": "default",
                        "x": 50.0, "y": 60.0, "s": 20.0, "color": "yellow",
                        "maxSearchRadius": 5.0, "continuousMode": 1, "dispOverlay": 0,
                        "overlayAlpha": 1.0}
    # no volume base: the current base first, continuous mode off
    view_set(v, "deleteBase", _base_num(v, "tseries-180216-092303"))
    info, defaults, start = SV.search_params_info(v, 5, 6, 2)
    assert start is None and defaults["continuousMode"] == 0
    assert defaults["baseName"] == view_get(v, "baseName")


@pytest.mark.session
def test_interrogator_without_a_gui_searches_the_clicked_voxel(ex, headless_ui):
    """No GUI: the dialog answers with its defaults; continuous mode opens and closes around
    it, as MATLAB's does around its modal dialog."""
    from mrpytools.plot.interrogators import run_interrogator
    v = ex
    res = run_interrogator(v, "searchForVoxel", [50, 60, 20], None)
    assert isinstance(res, SV.SearchResult) and res.marked and res.distance == 0
    names = [c.name for c in headless_ui.calls]
    i, j = names.index("show_figure"), names.index("params_dialog")
    assert i < j < names.index("figure_close")
    assert headless_ui.calls[i].kwargs["window"] == "searchForVoxel"
    assert headless_ui.calls[j].args[0] == "Look for voxel"
    assert not headless_ui.calls[j].kwargs["modal"]
    assert not SV.continuous_mode_active() and MI.mouse_functions(v) == (None, None)


@pytest.mark.session
def test_interrogator_with_a_modeless_dialog(ex, headless_ui, monkeypatch):
    """With a GUI: the interrogator returns at once; the dialog's callback starts and ends
    continuous mode, OK searches and marks, Cancel removes the marks and redraws."""
    v = ex
    got = {}

    def dialog(title, info, defaults=None, *, callback=None, ok_callback=None,
               cancel_callback=None, modal=None, **k):
        got.update(defaults=defaults, callback=callback, ok=ok_callback, cancel=cancel_callback,
                   modal=modal)
        return "the dialog"
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    assert SV.search_for_voxel(v, 1, 1, 50, 60, 20) is None
    assert got["modal"] is False and SV.continuous_mode_active()
    assert MI.mouse_functions(v)[0] is not None
    p = dict(got["defaults"])
    got["callback"](dict(p, continuousMode=0))
    assert not SV.continuous_mode_active() and MI.mouse_functions(v) == (None, None)
    got["callback"](dict(p, continuousMode=1, color="red"))
    assert SV.continuous_mode_active() and SV.continuous_mode().color == (1.0, 0.0, 0.0)
    got["ok"](dict(p, color="red"))
    assert not SV.continuous_mode_active()
    marks = MI.current_marks(v)
    assert marks is not None and marks.color == (1.0, 0.0, 0.0) and len(marks.points) == 1
    n = len(headless_ui.calls_to("refresh_display"))
    got["cancel"]()
    assert MI.current_marks(v) is None and len(headless_ui.calls_to("refresh_display")) == n + 1
    # an error in OK is reported, not raised into the dialog
    got["ok"](dict(p, baseName="no such base"))
    assert headless_ui.errors and "No base named no such base" in headless_ui.errors[-1].text
    headless_ui.errors.clear()


# ------------------------------------------------------------------------- continuous mode
@pytest.mark.session
def test_continuous_mode_follows_the_mouse(ex, headless_ui):
    from mrpytools.gui import logic as L
    from mrpytools.render.display import refresh_display
    v = ex                                        # the flat is shown; the volume is chosen
    _, defaults, _ = SV.search_params_info(v, 50, 60, 20)
    cm = SV.continuous_mode_start(v, defaults)
    assert SV.continuous_mode_start(v, defaults) is cm                # (only one)
    h = headless_ui.figures[-1]
    assert h.name == "searchForVoxel" and all(p.axis_off for p in h.spec.panels)
    vol = _base_num(v, "tseries-180216-092303")
    refresh_display(v)
    c = L.mouse_coords(v, 200, 160)
    assert L.mouse_moved(v, c)                                        # the window's call
    bc = (np.asarray(view_get(v, "base2base", vol)) @ np.r_[c["base"], 1.0])[:3]
    k = _round(bc).astype(int)
    data = view_get(v, "baseData", vol)
    p1, p2, p3 = h.spec.panels
    assert p1.title == "BaseCoord: %i %i %i" % tuple(k)
    assert np.array_equal(p1.image.data, data[:, :, k[2] - 1])        # imagesc(base(:,:,z))
    assert np.array_equal(p2.image.data, data[:, k[1] - 1, :])
    assert np.array_equal(p3.image.data, data[k[0] - 1, :, :])
    assert p1.image.cmap == "gray" and p1.image.clim is None and p1.equal and not p1.axis_off
    assert (p1.traces[0].x[0], p1.traces[0].y[0]) == (bc[1], bc[0])  # plot(bc(2), bc(1), '.')
    assert (p2.traces[0].x[0], p2.traces[0].y[0]) == (bc[2], bc[0])
    assert (p3.traces[0].x[0], p3.traces[0].y[0]) == (bc[2], bc[1])
    assert p1.traces[0].color == (1.0, 1.0, 0.0)
    n = len(headless_ui.calls_to("figure_update"))
    L.mouse_moved(v, c)                                               # same voxel: no redraw
    L.mouse_moved(v, None)                                            # off the image: nothing
    assert len(headless_ui.calls_to("figure_update")) == n
    # outside the chosen base: the first panel says so, the others stay
    L.mouse_moved(v, dict(c, base=np.array([5000.0, 5000.0, 5000.0])))
    q1, q2, q3 = h.spec.panels
    assert q1.axis_off and q1.title == ("Voxel: [ 5000 5000 5000] not found in base "
                                        "tseries-180216-092303 with dims [ 168 54 204]")
    assert q2 is p2 and q3 is p3
    # the overlay on the slices (dispOverlay)
    SV.update_continuous_mode_params(v, dict(defaults, dispOverlay=1, overlayAlpha=0.5))
    L.mouse_moved(v, c)
    img = h.spec.panels[0].image.data
    assert img.shape == data[:, :, 0].shape + (3,) and np.nanmax(img) <= 1
    # a click on the main image ends it (MATLAB's WindowButtonDownFcn): the window closes
    assert L.mouse_pressed(v, c)
    assert not SV.continuous_mode_active() and h.closed
    assert MI.mouse_functions(v) == (None, None) and not L.mouse_pressed(v, c)


@pytest.mark.session
def test_continuous_mode_messages_and_closing_the_window(ex, headless_ui):
    from mrpytools.gui import logic as L
    v = ex
    _, defaults, _ = SV.search_params_info(v, 50, 60, 20)
    SV.continuous_mode_start(v, dict(defaults, baseName="0017b_left_WM"))
    h = headless_ui.figures[-1]
    L.mouse_moved(v, {"base": np.array([10.0, 10.0, 10.0])})
    assert h.spec.panels[0].title == "Continuous mode not implemented for surface/flat maps"
    h.window_closed()                                                 # the user closes it
    assert not SV.continuous_mode_active() and MI.mouse_functions(v) == (None, None)


# ------------------------------------------------------------------------------- mainimage
def test_marks_last_until_the_next_redraw(monkeypatch):
    class V:                                          # a view_get stand-in
        pass
    monkeypatch.setattr("mrpytools.core.view.view_get", lambda v, name, *a: 7)
    monkeypatch.setattr(mlr, "interrogator", {})
    v = V()
    assert MI.marks_to_draw(v) is None
    m = MI.mark_image(v, points=[[3, 4], [5, 6]], color=(0, 1, 0), size=8)
    assert m.points.shape == (2, 2) and m.color == (0.0, 1.0, 0.0) and not m.shown
    assert MI.marks_to_draw(v) is m and m.shown        # this redraw draws them
    assert MI.current_marks(v) is m
    assert MI.marks_to_draw(v) is None                 # the next one drops them
    assert MI.current_marks(v) is None
    MI.mark_image(v, vertices=[12])
    MI.clear_marks(v)
    assert MI.marks_to_draw(v) is None
    # mouse functions: installed per view, removed only by their owner
    MI.set_mouse_functions(v, move=print, down=len, owner="me")
    assert MI.mouse_functions(v) == (print, len)
    MI.clear_mouse_functions(v, owner="someone else")
    assert MI.mouse_functions(v) == (print, len)
    MI.clear_mouse_functions(v, owner="me")
    assert MI.mouse_functions(v) == (None, None) and mlr.interrogator[7] == {}
