"""Tests for plugins/mlrAnatomy.py (mrLoadRet/Plugin/mlrAnatomy/mlrAnatomyPlugin.m): the panel
'Multiple base display' as MATLAB creates it, driven as the GUI drives it (core/panels.py
user_edit), the viewSet callbacks that keep it current, Make plane and calcPlaneCoords (against a
literal transcription of MATLAB's code and hand-computed interpolation), and a plane base through
viewSet newBase, isbase, File > Base anatomy > Save, mrLastView.mat and the display.

The plugin module is imported inside the tests (its registrations, made at import, would
otherwise outlive the test that made them: tests/conftest.py restores the registry after each
test, and a module is imported once); the fixture registers them again for each test."""

import os

import numpy as np
import pytest

import _example_data
from _session_factory import make_session
from mrpytools.core import panels as P
from mrpytools.core.lastview import mr_open_window, mr_save_view
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.validate import isbase
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile, nifti
from mrpytools.io.anat import load_anat
from mrpytools.io.matfile import MatStruct, as_list
from mrpytools.mlab import mround
from mrpytools.plugins import registry as R
from mrpytools.render.display import refresh_display
from mrpytools.render.imgproc import interp3
from test_surfcontours import _hdr, octahedron, surface_base

DIMS = (20, 24, 16)


@pytest.fixture
def anat():
    """The plugin module, with its registrations made for this test."""
    import mrpytools.plugins.mlrAnatomy as A
    A.register()
    return A


def volume(name="vol", dims=DIMS, seed=0, sform=np.eye(4)):
    """A volume base as loadAnat leaves one (curCoords, rotate 90), random data."""
    data = np.random.default_rng(seed).random(dims) * 100
    cur = np.ceil(np.array(dims, dtype=float) / 2).reshape(1, -1)
    return isbase(MatStruct(data=data, hdr=_hdr(sform), name=name, permutationMatrix=np.eye(3),
                            type=0.0, curCoords=cur, rotate=90.0))[1]


def surface(name="s1"):
    wm, tris = octahedron(radius=4.0)
    gm, _ = octahedron(radius=6.0)
    return surface_base(name, wm, gm, tris)


@pytest.fixture
def synth(tmp_path, anat):
    """A view of a synthetic session with a window (viewSet callbacks run only then) and the
    plugin installed; no base yet."""
    v = make_session(str(tmp_path / "s"), [np.zeros((4, 4, 3, 5), np.float32)])
    v.s.figure = object()
    anat.install(v)
    yield v
    close_session()


def ctl(v, tag):
    c = P.adjust_gui(v, "get", tag)
    assert c is not None, tag
    return c


def state(v, *tags):
    return {t: (ctl(v, t).get("Visible"), ctl(v, t).get("Value"), ctl(v, t).get("String"))
            for t in tags}


# ----------------------------------------------------------------------------------------------
# the install
# ----------------------------------------------------------------------------------------------
# tag: (style, position, String, Value, Visible), as mlrAnatomyPlugin.m:26-76 creates them
CONTROLS = {
    "multiBaseListbox": ("popupmenu", (0.01, 0.92, 0.98, 0.07), ["empty"], 1.0, "on"),
    "multiBaseCheckbox": ("checkbox", (0.01, 0.84, 0.48, 0.07), "MultiDisplay", 0.0, "on"),
    "multiBaseContoursCheckbox": ("checkbox", (0.51, 0.84, 0.48, 0.07), "Contours", 0.0, "on"),
    "multiBaseAlphaText": ("text", (0.01, 0.76, 0.2, 0.07), "Alpha", 0.0, "on"),
    "multiBaseAlphaSlider": ("slider", (0.22, 0.76, 0.57, 0.07), "Alpha", 0.0, "on"),
    "multiBaseAlphaEdit": ("edit", (0.8, 0.76, 0.19, 0.07), "", 0.0, "on"),
    "multiBaseOverlayText": ("text", (0.01, 0.68, 0.2, 0.07), "Overlay", 0.0, "on"),
    "multiBaseOverlay": ("popupmenu", (0.22, 0.68, 0.72, 0.07),
                         ["none", "yellow", "magenta", "cyan", "red", "green", "blue", "orange",
                          "purple", "white", "black"], 1.0, "on"),
    "multiBaseOverlayAlphaText": ("text", (0.01, 0.6, 0.2, 0.07), "Overlay Alpha", 0.0, "on"),
    "multiBaseOverlayAlphaSlider": ("slider", (0.22, 0.6, 0.57, 0.07), "Alpha", 0.0, "on"),
    "multiBaseOverlayAlphaEdit": ("edit", (0.8, 0.6, 0.19, 0.07), "", 0.0, "on"),
    "mlrAnatomyRotateAroundText": ("text", (0.01, 0.48, 0.2, 0.07), "Rotate around", 0.0, "off"),
    "mlrAnatomyRotateAroundX": ("radiobutton", (0.22, 0.52, 0.15, 0.07), "X", 0.0, "off"),
    "mlrAnatomyRotateAroundY": ("radiobutton", (0.42, 0.52, 0.15, 0.07), "Y", 0.0, "off"),
    "mlrAnatomyRotateAroundZ": ("radiobutton", (0.62, 0.52, 0.15, 0.07), "Z", 0.0, "off"),
    "mlrAnatomyRotateAroundSlider": ("slider", (0.22, 0.44, 0.57, 0.07), "Rotate", 0.0, "off"),
    "mlrAnatomyRotateAroundEdit": ("edit", (0.8, 0.44, 0.19, 0.07), "", 0.0, "off"),
    "mlrAnatomyCenterText": ("text", (0.01, 0.3, 0.2, 0.07), "Center", 0.0, "off"),
    "mlrAnatomyCenterX": ("radiobutton", (0.22, 0.36, 0.15, 0.07), "X", 0.0, "off"),
    "mlrAnatomyCenterY": ("radiobutton", (0.42, 0.36, 0.15, 0.07), "Y", 0.0, "off"),
    "mlrAnatomyCenterZ": ("radiobutton", (0.62, 0.36, 0.15, 0.07), "Z", 0.0, "off"),
    "mlrAnatomyCenterSlider": ("slider", (0.22, 0.28, 0.57, 0.07), "Rotate", 0.0, "off"),
    "mlrAnatomyCenterEdit": ("edit", (0.8, 0.28, 0.19, 0.07), "", 0.0, "off"),
}


def test_install_creates_matlabs_panel(synth, anat):
    v = synth
    (p,) = P.view_panels(v)
    assert (p.name, p.size, p.visible) == ("Multiple base display", 0.5, True)
    assert list(p.controls) == list(CONTROLS)
    for tag, (style, pos, string, value, visible) in CONTROLS.items():
        c = p.controls[tag]
        assert (c.get("Style"), c.get("Position"), c.get("String"), c.get("Value"),
                c.get("Visible")) == (style, pos, string, value, visible), tag
    # the sliders' ranges and steps
    sl = p.controls["mlrAnatomyRotateAroundSlider"]
    assert (sl.get("Min"), sl.get("Max"), sl.get("SliderStep")) == (0.0, 360.0, (1 / 360, 15 / 360))
    sl = p.controls["mlrAnatomyCenterSlider"]
    assert (sl.get("Min"), sl.get("Max"), sl.get("SliderStep")) == (-100.0, 100.0, (1 / 200, 10 / 200))
    sl = p.controls["multiBaseAlphaSlider"]
    assert (sl.get("Min"), sl.get("Max"), sl.get("SliderStep")) == (0.0, 1.0, (0.1, 0.25))
    # the callbacks
    assert p.controls["multiBaseCheckbox"].get("Callback") == (anat.multi_base_checkbox, "base")
    assert p.controls["multiBaseContoursCheckbox"].get("Callback") == \
        (anat.multi_base_checkbox, "contours")
    assert p.controls["multiBaseListbox"].get("Callback") is anat.multi_base_listbox_select
    assert mlr.callbacks["basechange"] == [anat.mlr_anatomy_base_change]
    assert mlr.callbacks["curbasechange"] == [anat.mlr_anatomy_base_change]
    # MATLAB's entry point
    assert anat.mlr_anatomy_plugin("help") == anat.HELP
    assert anat.mlr_anatomy_plugin("install", "not a view") is None


def test_menu_items_and_help(anat):
    assert R.menu_outline(R.menu_description("/File/Base anatomy"))[-3:] == [
        (0, "item", "Import FreeSurfer subject...", True, ""), (0, "separator", "", True, ""),
        (0, "item", "Make plane", True, "")]
    assert [n.label for n in R.menu_description("/File/ROI")][-2:] == [
        "Import", "Import Freesurfer Label"]
    assert R.menu_entry("mlrAnatomyMakePlaneBase").run == \
        "mrpytools.plugins.mlrAnatomy:mlr_anatomy_make_plane_base"
    assert R.menu_entry("mlrAnatomyImportFreesurferLabel").run == \
        "mrpytools.roi.fslabel:import_freesurfer_label_command"
    assert R.view_installs()["mlrAnatomy"] == "mrpytools.plugins.mlrAnatomy:install"
    assert R.check_registry() == []
    # Select Plugins shows MATLAB's help string (whitespace collapsed), without importing
    assert R.available_plugins()["mlrAnatomy"] == " ".join(anat.HELP.split())
    from mrpytools.edit.plugins import plugin_choices
    rows = {r[0]: r for r in plugin_choices(["Default", "GLM_v2", "mlrAnatomy", "pRF"])}
    assert rows["mlrAnatomy"][1:3] == ("python", True) and rows["pRF"][1] == "notported"


# ----------------------------------------------------------------------------------------------
# the base list follows the bases (viewSet callbacks)
# ----------------------------------------------------------------------------------------------
def test_the_base_list_follows_the_bases(synth, anat):
    v = synth
    lb = ctl(v, "multiBaseListbox")
    view_set(v, "newBase", volume())
    assert (lb.get("String"), lb.get("Value")) == (["empty"], 1.0)        # no surface
    view_set(v, "newBase", surface("s1"))
    view_set(v, "newBase", surface("s2"))
    assert (lb.get("String"), lb.get("Value")) == (["s1", "s2"], 1.0)     # s1 stays selected
    P.user_edit(lb, 2)
    view_set(v, "newBase", surface("s3"))
    assert (lb.get("String"), lb.get("Value")) == (["s1", "s2", "s3"], 2.0)
    view_set(v, "baseName", "s2renamed", 3)                                # basePopup -> callback
    assert lb.get("String") == ["s1", "s2renamed", "s3"] and lb.get("Value") == 1.0
    P.user_edit(lb, 3)
    view_set(v, "deleteBase", 2)                                           # s1 deleted
    assert (lb.get("String"), lb.get("Value")) == (["s2renamed", "s3"], 2.0)
    for _ in range(3):
        view_set(v, "deleteBase", 1)
    assert (lb.get("String"), lb.get("Value")) == (["empty"], 1.0)
    # MATLAB quirk: base type 3 (mlrLife's fascicle bases) is listed too; its fascicles are kept
    f = surface("fasc")
    f.type = 3.0
    f.fascicles = MatStruct(n=2.0, patches=np.empty((1, 2), dtype=object))
    view_set(v, "newBase", f)
    assert lb.get("String") == ["fasc"]
    assert view_get(v, "base", 1).fascicles is f.fascicles


def test_callbacks_run_in_matlabs_order(synth, headless_ui):
    """newBase: basePopup's 'baseChange' callbacks, then curBase's 'curBaseChange', then
    'newBase' (viewSet.m:759-770); deleteBase and baseName run 'baseChange'. Only with a window."""
    v = synth
    seen = []
    for name in ("baseChange", "curBaseChange", "newBase"):
        view_set(v, "callback", name, lambda view, n=name: seen.append((n, view_get(view,
                                                                                    "numBase"))))
    view_set(v, "newBase", volume())
    assert seen == [("baseChange", 1), ("curBaseChange", 1), ("newBase", 1)]
    seen.clear()
    view_set(v, "baseName", "renamed", 1)
    view_set(v, "deleteBase", 1)
    assert seen == [("baseChange", 1), ("baseChange", 0)]
    seen.clear()
    v.s.figure = None
    view_set(v, "newBase", volume())
    assert seen == []


def test_listbox_shows_the_selected_bases_settings(synth):
    v = synth
    view_set(v, "newBase", volume())
    s = surface("s1")
    s.multiDisplay = True
    s.alpha = 0.37
    s.overlayAlpha = None                    # empty: shown as 1
    s.overlay = "red"
    view_set(v, "newBase", s)
    t = surface("s2")
    t.overlay = "teal"                       # not one of color2RGB's names: added to the popup
    t.multiDisplayContours = 1.0
    view_set(v, "newBase", t)
    lb = ctl(v, "multiBaseListbox")
    assert state(v, "multiBaseCheckbox", "multiBaseContoursCheckbox", "multiBaseAlphaSlider",
                 "multiBaseAlphaEdit", "multiBaseOverlayAlphaSlider",
                 "multiBaseOverlayAlphaEdit") == {
        "multiBaseCheckbox": ("on", 1.0, "MultiDisplay"),
        "multiBaseContoursCheckbox": ("on", 0.0, "Contours"),
        "multiBaseAlphaSlider": ("on", 0.37, "Alpha"), "multiBaseAlphaEdit": ("on", 0.0, "0.37"),
        "multiBaseOverlayAlphaSlider": ("on", 1.0, "Alpha"),
        "multiBaseOverlayAlphaEdit": ("on", 0.0, "1")}
    assert ctl(v, "multiBaseOverlay").get("Value") == 5.0                  # 'red'
    P.user_edit(lb, 2)
    ov = ctl(v, "multiBaseOverlay")
    assert ov.get("String")[-1] == "teal" and ov.get("Value") == 12.0
    assert ctl(v, "multiBaseContoursCheckbox").get("Value") == 1.0
    assert ctl(v, "multiBaseAlphaEdit").get("String") == "1"
    assert all(ctl(v, t).get("Visible") == "off" for t in P.view_panels(v)[0].controls
               if t.startswith("mlrAnatomy"))


def test_controls_set_the_selected_base(synth, headless_ui):
    v = synth
    view_set(v, "newBase", volume())
    view_set(v, "newBase", surface("s1"))
    view_set(v, "newBase", surface("s2"))
    P.user_edit(ctl(v, "multiBaseListbox"), 2)                             # s2 = base 3
    n_refresh = len(headless_ui.calls_to("refresh_display"))
    assert P.user_edit(ctl(v, "multiBaseCheckbox"))
    assert view_get(v, "baseMultiDisplay", 3) == 1.0 and view_get(v, "baseMultiDisplay", 2) is False
    assert P.user_edit(ctl(v, "multiBaseContoursCheckbox"))
    assert view_get(v, "baseMultiDisplayContours", 3) == 1.0
    assert P.user_edit(ctl(v, "multiBaseCheckbox"))
    assert view_get(v, "baseMultiDisplay", 3) == 0.0
    # Alpha: the slider rounds to 1/100 and writes the edit box; the edit box sets the slider
    P.user_edit(ctl(v, "multiBaseAlphaSlider"), 0.456)
    assert view_get(v, "baseAlpha", 3) == 0.46
    assert ctl(v, "multiBaseAlphaEdit").get("String") == "0.46"
    P.user_edit(ctl(v, "multiBaseAlphaEdit"), " 0.3 ")
    assert view_get(v, "baseAlpha", 3) == 0.3 and ctl(v, "multiBaseAlphaSlider").get("Value") == 0.3
    for bad in ("2", "-0.1", "abc", "0.1 0.2", "", "nan"):
        P.user_edit(ctl(v, "multiBaseAlphaEdit"), bad)                     # put back
        assert ctl(v, "multiBaseAlphaEdit").get("String") == "0.3", bad
    assert view_get(v, "baseAlpha", 3) == 0.3
    # Overlay and its alpha
    P.user_edit(ctl(v, "multiBaseOverlay"), 6)
    assert view_get(v, "baseOverlay", 3) == "green"
    P.user_edit(ctl(v, "multiBaseOverlay"), 1)
    assert view_get(v, "baseOverlay", 3) is None                          # 'none' -> []
    P.user_edit(ctl(v, "multiBaseOverlayAlphaSlider"), 0.124)
    assert view_get(v, "baseOverlayAlpha", 3) == 0.12
    assert ctl(v, "multiBaseOverlayAlphaEdit").get("String") == "0.12"
    P.user_edit(ctl(v, "multiBaseOverlayAlphaEdit"), "7")
    assert ctl(v, "multiBaseOverlayAlphaEdit").get("String") == "0.12"
    assert view_get(v, "baseAlpha", 2) == 1.0 and view_get(v, "baseOverlay", 2) is None
    # a redraw after every value set (3 checkbox clicks, 2 alphas, 2 overlays, 1 overlay alpha),
    # none after a bad value
    assert len(headless_ui.calls_to("refresh_display")) - n_refresh == 8
    # with no surface ('empty') nothing is set
    view_set(v, "deleteBase", 3)
    view_set(v, "deleteBase", 2)
    assert ctl(v, "multiBaseListbox").get("String") == ["empty"]
    P.user_edit(ctl(v, "multiBaseCheckbox"))
    P.user_edit(ctl(v, "multiBaseOverlayAlphaSlider"), 0.5)
    assert view_get(v, "baseMultiDisplay", 1) is False


# ----------------------------------------------------------------------------------------------
# calcPlaneCoords
# ----------------------------------------------------------------------------------------------
def matlab_calc_plane_coords(canonical, x0, y0, z0, x_rot, y_rot, z_rot, width, height):
    """calcPlaneCoords (mlrAnatomyPlugin.m:586-659), statement by statement: MATLAB's meshgrid,
    transposes, column-major (:) and repmat. Returns (coords n x 3, tris)."""
    cd = canonical.shape
    c, s = np.cos(np.pi * z_rot / 180), np.sin(np.pi * z_rot / 180)
    rotxy = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    c, s = np.cos(np.pi * x_rot / 180), np.sin(np.pi * x_rot / 180)
    rotyz = np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]])
    c, s = np.cos(np.pi * y_rot / 180), np.sin(np.pi * y_rot / 180)
    rotxz = np.array([[c, 0, -s, 0], [0, 1, 0, 0], [s, 0, c, 0], [0, 0, 0, 1]])
    r = rotxy @ rotyz @ rotxz
    x, y = np.meshgrid(np.arange(1, width + 1), np.arange(1, height + 1))   # [x y] = meshgrid
    z = np.ones(x.shape) * mround(cd[2] / 2)
    x, y, z = x.T, y.T, z.T
    coords = np.column_stack([y.ravel(order="F"), x.ravel(order="F"),
                              z.ravel(order="F")]).astype(float)
    for k in range(3):
        coords[:, k] = coords[:, k] - cd[k] / 2
    coords = np.column_stack([coords, np.ones(len(coords))])
    coords = r @ coords.T
    coords = coords[:3, :].T
    for k in range(3):
        coords[:, k] = coords[:, k] + cd[k] / 2
    coords = coords + np.array([x0, y0, z0])
    w, h = cd[0], cd[1]
    rep = lambda a, m, n: np.tile(a, (m, n))                           # noqa: E731 (repmat)
    t1a = rep(np.arange(1, h), w - 1, 1) + rep(np.arange(0, w - 1) * h, h - 1, 1).T
    t2a = rep(np.arange(2, h + 1), w - 1, 1) + rep(np.arange(0, w - 1) * h, h - 1, 1).T
    t3a = rep(np.arange(1, h), w - 1, 1) + rep(np.arange(1, w) * h, h - 1, 1).T
    t1b = rep(np.arange(2, h + 1), w - 1, 1) + rep(np.arange(0, w - 1) * h, h - 1, 1).T
    t2b = rep(np.arange(1, h), w - 1, 1) + rep(np.arange(1, w) * h, h - 1, 1).T
    t3b = rep(np.arange(2, h + 1), w - 1, 1) + rep(np.arange(1, w) * h, h - 1, 1).T
    f = lambda a, b: np.concatenate([a.ravel(order="F"), b.ravel(order="F")])   # noqa: E731
    tris = np.column_stack([f(t1a, t1b), f(t2a, t2b), f(t3a, t3b)]).astype(float)
    return coords, tris


def trilinear(V, p):
    """A point's trilinear interpolation, by hand: 0 outside the grid (interp3 'linear', 0)."""
    i, j, k = p
    n = V.shape
    if not (1 <= i <= n[0] and 1 <= j <= n[1] and 1 <= k <= n[2]):
        return 0.0
    lo = [min(int(np.floor(q)), m - 1) for q, m in zip(p, n)]
    t = [q - a for q, a in zip(p, lo)]
    total = 0.0
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                w = ((t[0] if di else 1 - t[0]) * (t[1] if dj else 1 - t[1])
                     * (t[2] if dk else 1 - t[2]))
                if w:
                    total += w * V[lo[0] + di - 1, lo[1] + dj - 1, lo[2] + dk - 1]
    return total


def test_interp3_against_hand_computed_values():
    V = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4) ** 1.5
    # interp3(V, x, y, z): x the column (dim 2), y the row (dim 1), z the page (dim 3)
    pts = [(1, 1, 1), (2, 3, 4), (1.5, 2.25, 3.75), (1.0, 2.5, 1.2), (2, 1, 2.5)]
    for p in pts:
        got = interp3(V, np.array([p[1]]), np.array([p[0]]), np.array([p[2]]), "linear", 0)[0]
        assert got == pytest.approx(trilinear(V, p), abs=1e-12), p
    # a value worked out on paper: V(1.5, 2.25, 3.75) mixes the 8 corners with weights 1/2 *
    # (3/4 or 1/4) * (1/4 or 3/4)
    corners = [(i, j, k) for i in (1, 2) for j in (2, 3) for k in (3, 4)]
    weights = [0.5 * (0.75 if j == 2 else 0.25) * (0.25 if k == 3 else 0.75)
               for i, j, k in corners]
    expect = sum(w * V[i - 1, j - 1, k - 1] for w, (i, j, k) in zip(weights, corners))
    got = interp3(V, np.array([2.25]), np.array([1.5]), np.array([3.75]), "linear", 0)[0]
    assert got == pytest.approx(expect, abs=1e-12)
    # outside: 0; on the edge: inside
    out = interp3(V, np.array([0.999, 3.0, 3.0001]), np.array([1, 2, 1]), np.array([1, 4, 1]),
                  "linear", 0)
    assert out[0] == 0 and out[1] == V[1, 2, 3] and out[2] == 0


PLACEMENTS = [(0, 0, 0, 0, 0, 0), (0, 0, 0, 30, 0, 0), (10, -5, 3, 15, 45, 60),
              (-20, 0, 7.5, 0, 90, 0), (3, 4, 5, 360, 180, 270)]


def test_calc_plane_coords_is_matlabs(anat):
    vol = volume(dims=(14, 9, 11), seed=3)
    b = anat.make_plane_base(vol)
    assert (b.plane.width, b.plane.height) == (9.0, 14.0)
    assert list(b.plane.keys()) == ["canonical", "x", "y", "z", "zRot", "yRot", "xRot", "width",
                                    "height"]
    assert b.plane.canonical is vol.data                                 # the same array
    for q in PLACEMENTS:
        b2 = b.copy(deep=False)
        b2.plane = b.plane.copy(deep=False)
        for f, val in zip(("x", "y", "z", "xRot", "yRot", "zRot"), q):
            b2.plane[f] = float(val)
        out = anat.calc_plane_coords(b2)
        coords, tris = matlab_calc_plane_coords(vol.data, *q, 9, 14)
        cm = out.coordMap
        np.testing.assert_allclose(cm.innerVtcs, coords, rtol=0, atol=1e-12, err_msg=str(q))
        np.testing.assert_array_equal(cm.tris, tris)
        assert cm.coords.shape == (1, 126, 1, 3) and cm.tris.shape == (2 * 13 * 8, 3)
        for f in ("coords", "innerCoords", "outerCoords"):
            np.testing.assert_array_equal(cm[f].reshape(-1, 3), cm.innerVtcs)
        np.testing.assert_array_equal(cm.outerVtcs, cm.innerVtcs)
        # the data: the canonical resliced (by hand, point by point)
        expect = [trilinear(vol.data, p) for p in coords]
        assert out.data.shape == (1, 126)
        np.testing.assert_allclose(out.data.ravel(), expect, rtol=0, atol=1e-9)
        assert b2.coordMap is b.coordMap and b2.data is b.data          # b2 not modified
    # the default placement is the middle slice, exactly: vertex x + (y-1)*width = V(y, x, 6)
    np.testing.assert_array_equal(b.data.reshape(14, 9), vol.data[:, :, 5])


def test_make_plane_base_fields(anat):
    vol = volume(seed=1)
    b = anat.make_plane_base(vol)
    assert b.name == "volPlane" and b.type == 2.0
    cm = b.coordMap
    assert list(cm.keys()) == ["dims", "innerSurfaceFileName", "innerCoordsFileName",
                               "outerSurfaceFileName", "outerCoordsFileName", "curvFileName",
                               "anatFileName", "path", "coords", "outerCoords", "innerCoords",
                               "innerVtcs", "outerVtcs", "tris"]
    np.testing.assert_array_equal(cm.dims, [[20.0, 24.0, 16.0]])
    assert cm.anatFileName == "vol" and cm.path == "" and cm.curvFileName == ""
    tf, inst = isbase(b)
    assert tf and inst.coordMap.coords is cm.coords and inst.plane is b.plane
    for f in ("clip", "range", "gamma", "hdr", "permutationMatrix", "rotate", "curCoords"):
        assert b[f] is vol[f], f
    assert vol.get("plane") is None and vol.type == 0.0                 # the volume unchanged


# ----------------------------------------------------------------------------------------------
# Make plane and the plane controls
# ----------------------------------------------------------------------------------------------
def test_make_plane_dialog_and_install(synth, anat, headless_ui):
    v = synth
    with pytest.warns(UserWarning, match="Could not find any volume anatomies"):
        assert anat.mlr_anatomy_make_plane_base(v) is None
    assert headless_ui.warnings[-1] == "(mlrAnatomyMakePlaneBase) Could not find any volume " \
        "anatomies to make a plane base from."
    view_set(v, "newBase", volume("small", dims=(8, 9, 10)))
    view_set(v, "newBase", surface("s1"))
    # one volume: no dialog
    b = anat.mlr_anatomy_make_plane_base(v)
    assert headless_ui.calls_to("params_dialog") == []
    assert b.name == "smallPlane" and view_get(v, "baseName") == "smallPlane"
    assert view_get(v, "baseType") == 2 and view_get(v, "base").plane.canonical is \
        view_get(v, "baseVolume", 1).data
    view_set(v, "newBase", volume("big", dims=(20, 24, 16)))
    view_set(v, "newBase", volume("tie", dims=(24, 20, 16)))
    assert anat.plane_dialog_list(v) == ["big", "small", "tie"]          # largest (first) on top
    b = anat.mlr_anatomy_make_plane_base(v)                              # headless: the first
    call = headless_ui.calls_to("params_dialog")[-1]
    assert call.args[0] == "Choose base to make plane from"
    assert b.name == "bigPlane" and b.coordMap.anatFileName == "big"
    # the plane is listed; the selection stays where it was
    assert ctl(v, "multiBaseListbox").get("String") == ["s1", "smallPlane", "bigPlane"]
    assert ctl(v, "multiBaseListbox").get("Value") == 1.0
    # cancelled
    headless_ui.params_dialog = lambda *a, **k: None
    assert anat.mlr_anatomy_make_plane_base(v) is None
    del headless_ui.params_dialog
    # the same plane again: viewSet newBase's 'Non unique Base name' question (headless: the name
    # left as it is, so refused with a warning): nothing installed
    n = int(view_get(v, "numBase"))
    with pytest.warns(UserWarning, match="Base name bigPlane is not unique"):
        assert anat.mlr_anatomy_make_plane_base(v) is None
    assert int(view_get(v, "numBase")) == n and "not unique" in headless_ui.warnings[-1]


def test_plane_controls(synth, anat, headless_ui):
    v = synth
    view_set(v, "newBase", volume())
    view_set(v, "newBase", surface("s1"))
    anat.mlr_anatomy_make_plane_base(v)
    plane_num = int(view_get(v, "baseNum", "volPlane"))
    P.user_edit(ctl(v, "multiBaseListbox"), 2)
    rot = ("mlrAnatomyRotateAroundX", "mlrAnatomyRotateAroundY", "mlrAnatomyRotateAroundZ",
           "mlrAnatomyRotateAroundSlider", "mlrAnatomyRotateAroundEdit")
    cen = ("mlrAnatomyCenterX", "mlrAnatomyCenterY", "mlrAnatomyCenterZ", "mlrAnatomyCenterSlider",
           "mlrAnatomyCenterEdit")
    assert state(v, *rot) == {rot[0]: ("on", 1.0, "X"), rot[1]: ("on", 0.0, "Y"),
                              rot[2]: ("on", 0.0, "Z"), rot[3]: ("on", 0.0, "Rotate"),
                              rot[4]: ("on", 0.0, "0.0")}
    assert all(ctl(v, t).get("Visible") == "on" for t in anat.CENTER_CONTROLS)

    def plane():
        return view_get(v, "base", plane_num).plane

    def check_coords(q):
        b = view_get(v, "base", plane_num)
        coords, _ = matlab_calc_plane_coords(b.plane.canonical, *q, 24, 20)
        np.testing.assert_allclose(b.coordMap.innerVtcs, coords, rtol=0, atol=1e-12)
    n_refresh = len(headless_ui.calls_to("refresh_display"))
    # slider: whole degrees, the edit box '%0.1f'
    P.user_edit(ctl(v, rot[3]), 30.4)
    assert plane().xRot == 30.0 and ctl(v, rot[4]).get("String") == "30.0"
    check_coords((0, 0, 0, 30, 0, 0))
    # edit box: to 0.1, clipped to 0..360; the slider follows
    P.user_edit(ctl(v, rot[4]), "12.54")
    assert plane().xRot == 12.5 and ctl(v, rot[3]).get("Value") == 12.5
    assert ctl(v, rot[4]).get("String") == "12.5"
    P.user_edit(ctl(v, rot[4]), "400")
    assert plane().xRot == 360.0
    P.user_edit(ctl(v, rot[4]), "nan")                       # MATLAB's max(0,NaN) is 0
    assert plane().xRot == 0.0 and ctl(v, rot[4]).get("String") == "0.0"
    P.user_edit(ctl(v, rot[4]), "12.5")
    # a radio button selects the axis: MATLAB quirk, its value written with '%i'
    P.user_edit(ctl(v, rot[1]))
    assert [ctl(v, t).get("Value") for t in rot[:3]] == [0.0, 1.0, 0.0]
    assert ctl(v, rot[4]).get("String") == "0" and ctl(v, rot[3]).get("Value") == 0.0
    P.user_edit(ctl(v, rot[3]), 45)
    assert (plane().xRot, plane().yRot) == (12.5, 45.0)
    P.user_edit(ctl(v, rot[0]))
    assert ctl(v, rot[4]).get("String") == "1.250000e+01" and ctl(v, rot[3]).get("Value") == 12.5
    P.user_edit(ctl(v, rot[2]))
    P.user_edit(ctl(v, rot[2]))                              # clicked again: stays selected
    assert ctl(v, rot[2]).get("Value") == 1.0
    P.user_edit(ctl(v, rot[4]), "60")
    check_coords((0, 0, 0, 12.5, 45, 60))
    # text that is not one number puts the plane's value back (MATLAB's callback fails)
    P.user_edit(ctl(v, rot[4]), "sixty")
    assert ctl(v, rot[4]).get("String") == "60.0" and plane().zRot == 60.0
    # the centre: '%0.1f' everywhere, clipped to -100..100
    P.user_edit(ctl(v, cen[4]), "-150")
    assert plane().x == -100.0 and ctl(v, cen[3]).get("Value") == -100.0
    P.user_edit(ctl(v, cen[2]))
    assert ctl(v, cen[4]).get("String") == "0.0"
    P.user_edit(ctl(v, cen[3]), 7.6)
    assert plane().z == 8.0 and ctl(v, cen[4]).get("String") == "8.0"
    P.user_edit(ctl(v, cen[4]), "2.25")
    assert plane().z == 2.3                                  # round(22.5)/10
    P.user_edit(ctl(v, cen[0]))
    assert ctl(v, cen[4]).get("String") == "-100.0"
    check_coords((-100, 0, 2.3, 12.5, 45, 60))
    assert len(headless_ui.calls_to("refresh_display")) > n_refresh
    # the data follow: the canonical resliced at the new vertices
    b = view_get(v, "base", plane_num)
    np.testing.assert_allclose(
        b.data.ravel()[::37], [trilinear(b.plane.canonical, p) for p in b.coordMap.innerVtcs[::37]],
        rtol=0, atol=1e-9)
    # another base selected: the plane controls go
    P.user_edit(ctl(v, "multiBaseListbox"), 1)
    assert all(ctl(v, t).get("Visible") == "off" for t in anat.ROTATE_CONTROLS +
               anat.CENTER_CONTROLS)


def test_plane_controls_without_a_plane_change_as_matlabs(synth, anat, headless_ui):
    """The popup falls back to 'empty' when the last surface goes, and the plane controls stay on
    screen (mlrAnatomyBaseChange does not hide them then). MATLAB's callbacks set the controls
    first -- the clicked radio button the only one selected, the slider's rounded value into the
    edit box, the edit box's value into the slider and itself -- and only then fail on the
    missing plane (b.plane of [], calcPlaneCoords): the controls change the same here, then
    nothing more happens."""
    v = synth
    view_set(v, "newBase", volume())
    anat.mlr_anatomy_make_plane_base(v)
    lb = ctl(v, "multiBaseListbox")
    assert lb.get("String") == ["volPlane"]
    P.user_edit(lb, 1)
    rot = ("mlrAnatomyRotateAroundX", "mlrAnatomyRotateAroundY", "mlrAnatomyRotateAroundZ",
           "mlrAnatomyRotateAroundSlider", "mlrAnatomyRotateAroundEdit")
    cen = ("mlrAnatomyCenterX", "mlrAnatomyCenterY", "mlrAnatomyCenterZ", "mlrAnatomyCenterSlider",
           "mlrAnatomyCenterEdit")
    P.user_edit(ctl(v, rot[4]), "20")
    view_set(v, "deleteBase", 2)
    assert (lb.get("String"), lb.get("Value")) == (["empty"], 1.0)
    assert all(ctl(v, t).get("Visible") == "on" for t in rot + cen)       # still on screen
    assert anat.mlr_anatomy_get_selected_base(v) == (None, None)
    n_bases, n_refresh = int(view_get(v, "numBase")), len(headless_ui.calls_to("refresh_display"))
    # a radio button: exclusive, as MATLAB's callback sets it before failing at b.plane
    assert P.user_edit(ctl(v, rot[1]))
    assert [ctl(v, t).get("Value") for t in rot[:3]] == [0.0, 1.0, 0.0]
    assert ctl(v, rot[3]).get("Value") == 20.0 and ctl(v, rot[4]).get("String") == "20.0"
    # the edit box: the slider and the box itself, as MATLAB sets them before calcPlaneCoords
    assert P.user_edit(ctl(v, rot[4]), "30")
    assert ctl(v, rot[3]).get("Value") == 30.0 and ctl(v, rot[4]).get("String") == "30.0"
    assert P.user_edit(ctl(v, rot[4]), "412.34")                          # clipped to 0..360
    assert ctl(v, rot[3]).get("Value") == 360.0 and ctl(v, rot[4]).get("String") == "360.0"
    # the slider: its rounded value into the edit box
    assert P.user_edit(ctl(v, rot[3]), 45.6)
    assert ctl(v, rot[3]).get("Value") == 45.6 and ctl(v, rot[4]).get("String") == "46.0"
    # text that is not a number: no plane value to put back, the box keeps it
    assert P.user_edit(ctl(v, rot[4]), "abc")
    assert ctl(v, rot[4]).get("String") == "abc" and ctl(v, rot[3]).get("Value") == 45.6
    # the centre the same way
    assert P.user_edit(ctl(v, cen[2]))
    assert [ctl(v, t).get("Value") for t in cen[:3]] == [0.0, 0.0, 1.0]
    assert P.user_edit(ctl(v, cen[4]), "-7.25")
    assert ctl(v, cen[3]).get("Value") == -7.3 and ctl(v, cen[4]).get("String") == "-7.3"
    # no error reported, no base made or changed, nothing redrawn
    assert headless_ui.errors == []
    assert int(view_get(v, "numBase")) == n_bases == 1
    assert len(headless_ui.calls_to("refresh_display")) == n_refresh


def test_edit_boxes_read_numbers_as_matlab(synth, anat):
    """The Alpha boxes read their text with str2num, which evaluates MATLAB expressions ('pi/4',
    '1/2'); the plane's boxes with mrStr2num, which does not evaluate text one of whose words
    names a function ('pi' alone) but evaluates the rest ('pi*20')."""
    v = synth
    view_set(v, "newBase", volume())
    anat.mlr_anatomy_make_plane_base(v)
    P.user_edit(ctl(v, "multiBaseListbox"), 1)
    alpha = ctl(v, "multiBaseAlphaEdit")
    P.user_edit(alpha, "pi/4")
    assert view_get(v, "baseAlpha", 2) == np.pi / 4
    assert ctl(v, "multiBaseAlphaSlider").get("Value") == np.pi / 4
    P.user_edit(alpha, "1/2")
    assert view_get(v, "baseAlpha", 2) == 0.5
    P.user_edit(alpha, "pi")                                  # 3.14: outside 0..1, put back
    assert view_get(v, "baseAlpha", 2) == 0.5 and alpha.get("String") == "0.5"
    P.user_edit(ctl(v, "multiBaseOverlayAlphaEdit"), "0.2 + 0.05")
    assert view_get(v, "baseOverlayAlpha", 2) == 0.25
    edit = ctl(v, "mlrAnatomyRotateAroundEdit")
    P.user_edit(edit, "pi*20")                                # 62.83..., to 0.1
    assert view_get(v, "base", 2).plane.xRot == 62.8 and edit.get("String") == "62.8"
    P.user_edit(edit, "pi")                                   # a function's name: not a number
    assert view_get(v, "base", 2).plane.xRot == 62.8 and edit.get("String") == "62.8"
    P.user_edit(edit, "45 +10")                               # [45 10]: not one number
    assert view_get(v, "base", 2).plane.xRot == 62.8
    P.user_edit(edit, "45+10")
    assert view_get(v, "base", 2).plane.xRot == 55.0


def test_plane_base_is_drawn(synth, anat):
    v = synth
    view_set(v, "newBase", volume())
    b = anat.mlr_anatomy_make_plane_base(v)
    out = refresh_display(v)
    assert np.shape(out.img) == (1, 480, 3) and np.all(np.isfinite(out.img))
    surf = view_get(v, "baseSurface")
    assert surf.vtcs.shape == (480, 3) and surf.tris.shape == (874, 3)
    # brighter data, brighter grey (the canonical's clip)
    d = b.data.ravel()
    lo, hi = np.argmin(d), np.argmax(d)
    assert out.img[0, hi, 0] > out.img[0, lo, 0]


# ----------------------------------------------------------------------------------------------
# a plane base saved and read back
# ----------------------------------------------------------------------------------------------
def _write_anatomy(root, name="anat", dims=(12, 14, 10)):
    data = np.random.default_rng(5).random(dims).astype(np.float32) * 50
    pd = np.ones((8, 1))
    h = MatStruct(pixdim=pd, qform44=np.eye(4), qform_code=1.0, sform44=np.eye(4), sform_code=1.0)
    os.makedirs(os.path.join(root, "Anatomy"), exist_ok=True)
    nifti.write_nifti(os.path.join(root, "Anatomy", f"{name}.nii"), data, h, "float32")


def test_plane_base_saves_and_loads_back(tmp_path, anat, headless_ui):
    """File > Base anatomy > Save writes the plane (its data as the image, the base struct with
    plane.canonical into the .mat); Load brings it back as a plane whose controls work;
    mrLastView.mat keeps it and the panel."""
    from mrpytools.edit.filesave import save_base
    root = str(tmp_path / "s")
    make_session(root, [np.zeros((4, 4, 3, 5), np.float32)])
    _write_anatomy(root)
    close_session()
    open_session(root)
    v = mr_open_window(last_view=None, figure=object())    # the plugin installs its panel
    assert [p.name for p in P.view_panels(v)] == ["Multiple base display"]
    load_anat(v, "anat.nii")
    b = anat.mlr_anatomy_make_plane_base(v)
    path = save_base(v, confirm=False)
    assert path == os.path.join(root, "Anatomy", "anatPlane.img")
    side = matfile.loadmat(os.path.join(root, "Anatomy", "anatPlane.mat"))["base"]
    assert side.type == 2.0 and side.plane.canonical.shape == (12, 14, 10)
    np.testing.assert_array_equal(side.plane.canonical, view_get(v, "baseVolume", 1).data)
    view_set(v, "deleteBase", 2)
    load_anat(v, "anatPlane.img")
    back = view_get(v, "base")
    assert back.name == "anatPlane" and back.type == 2.0 and back.plane.width == 14.0
    np.testing.assert_allclose(np.ravel(back.data), np.ravel(b.data), rtol=1e-6)  # float32 image
    np.testing.assert_array_equal(back.coordMap.tris, b.coordMap.tris)
    np.testing.assert_array_equal(back.coordMap.innerVtcs, b.coordMap.innerVtcs)
    lb = ctl(v, "multiBaseListbox")
    assert lb.get("String") == ["anatPlane"]
    assert ctl(v, "mlrAnatomyRotateAroundEdit").get("Visible") == "on"
    P.user_edit(ctl(v, "mlrAnatomyRotateAroundSlider"), 90)
    assert view_get(v, "base").plane.xRot == 90.0
    P.user_edit(ctl(v, "multiBaseAlphaSlider"), 0.5)
    P.hide_panel(v, "Multiple base display")
    # mrLastView.mat
    assert mr_save_view(v) == os.path.join(root, "mrLastView.mat")
    close_session()
    open_session(root)
    anat.register()
    v = mr_open_window(figure=object())
    names = view_get(v, "baseNames")
    assert names == ["anat", "anatPlane"]
    b = view_get(v, "base", 2)
    assert b.plane.xRot == 90.0 and b.alpha == 0.5 and b.plane.canonical.shape == (12, 14, 10)
    (p,) = P.view_panels(v)
    assert not p.visible                                    # hidden as it was saved
    assert ctl(v, "multiBaseListbox").get("String") == ["anatPlane"]
    assert ctl(v, "mlrAnatomyRotateAroundSlider").get("Value") == 90.0
    assert ctl(v, "multiBaseAlphaEdit").get("String") == "0.5"
    P.disp_panel(v, "Multiple base display")
    P.user_edit(ctl(v, "mlrAnatomyCenterEdit"), "3")
    assert view_get(v, "base", 2).plane.x == 3.0
    close_session()


# ----------------------------------------------------------------------------------------------
# the example session (read-only: bases installed in memory)
# ----------------------------------------------------------------------------------------------
@pytest.mark.session
def test_on_the_example_session(session_dir, anat, headless_ui):
    """mrLastView.mat's surfaces and tseries base on a view with the plugin: the popup lists the
    two surfaces; a plane through the 168 x 54 x 204 tseries base (the only volume), rotated."""
    # the bases' names, from the files they were made from (the part of the name without the
    # subject's ID or a date: tests/_example_data.py)
    anat_dir = os.path.join(session_dir, "Anatomy")
    left, right = (os.path.splitext(_example_data.find_name(anat_dir, f"*_{h}_WM.hdr"))[0]
                   for h in ("left", "right"))
    tseries = os.path.splitext(_example_data.find_name(
        os.path.join(session_dir, "Averages", "TSeries"), "tseries-*.img"))[0]
    open_session(session_dir)
    try:
        v = new_view()
        v.s.figure = object()
        anat.install(v)
        lv = matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"), variable_names=["view"])
        byname = {b.name: b for b in as_list(lv["view"].baseVolumes)}
        for name in (left, right, tseries):
            view_set(v, "newBase", byname[name])
        del lv, byname
        lb = ctl(v, "multiBaseListbox")
        assert lb.get("String") == [left, right]
        # the left surface's stored settings (mrLastView: multiDisplayContours = 1)
        assert ctl(v, "multiBaseContoursCheckbox").get("Value") == \
            float(view_get(v, "baseMultiDisplayContours", 1))
        assert anat.plane_dialog_list(v) == [tseries]
        b = anat.mlr_anatomy_make_plane_base(v)
        assert b.name == tseries + "Plane" and b.data.shape == (1, 168 * 54)
        assert b.plane.canonical is view_get(v, "baseVolume", 3).data
        P.user_edit(lb, 3)
        P.user_edit(ctl(v, "mlrAnatomyRotateAroundEdit"), "20")
        P.user_edit(ctl(v, "mlrAnatomyRotateAroundZ"))
        P.user_edit(ctl(v, "mlrAnatomyRotateAroundEdit"), "35")
        P.user_edit(ctl(v, "mlrAnatomyCenterEdit"), "5")
        b = view_get(v, "base", 4)
        coords, tris = matlab_calc_plane_coords(b.plane.canonical, 5, 0, 0, 20, 0, 35, 54, 168)
        np.testing.assert_allclose(b.coordMap.innerVtcs, coords, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(b.coordMap.tris, tris)
        out = refresh_display(v)
        assert np.shape(out.img) == (1, 168 * 54, 3)
    finally:
        close_session()
