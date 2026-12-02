"""Tests for mrAlign's Check Alignment windows (align/checkfig.py: checkAlignmentGUI.m/.fig and
mrAlignGUI.m's jointHistogramMenuItem_Callback).

The layout is compared with checkAlignmentGUI.fig itself (read with io/matfile.py; skipped where
the MATLAB sources are not at ~/proj/mrTools), the callbacks with what checkAlignmentGUI.m does.
The numbers come from align/compute.py, replaced here by stand-ins (its own tests check them).
The MATLAB comparison is tests/test_align_display_reference.py (validation/
mraligndisplay_check.m)."""

import os
import sys
import types

import numpy as np
import pytest

from mrpytools import mlab
from mrpytools.align import checkfig as C
from mrpytools.align.state import new_state
from mrpytools.io.matfile import MatStructArray, loadmat
from mrpytools.plot.figure import Image, auto_clim, image_rgb

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _fig_path():
    for d in (os.environ.get("MRPY_MRTOOLS") or "", os.path.join(os.path.dirname(REPO), "mrTools"),
              os.path.join(os.path.dirname(REPO), "proj", "mrTools"),
              os.path.expanduser("~/proj/mrTools")):
        p = os.path.join(d, "mrAlign", "checkAlignmentGUI.fig")
        if d and os.path.isfile(p):
            return p
    return None


@pytest.fixture(autouse=True)
def _close_windows():
    yield
    g = C.open_check_alignment()
    if g is not None:
        g.close()


@pytest.fixture
def compute(monkeypatch):
    """align/compute.py, or a stand-in module while it does not exist: the tests set its
    functions."""
    import mrpytools.align as pkg
    try:
        from mrpytools.align import compute as mod
    except Exception:  # noqa: BLE001
        mod = types.ModuleType("mrpytools.align.compute")
        monkeypatch.setitem(sys.modules, "mrpytools.align.compute", mod)
        monkeypatch.setattr(pkg, "compute", mod, raising=False)
    return mod


def _vols(n=5, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(100, 20, (12, 10, n))
    b = rng.normal(50, 5, (12, 10, n))
    c = rng.normal(300, 40, (12, 10, n))
    return a, b, c


# ==============================================================================================
def test_layout_is_the_figs():
    """checkfig's FIGURE and CONTROLS are checkAlignmentGUI.fig's. A record of MATLAB's layout
    that the window does not use -- its FigureSpec is a 1 x 3 grid (a FigureSpec has no axes
    positions), the controls are a dialog's rows, and its colour is the one MATLAB R2025b shows
    (WINDOW_COLOR), not the .fig's. tests/test_align_display_reference.py compares the
    arrangement the window shows with MATLAB's live axes."""
    p = _fig_path()
    if p is None:
        pytest.skip("mrTools' checkAlignmentGUI.fig not found (~/proj/mrTools)")
    fig = loadmat(p)["hgS_070000"]
    props = fig.properties
    assert props.Tag == C.FIGURE["Tag"] and props.Units == C.FIGURE["Units"]
    assert np.allclose(np.ravel(props.Position), C.FIGURE["Position"], rtol=0, atol=1e-12)
    assert np.allclose(np.ravel(props.Color), C.FIGURE["Color"], rtol=0, atol=1e-12)
    assert (props.Name, props.MenuBar, props.NumberTitle) == ("checkAlignmentGUI", "none", "off")
    kids = fig.children
    kids = list(kids) if isinstance(kids, (MatStructArray, list)) else [kids]
    controls = [k.properties for k in kids if k.type == "uicontrol"]
    assert [c.Tag for c in controls] == [c[0] for c in C.CONTROLS]
    for c, (tag, style, string, pos, size, _cb) in zip(controls, C.CONTROLS):
        assert c.get("Style", "pushbutton") == style
        s = c.String if isinstance(c.String, str) else np.ravel(c.String)[0]
        assert s == string
        assert np.allclose(np.ravel(c.Position), pos, rtol=0, atol=1e-9)
        assert abs(float(c.FontSize) - size) < 1e-9
        assert c.Units == "characters"


def test_opening_draws_the_three_volumes(headless_ui):
    a, b, c = _vols()
    s = new_state()
    for corr in (0, 1, 2):
        g = C.check_alignment_gui(s, a, b, c, corr)
        assert g.title == C.TITLES[corr] and g.handle.spec.name == C.TITLES[corr]
        assert g.handle.name == "checkAlignmentGUI"
        assert g.slice == 1 and g.n_slices == 5
        st = g.slider_settings()
        assert st["Min"] == 1 and st["Max"] == 5 and st["Value"] == 1
        assert st["SliderStep"] == (1 / 4, 10 / 4)
        spec = g.handle.spec
        assert (spec.nrows, spec.ncols) == (1, 3)
        # MATLAB R2025b's default figure colour, as it shows the window (not the .fig's grey)
        assert spec.bgcolor == C.WINDOW_COLOR == (245 / 255,) * 3
        for i, (p, v) in enumerate(zip(spec.panels, (a, b, c))):
            assert (p.row, p.col) == (0, i) and p.equal and p.axis_off
            # imagesc, each image its own scaling: MATLAB's automatic limits (the finite range)
            sl = v[:, :, 0]
            assert p.image.clim == (sl.min(), sl.max()) and not p.image.direct
            assert np.array_equal(p.image.cmap, mlab.gray(256))
            assert np.array_equal(p.image.data, sl)
    assert len({h.name for h in headless_ui.figures}) == 1     # one window, reused
    assert len(headless_ui.figures) == 1
    dlg = headless_ui.calls_to("params_dialog")
    assert [d.args[0] for d in dlg] == [C.TITLES[0], C.TITLES[1], C.TITLES[2]]
    assert all(d.kwargs["modal"] is False for d in dlg)


def test_slider_rounds_and_redraws():
    a, b, c = _vols()
    g = C.check_alignment_gui(new_state(), a, b, c, 1)
    g.slice_slider(2.6)
    assert g.slice == 3
    for p, v in zip(g.handle.spec.panels, (a, b, c)):
        assert np.array_equal(p.image.data, v[:, :, 2])
    # the dialog's field (the slider's stand-in)
    g._dialog_callback(g._generation, {"Slices": 5.0})
    assert g.slice == 5
    info = {r[0]: r for r in g.params_info()}
    assert "minmax=[1 5]" in info["Slices"] and "round=1" in info["Slices"]
    assert [info[n][3] for n, _l, _c in C.BUTTONS] == [f"buttonString={lab}"
                                                         for _n, lab, _c in C.BUTTONS]


def test_one_slice_does_not_break_the_slider():
    a, b, c = _vols(n=1)
    g = C.check_alignment_gui(new_state(), a, b, c, 0)
    assert g.slider_settings()["SliderStep"] == (np.inf, np.inf) and g.slice == 1


def test_auto_clim_is_matlabs_rule():
    """plot/figure.py auto_clim (checkfig's images use it; tests/test_figure.py tests the default
    Image(clim=None) rule): MATLAB's automatic CLim -- the finite range (NaN and +-Inf left
    out); a constant c gives [c-1 c+1] (R2025b's CLim for 7, 0, -2.5: [6 8], [-1 1], [-3.5
    -1.5]), so the constant takes row fix(N/2)+1; nothing finite: [0 1]."""
    assert auto_clim(np.array([[2.0, np.nan], [-np.inf, 5.0], [np.inf, 3.0]])) == (2.0, 5.0)
    for c in (7.0, 0.0, -2.5):
        assert auto_clim(np.full((3, 4), c)) == (c - 1, c + 1)
        rgb = image_rgb(Image(np.full((3, 4), c), cmap="gray", clim=auto_clim(np.full((3, 4), c))))
        assert np.array_equal(rgb, np.broadcast_to(mlab.gray(256)[128], (3, 4, 3)))
    assert auto_clim(np.array([[4.0, np.nan, np.inf]])) == (3.0, 5.0)
    assert auto_clim(np.full((2, 2), np.nan)) == (0.0, 1.0)
    # the default rule is MATLAB's too since the user's decision of 2026-12-01: a constant image
    # without limits takes the middle colour, as with clim=auto_clim(...)
    assert np.array_equal(image_rgb(Image(np.full((2, 2), 7.0), cmap="gray"))[0, 0],
                          mlab.gray(256)[128])


def test_constant_slice_is_mid_grey():
    """A constant slice c: MATLAB's automatic colour limits are [c-1 c+1] (R2025b: [6 8], [-1 1],
    [-3.5 -1.5] for 7, 0, -2.5 -- mraligndisplay_check part D), so imagesc draws it in
    gray(256)'s row 129 (0.502), not black; a slice with NaN beside its constant values too
    (NaN takes the first colour)."""
    a, b, c = _vols(n=3)
    a[:, :, 0], b[:, :, 0], c[:, :, 0] = 7.0, 0.0, -2.5
    c[2, 3, 0] = np.nan
    g = C.check_alignment_gui(new_state(), a, b, c, 0)
    grey = mlab.gray(256)
    for p, k in zip(g.handle.spec.panels, (7.0, 0.0, -2.5)):
        assert p.image.clim == (k - 1, k + 1)
        rgb = image_rgb(p.image)
        fin = np.isfinite(p.image.data)
        assert np.array_equal(rgb[fin], np.broadcast_to(grey[128], (int(fin.sum()), 3)))
        assert np.array_equal(rgb[~fin], np.broadcast_to(grey[0], (int((~fin).sum()), 3)))
    g.slice_slider(2)                                    # the next slices are not constant
    for p, v in zip(g.handle.spec.panels, (a, b, c)):
        assert p.image.clim == (v[:, :, 1].min(), v[:, :, 1].max())


def test_recompute_buttons(compute, monkeypatch, headless_ui):
    a, b, c = _vols()
    s = new_state()
    calls = []

    def check_alignment(state, correction):
        calls.append((state, correction))
        x, y, z = _vols(n=4, seed=correction + 1)
        return x, y, z                       # (inplanes, volume, mosaic)

    monkeypatch.setattr(compute, "check_alignment", check_alignment, raising=False)
    g = C.check_alignment_gui(s, a, b, c, 1)
    g.slice_slider(3)
    g._button(2)
    assert calls == [(s, 2)]
    inplanes, volume, mosaic = _vols(n=4, seed=3)
    assert g.title == C.TITLES[2] and g.slice == 1 and g.n_slices == 4
    panels = g.handle.spec.panels
    assert np.array_equal(panels[0].image.data, inplanes[:, :, 0])   # vol1: the inplanes
    assert np.array_equal(panels[1].image.data, mosaic[:, :, 0])     # vol2: the mosaic
    assert np.array_equal(panels[2].image.data, volume[:, :, 0])     # vol3: the volume
    assert headless_ui.calls_to("params_dialog")[-1].args[0] == C.TITLES[2]
    # a failing recompute reports and leaves the window
    monkeypatch.setattr(compute, "check_alignment",
                        lambda state, c: (_ for _ in ()).throw(RuntimeError("boom")),
                        raising=False)
    g._button(0)
    assert headless_ui.errors and "boom" in headless_ui.errors[-1].text
    headless_ui.errors.clear()
    assert g.title == C.TITLES[2] and not g.closed


def test_ok_and_close():
    a, b, c = _vols()
    g = C.check_alignment_gui(new_state(), a, b, c, 0)
    h = g.handle
    g.ok()
    assert g.closed and h.closed and C.open_check_alignment() is None
    g = C.check_alignment_gui(new_state(), a, b, c, 0)
    g.handle.window_closed()                 # the window's close button
    assert g.closed and C.open_check_alignment() is None
    g = C.check_alignment_gui(new_state(), a, b, c, 0)
    g._dialog_end(g._generation)             # the dialog's OK / Cancel / close button
    assert g.closed


def test_dialog_rebuilt_in_place_and_closed_with_the_window(monkeypatch, headless_ui):
    """With a GUI: a recompute rebuilds the dialog in place (replace=, the old one's cancel
    ignored); closing the window closes the dialog."""
    made = []

    class FakeDialog:
        def __init__(self, kw):
            self.kw, self.closed = kw, False

        def close(self):
            self.closed = True
            self.kw["cancel_callback"]()

    def params_dialog(title, info, defaults=None, **kw):
        made.append(FakeDialog(kw))
        if kw.get("replace") is not None:
            kw["replace"].close()
        return made[-1]

    monkeypatch.setattr(headless_ui, "params_dialog", params_dialog)
    a, b, c = _vols()
    g = C.check_alignment_gui(new_state(), a, b, c, 0)
    g.opening(a, b, c, 1)                    # what a recompute does
    assert len(made) == 2 and made[1].kw["replace"] is made[0] and made[0].closed
    assert not g.closed and g.dialog is made[1]
    made[1].kw["callback"]({"Slices": 4.0})
    assert g.slice == 4
    g.handle.window_closed()
    assert g.closed and made[1].closed


def test_show_mosaic(compute, monkeypatch):
    a, b, c = _vols()
    s = new_state()
    monkeypatch.setattr(compute, "mosaic_data", lambda state: (a, b, c, 2), raising=False)
    g = C.show_check_alignment(s)
    assert g.title == C.TITLES[2]
    assert np.array_equal(g.handle.spec.panels[1].image.data, b[:, :, 0])
    assert C.show_check_alignment(s) is g                         # the singleton
    monkeypatch.setattr(compute, "mosaic_data", lambda state: None, raising=False)
    assert C.show_check_alignment(s) is None


def test_joint_histogram(compute, monkeypatch, headless_ui):
    h = np.array([[0.0, 1, 4], [9, 0, 2]])
    monkeypatch.setattr(compute, "joint_histogram", lambda state: h, raising=False)
    handle = C.show_joint_histogram(new_state())
    assert headless_ui.calls_to("show_figure")[-1].kwargs["new"] is True
    p = handle.spec.panels[0]
    with np.errstate(divide="ignore"):
        assert np.array_equal(p.image.data, np.log(h))
    # imagesc's automatic limits: the finite range of log(h) (log 0 = -Inf takes the first colour)
    assert p.equal and p.axis_off and p.image.clim == (0.0, np.log(9.0))
    assert np.array_equal(p.image.cmap, mlab.gray(256))
    assert headless_ui.messages[-1] == "Press a key to continue..."
    assert not handle.closed
    handle.key("a")
    assert handle.closed
    monkeypatch.setattr(compute, "joint_histogram", lambda state: None, raising=False)
    assert C.show_joint_histogram(new_state()) is None
