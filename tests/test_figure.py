"""Tests for plot/figure.py, the Qt-free figure model: image colours (MATLAB's image / imagesc
mapping), extents and orientation, colormaps by name, and the click / key / move handlers --
the parts a later interactive plot (mlrDisplayEPI, mlrSpikeDetector) builds on."""

import numpy as np
import pytest

from mrpytools import mlab
from mrpytools.plot import figure as F
from mrpytools.plot import interrogators as I


def test_interrogators_reexport_the_figure_model():
    assert I.FigureSpec is F.FigureSpec and I.Panel is F.Panel and I.Trace is F.Trace
    assert I.Image is F.Image and I.BLACK == F.BLACK


def test_scaled_image_follows_caxis():
    """imagesc: index fix((v - cmin)/(cmax - cmin)*N) + 1, clamped; cmax takes the last colour;
    NaN the first."""
    cmap = mlab.gray(4)
    d = np.array([[0.0, 0.24, 0.25, 0.5], [0.99, 1.0, 2.0, np.nan]])
    rgb = F.image_rgb(F.Image(d, cmap=cmap, clim=(0.0, 1.0)))
    idx = [[0, 0, 1, 2], [3, 3, 3, 0]]                  # 0-based rows of the colormap
    np.testing.assert_array_equal(rgb, cmap[np.array(idx)])
    # default limits: the finite data range
    rgb = F.image_rgb(F.Image(np.array([[2.0, 4.0], [3.0, np.inf]]), cmap="gray", n_colors=3))
    np.testing.assert_array_equal(rgb[0, 0], [0, 0, 0])
    np.testing.assert_array_equal(rgb[0, 1], [1, 1, 1])
    np.testing.assert_array_equal(rgb[1, 0], [0.5, 0.5, 0.5])
    # a constant image: the first colour
    np.testing.assert_array_equal(F.image_rgb(F.Image(np.full((2, 2), 7.0), cmap="hot")),
                                  np.broadcast_to(mlab.hot(256)[0], (2, 2, 3)))


def test_direct_image_indexes_the_colormap():
    """image(): value v is colormap row floor(v) (1-based), clamped to the colormap; this is how
    mlrDisplayEPI shows its 0-255 images with gray(256)."""
    cmap = mlab.gray(256)
    d = np.array([[0.0, 1.0, 1.9, 255.0, 256.0, 300.0, np.nan]])
    rgb = F.image_rgb(F.Image(d, cmap="gray", direct=True))
    np.testing.assert_array_equal(rgb[0], cmap[[0, 0, 0, 254, 255, 255, 0]])


def test_true_colour_and_bad_shapes():
    rgb = np.random.default_rng(0).random((3, 4, 3))
    np.testing.assert_array_equal(F.image_rgb(F.Image(rgb)), rgb)
    np.testing.assert_array_equal(F.image_rgb(F.Image(np.full((1, 1, 3), 255, np.uint8))),
                                  np.ones((1, 1, 3)))
    np.testing.assert_array_equal(F.image_rgb(F.Image(np.full((1, 1, 3), 2.0))), np.ones((1, 1, 3)))
    with pytest.raises(ValueError):
        F.image_rgb(F.Image(np.zeros((2, 2, 2, 2))))
    with pytest.raises(ValueError):
        F.colormap(np.zeros((3, 4)))


def test_colormaps_by_name():
    np.testing.assert_array_equal(F.colormap("jet", 64), mlab.jet(64))
    np.testing.assert_array_equal(F.colormap("gray"), mlab.gray(256))
    from mrpytools.core.colormaps import eval_colormap
    np.testing.assert_array_equal(F.colormap("hotColdCmap", 32), eval_colormap("hotColdCmap", 32))
    with pytest.raises(NotImplementedError):
        F.colormap("noSuchColormap")


def test_extent_and_orientation():
    img = F.Image(np.zeros((3, 5)))
    assert F.image_extent(img) == (0.5, 5.5, 0.5, 3.5)        # pixel centres at 1..n
    img = F.Image(np.zeros((3, 5)), xdata=(0.0, 8.0), ydata=(10.0, 20.0))
    assert F.image_extent(img) == (-1.0, 9.0, 7.5, 22.5)       # steps of 2 and 5
    assert F.image_extent(F.Image(np.zeros((1, 1)))) == (0.5, 1.5, 0.5, 1.5)
    assert F.panel_ydir(F.Panel(0, 0, image=img)) == "reverse"     # image() sets YDir reverse
    assert F.panel_ydir(F.Panel(0, 0)) == "normal"
    assert F.panel_ydir(F.Panel(0, 0, image=img, ydir="normal")) == "normal"
    with pytest.raises(ValueError):
        F.panel_ydir(F.Panel(0, 0, ydir="up"))


def _spike_like():
    """A click/key handler in the style of mlrSpikeDetector: a cursor on an image panel moved by
    clicks (rounded CurrentPoint) and the arrow keys; returns a new spec each time."""
    state = {"frame": 3, "slice": 2}
    data = np.arange(20, dtype=float).reshape(4, 5)          # 4 slices x 5 frames

    def build():
        f, s = state["frame"], state["slice"]
        box = F.Trace(np.array([f - .5, f + .5, f + .5, f - .5, f - .5]),
                      np.array([s - .5, s - .5, s + .5, s + .5, s - .5]), "line", (1, 0, 1), 3.0)
        return F.FigureSpec("Spike Detector", 2, 1, [
            F.Panel(0, 0, title="Slice %i, Frame %i" % (s, f), tag="matrix", ydir="normal",
                    image=F.Image(data, cmap="gray", clim=(0, 8)), traces=[box]),
            F.Panel(1, 0, tag="tseries", vlines=[(f, (0, 0, 0))])],
            on_click=on_click, on_key=on_key)

    def on_click(i, x, y, modifiers):
        if spec_holder[0].panels[i].tag != "matrix":
            return None
        f, s = int(mlab.mround(x)), int(mlab.mround(y))
        if not (1 <= f <= 5 and 1 <= s <= 4):
            return None
        state.update(frame=f, slice=s)
        spec_holder[0] = build()
        return spec_holder[0]

    def on_key(key):
        moves = {"left": ("frame", -1), "right": ("frame", 1), "up": ("slice", 1),
                 "down": ("slice", -1)}
        if key not in moves:
            return None
        k, d = moves[key]
        state[k] = int(np.clip(state[k] + d, 1, 5 if k == "frame" else 4))
        spec_holder[0] = build()
        return spec_holder[0]
    spec_holder = [None]
    spec_holder[0] = build()
    return spec_holder, state


def test_click_and_key_handlers():
    holder, state = _spike_like()
    spec = holder[0]
    assert spec.interactive and spec.panel("matrix") is spec.panels[0]
    new = F.dispatch_click(spec, 0, 4.4, 1.6, ["shift"])
    assert new is not None and (state["frame"], state["slice"]) == (4, 2)
    assert new.panels[0].title == "Slice 2, Frame 4" and new.panels[1].vlines == [(4, (0, 0, 0))]
    assert F.dispatch_click(new, 1, 4.0, 1.0) is None                # the other panel: nothing
    assert F.dispatch_click(new, 0, 40.0, 1.0) is None               # outside the matrix
    assert F.dispatch_key(new, "up").panels[0].title == "Slice 3, Frame 4"
    assert F.dispatch_key(holder[0], "q") is None
    assert F.dispatch_move(holder[0], 0, 1, 1) is None               # no move handler
    assert F.dispatch_click(F.FigureSpec("plain", 1, 1), 0, 1, 1) is None
    with pytest.raises(ValueError, match="unknown modifier"):
        F.dispatch_click(holder[0], 0, 1, 1, ["hyper"])
    with pytest.raises(ValueError):
        F.dispatch_key(holder[0], "")
    bad = F.FigureSpec("bad", 1, 1, on_key=lambda k: "not a spec")
    with pytest.raises(TypeError, match="returns a FigureSpec or None"):
        F.dispatch_key(bad, "left")
    assert F.normalize_modifiers("Shift") == frozenset({"shift"})
    assert F.normalize_modifiers(None) == frozenset()


def test_move_handler():
    seen = []
    spec = F.FigureSpec("cursor", 1, 1, [F.Panel(0, 0)],
                        on_move=lambda i, x, y: seen.append((i, x, y)) or None)
    assert F.dispatch_move(spec, 0, 2.5, 3) is None and seen == [(0, 2.5, 3.0)]
