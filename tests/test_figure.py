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
    # a constant image: MATLAB's automatic limits c-1 ... c+1, the colormap's middle colour,
    # row fix(N/2)+1 (the user's decision of 2026-12-01; MATLAB R2025b: mraligndisplay_check D)
    np.testing.assert_array_equal(F.image_rgb(F.Image(np.full((2, 2), 7.0), cmap="hot")),
                                  np.broadcast_to(mlab.hot(256)[128], (2, 2, 3)))


def test_direct_image_indexes_the_colormap():
    """image(): value v is colormap row floor(v) (1-based), clamped to the colormap; this is how
    mlrDisplayEPI shows its 0-255 images with gray(256)."""
    cmap = mlab.gray(256)
    d = np.array([[0.0, 1.0, 1.9, 255.0, 256.0, 300.0, np.nan]])
    rgb = F.image_rgb(F.Image(d, cmap="gray", direct=True))
    np.testing.assert_array_equal(rgb[0], cmap[[0, 0, 0, 254, 255, 255, 0]])


def test_infinite_values_take_the_clamped_colour():
    """MATLAB clamps the colormap index: +Inf takes the last colour (fix(Inf) beyond N), -Inf
    the first, NaN the first -- for imagesc and image alike, a constant image included."""
    cmap = mlab.hot(8)
    d = np.array([[np.inf, -np.inf, np.nan, 0.0, 1.0]])
    rgb = F.image_rgb(F.Image(d, cmap=cmap, clim=(0.0, 1.0)))
    np.testing.assert_array_equal(rgb[0], cmap[[7, 0, 0, 0, 7]])
    rgb = F.image_rgb(F.Image(d, cmap=cmap, direct=True))
    np.testing.assert_array_equal(rgb[0], cmap[[7, 0, 0, 0, 0]])
    rgb = F.image_rgb(F.Image(np.array([[2.0, np.inf, 2.0]]), cmap=cmap))       # constant
    np.testing.assert_array_equal(rgb[0], cmap[[4, 7, 4]])      # limits 1 ... 3: the middle
    rgb = F.image_rgb(F.Image(np.array([[2.0, 4.0], [3.0, np.inf]]), cmap="gray", n_colors=3))
    np.testing.assert_array_equal(rgb[1, 1], [1, 1, 1])


def test_image_rgb8_is_the_rounded_colours_block_by_block(monkeypatch):
    """What a window draws: uint8 round(255*colour) from a lookup table, in blocks of rows (the
    limits of imagesc still those of the whole image)."""
    rng = np.random.default_rng(4)
    d = rng.normal(0, 3, (37, 23))
    d[5, 7], d[30, 2], d[11, 11] = np.nan, np.inf, -np.inf
    for img in (F.Image(d, cmap="jet"), F.Image(d, cmap="gray", clim=(-2.0, 5.0)),
                F.Image(np.abs(d) * 40, cmap="hot", direct=True)):
        ref = F.image_rgb(img)
        want = np.round(255 * ref).astype(np.uint8)
        got = F.image_rgb8(img)
        assert got.dtype == np.uint8 and got.shape == (37, 23, 3)
        np.testing.assert_array_equal(got, want)
        monkeypatch.setattr(F, "_BLOCK", 50)                  # two rows per block
        np.testing.assert_array_equal(F.image_rgb8(img), want)
        np.testing.assert_array_equal(F.image_rgb(img), ref)
        monkeypatch.undo()
    lo, hi = F._data_limits(d)
    assert (lo, hi) == (float(np.nanmin(d[np.isfinite(d)])), float(np.nanmax(d[np.isfinite(d)])))
    monkeypatch.setattr(F, "_BLOCK", 30)
    assert F._data_limits(d) == (lo, hi)
    assert F._data_limits(np.full((3, 3), np.nan)) == (0.0, 1.0)
    rgb = np.full((2, 2, 3), 255, np.uint8)
    assert F.image_rgb8(F.Image(rgb)) is rgb
    np.testing.assert_array_equal(F.image_rgb8(F.Image(np.full((1, 1, 3), 0.5))), [[[128] * 3]])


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


# ------------------------------------------------- colorbars, coloured text, partial redraws (2A)
def test_colorbar_scale():
    """MATLAB's colorbar of an image: imagesc's colour limits (caxis, or the data's range) and
    the colormap, lowest first; image's direct mapping spans the rows 1 ... N+1."""
    img = F.Image(np.array([[1.0, 9.0], [3.0, np.nan]]), cmap="gray", clim=(0.0, 8.0))
    lo, hi, cmap = F.colorbar_scale(img)
    assert (lo, hi) == (0.0, 8.0)
    np.testing.assert_array_equal(cmap, mlab.gray(256))
    lo, hi, _ = F.colorbar_scale(F.Image(np.array([[2.0, 5.0], [np.inf, 3.0]]), cmap="hot"))
    assert (lo, hi) == (2.0, 5.0)
    assert F.colorbar_scale(F.Image(np.full((2, 2), 4.0)))[:2] == (3.0, 5.0)    # constant: c-1, c+1
    assert F.colorbar_scale(F.Image(np.full((2, 2), 4.0), clim=(4.0, 4.0)))[:2] == (4.0, 5.0)
    lo, hi, cmap = F.colorbar_scale(F.Image(np.zeros((2, 2)), cmap="jet", direct=True,
                                            n_colors=64))
    assert (lo, hi) == (1.0, 65.0) and cmap.shape == (64, 3)
    with pytest.raises(ValueError):
        F.colorbar_scale(F.Image(np.zeros((2, 2, 3))))
    bar = F.Colorbar("southoutside", "Max FFT Z value in Slice/Frame")
    assert F.Panel(0, 0, colorbar=bar).colorbar.label == "Max FFT Z value in Slice/Frame"
    assert F.Panel(0, 0).colorbar is None and F.Colorbar().location == "eastoutside"
    with pytest.raises(ValueError, match="colorbar location"):
        F.Colorbar("inside")


def test_text_in_several_colours():
    t = F.Text(10.0, 3.0, valign="top", parts=[("Slices: ", F.BLACK), ("1 ", (1, 0, 0)),
                                                ("2", (0, 1, 0))])
    assert t.text == "Slices: 1 2" and t.parts[1] == ("1 ", (1, 0, 0))
    assert F.Text(1, 2, "plain").parts == [] and F.Text(1, 2, "a").text == "a"


def test_same_layout_lets_a_window_redraw_only_new_panels():
    """A spec that keeps the grid and the panels' cells: a window can keep the Panel objects it
    shows already (the spike detector's cursor redraws one panel)."""
    a, b = F.Panel(0, 0), F.Panel(1, 0, colspan=2)
    s1 = F.FigureSpec("x", 2, 2, [a, b])
    assert F.same_layout(s1, F.FigureSpec("y", 2, 2, [a, F.Panel(1, 0, colspan=2, title="t")]))
    assert not F.same_layout(s1, F.FigureSpec("y", 2, 2, [a, F.Panel(1, 1)]))
    assert not F.same_layout(s1, F.FigureSpec("y", 2, 3, [a, b]))
    assert not F.same_layout(s1, F.FigureSpec("y", 2, 2, [a]))
    assert not F.same_layout(s1, F.FigureSpec("y", 2, 2, [a, b], font_size=14))
    assert not F.same_layout(None, s1)


# --------------------------------------------- filled polygons, rotated text (GLM_v2's plots)
def test_fill_trace_fields_and_validation():
    """Trace(style='fill'): MATLAB's fill / patch -- the face colour, its opacity (FaceAlpha),
    the edge colour (None: 'EdgeColor','none', the default); a translucent colour for the other
    styles too. Bad values are refused when the spec is built, not when a window draws it."""
    t = F.Trace(np.array([0.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0]), "fill", (1, 0, 0), alpha=.25)
    assert t.alpha == 0.25 and t.edgecolor is None and "fill" in F.TRACE_STYLES
    assert F.Trace(np.zeros(2), np.zeros(2)).alpha == 1.0          # every style: opaque default
    e = F.Trace(np.zeros(3), np.zeros(3), "fill", edgecolor=np.array([0, 0, 1]), width=2.0)
    assert e.edgecolor == (0.0, 0.0, 1.0) and isinstance(e.edgecolor[0], float)
    assert F.Trace(np.zeros(2), np.zeros(2), "line", alpha=np.float64(.5)).alpha == 0.5
    for bad in (-0.1, 1.5, float("nan"), "half", None):
        with pytest.raises(ValueError, match="alpha"):
            F.Trace(np.zeros(2), np.zeros(2), "fill", alpha=bad)
    with pytest.raises(ValueError, match="edgecolor"):
        F.Trace(np.zeros(2), np.zeros(2), "fill", edgecolor=(0, 0))
    with pytest.raises(ValueError, match="as many x as y"):
        F.Trace(np.zeros(3), np.zeros(2), "fill")
    with pytest.raises(ValueError, match="no error bars"):
        F.Trace(np.zeros(2), np.zeros(2), "fill", err=np.ones(2))
    # MATLAB's LineStyle ('--r': the model time series of glmPlot)
    assert F.Trace(np.zeros(2), np.zeros(2)).linestyle == "-"
    assert F.Trace(np.zeros(2), np.zeros(2), "line", F.RED, linestyle="--").linestyle == "--"
    assert set(F.LINE_STYLES) == {"-", "--", ":", "-."}
    with pytest.raises(ValueError, match="linestyle"):
        F.Trace(np.zeros(2), np.zeros(2), "line", linestyle="dashed")
    # positional fields keep their places (x, y, style, color, width, err, symbol, label)
    p = F.Trace(np.zeros(2), np.ones(2), "bars", (0, 1, 0), 0.8, None, None, "b")
    assert (p.width, p.label, p.alpha, p.edgecolor) == (0.8, "b", 1.0, None)


def test_marker_face_and_edge_colours():
    """A marked line's look (MATLAB's MarkerFaceColor and MarkerEdgeColor, glmPlot's plotEhdr):
    ``markerfacecolor`` and ``edgecolor`` RGB triples (floats), None by default -- the markers
    then take the trace's colour, as before; bad values refused when the spec is built."""
    import dataclasses
    t = F.Trace(np.arange(3.0), np.ones(3), "linepoints", (0, 1, 0), 2.0, symbol="o",
                markerfacecolor=np.array([1, 165 / 255, 0]), edgecolor=F.BLACK)
    assert t.markerfacecolor == (1.0, 165 / 255, 0.0) and isinstance(t.markerfacecolor[2], float)
    assert t.edgecolor == (0.0, 0.0, 0.0) and t.color == (0, 1, 0) and t.width == 2.0
    d = F.Trace(np.zeros(2), np.zeros(2), "points")
    assert d.markerfacecolor is None and d.edgecolor is None
    for bad in ((1, 0), (1, 0, 0, 1)):
        with pytest.raises(ValueError, match="markerfacecolor"):
            F.Trace(np.zeros(2), np.zeros(2), "points", markerfacecolor=bad)
    # the new field comes last: the positional ones keep their places
    names = [f.name for f in dataclasses.fields(F.Trace)]
    assert names[-1] == "markerfacecolor" and names[:8] == ["x", "y", "style", "color", "width",
                                                           "err", "symbol", "label"]


def test_fill_polygons_split_at_nans_and_close():
    """The polygons of a 'fill' trace: split where x or y is not finite, a closing repeat of
    the first vertex dropped (a window closes every polygon), runs of fewer than two vertices
    dropped; counterclockwise=True turns every polygon the same way (positive shoelace area),
    so that the non-zero winding rule fills their union."""
    nan = np.nan
    x = np.array([nan, 0, 2, 2, 0, 0, nan, nan, 5, 6, 6, nan, 9, nan, 3, np.inf, 4, 4, 3])
    y = np.array([nan, 0, 0, 1, 1, 0, nan, nan, 0, 1, 0, nan, 9, nan, 3, 3.0, 3, 4, 4])
    t = F.Trace(x, y, "fill")
    polys = F.fill_polygons(t)
    assert [p[0].tolist() for p in polys] == [[0, 2, 2, 0], [5, 6, 6], [4, 4, 3]]
    assert [p[1].tolist() for p in polys] == [[0, 0, 1, 1], [0, 1, 0], [3, 4, 4]]
    ccw = F.fill_polygons(t, counterclockwise=True)
    assert [p[0].tolist() for p in ccw] == [[0, 2, 2, 0], [6, 6, 5], [4, 4, 3]]   # 2nd: was CW
    assert all(F._signed_area(px, py) > 0 for px, py in ccw)
    assert F._signed_area(np.array([0.0, 0, 1]), np.array([0.0, 1, 0])) == -0.5    # clockwise
    two = F.fill_polygons(F.Trace(np.array([1.0, 2.0, 1.0]), np.array([1.0, 2.0, 1.0]), "fill"))
    assert [p[0].tolist() for p in two] == [[1.0, 2.0]]          # a segment: an edge, no face
    assert F.fill_polygons(F.Trace(np.array([nan, 1.0]), np.array([nan, 2.0]), "fill")) == []
    assert F.fill_polygons(F.Trace(np.zeros(0), np.zeros(0), "fill")) == []
    # 2-D input is taken in order (column vectors as MATLAB's fill gets them)
    col = F.fill_polygons(F.Trace(np.array([[0.0], [1.0], [1.0]]), np.array([[0.0], [0.0], [1.0]]),
                                  "fill"))
    assert col[0][0].tolist() == [0.0, 1.0, 1.0]
    # the arrays returned are copies: changing them does not change the trace
    polys[0][0][0] = 99.0
    assert t.x[1] == 0


def test_text_rotation():
    """Text(..., rotation=degrees): MATLAB's Rotation (counter-clockwise, about (x, y), the
    alignment applied in the text's own frame); 0 by default; a number or nothing."""
    assert F.Text(1, 2, "a").rotation == 0.0
    t = F.Text(1, 2, "EV - Component 1", halign="right", valign="top", rotation=45)
    assert t.rotation == 45.0 and isinstance(t.rotation, float)
    assert F.Text(1, 2, rotation=np.float32(-90)).rotation == -90.0
    for bad in ("steep", float("inf"), None):
        with pytest.raises(ValueError, match="rotation"):
            F.Text(1, 2, "a", rotation=bad)


def test_plot_stims_fills_its_patches_as_matlabs_plotframe():
    """plotStims (analysis/glmv2/plotstims.py) through the fill contract: one opaque 'fill'
    trace per stimulus, no edges (plotFrame's 'edgecolor','none', 'faceAlpha' commented out),
    in the stimulus' colour, whose polygons are the patches plotFrame draws -- the boxes of a
    lone stimulus and the diagonal stripes of several at once."""
    from mrpytools.analysis.glmv2.plotstims import plot_stims, stims_panel
    m = np.zeros((8, 3))
    m[1:3, 0] = 1                                    # a box of stimulus 1
    m[4, :2] = 1                                     # stimuli 1 and 2 together: stripes
    m[6, 1] = 1
    colors = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=float)
    sp = plot_stims(m, None, 2.0, colors, (0.0, 1.0))
    assert [t.style for t in sp.traces] == ["fill", "fill"] and sp.stim_traces[2] is None
    for k, t in enumerate(sp.stim_traces[:2]):
        assert t.color == tuple(colors[k]) and t.alpha == 1.0 and t.edgecolor is None
        mine = [(x, y) for x, y, _c, s in sp.patches if s == k]
        got = F.fill_polygons(t)
        assert len(got) == len(mine)
        for (gx, gy), (px, py) in zip(got, mine):
            np.testing.assert_array_equal(gx, px)
            np.testing.assert_array_equal(gy, py)
    # stimulus 1: its box (frames 2-3: 2 s .. 6 s, from bottom -1 to top 2) and two stripes
    first = F.fill_polygons(sp.stim_traces[0])
    assert first[0][0].tolist() == [2.0, 6.0, 6.0, 2.0] and first[0][1].tolist() == [2, 2, -1, -1]
    assert len(first) == 3
    panel = stims_panel(sp, legend=["A", "B", "C"])
    assert [(t.style, t.label, t.color) for t in panel.traces] == [
        ("fill", "A", (1.0, 0.0, 0.0)), ("fill", "B", (0.0, 0.0, 1.0))]
    # with run transitions: their legend entry is plotStims' dotted black line (':k')
    sp = plot_stims(m, None, 2.0, colors, (0.0, 1.0), np.array([[1, 4], [5, 8]]))
    last = stims_panel(sp, legend=["A", "B", "C"]).traces[-1]
    assert (last.label, last.style, last.linestyle, last.color) == ("Run Transitions", "line",
                                                                    ":", F.BLACK)


def test_plot_stims_legend_in_a_panel_of_its_own():
    """plotExperimentalDesign's legend sits beside the axes, in a box of its own
    (getGlmEVParamsGUI.m:395-396): stims_legend_panel gives a panel without axes holding only
    the legend -- a filled box per stimulus drawn, in its colour, then plotStims' ':k' 'Run
    Transitions' --, its entries outside the panel's limits; stims_panel without a legend is as
    before (glmPlot's), with one it still draws the legend in the axes."""
    from mrpytools.analysis.glmv2.plotstims import (legend_panel, plot_stims, stims_legend,
                                                    stims_legend_panel, stims_panel)
    m = np.zeros((8, 3))
    m[1:3, 0] = 1
    m[6, 2] = 1
    colors = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=float)
    sp = plot_stims(m, None, 2.0, colors, (0.0, 1.0), np.array([[1, 4], [5, 8]]))
    p = stims_legend_panel(sp, ["A", "B", "C"], 1, 7, colspan=1, tag="legend1")
    assert (p.row, p.col, p.colspan, p.tag) == (1, 7, 1, "legend1")
    assert p.legend and p.axis_off and p.xlim == (0.0, 1.0) and p.ylim == (0.0, 1.0)
    assert [(t.label, t.style, t.color) for t in p.traces] == [
        ("A", "fill", (1.0, 0.0, 0.0)), ("C", "fill", (0.0, 1.0, 0.0)),
        ("Run Transitions", "line", F.BLACK)]                    # (B is never on: no entry)
    assert p.traces[-1].linestyle == ":" and p.traces[0].alpha == 1.0 and \
        p.traces[0].edgecolor is None
    for t in p.traces:                               # (drawn where the panel does not show)
        assert np.nanmax(np.asarray(t.x)) < 0 and np.nanmax(np.asarray(t.y)) < 0
    assert len(F.fill_polygons(p.traces[0])) == 1                # (one box, not the patches)
    assert [t.label for t in stims_legend(sp, ["A", "B", "C"])] == ["A", "C", "Run Transitions"]
    # no run transitions: no 'Run Transitions' entry
    sp2 = plot_stims(m, None, 2.0, colors, (0.0, 1.0))
    assert [t.label for t in stims_legend_panel(sp2, ["A", "B", "C"]).traces] == ["A", "C"]
    # stims_panel: no legend -- unlabelled fills, no legend; with one -- the legend in the axes
    plain = stims_panel(sp)
    assert not plain.legend and [t.label for t in plain.traces] == ["", ""]
    assert stims_panel(sp, legend=["A", "B", "C"]).legend
    # legend_panel takes any traces: a dashed red line keeps its line style
    q = legend_panel([F.Trace(np.array([np.nan]), np.array([np.nan]), "line", F.RED,
                              label="Run transitions", linestyle="--")], 7, 0)
    assert (q.row, q.col) == (7, 0) and q.traces[0].linestyle == "--" and q.traces[0].color == F.RED
