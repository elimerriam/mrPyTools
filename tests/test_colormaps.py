import numpy as np
import pytest

from mrpytools.core.colormaps import make_colormap, BUILTIN_COLORMAPS


def test_color_names_are_color2rgbs_and_the_preferences(headless_ui):
    """color2RGB with no argument: its ten names, then the colorNames preference's (fixBadChars
    applied); an entry that is not a name and an RGB triplet: color2RGB's message, none of the
    user's. The old names (plot/searchvoxel.py color_names, viewget_base_roi._pref_color_names)
    give the same."""
    from mrpytools.core import colormaps as C, prefs
    from mrpytools.core.viewget_base_roi import _pref_color_names
    from mrpytools.plot import searchvoxel
    builtin = ["yellow", "magenta", "cyan", "red", "green", "blue", "orange", "purple", "white",
               "black"]
    assert C.color_names() == builtin == C.COLOR_NAMES and C.pref_color_names() == []
    prefs.set_pref("colorNames", [["my colour", [0.3, 0.8, 0.2]], ["teal", np.array([0, .5, .5])]])
    assert C.color_names() == builtin + ["my_colour", "teal"]
    assert [n for n, _ in C.pref_color_names()] == ["my_colour", "teal"]
    assert C.color2rgb("My_Colour", C.pref_color_names()) == (0.3, 0.8, 0.2)
    assert searchvoxel.color_names() == C.color_names()
    assert _pref_color_names() == C.pref_color_names()
    # as MATLAB's preferences file holds it: a cell of cells
    cell = np.empty((1, 1), dtype=object)
    entry = np.empty((1, 2), dtype=object)
    entry[0, 0], entry[0, 1] = "dark", np.array([[0.1, 0.1, 0.1]])
    cell[0, 0] = entry
    prefs.set_pref("colorNames", cell)
    assert C.color_names() == builtin + ["dark"]
    prefs.set_pref("colorNames", [["bad", [1, 2]]])
    assert C.color_names() == builtin
    assert headless_ui.messages[-1].startswith("(color2RGB) colorNames preference is of an "
                                               "unrecognized fromat")


def test_builtin_shapes_and_ranges():
    for name in BUILTIN_COLORMAPS[1:]:
        c = make_colormap(name, 64)
        assert c.shape == (64, 3) and c.min() >= 0 and c.max() <= 1.0 + 1e-12, name
    assert make_colormap("nope", 8) is None


def test_matlab_formulas():
    np.testing.assert_allclose(make_colormap("cool", 3), [[0, 1, 1], [0.5, 0.5, 1], [1, 0, 1]])
    np.testing.assert_allclose(make_colormap("copper", 3)[-1], [1.0, 0.7812, 0.4975])
    np.testing.assert_allclose(make_colormap("flag", 6), [[1, 0, 0], [1, 1, 1], [0, 0, 1], [0, 0, 0], [1, 0, 0], [1, 1, 1]])
    np.testing.assert_allclose(make_colormap("bone", 256)[-1], [1, 1, 1])             # white at the top end
    np.testing.assert_allclose(make_colormap("pink", 256)[-1], [1, 1, 1])


def test_mrtools_colormaps_with_grays():
    c = make_colormap("rygbCmap", 8, 4)
    assert c.shape == (12, 3)
    np.testing.assert_array_equal(c[4:], [[1, 0, 0]] * 2 + [[1, 1, 0]] * 2 + [[0, 1, 0]] * 2 + [[0, 0, 1]] * 2)
    assert make_colormap("coolCmap", 6, 3).shape == (9, 3)
    assert make_colormap("redGreenCmap", 6, 2).shape == (8, 3)
    assert make_colormap("hsvDoubleCmap", 6, 2).shape == (8, 3)
    o = make_colormap("overlapCmap", 9, 3)
    assert o.shape == (12, 3) and o[3, 0] == 0.7 and o[6, 1] == 0.7 and o[-1, 2] == 0.7
    assert make_colormap("bicolorCmap", 10, 4).shape == (14, 3)
    h = make_colormap("cmapHSV", 12)
    assert h.shape == (12, 3)
    assert make_colormap("cmapExtendedHSV", 10, 3).shape[0] == 13
