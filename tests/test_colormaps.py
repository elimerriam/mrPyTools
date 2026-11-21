import numpy as np
import pytest

from mrpytools.core.colormaps import make_colormap, BUILTIN_COLORMAPS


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
