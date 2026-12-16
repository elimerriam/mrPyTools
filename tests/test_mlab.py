"""Tests for mrpytools.mlab (MATLAB behaviour in one module) and for the colormap module both
colormap call paths share (core/colormaps.py)."""

import ast
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

from mrpytools import mlab
from mrpytools.core import colormaps as cm
from mrpytools.core import viewset_analysis as vsa
from mrpytools.io import nifti
from mrpytools.io.matfile import MatOpaque, MatStruct, MatStructArray
from mrpytools.mlab import (as_cell_items, as_floats, as_row, cell_items, cell_row,
                            drop_trailing_singletons, iscell, mcolon, mlength, mround)

SRC = os.path.dirname(os.path.dirname(os.path.abspath(mlab.__file__)))


def _naive_round(x):
    """The formula six modules used to have."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


# ------------------------------------------------------------------------------- layering
def _imports(path):
    """(level, module) of every import in a source file."""
    out = []
    for node in ast.walk(ast.parse(open(path).read())):
        if isinstance(node, ast.Import):
            out += [(0, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            out.append((node.level, node.module or ""))
    return out


def test_mlab_imports_only_the_standard_library_and_numpy():
    for level, mod in _imports(mlab.__file__):
        top = mod.split(".")[0]
        assert level == 0 and (top == "numpy" or top in sys.stdlib_module_names), mod


def test_colormaps_import_only_mlab():
    """At module level core/colormaps.py imports numpy and mlab and nothing else of mrpytools
    (any module can import it without an import cycle; the next test checks the modules loaded).
    Only reading the colorNames preference -- pref_color_names, which color_names calls -- imports
    core/prefs.py, core/mlrutil.py (fixBadChars), core/mlr.py (disp) and io/matfile.py, inside the
    function, when it is called."""
    tree = ast.parse(open(cm.__file__).read())
    inner = {id(n) for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
             for n in ast.walk(f) if n is not f}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found = [(0, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            found = [(node.level, node.module or "")]
        else:
            continue
        for level, mod in found:
            top = mod.split(".")[0]
            ok = (level == 0 and (top == "numpy" or top in sys.stdlib_module_names)) or \
                 (level == 2 and mod == "mlab")
            if id(node) in inner:
                ok = ok or (level == 1 and mod in ("prefs", "mlrutil", "mlr")) or \
                    (level == 2 and mod == "io.matfile")
            assert ok, (level, mod)


def test_importing_colormaps_loads_no_other_mrpytools_module():
    code = ("import sys, mrpytools.core.colormaps; "
            "print(sorted(m for m in sys.modules if m.startswith('mrpytools')))")
    env = dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""))
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                         check=True).stdout
    assert out.strip() == str(["mrpytools", "mrpytools.core", "mrpytools.core.colormaps",
                               "mrpytools.mlab"])


# ------------------------------------------------------------------------------- round
EDGE = [0.49999999999999994, -0.49999999999999994, 2.0**52 + 1, -(2.0**52 + 1)]


def test_mround_edge_cases_where_floor_abs_plus_half_is_wrong():
    # MATLAB: round(0.49999999999999994) = 0, round(2^52+1) = 2^52+1
    expected = [0.0, -0.0, 2.0**52 + 1, -(2.0**52 + 1)]
    for x, e in zip(EDGE, expected):
        assert mround(x) == e, x
        assert _naive_round(x) != e, x          # the old copies' answer
    np.testing.assert_array_equal(mround(np.array(EDGE)), expected)


def test_mround_halves_away_from_zero_nan_and_inf():
    x = np.array([2.5, -2.5, 0.5, -0.5, 1.5, -1.5, 2.4, -2.6, 0.0, np.nan, np.inf, -np.inf])
    np.testing.assert_array_equal(mround(x),
                                  [3, -3, 1, -1, 2, -2, 2, -3, 0, np.nan, np.inf, -np.inf])
    for v, e in [(2.5, 3), (-2.5, -3), (0.5, 1), (-0.5, -1)]:
        assert mround(v) == e
    assert np.isnan(mround(np.nan))
    assert mround(np.inf) == np.inf and mround(-np.inf) == -np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("error")           # Inf - floor(Inf) must not warn
        mround(np.array([np.inf, -np.inf, np.nan]))
        mround(np.inf)


def test_mround_return_types():
    # scalars (Python, numpy, 0-d arrays) -> numpy float64 scalar, which is a float
    for x, e in ((2.5, 3), (np.float64(2.5), 3), (np.asarray(2.5), 3), (2, 2),
                 (np.float32(-2.5), -3)):
        r = mround(x)
        assert type(r) is np.float64 and isinstance(r, float) and np.ndim(r) == 0, type(x)
        assert type(int(r)) is int and int(r) == e
        assert type(float(r)) is float
    # arrays and lists -> float64 array of the same shape
    for x in ([0.5, 1.5], np.arange(6.0).reshape(2, 3) + 0.5, np.zeros((0, 3)),
              np.array([1, 2], dtype=np.int16), np.array([0.5], dtype=np.float32)):
        r = mround(x)
        assert isinstance(r, np.ndarray) and r.dtype == np.float64 and r.shape == np.shape(x)
    # complex: real and imaginary parts separately, as MATLAB
    assert mround(2.5 - 1.5j) == 3 - 2j and type(mround(2.5 - 1.5j)) is np.complex128
    z = np.array([complex(0.5, 0.5), complex(-2.5, np.inf), complex(0.49999999999999994, -1.5)])
    np.testing.assert_array_equal(mround(z), [complex(1, 1), complex(-3, np.inf), complex(0, -2)])


def test_mround_reexported_from_imgproc():
    from mrpytools.render import imgproc
    assert imgproc.mround is mround and imgproc.matlab_gray is mlab.gray


def test_nifti_integer_conversion_uses_matlab_round():
    out = nifti._to_int(np.array([0.49999999999999994, 2.5, -2.5, np.nan, 1e9]), np.int16)
    assert out.dtype == np.int16 and out.tolist() == [0, 3, -3, 0, 32767]


# ------------------------------------------------------------------------------- colon
@pytest.mark.parametrize("a, d, b, n", [
    (0, 0.1, 1, 11), (0, 0.1, 0.3, 4), (1, 0.2, 2, 6), (0, 1 / 3, 1, 4), (0, 0.7, 2.1, 4),
    (0, 0.05, 1, 21), (0.1, 0.1, 0.5, 5), (0, 1e-3, 1, 1001), (-1, 0.25, 1, 9), (1, -0.1, 0, 11),
    (0.5, 0.5, 10.25, 20), (0, 0.3, 1, 4), (0, 1, 10, 11), (0, 3, 10, 4), (10, -1, 1, 10),
])
def test_mcolon_lengths_for_floating_point_steps(a, d, b, n):
    c = mcolon(a, d, b)
    assert c.shape == (1, n) and c.dtype == np.float64
    assert c[0, 0] == a


def test_mcolon_count_is_not_floor_of_the_quotient():
    assert int(np.floor((0.3 - 0) / 0.1)) + 1 == 3        # (0.3-0)/0.1 = 2.9999999999999996
    assert mcolon(0, 0.1, 0.3).shape == (1, 4)             # MATLAB: 4 elements


def test_mcolon_end_point_and_symmetry():
    c = mcolon(0, 0.1, 0.3)
    assert c[0, -1] == 0.3                         # snapped to b, not 3*0.1 = 0.30000000000000004
    assert c[0, 2] == 0.3 - 0.1                    # second half counted back from the end
    c = mcolon(0, 0.1, 1)
    assert c[0, 5] == 0.5 and c[0, 3] == 3 * 0.1   # middle is (a+c)/2; first half a + k*d
    for bins in range(2, 40):                      # cortical depths (viewGet corticalDepths)
        c = mcolon(0, 1 / (bins - 1), 1)
        assert c.shape == (1, bins) and c[0, 0] == 0 and c[0, -1] == 1
    assert mcolon(1, 1, 0).shape == (1, 0) and mcolon(0, 0, 1).shape == (1, 0)
    assert mcolon(0, np.inf, 1).tolist() == [[0.0]]
    from mrpytools.core.viewget_base_roi import mcolon as old_name
    assert old_name is mcolon


# ------------------------------------------------------------------------------- length, rows
def test_mlength():
    sa0 = MatStructArray([], fieldnames=["a"], shape=(0, 0))
    sa = MatStructArray([MatStruct(a=1), MatStruct(a=2), MatStruct(a=3)], shape=(3, 1))
    cases = [(None, 0), ("", 0), ("abc", 3), ([], 0), ([1, 2], 2), ((1,), 1),
             (np.zeros((0, 3)), 0), (np.zeros((2, 5)), 5), (np.zeros(7), 7),
             (np.zeros((2, 3, 4)), 4),
             (np.array(5.0), 1), (5.0, 1), (3, 1), (True, 1), (np.float64(2), 1),
             (MatStruct(a=1), 1), (sa0, 0), (sa, 3), (MatOpaque("function_handle"), 1)]
    for x, n in cases:
        assert mlength(x) == n and type(mlength(x)) is int, x


# ------------------------------------------------------------------------------- text
def test_num2str_sprintf_g_and_sprintf_i():
    """num2str's default format (num2str.m), sprintf('%.<n>g') and sprintf('%i') as MATLAB
    prints them -- the helpers core/panels.py (a uicontrol's String) and combine/mexpr.py (the
    expressions of Combine/Transform Overlays) share."""
    n2s = mlab.num2str
    assert [n2s(x) for x in (0.37, 1, 1 / 3, 12.5, 0.5, 1e-5, 123456.789, -2)] == \
        ["0.37", "1", "0.33333", "12.5", "0.5", "1e-05", "123456.789", "-2"]
    assert n2s(np.pi) == "3.1416" and n2s(-0.0) == "0" and n2s(True) == "1"
    assert n2s(np.finfo(float).eps) == "2.2204e-16"            # MATLAB's num2str help page
    # a scalar goes through num2str's %g branch: whole numbers exactly up to 16 digits, and
    # num2str(1e20) is '1e+20' (MATLAB R2025b, glmv2plots_check.m section N)
    assert n2s([]) == "" and n2s(np.array([[2.0]])) == "2" and n2s(1e20) == "1e+20"
    assert n2s(None) == ""                                     # MATLAB's num2str([]) (not 'NaN')
    assert n2s(2.0 ** 53) == "9007199254740992"
    # at most 16 significant digits (MATLAB R2025b: num2str(1e15/3), anatomy_check section E)
    assert n2s(1e15 / 3) == "333333333333333.3" and n2s(123456789.123) == "123456789.123"
    assert n2s(-0.001234567) == "-0.0012346"
    assert mlab.sprintf_g(1e-7, 5) == "1e-07" and mlab.sprintf_g(1.5e100, 3) == "1.5e+100"
    assert mlab.sprintf_g(np.nan, 5) == "NaN" and mlab.sprintf_g(-np.inf, 15) == "-Inf"
    assert mlab.sprintf_g(0.1, 15) == "0.1" and mlab.sprintf_g(2 / 3, 15) == "0.666666666666667"
    assert mlab.sprintf_i(30.0) == "30" and mlab.sprintf_i(12.5) == "1.250000e+01"
    assert mlab.sprintf_i(np.array([[-7.0]])) == "-7" and mlab.sprintf_i(-np.inf) == "-Inf"


def test_num2str_integer_vectors_as_matlab_wrote_them():
    """num2str of integer vectors as MATLAB wrote them: every element right-aligned in a field of
    the largest magnitude's digits plus two, with no column for a minus sign (int2str.m's
    floor(log10(m)) + 3), leading blanks trimmed. MATLAB R2025b's findMaxRoi printout
    (validation/glmv2plots_check.m, sections A and A2) and averageTSeries' scan descriptions in
    the example session (num2str(scanList), written by MATLAB)."""
    n2s = mlab.num2str
    recorded = {(-24, -121, -77): "-24 -121  -77", (-22, -112, -65): "-22 -112  -65",
                (-21, -118, -70): "-21 -118  -70", (-19, -127, -71): "-19 -127  -71",
                (-10, -119, -82): "-10 -119  -82", (-20, -117, -70): "-20 -117  -70",
                (91, 83, 44): "91  83  44", (102, 82, 47): "102   82   47",
                (67, 8, 82): "67   8  82", (105, 47, 131): "105   47  131",
                (90, 43, 131): "90   43  131", (1, 2, 5, 6): "1  2  5  6", (3, 4): "3  4",
                tuple(range(1, 17)): "1   2   3   4   5   6   7   8   9  10  11  12  13  14  15"
                                     "  16"}
    for x, s in recorded.items():
        assert n2s(np.array(x, dtype=float)) == s, x
        assert n2s(np.array([x], dtype=float)) == s, x               # a 1 x n row, as MATLAB's


def test_num2str_follows_num2str_m():
    """The rest of num2str.m / int2str.m's rules (to be compared with MATLAB R2025b's own text
    once validation/glmv2plots_check.m has recorded its num2str probes:
    tests/test_glmv2plots_reference.py test_num2str_matches_matlab)."""
    n2s = mlab.num2str
    # integers: floor(log10(m)) + 3 wide -- a power of ten counts its digits; 0 gives 3
    assert n2s([1, -1]) == "1 -1" and n2s([1, 0, -1]) == "1  0 -1" and n2s([-5, 10]) == "-5  10"
    assert n2s(np.arange(1, 11)) == "1   2   3   4   5   6   7   8   9  10"
    assert n2s([100, 5]) == "100    5" and n2s([0, 0, 0]) == "0  0  0"
    # NaN and Inf in an integer array count as 314 for the width (int2str.m)
    assert n2s([1, np.nan, 3]) == "1  NaN    3" and n2s([1, np.inf, -np.inf]) == "1  Inf -Inf"
    assert n2s([np.nan, np.nan]) == "NaN  NaN" and n2s(np.nan) == "NaN" and n2s(-np.inf) == "-Inf"
    # other values: '%<d+7>.<d>g' fields (d + 7: the longest a %.<d>g number can be)
    assert n2s([0.5, 0.25]) == "0.5" + " " * 8 + "0.25"
    assert n2s([1.5, 2]) == "1.5" + " " * 11 + "2"
    assert n2s([0.5, 0.5, -1]) == "0.5" + " " * 9 + "0.5" + " " * 10 + "-1"
    assert n2s([np.pi, 1e-7]) == "3.1416" + " " * 7 + "1e-07"
    # NaN and Inf count as 314 here too: d = 3 + 4 = 7 (MATLAB R2025b, glmv2plots_check.m
    # section N: '1.5           NaN          -Inf', '0.1234568           NaN')
    assert n2s([1.5, np.nan, -np.inf]) == "1.5" + " " * 11 + "NaN" + " " * 10 + "-Inf"
    assert n2s([0.123456789, np.nan]) == "0.1234568" + " " * 11 + "NaN"
    # a matrix: its rows (MATLAB's char matrix), the blank columns common to all rows trimmed
    assert n2s(np.array([[1, 2], [-3, 40]])) == " 1   2\n-3  40"
    assert n2s(np.array([[1.0], [2.0]])) == "1\n2"
    assert n2s(np.array([[0.5, 1], [2, 0.25]])) == "0.5" + " " * 11 + "1\n  2" + " " * 8 + "0.25"


def test_sprintf_f():
    """MATLAB's sprintf('%.<n>f', x): C's %f, NaN / Inf / -Inf as MATLAB writes them (Python's
    'nan', 'inf' otherwise); the one copy of the four the port had (plot/plots.py's '%0.<n>f',
    io/mlrimage.py's, the GLM_v2 interrogators' and glmPlot's, which give the same text)."""
    assert mlab.sprintf_f(2 / 3, 4) == "0.6667" and mlab.sprintf_f(2 / 3) == "0.666667"
    assert mlab.sprintf_f(-0.5, 0) == "-0" and mlab.sprintf_f(2.5, 0) == "2"      # (C's %.0f)
    assert mlab.sprintf_f(np.nan, 3) == "NaN" and mlab.sprintf_f(np.inf, 1) == "Inf"
    assert mlab.sprintf_f(-np.inf, 2) == "-Inf" and mlab.sprintf_f(np.float32(0.1), 2.0) == "0.10"
    rng = np.random.default_rng(0)
    for x in np.concatenate([rng.normal(0, 10, 200), rng.normal(0, 1e9, 50), [0.0, -0.0, 1e300]]):
        for n in (0, 1, 2, 4, 6):
            assert mlab.sprintf_f(x, n) == "%0.*f" % (n, x) == "%.*f" % (n, float(x))


def test_as_row_and_as_floats():
    for x in ([1, 2, 3], (1.0, 2.0, 3.0), range(1, 4), np.array([1, 2, 3]),
              np.array([[1.0], [2], [3]])):
        r = as_row(x)
        assert r.dtype == np.float64 and r.shape == (1, 3) and r.tolist() == [[1, 2, 3]]
    assert as_row([]).shape == (1, 0) and as_row(range(1, 1)).shape == (1, 0)
    # MATLAB's [] (None) is an empty row too -- np.asarray(None, dtype=float) is NaN, which made
    # it [[NaN]] until 2026-12-16 (num2str(as_row(None)) wrote 'NaN' where num2str([]) is '')
    assert as_row(None).shape == (1, 0) and as_row(None).dtype == np.float64
    assert mlab.num2str(as_row(None)) == ""
    assert as_row(5).shape == (1, 1)
    a = np.array([[1.0, 2.0]])
    assert np.shares_memory(as_row(a), a)          # like np.asarray: no copy
    assert as_floats(None) == [] and as_floats(np.zeros((0, 3))) == []
    assert as_floats(np.array([[1, 2], [3, 4]])) == [1.0, 3.0, 2.0, 4.0]   # column-major
    assert all(type(v) is float for v in as_floats(np.array([1, 2], dtype=np.int32)))


def test_drop_trailing_singletons():
    for shape, expected in [((2, 3, 1), (2, 3)), ((2, 1, 1, 1), (2, 1)), ((1, 1, 1), (1, 1)),
                            ((2, 3, 4, 1), (2, 3, 4)), ((2, 3), (2, 3)), ((3,), (3,)),
                            ((0, 3, 1), (0, 3))]:
        a = np.arange(int(np.prod(shape)), dtype=float).reshape(shape, order="F")
        r = drop_trailing_singletons(a)
        assert r.shape == expected and np.array_equal(r.ravel(order="F"), a.ravel(order="F"))
        assert (r is a) == (shape == expected)       # unchanged arrays are returned as they are


# ------------------------------------------------------------------------------- statistics
def _hist_by_comparison(y, n):
    """hist(y, n) counted with comparisons: bin k holds (xx(k), xx(k+1)], the first bin also the
    minimum (no double lies strictly between x and x + eps(x), so this is hist.m's eps-shifted
    histc); the edges linspace's, ``lo + ((0:n)*(hi - lo))/n`` (R2025b's hist: mlab.hist_edges)."""
    y = np.ravel(y)
    y = y[~np.isnan(y)]
    lo, hi = y.min(), y.max()
    if lo == hi:
        lo, hi = lo - np.floor(n / 2) - 0.5, hi + np.ceil(n / 2) - 0.5
    w = (hi - lo) / n
    xx = np.array([lo + (k * (hi - lo)) / n for k in range(n + 1)])
    xx[0], xx[-1] = lo, hi
    cnt = np.zeros(n, dtype=int)
    for v in y:
        k = 0
        while k < n - 1 and v > xx[k + 1]:
            k += 1
        cnt[k] += 1
    return cnt, xx[:-1] + w / 2


def test_hist_counts_an_edge_value_in_the_bin_below():
    """MATLAB's hist (hist.m: edges shifted by eps(xx), "( ] instead of [ )"; MathWorks: "The hist
    function includes values falling on the right edge of each bin (the first bin includes both
    edges)"): hist(0:10, 10) is [2 1 1 1 1 1 1 1 1 1]."""
    cnt, centers = mlab.hist(np.arange(11.0), 10)
    assert cnt.tolist() == [2, 1, 1, 1, 1, 1, 1, 1, 1, 1] and cnt.dtype == np.int64
    np.testing.assert_allclose(centers, np.arange(0.5, 10, 1.0))
    assert mlab.hist(np.array([1.0, 2, 3]), 2)[0].tolist() == [2, 1]          # 2 on the edge
    cnt, centers = mlab.hist(np.array([3.0, 3.0, np.nan]), 4)                # constant, NaN
    assert cnt.tolist() == [0, 0, 2, 0] and centers.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert mlab.hist(np.full(3, np.nan), 5)[0].tolist() == [0] * 5
    assert mlab.hist(np.arange(10.0))[0].tolist() == [1] * 10                 # 10 bins by default
    rng = np.random.default_rng(0)
    for y in (np.round(rng.normal(0, 30, 400)), rng.random(300), np.arange(-7.0, 93.0),
              np.arange(0.0, 4029.0, 3.0)):
        got, want = mlab.hist(y, 100), _hist_by_comparison(y, 100)
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])


def test_one_hist_for_the_base_clip_and_the_epi_display():
    """isbase's defaultClip (validate.matlab_hist) and mlrDisplayEPI (epi.hist_counts) use the
    same MATLAB hist; nanmean, prctile and iqr live in mlab, analysis/spikes.py re-exports them."""
    from mrpytools.analysis import spikes
    from mrpytools.core import validate
    from mrpytools.plot import epi
    y = np.repeat(mlab.hist_edges(0.0, 4028.0, 100)[0][::25], 3)   # values exactly on edges
    for got in (validate.matlab_hist(y, 100), epi.hist_counts(y, 100)):
        np.testing.assert_array_equal(got[0], mlab.hist(y, 100)[0])
    assert validate.matlab_hist(np.arange(11.0), 10)[0].tolist() == [2] + [1] * 9
    assert spikes.nanmean is mlab.nanmean and spikes.prctile is mlab.prctile
    assert spikes.iqr is mlab.iqr


# ------------------------------------------------------------------------------- cells
def test_cells():
    c = np.empty((2, 2), dtype=object)
    c[0, 0], c[1, 0], c[0, 1], c[1, 1] = "a", "b", "c", "d"
    assert iscell(c) and iscell([]) and iscell(()) and not iscell(np.zeros(2)) and not iscell("a")
    assert not iscell(None) and not iscell(MatStruct(a=1))
    assert cell_items(c) == ["a", "b", "c", "d"]   # linear (column-major) order
    assert cell_items(None) == [] and cell_items("") == [] and cell_items(np.zeros((0, 0))) == []
    assert cell_items((1, 2)) == [1, 2]
    for bad in ("abc", 5.0, np.zeros(3), MatStruct(a=1)):
        with pytest.raises(TypeError):
            cell_items(bad)
    assert as_cell_items(c) == ["a", "b", "c", "d"] and as_cell_items(None) == []
    arr = np.zeros(3)
    assert as_cell_items("abc") == ["abc"] and as_cell_items((1,)) == [1]
    assert as_cell_items(arr)[0] is arr
    r = cell_row(["x", [1, 2], None])
    assert r.shape == (1, 3) and r.dtype == object and r[0, 1] == [1, 2] and r[0, 2] is None
    assert cell_row([]).shape == (1, 0) and cell_row([], empty=(0, 0)).shape == (0, 0)
    assert cell_row(["only"]).shape == (1, 1)


# ------------------------------------------------------------------------------- MATLAB colormaps
def test_matlab_colormaps():
    np.testing.assert_array_equal(mlab.gray(3), [[0, 0, 0], [0.5, 0.5, 0.5], [1, 1, 1]])
    np.testing.assert_array_equal(mlab.cool(3), [[0, 1, 1], [0.5, 0.5, 1], [1, 0, 1]])
    np.testing.assert_allclose(mlab.jet(4), [[0, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 0]])
    np.testing.assert_allclose(mlab.rgb2hsv(np.array([[1.0, 0.5, 0.0]])), [[30 / 360, 1.0, 1.0]])
    h = np.linspace(0, 1, 13)[:-1]
    np.testing.assert_allclose(mlab.rgb2hsv(mlab.hsv2rgb(h, np.ones(12), np.ones(12)))[:, 0], h)
    for f in (mlab.gray, mlab.hot, mlab.hsv, mlab.jet, mlab.cool, mlab.pink, mlab.bone, mlab.copper,
              mlab.flag):
        assert f().shape == (256, 3) and f(5).shape == (5, 3)
    from mrpytools.core import mlrutil
    assert mlrutil.jet is mlab.jet and mlrutil.color2rgb is cm.color2rgb


def test_brighten_is_matlabs_and_the_one_copy():
    """MATLAB's brighten(map, beta): map.^(1 - min(1-sqrt(eps), beta)) brightens, map.^(1/(1 +
    max(-1+sqrt(eps), beta))) darkens. mrFlatViewer (plot/viewers.py, brighten(gray, -0.5)) and
    selectCropRegion (plot/cropregion.py, colormap(gray); brighten(0.6)) share mlab's -- they
    had a copy each."""
    from mrpytools.plot import cropregion, viewers
    g = mlab.gray(256)
    np.testing.assert_array_equal(mlab.brighten(g, 0.6), g ** 0.4)          # 1 - 0.6 == 0.4
    np.testing.assert_allclose(mlab.brighten(g, -0.5), g ** 2)
    np.testing.assert_array_equal(mlab.brighten(g, 0), g)
    seps = np.sqrt(np.finfo(float).eps)
    np.testing.assert_array_equal(mlab.brighten(g, 1.0), g ** seps)        # beta clipped below 1
    np.testing.assert_array_equal(mlab.brighten(g, -1.0), g ** (1 / seps))
    assert mlab.brighten([[0.25, 0.5, 1.0]], 0.5).shape == (1, 3)
    assert viewers.brighten is mlab.brighten
    cropregion._BRIGHT = None
    np.testing.assert_array_equal(cropregion._brightened_gray(), g ** 0.4)


# ------------------------------------------------------------------------- colormap call paths
TWO_ARG = [n for n in cm.EDIT_OVERLAY_TWO_ARG if n != "cmapHSV"]   # get (numGrays, numColors)
NO_DEFAULT = ("rygbCmap", "bicolorCmap")                              # numColors has no default


@pytest.mark.parametrize("name", sorted(cm.COLORMAP_FUNCTIONS))
def test_both_colormap_call_paths_give_the_same_maps(name):
    """Edit Overlay (make_colormap: numGrays/numColors from the dialog) and viewSet 'overlayCmap'
    (eval_colormap: one argument, numGrays for a two-argument map) call the same function."""
    f = cm.COLORMAP_FUNCTIONS[name]
    for ng, nc in [(0, 256), (128, 96)]:
        edit = cm.make_colormap(name, nc, ng)
        if name in TWO_ARG:
            np.testing.assert_array_equal(edit, f(ng, nc))
            assert edit.shape == (ng + nc, 3)
            if nc == 96 and name not in NO_DEFAULT:          # f(ng) uses the default 96 colours
                np.testing.assert_array_equal(edit, cm.eval_colormap(name, ng))
        else:
            np.testing.assert_array_equal(edit, f(nc))
            np.testing.assert_array_equal(edit, cm.eval_colormap(name, nc))
    if name in NO_DEFAULT:
        with pytest.raises(NotImplementedError):
            cm.eval_colormap(name, 256)
    else:
        one = cm.eval_colormap(name, 256)
        np.testing.assert_array_equal(one, f(256))
        assert one.dtype == np.float64 and one.shape[1] == 3
        if name in TWO_ARG:
            assert one.shape == (256 + 96, 3)
            np.testing.assert_array_equal(one, cm.make_colormap(name, 96, 256))
    assert vsa.eval_colormap is cm.eval_colormap and vsa.COLORMAP_FUNCTIONS is cm.COLORMAP_FUNCTIONS


def test_matlab_defaults_of_two_argument_colormaps():
    for name in ("coolCmap", "hsvDoubleCmap", "overlapCmap", "redGreenCmap", "cmapExtendedHSV"):
        assert cm.COLORMAP_FUNCTIONS[name]().shape == (128 + 96, 3), name
    with pytest.raises(TypeError):
        cm.rygb_cmap(128)
    with pytest.raises(ValueError):
        cm.extended_hsv_cmap(0, 96, 2.5)


def test_overlap_cmap_truncates_where_matlab_errors():
    """numColors not divisible by 3: MATLAB's subscripts are not integers (it errors); the
    bounds are truncated (docs/differences.md)."""
    c = cm.overlap_cmap(0, 256)
    red, green, blue = (np.flatnonzero(c[:, k] == 0.7) + 1 for k in range(3))   # 1-based rows
    assert red.tolist() == list(range(1, 86))
    assert green.tolist() == list(range(86, 171))
    assert blue.tolist() == list(range(170, 257))
    c = cm.overlap_cmap(0, 96)                     # divisible: MATLAB's own rows
    red, green, blue = (np.flatnonzero(c[:, k] == 0.7) + 1 for k in range(3))
    assert (red.tolist(), green.tolist(), blue.tolist()) == \
        (list(range(1, 33)), list(range(33, 65)), list(range(64, 97)))


def test_value_ramp_colormaps_end_on_their_colour():
    for name in ("red", "blue", "green", "magenta", "orange", "purple"):
        c = cm.eval_colormap(name, 256)
        rgb = np.array(cm.color2rgb(name))
        np.testing.assert_allclose(c[-1], rgb / rgb.max(), atol=1e-12)    # its hue at value 1
        assert c.shape == (256, 3)
    np.testing.assert_allclose(cm.eval_colormap("crimson", 4)[-1], [1, 0, 0.3])


def test_make_colormap_unknown_and_registered():
    assert cm.make_colormap("default") is None and cm.make_colormap("nope", 8) is None
    with pytest.raises(NotImplementedError):
        cm.eval_colormap("nope")
    try:
        cm.register_colormap("myCmap", lambda n: np.ones((n, 3)))
        assert cm.make_colormap("myCmap", 5, 3).shape == (5, 3)      # one argument: numColors
        assert cm.eval_colormap("myCmap", 7).shape == (7, 3)
    finally:
        del cm.COLORMAP_FUNCTIONS["myCmap"]


def test_default_color_order_is_r2025as_gem_palette():
    """MATLAB's default colour order since R2025a (the light theme's 'gem', what the user's
    R2025b draws with: his editstimfile and glmv2plots references hold the first two colours on
    lines drawn without a colour); the old R2014b-R2024b order is kept beside it."""
    assert mlab.COLOR_ORDER[0] == (0.0660, 0.4430, 0.7450)
    assert mlab.COLOR_ORDER[1] == (0.8660, 0.3290, 0.0)
    assert len(mlab.COLOR_ORDER) == len(mlab.COLOR_ORDER_R2014B) == 7
    assert mlab.COLOR_ORDER_R2014B[0] == (0.0, 0.4470, 0.7410)
    assert mlab.series_color(1) == mlab.COLOR_ORDER[0]
    assert mlab.series_color(7) == mlab.COLOR_ORDER[6]
    assert mlab.series_color(8) == mlab.COLOR_ORDER[0]                # mod(k-1, 7)+1
    assert mlab.series_color(2, mlab.COLOR_ORDER_R2014B) == (0.85, 0.325, 0.098)
    assert all(isinstance(c, float) for c in mlab.series_color(3))


def test_no_module_keeps_its_own_copy_of_matlabs_default_colours():
    """MATLAB's default colours live in mlab only: no other module of the package spells out a
    colour of either default colour order as a literal triple (copies drift: four modules kept
    R2014b's colours after the user's MATLAB had moved to R2025a's)."""
    rows = np.array([r for r in mlab.COLOR_ORDER + mlab.COLOR_ORDER_R2014B if any(r)])
    root = os.path.dirname(mlab.__file__)
    hits = []
    for dirpath, _, files in os.walk(root):
        for f in files:
            path = os.path.join(dirpath, f)
            if not f.endswith(".py") or os.path.samefile(path, mlab.__file__):
                continue
            tree = ast.parse(open(path, encoding="utf-8").read())
            for node in ast.walk(tree):
                if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 3 and all(
                        isinstance(e, ast.Constant) and isinstance(e.value, (int, float))
                        and not isinstance(e.value, bool) for e in node.elts):
                    c = np.array([e.value for e in node.elts], dtype=float)
                    if np.any(np.all(np.abs(rows - c) < 5e-4, axis=1)):
                        hits.append(f"{os.path.relpath(path, root)}:{node.lineno} {tuple(c)}")
    assert not hits, hits
