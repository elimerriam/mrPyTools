"""'cubic' (cubic convolution) and 'spline' (not-a-knot) interpolation: render/interpn.py, interp3 /
interp2 (render/imgproc.py), warpAffine3 and warpAffineInterp3 (analysis/registration.py),
getNewSpaceOverlay (render/basespace.py).

No MATLAB here: the checks are definitions transcribed literally and independently of the code
(Keys' piecewise kernel with its boundary samples; the not-a-knot spline as the linear system of
its polynomial pieces, also on unevenly spaced sites), exact reproduction of polynomials (cubic
convolution: quadratics, with the edge rule; spline: cubics, extrapolation included), scipy where it
is mathematically the same (RegularGridInterpolant's 'cubic' is a tensor not-a-knot spline, i.e.
MATLAB's 'spline', not MATLAB's 'cubic'), and the properties the port promises: MATLAB R2025b's
rules as measured by validation/interp_check.m (NaN and Inf query points, 'cubic' as 'linear' with
two samples; the slices a spline drops for a NaN and the 'cubic' NaN rule, both behind
``matlab=True`` -- the port's default for a spline of data with NaN, 'linear', is
tests/test_interp_spline_nan.py), lazy reading of a time series. MATLAB's own numbers are compared
in tests/test_interp_reference.py."""

import numpy as np
import pytest

from mrpytools.analysis.registration import (add_border3, interpn_linear, interpn_nearest, warp_affine3,
                                             warp_affine_interp3)
from mrpytools.render import basespace as B
from mrpytools.render.imgproc import interp2, interp3, interp3_prepare
from mrpytools.render.interpn import (Gridded, LazyLast, cubic_weights, hermite_weights, interpn,
                                      spline_slope_matrix)


# ----------------------------------------------------------------------------------------------
# independent definitions
# ----------------------------------------------------------------------------------------------
def keys_kernel(s):
    """Keys' cubic convolution kernel, a = -1/2, as the paper's piecewise formula."""
    s = abs(s)
    if s <= 1:
        return 1.5 * s ** 3 - 2.5 * s ** 2 + 1
    if s < 2:
        return -0.5 * s ** 3 + 2.5 * s ** 2 - 4 * s + 2
    return 0.0


def keys_1d(f, q):
    """Cubic convolution of samples f(1..n), n >= 3, at q in [1, n]: samples 0 and n+1 are the
    parabola's (3 f1 - 3 f2 + f3), the interpolant is sum f_j u(q - j) -- a literal transcription
    (with two samples MATLAB's 'cubic' is 'linear': test_cubic_with_two_samples_is_linear)."""
    f = [float(v) for v in f]
    n = len(f)
    assert n >= 3
    ext = [3 * f[0] - 3 * f[1] + f[2]] + f + [3 * f[-1] - 3 * f[-2] + f[-3]]
    return sum(ext[j] * keys_kernel(q - j) for j in range(n + 2))


def keys_nd(V, q):
    arr = np.asarray(V, dtype=float)
    for d in range(arr.ndim):
        arr = np.apply_along_axis(lambda line, qq=q[d]: keys_1d(line, qq), 0, arr)
    return float(arr)


def notaknot_pieces(f, x=None):
    """The not-a-knot cubic spline through f at the sites x (default 1..n), n >= 4, as n-1
    polynomials c0 + c1 s + c2 s^2 + c3 s^3 (s = position - x_i on [x_i, x_i+1]): the linear system
    of its definition -- interpolation, C1, C2 at the inner nodes, third derivative continuous at
    nodes 2 and n-1."""
    n = len(f)
    x = np.arange(1.0, n + 1) if x is None else np.asarray(x, dtype=float)
    h = np.diff(x)
    m = n - 1
    M = np.zeros((4 * m, 4 * m))
    r = np.zeros(4 * m)
    row = 0
    for i in range(m):                                  # p_i(0) = f_i, p_i(h_i) = f_{i+1}
        M[row, 4 * i] = 1
        r[row] = f[i]
        row += 1
        M[row, 4 * i:4 * i + 4] = [1, h[i], h[i] ** 2, h[i] ** 3]
        r[row] = f[i + 1]
        row += 1
    for i in range(m - 1):                              # C1, C2 at node i+1
        M[row, 4 * i:4 * i + 4] = [0, 1, 2 * h[i], 3 * h[i] ** 2]
        M[row, 4 * (i + 1) + 1] = -1
        row += 1
        M[row, 4 * i:4 * i + 4] = [0, 0, 2, 6 * h[i]]
        M[row, 4 * (i + 1) + 2] = -2
        row += 1
    for i in (0, m - 2):                                # p'''_i = p'''_{i+1} at nodes 2 and n-1
        M[row, 4 * i + 3] = 6
        M[row, 4 * (i + 1) + 3] = -6
        row += 1
    c = np.linalg.solve(M, r)
    return c.reshape(m, 4)


def spline_1d(f, q, x=None):
    """The spline through f at the sites x (default 1..n) at q: the line (two sites), the parabola
    (three), the not-a-knot spline; outside the sites the end pieces."""
    f = np.asarray(f, dtype=float)
    n = len(f)
    x = np.arange(1.0, n + 1) if x is None else np.asarray(x, dtype=float)
    if n == 2:
        return f[0] + (f[1] - f[0]) * (q - x[0]) / (x[1] - x[0])
    if n == 3:                                          # the parabola through the three points
        c = np.polyfit(x, f, 2)
        return np.polyval(c, q)
    c = notaknot_pieces(f, x)
    i = min(max(int(np.searchsorted(x, q, side="right")) - 1, 0), n - 2)
    s = q - x[i]
    return float(np.polyval(c[i][::-1], s))


def spline_nd(V, q):
    arr = np.asarray(V, dtype=float)
    for d in range(arr.ndim):
        arr = np.apply_along_axis(lambda line, qq=q[d]: spline_1d(line, qq), 0, arr)
    return float(arr)


def _grid(shape):
    return np.meshgrid(*[np.arange(1.0, n + 1) for n in shape], indexing="ij")


def _queries(rng, shape, m, margin=0.0):
    return [rng.uniform(1 - margin, n + margin, m) for n in shape]


# ----------------------------------------------------------------------------------------------
# the 1-D pieces
# ----------------------------------------------------------------------------------------------
def test_weights_at_nodes_and_partition_of_unity():
    for t in (0.0, 1.0):
        assert cubic_weights([t])[:, 0].tolist() == ([0, 1, 0, 0] if t == 0 else [0, 0, 1, 0])
        assert hermite_weights([t])[:, 0].tolist() == ([1, 0, 0, 0] if t == 0 else [0, 0, 1, 0])
    t = np.linspace(0, 1, 11)
    np.testing.assert_allclose(cubic_weights(t).sum(axis=0), 1, atol=1e-15)
    np.testing.assert_allclose(hermite_weights(t)[0] + hermite_weights(t)[2], 1, atol=1e-15)
    # the weights are Keys' kernel at the four distances
    for tt in (0.13, 0.5, 0.91):
        w = cubic_weights([tt])[:, 0]
        np.testing.assert_allclose(w, [keys_kernel(tt + 1), keys_kernel(tt), keys_kernel(tt - 1),
                                       keys_kernel(tt - 2)], atol=1e-15)


@pytest.mark.parametrize("n", [4, 5, 8, 17])
def test_slope_matrix_is_the_not_a_knot_spline(n):
    rng = np.random.default_rng(n)
    f = rng.normal(size=n)
    s = spline_slope_matrix(n) @ f
    c = notaknot_pieces(f)
    np.testing.assert_allclose(s[:-1], c[:, 1], atol=1e-11)         # slope at the left end of each piece
    np.testing.assert_allclose(s[-1], c[-1, 1] + 2 * c[-1, 2] + 3 * c[-1, 3], atol=1e-11)


def test_slope_matrix_small_sizes():
    np.testing.assert_allclose(spline_slope_matrix(2) @ [1.0, 4.0], [3, 3])
    f = np.array([1.0, 5.0, 2.0])                                   # parabola through them
    c = np.polyfit([1, 2, 3], f, 2)
    np.testing.assert_allclose(spline_slope_matrix(3) @ f, np.polyval(np.polyder(c), [1, 2, 3]), atol=1e-13)
    with pytest.raises(ValueError):
        spline_slope_matrix(1)


# ----------------------------------------------------------------------------------------------
# cubic convolution
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(6, 7), (6, 7, 5), (5, 4, 6, 4)])
def test_cubic_matches_the_literal_transcription(shape):
    rng = np.random.default_rng(len(shape))
    V = rng.normal(size=shape) * 10
    q = _queries(rng, shape, 12)
    q = [np.concatenate([c, [1.0, float(n)]]) for c, n in zip(q, shape)]      # and a corner
    got = interpn(V, q, "cubic")
    want = [keys_nd(V, [c[k] for c in q]) for k in range(len(q[0]))]
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_cubic_reproduces_quadratics_to_the_edge_and_hits_the_nodes():
    shape = (6, 7, 5)
    y, x, z = _grid(shape)
    f = lambda y, x, z: 1 + 0.3 * y - 0.2 * x + 0.05 * z + 0.1 * y ** 2 - 0.3 * x ** 2 + 0.2 * z * x   # noqa: E731
    V = f(y, x, z)
    q = _queries(np.random.default_rng(3), shape, 300)
    np.testing.assert_allclose(interpn(V, q, "cubic"), f(*q), atol=1e-12)
    np.testing.assert_array_equal(interpn(V, [y.ravel(), x.ravel(), z.ravel()], "cubic"), V.ravel())
    # not cubics: cubic convolution is only third order accurate
    W = (x ** 3).astype(float)
    assert np.abs(interpn(W, q, "cubic") - q[1] ** 3).max() > 1e-3


def test_cubic_outside_is_nan_unless_extrap():
    V = np.arange(1.0, 25).reshape(4, 3, 2) ** 1.5
    q = [np.array([0.99, 2.0, 2.0, 4.0001]), np.array([2.0, 3.01, 2.0, 2.0]), np.array([1.0, 1.0, 1.5, 1.0])]
    out = interpn(V, q, "cubic")
    assert np.isnan(out[[0, 1, 3]]).all() and np.isfinite(out[2])
    out = interpn(V, q, "cubic", -77.0)
    assert out[0] == out[1] == out[3] == -77.0 and out[2] != -77.0


# ----------------------------------------------------------------------------------------------
# spline
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(8,), (6, 7), (6, 5, 7)])
def test_spline_matches_the_system_of_its_definition(shape):
    rng = np.random.default_rng(10 + len(shape))
    V = rng.normal(size=shape) * 10
    q = _queries(rng, shape, 10, margin=1.5)                        # some outside: extrapolated
    got = interpn(V, q, "spline")
    want = [spline_nd(V, [c[k] for c in q]) for k in range(len(q[0]))]
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10)


def test_spline_reproduces_cubics_also_outside():
    shape = (6, 7, 5)
    y, x, z = _grid(shape)
    f = lambda y, x, z: 1 + 0.3 * y - 0.2 * x ** 3 + 0.05 * z ** 3 + 0.1 * y * x * z + 0.4 * y ** 2   # noqa: E731
    q = _queries(np.random.default_rng(4), shape, 300, margin=2.0)
    np.testing.assert_allclose(interpn(f(y, x, z), q, "spline"), f(*q), rtol=1e-11, atol=1e-10)
    # with extrap given the outside gets it
    out = interpn(f(y, x, z), q, "spline", -5.0)
    outside = np.zeros(300, bool)
    for c, n in zip(q, shape):
        outside |= (c < 1) | (c > n)
    assert outside.any() and (out[outside] == -5.0).all()
    np.testing.assert_allclose(out[~outside], f(*[c[~outside] for c in q]), rtol=1e-11, atol=1e-10)


def test_spline_against_scipy():
    scipy_interp = pytest.importorskip("scipy.interpolate")
    rng = np.random.default_rng(5)
    shape = (6, 7, 5)
    V = rng.normal(size=shape)
    # RegularGridInterpolant's 'cubic' is the tensor-product not-a-knot spline: MATLAB's 'spline'
    # (not MATLAB's 'cubic', which is cubic convolution). SciPy 1.13 moved that exact solution to
    # 'cubic_legacy': its new 'cubic' solves for the spline iteratively, to about 1e-5 (his Mac's
    # run of 2026-12-06: every value off by ~1e-5, the port equal to MATLAB's to 1e-12 --
    # interp_check)
    grid = [np.arange(1.0, n + 1) for n in shape]
    rgi = None
    for method in ("cubic_legacy", "cubic"):
        try:
            rgi = scipy_interp.RegularGridInterpolator(grid, V, method=method)
            break
        except ValueError:
            continue
    if rgi is None:
        pytest.skip("this scipy's RegularGridInterpolator has no 'cubic'")
    q = _queries(rng, shape, 200)
    np.testing.assert_allclose(interpn(V, q, "spline"), rgi(np.stack(q, axis=-1)), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("method", ["cubic", "spline"])
def test_small_sizes(method):
    # three samples (in every dimension): the parabola (cubic convolution gets its edge samples
    # from it)
    p = lambda v: 3 - 2 * v + 0.5 * v ** 2           # noqa: E731
    g = p(np.array([1.0, 2.0, 3.0]))
    q = np.array([1.0, 1.7, 2.5, 3.0])
    np.testing.assert_allclose(interpn(np.stack([g, g, g], 1), [q, np.full(4, 2.3)], method), p(q),
                               atol=1e-13)
    # two samples: the line (MATLAB's 'cubic' is 'linear' then, everywhere)
    f = np.array([2.0, 7.0])
    q = np.array([1.0, 1.4, 2.0])
    np.testing.assert_allclose(interpn(np.stack([f, f], 1), [q, np.ones(3)], method), 2 + 5 * (q - 1), atol=1e-13)
    with pytest.raises(ValueError, match="at least two"):
        interpn(np.ones((5, 1, 4)), [np.array([2.0])] * 3, method)
    with pytest.raises(ValueError):
        Gridded(np.ones((4, 1)), method)


def test_cubic_with_two_samples_is_linear():
    """MATLAB R2025b (interp_check.m: (2, 4, 4) and (7, 6, 2) volumes equal trilinear interpolation
    to 1e-14): 'cubic' with fewer than three samples in any dimension is 'linear' in every
    dimension -- with linear's NaN rule (a weight of 0 skips a NaN), whatever ``matlab`` says."""
    rng = np.random.default_rng(31)
    for shape in [(2, 5, 4), (6, 7, 2), (4, 2, 5)]:
        V = rng.normal(size=shape)
        q = _queries(rng, shape, 60, margin=0.2)
        lin = interp3(V, q[1], q[0], q[2], "linear")
        np.testing.assert_array_equal(interp3(V, q[1], q[0], q[2], "cubic"), lin)
        np.testing.assert_allclose(interpn(V, q, "cubic"), interpn_linear(V, q), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(interpn(LazyLast.of(V), q, "cubic"), interpn_linear(V, q),
                                   rtol=1e-14, atol=1e-14)
    V = rng.normal(size=(2, 5, 4))
    V[0, 2, 1] = np.nan                                              # (y, x, z) 0-based
    node = ([4.0], [1.0], [2.0])                                     # x, y, z: beside the NaN
    for matlab in (False, True):
        assert np.isfinite(interp3(V, *node, "cubic", matlab=matlab)[0])
    assert np.isnan(interp3(V, [3.0], [1.0], [2.0], "cubic")[0])     # the NaN's node
    # three samples: cubic convolution, not linear
    W = rng.normal(size=(3, 5, 4))
    q = _queries(rng, W.shape, 20)
    assert np.abs(interp3(W, q[1], q[0], q[2], "cubic") - interp3(W, q[1], q[0], q[2], "linear")).max() > 1e-3


def test_nan_and_inf_query_points():
    """MATLAB R2025b's rule (interp_check.m A-C, every method in 2-, 3- and 4-D): a NaN
    coordinate gives NaN, with an extrap given too -- unless another coordinate is outside, which
    gives the extrap; outside (+-Inf included) the extrap, or without one NaN, but a spline
    extrapolates -- at +-Inf in nested Horner form: +-Inf for the outermost dimension (interpn's
    first, interp3's x), NaN for an inner one; and NaN along a dimension of fewer than four
    samples, whose cubic coefficient is an exact 0 (0 * Inf: interp_check.m part F4, the user's
    run of 2026-12-01)."""
    V = np.arange(12.0).reshape(3, 4) ** 2
    q = [np.array([0.5, np.nan, 2.0, np.inf, np.nan]), np.array([2.0, 2.0, np.nan, 2.0, 0.5])]
    out = interpn(V, q, "spline")
    assert np.isfinite(out[0]) and np.isnan(out[[1, 2, 4]]).all()
    assert np.isnan(out[3])                         # column 2: 1, 25, 81 -- a parabola: 0 * Inf
    out = interpn(V, q, "spline", -9.0)
    assert out[0] == -9.0 and np.isnan(out[1]) and np.isnan(out[2]) and out[3] == -9.0 and out[4] == -9.0
    assert np.isnan(interpn(V, [np.array([2.0]), np.array([np.inf])], "spline")[0])     # inner: NaN
    W = np.random.default_rng(32).normal(size=(5, 6, 4))
    x = np.array([np.nan, 2.0, 2.0, np.nan, np.nan, np.inf, 2.5])
    y = np.array([3.0, np.nan, 3.0, np.nan, 3.0, 3.0, 3.5])
    z = np.array([2.0, 2.0, np.nan, 2.0, 9.0, 2.0, 2.5])
    for m in ("nearest", "linear", "cubic", "spline"):
        out = interp3(W, x, y, z, m, -77.0)
        assert np.isnan(out[:4]).all() and out[4] == -77.0 and out[5] == -77.0 and np.isfinite(out[6])
        out = interp2(W[:, :, 0], x, y, m, -77.0)
        assert np.isnan(out[[0, 1, 3, 4]]).all() and out[5] == -77.0 and np.isfinite(out[[2, 6]]).all()
    for f in (interpn_linear, interpn_nearest):
        out = f(W, [y, x, z], -77.0)
        assert np.isnan(out[:4]).all() and out[4] == -77.0 and out[5] == -77.0 and np.isfinite(out[6])
        np.testing.assert_array_equal(f(LazyLast.of(W), [y, x, z], -77.0), out)
    # a spline without extrap at Inf: interp3 evaluates x outermost
    assert np.isinf(interp3(W, [-np.inf], [3.0], [2.0], "spline")[0])
    assert np.isnan(interp3(W, [2.0], [-np.inf], [2.0], "spline")[0])
    assert np.isinf(interpn(W, [np.array([-np.inf]), np.array([2.0]), np.array([2.0])], "spline")[0])


def test_cubic_nan_rule_default_and_matlab():
    """'cubic' with a NaN sample (interp_check.m part B): MATLAB multiplies every stencil sample, a
    NaN of weight 0 too -- a node within two before / one after the NaN on its lines is NaN
    (``matlab=True``); by default a weight of exactly 0 is skipped, so such a node keeps its value
    (and a value that the NaN sample cannot change). A NaN of nonzero weight: NaN in both."""
    V = np.random.default_rng(6).normal(size=(7, 8, 6))
    V[3, 4, 2] = np.nan                                              # (y, x, z) 0-based
    nodes = [(4.0, 5.0, 4.0), (4.0, 6.0, 3.0), (5.0, 5.0, 3.0), (3.0, 5.0, 3.0), (2.0, 5.0, 3.0),
             (4.0, 5.0, 1.0)]                                        # (y, x, z): on the NaN's lines
    for y, x, z in nodes:
        q = [np.array([y]), np.array([x]), np.array([z])]
        assert np.isfinite(interpn(V, q, "cubic")[0])
        assert np.isnan(interpn(V, q, "cubic", matlab=True)[0])
        assert np.isnan(interp3(V, q[1], q[0], q[2], "cubic", matlab=True)[0])
        Vz = np.where(np.isnan(V), 1e6, V)
        assert interpn(V, q, "cubic")[0] == interpn(Vz, q, "cubic")[0]
    far = [np.array([4.0]), np.array([5.0]), np.array([6.0])]        # three nodes after: outside the stencil
    assert np.isfinite(interpn(V, far, "cubic", matlab=True)[0])
    for q in ([np.array([4.0]), np.array([5.0]), np.array([3.0])],     # the NaN's node
              [np.array([4.5]), np.array([5.5]), np.array([3.5])]):    # a cell with the NaN at weight > 0
        assert np.isnan(interpn(V, q, "cubic")[0]) and np.isnan(interpn(V, q, "cubic", matlab=True)[0])
    assert np.isfinite(interpn(V, [np.array([1.5]), np.array([1.5]), np.array([1.5])], "cubic", matlab=True)[0])
    # the module switch
    from mrpytools.render import interpn as IN
    old = IN.MATLAB_CUBIC_NAN
    try:
        IN.MATLAB_CUBIC_NAN = True
        assert np.isnan(interpn(V, [np.array([4.0]), np.array([5.0]), np.array([4.0])], "cubic")[0])
    finally:
        IN.MATLAB_CUBIC_NAN = old
    # the lazy last dimension follows the same rules
    q = [np.array([4.0]), np.array([5.0]), np.array([4.0])]
    assert np.isfinite(interpn(LazyLast.of(V), q, "cubic")[0])
    assert np.isnan(interpn(LazyLast.of(V), q, "cubic", matlab=True)[0])


def _spline_dropping(V, q, axis):
    """MATLAB's spline of an array with NaN, independently of the code: every slice across
    ``axis`` that holds a NaN is dropped and the spline along ``axis`` goes through the others
    (spline.m's chckxy on a vector-valued spline); the other dimensions as usual. One query
    point ``q`` (a sequence, one coordinate per dimension)."""
    V = np.moveaxis(np.asarray(V, dtype=float), axis, -1)
    qq = list(q)
    qa = qq.pop(axis)
    keep = ~np.isnan(V).reshape(-1, V.shape[-1]).any(axis=0)
    sites = np.flatnonzero(keep) + 1.0
    line = np.apply_along_axis(lambda f: spline_1d(f[keep], qa, sites), -1, V)
    return spline_nd(line, qq) if line.ndim else float(line)


def test_spline_drops_the_slices_with_a_nan():
    """MATLAB R2025b's rule, ``matlab=True`` (interp_check.m part B: a 7x8x6 volume with one NaN
    equals this to 4e-15; the port's default is 'linear' there: tests/test_interp_spline_nan.py):
    a 'spline' leaves out every slice across the last griddedInterpolant dimension -- interp3's
    and interpn's dimension 3, interp2's rows (to be confirmed: part F) -- that holds a NaN; the
    result is finite, the NaN's own node included; nodes in the dropped slice are no longer the
    data, nodes of the other slices are."""
    rng = np.random.default_rng(33)
    V = rng.normal(size=(6, 7, 6)) * 5
    V[2, 3, 1] = np.nan
    V[4, 1, 4] = np.nan                                               # slices z = 2 and z = 5 dropped
    pts = [(3.0, 4.0, 2.0), (3.0, 4.0, 3.0), (5.0, 2.0, 5.0), (2.5, 3.5, 1.5), (5.5, 6.5, 5.5),
           (1.0, 1.0, 1.0), (6.0, 7.0, 6.0), (3.3, 2.2, 4.4)]
    q = [np.array([p[d] for p in pts]) for d in range(3)]
    got = interpn(V, q, "spline", matlab=True)
    want = [_spline_dropping(V, p, 2) for p in pts]
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(interp3(V, q[1], q[0], q[2], "spline", matlab=True), want, rtol=1e-11,
                               atol=1e-11)
    np.testing.assert_allclose(interp3(V, q[1], q[0], q[2], "spline", -5.0, matlab=True), want,
                               rtol=1e-11, atol=1e-11)
    assert np.isfinite(got).all()
    y, x, z = _grid(V.shape)
    at_nodes = interpn(V, [y.ravel(), x.ravel(), z.ravel()], "spline", matlab=True).reshape(V.shape)
    clean = [0, 2, 3, 5]
    np.testing.assert_allclose(at_nodes[:, :, clean], V[:, :, clean], atol=1e-11)
    assert np.abs(at_nodes[:, :, 1] - np.nan_to_num(V[:, :, 1])).max() > 1e-3
    # a prepared interpolant (interp3_prepare: getNewSpaceOverlay) and complex data do the same
    np.testing.assert_allclose(interp3(interp3_prepare(V, "spline", matlab=True), q[1], q[0], q[2],
                                       "spline"), want, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(interpn(V + 1j * V, q, "spline", matlab=True).imag, want, rtol=1e-11,
                               atol=1e-11)
    # interp2: griddedInterpolant sees the columns first, so the rows with a NaN are dropped
    A = rng.normal(size=(6, 7))
    A[2, 3] = np.nan
    pts2 = [(3.0, 2.0), (3.0, 4.0), (2.0, 4.0), (2.5, 3.5), (5.5, 6.5)]  # (y, x)
    got2 = interp2(A, [p[1] for p in pts2], [p[0] for p in pts2], "spline", matlab=True)
    np.testing.assert_allclose(got2, [_spline_dropping(A, p, 0) for p in pts2], rtol=1e-11, atol=1e-11)
    assert got2[2] == pytest.approx(A[1, 3], abs=1e-12)                # another row: its data
    np.testing.assert_allclose(interpn(A, [np.array([p[0] for p in pts2]), np.array([p[1] for p in pts2])],
                                       "spline", matlab=True), [_spline_dropping(A, p, 1) for p in pts2],
                               rtol=1e-11, atol=1e-11)                 # interpn: the last dimension
    # too few slices left: MATLAB's error
    W = rng.normal(size=(4, 5, 3))
    W[0, 0, :2] = np.nan
    with pytest.raises(ValueError, match="Insufficient finite values"):
        interpn(W, [np.array([2.0])] * 3, "spline", matlab=True)
    W[0, 0, :] = rng.normal(size=3)
    W[0, 0, 1] = np.nan                                               # two left: the line in z
    np.testing.assert_allclose(interpn(W, [np.array([2.0]), np.array([3.0]), np.array([2.0])], "spline",
                                       matlab=True),
                               [_spline_dropping(W, (2.0, 3.0, 2.0), 2)], atol=1e-12)


def test_spline_lazy_last_drops_frames_with_a_nan():
    """MATLAB's rule (``matlab=True``) for a time series read frame by frame: a frame that holds a
    NaN anywhere is left out of the time spline, as the dense array's last dimension. Every frame
    is checked once (the rule for a series, 2026-12-02): a NaN in a frame the queries do not reach
    is found by that check and dropped as MATLAB drops it (more than 30 frames away, its effect on
    the values is below double precision; until 2026-12-02 such a frame was not read at all)."""
    rng = np.random.default_rng(34)
    V = rng.normal(size=(4, 5, 3, 9))
    V[1, 2, 0, 4] = np.nan
    q = _queries(rng, V.shape, 80)
    dense = interpn(V, q, "spline", np.nan, matlab=True)
    assert np.isfinite(dense).all()
    np.testing.assert_allclose(interpn(LazyLast.of(V), q, "spline", np.nan, matlab=True), dense,
                               rtol=1e-13, atol=1e-13)
    pts = [tuple(c[k] for c in q) for k in range(5)]
    np.testing.assert_allclose(dense[:5], [_spline_dropping(V, p, 3) for p in pts], rtol=1e-11, atol=1e-11)
    W = rng.normal(size=(3, 4, 3, 80))
    W[1, 1, 1, 75] = np.nan
    qw = [rng.uniform(1, n, 30) for n in W.shape[:3]] + [rng.uniform(3, 8, 30)]
    cnt = _Counting(W)
    lazy = interpn(LazyLast.of(cnt), qw, "spline", np.nan, matlab=True)
    assert cnt.reads.count(75) == 1
    np.testing.assert_allclose(lazy, interpn(W, qw, "spline", np.nan, matlab=True), rtol=1e-13, atol=1e-13)
    W[0, 0, 0, :] = np.nan                                            # every frame: MATLAB's error
    with pytest.raises(ValueError, match="Insufficient finite values"):
        interpn(LazyLast.of(W), qw, "spline", np.nan, matlab=True)
    # warpAffineInterp3 (spline) on a series with a NaN frame equals the dense interpolation
    ts = rng.normal(size=(5, 6, 4, 7)) + 50
    ts[2, 2, 1, 3] = np.nan
    st = np.array([0.1, -0.2, 0.3, 0.0])
    out = warp_affine_interp3(ts, 4, A_ROT, st, np.nan, "spline", matlab=True)
    x, y, z = np.meshgrid(np.arange(1.0, 7), np.arange(1.0, 6), np.arange(1.0, 5))
    w = A_ROT[:3] @ np.vstack([x.ravel(order="F"), y.ravel(order="F"), z.ravel(order="F"), np.ones(x.size)])
    tq = (4 - st[None, None, :] * np.ones((5, 6, 4))).ravel(order="F")
    want = interpn(ts, [w[1], w[0], w[2], tq], "spline", np.nan, matlab=True).reshape((5, 6, 4), order="F")
    np.testing.assert_allclose(out, want, rtol=1e-12, atol=1e-12)


# ----------------------------------------------------------------------------------------------
# interp3 / interp2 / prepared interpolants
# ----------------------------------------------------------------------------------------------
def test_interp3_axis_order_and_defaults():
    shape = (6, 7, 5)                                                # (y, x, z)
    y, x, z = _grid(shape)
    f = lambda y, x, z: 2 + y + 0.5 * x - 3 * z                      # noqa: E731
    V = f(y, x, z)
    rng = np.random.default_rng(7)
    qy, qx, qz = _queries(rng, shape, 40)
    for m in ("cubic", "spline"):
        np.testing.assert_allclose(interp3(V, qx, qy, qz, m), f(qy, qx, qz), atol=1e-12)
        np.testing.assert_allclose(interp3(V, qx.reshape(5, 8), qy.reshape(5, 8), qz.reshape(5, 8), m),
                                   f(qy, qx, qz).reshape(5, 8), atol=1e-12)
    assert np.isnan(interp3(V, [0.5], [2.0], [2.0], "cubic")[0])
    assert np.isnan(interp3(V, [0.5], [2.0], [2.0], "linear")[0])
    assert interp3(V, [0.5], [2.0], [2.0], "spline")[0] == pytest.approx(f(2.0, 0.5, 2.0), abs=1e-12)
    assert np.isnan(interp3(V, [0.5], [2.0], [2.0], "spline", np.nan)[0])
    assert interp3(V, [0.5], [2.0], [2.0], "cubic", -4)[0] == -4
    with pytest.raises(NotImplementedError):
        interp3(V, [2.0], [2.0], [2.0], "pchip")
    with pytest.raises(NotImplementedError):
        interp3(V, [2.0], [2.0], [2.0], "makima")
    with pytest.raises(ValueError):
        interp3(V, [2.0], [2.0], [2.0], "bogus")


def test_prepared_interpolant_is_the_same():
    rng = np.random.default_rng(8)
    V = rng.normal(size=(5, 6, 7))
    q = _queries(rng, V.shape, 50)
    for m in ("cubic", "spline"):
        g = interp3_prepare(V, m)
        assert isinstance(g, Gridded)
        np.testing.assert_array_equal(interp3(g, q[1], q[0], q[2], m, np.nan), interp3(V, q[1], q[0], q[2], m, np.nan))
    assert interp3_prepare(V, "linear") is V and interp3_prepare(V, "nearest") is V
    # complex data
    Vc = V + 1j * rng.normal(size=V.shape)
    for m in ("cubic", "spline"):
        out = interp3(Vc, q[1], q[0], q[2], m, np.nan)
        np.testing.assert_allclose(out.real, interp3(V, q[1], q[0], q[2], m, np.nan), atol=1e-13)
        assert np.iscomplexobj(out)


def test_interp2():
    shape = (6, 7)
    y, x = _grid(shape)
    f = lambda y, x: 1 + 0.2 * y - x + 0.1 * y * x + 0.3 * x ** 2        # noqa: E731
    rng = np.random.default_rng(9)
    qy, qx = _queries(rng, shape, 30)
    np.testing.assert_allclose(interp2(f(y, x), qx, qy, "cubic"), f(qy, qx), atol=1e-12)
    g = lambda y, x: f(y, x) + 0.05 * y ** 3 - 0.02 * x ** 3             # noqa: E731
    np.testing.assert_allclose(interp2(g(y, x), qx, qy, "spline"), g(qy, qx), atol=1e-11)
    assert np.isnan(interp2(f(y, x), [0.5], [2.0], "cubic")[0])
    assert interp2(f(y, x), [0.5], [2.0], "cubic", -1.0)[0] == -1.0


# ----------------------------------------------------------------------------------------------
# a series read frame by frame
# ----------------------------------------------------------------------------------------------
class _Counting:
    """An array that counts the frames read."""

    def __init__(self, a):
        self.a, self.shape, self.dtype, self.reads = a, a.shape, a.dtype, []

    def __getitem__(self, key):
        self.reads.append(key[-1])
        return self.a[key]


@pytest.mark.parametrize("method", ["cubic", "spline"])
def test_lazy_last_equals_dense_and_reads_what_it_needs(method):
    rng = np.random.default_rng(11)
    V = rng.normal(size=(5, 6, 4, 12))
    q = _queries(rng, V.shape, 200, margin=0.3)
    q[3] = np.clip(q[3], 4.2, 6.7)                                    # a few time cells only
    dense = interpn(V, q, method, np.nan)
    cnt = _Counting(V)
    lazy = interpn(LazyLast.of(cnt), q, method, np.nan)
    np.testing.assert_allclose(lazy, dense, rtol=1e-12, atol=1e-12)
    if method == "cubic":
        assert set(cnt.reads) <= {2, 3, 4, 5, 6, 7, 8}                # frames 3..9 (0-based 2..8) at most
    else:
        # slopes are global along the last axis (the coefficients decay as 0.27**k, all above the
        # 1e-17 cut for 12 frames): every frame is needed, but each is read exactly once
        assert sorted(cnt.reads) == list(range(V.shape[3]))


def test_lazy_last_complex_and_dtype():
    rng = np.random.default_rng(21)
    V = rng.normal(size=(4, 5, 3, 6)) + 1j * rng.normal(size=(4, 5, 3, 6))
    q = _queries(rng, V.shape, 40)
    for m in ("cubic", "spline"):
        dense = interpn(V, q, m, np.nan)
        assert np.iscomplexobj(dense)
        np.testing.assert_allclose(interpn(LazyLast.of(V), q, m, np.nan), dense, rtol=1e-12, atol=1e-12)
        # a source without dtype: frame 0's is used
        class NoDtype:
            shape = V.shape
            def __getitem__(self, k):
                return V[k]
        np.testing.assert_allclose(interpn(LazyLast.of(NoDtype()), q, m, np.nan), dense, rtol=1e-12, atol=1e-12)
    # frames that disagree with the declared dtype are refused, not silently truncated
    bad = LazyLast(lambda j: V[..., j], V.shape, np.float64)
    with pytest.raises(ValueError, match="complex"):
        interpn(bad, q, "cubic", np.nan)


def test_one_dimensional_cubic_is_refused_but_spline_is_not():
    f = np.arange(8.0) ** 2
    with pytest.raises(NotImplementedError, match="pchip"):
        interpn(f, [np.array([2.5])], "cubic")
    with pytest.raises(NotImplementedError, match="pchip"):
        Gridded(f, "cubic")
    assert interpn(f, [np.array([2.5])], "spline")[0] == pytest.approx(1.5 ** 2)


def test_interp2_spline_default_extrapolates_like_matlab():
    y, x = _grid((6, 7))
    f = lambda y, x: 1 + 0.2 * y - x + 0.1 * y * x + 0.05 * x ** 3     # noqa: E731
    assert interp2(f(y, x), [0.5], [2.0], "spline")[0] == pytest.approx(f(2.0, 0.5), abs=1e-11)
    assert np.isnan(interp2(f(y, x), [0.5], [2.0], "spline", np.nan)[0])
    for m in ("nearest", "linear", "cubic"):
        assert np.isnan(interp2(f(y, x), [0.5], [2.0], m)[0])


def test_lazy_index_map_repeats_frames_without_copying():
    V = np.random.default_rng(12).normal(size=(4, 5, 4, 6))
    mapped = np.concatenate([V[..., :1], V], axis=3)
    q = _queries(np.random.default_rng(13), mapped.shape, 60)
    for m in ("cubic", "spline"):
        np.testing.assert_allclose(interpn(LazyLast.of(V, [0] + list(range(6))), q, m, np.nan),
                                   interpn(mapped, q, m, np.nan), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(interpn_linear(LazyLast.of(V, [0] + list(range(6))), q),
                                  interpn_linear(mapped, q))
    np.testing.assert_array_equal(interpn_nearest(LazyLast.of(V, [0] + list(range(6))), q),
                                  interpn_nearest(mapped, q))


def test_interpn_nearest_ties_up_and_outside():
    V = np.arange(24.0).reshape(2, 3, 4)
    q = [np.array([1.5, 1.49, 2.0, 0.99]), np.array([1.0, 1.0, 3.0, 1.0]), np.array([1.0, 1.0, 4.0, 1.0])]
    out = interpn_nearest(V, q, -1.0)
    assert out.tolist() == [V[1, 0, 0], V[0, 0, 0], V[1, 2, 3], -1.0]


# ----------------------------------------------------------------------------------------------
# warpAffine3
# ----------------------------------------------------------------------------------------------
def _poly_vol(shape):
    y, x, z = _grid(shape)
    f = lambda y, x, z: 100 + 3 * y - 2 * x + z + 0.05 * y * x + 0.02 * x ** 3 - 0.01 * z ** 3 + 0.03 * y ** 2   # noqa: E731
    return f, f(y, x, z)


A_ROT = np.array([[0.995, -0.0998, 0, 0.8], [0.0998, 0.995, 0, -0.5], [0, 0, 1, 0.3], [0, 0, 0, 1.0]])


@pytest.mark.parametrize("method", ["nearest", "linear", "cubic", "spline"])
def test_warp_affine3_identity_and_integer_shift(method):
    rng = np.random.default_rng(14)
    V = rng.normal(size=(7, 8, 6)) * 5 + 100
    rtol = 1e-7 if method in ("nearest", "linear") else 0       # (assert_allclose's default rtol hides 1e-7)
    np.testing.assert_allclose(warp_affine3(V, np.eye(4), np.nan, 0, method), V, rtol=rtol, atol=1e-11)
    shift = np.eye(4)
    shift[:3, 3] = [1, 0, 2]                                          # sample x+1, z+2: output x runs to nx-1
    out = warp_affine3(V, shift, np.nan, 0, method)
    np.testing.assert_allclose(out[:, :-1, :-2], V[:, 1:, 2:], rtol=rtol, atol=1e-11)
    assert np.isnan(out[:, -1, :]).all() and np.isnan(out[:, :, -2:]).all()
    assert (warp_affine3(V, shift, -5, 0, method)[:, -1, :] == -5).all()


@pytest.mark.parametrize("method", ["cubic", "spline"])
def test_warp_affine3_reproduces_polynomials(method):
    shape = (9, 10, 8)
    f, V = _poly_vol(shape)
    if method == "cubic":
        f2 = lambda y, x, z: 100 + 3 * y - 2 * x + z + 0.05 * y * x + 0.03 * y ** 2        # noqa: E731
        y, x, z = _grid(shape)
        V = f2(y, x, z)
        f = f2
    out = warp_affine3(V, A_ROT, np.nan, 0, method)
    y, x, z = _grid(shape)
    # output voxel (row, column, slice) samples at A [x y z 1]'
    sx = A_ROT[0, 0] * x + A_ROT[0, 1] * y + A_ROT[0, 2] * z + A_ROT[0, 3]
    sy = A_ROT[1, 0] * x + A_ROT[1, 1] * y + A_ROT[1, 2] * z + A_ROT[1, 3]
    sz = A_ROT[2, 0] * x + A_ROT[2, 1] * y + A_ROT[2, 2] * z + A_ROT[2, 3]
    inside = (sx >= 1) & (sx <= shape[1]) & (sy >= 1) & (sy <= shape[0]) & (sz >= 1) & (sz <= shape[2])
    assert inside.sum() > 0.5 * inside.size and (~inside).any()
    np.testing.assert_allclose(out[inside], f(sy, sx, sz)[inside], rtol=1e-11, atol=1e-9)
    assert np.isnan(out[~inside]).all()


def test_warp_affine3_methods_through_interp3():
    V = np.random.default_rng(15).normal(size=(6, 7, 5))
    for m in ("cubic", "spline"):
        out = warp_affine3(V, A_ROT, -7.0, 0, m)
        x, y, z = np.meshgrid(np.arange(1.0, 8), np.arange(1.0, 7), np.arange(1.0, 6))
        w = A_ROT[:3] @ np.vstack([x.ravel(order="F"), y.ravel(order="F"), z.ravel(order="F"), np.ones(x.size)])
        want = interp3(V, w[0], w[1], w[2], m, -7.0).reshape(V.shape, order="F")
        np.testing.assert_array_equal(out, want)
    with pytest.raises(NotImplementedError):
        warp_affine3(V, A_ROT, 0, 0, "pchip")
    with pytest.raises(ValueError):
        warp_affine3(V[:, :, :1], A_ROT, 0, 0, "cubic")                 # one slice: interp3 needs two


def test_add_border3_repeats_edges_and_leaves_corners_zero():
    im = np.arange(1.0, 13).reshape(3, 4)
    b = add_border3(im, 2)
    assert b.shape == (7, 8)
    np.testing.assert_array_equal(b[2:5, 2:6], im)
    np.testing.assert_array_equal(b[2:5, 0], im[:, 0])
    np.testing.assert_array_equal(b[2:5, 1], im[:, 0])
    np.testing.assert_array_equal(b[2:5, 7], im[:, -1])
    np.testing.assert_array_equal(b[0, 2:6], im[0])
    np.testing.assert_array_equal(b[6, 2:6], im[-1])
    for r in (slice(0, 2), slice(5, 7)):                               # MATLAB's quirk: the corners stay 0
        for c in (slice(0, 2), slice(6, 8)):
            assert (b[r, c] == 0).all()


@pytest.mark.parametrize("method", ["nearest", "linear", "cubic", "spline"])
def test_warp_affine3_border(method):
    rng = np.random.default_rng(16)
    V = rng.normal(size=(6, 7, 5)) + 50
    shift = np.eye(4)
    shift[:3, 3] = [-1, 0, 0]                      # x - 1: the first column is sampled outside the volume
    plain = warp_affine3(V, shift, np.nan, 0, method)
    assert np.isnan(plain[:, 0, :]).all()
    out = warp_affine3(V, shift, np.nan, 2, method)
    # with a border of 2 that column is inside: the replicated edge column (x = 0 -> column 1's value),
    # for nearest exactly; and the sample at x = 1 of the shifted grid is column 1 itself
    if method == "nearest":
        np.testing.assert_array_equal(out[:, 0, :], V[:, 0, :])
    if method != "spline":                         # (a spline's border changes every value a little)
        np.testing.assert_allclose(out[:, 1:, :], V[:, :-1, :], atol=1e-9)
    # a border of B puts points up to B voxels outside inside: x - 3 is outside the border
    far = np.eye(4)
    far[0, 3] = -3
    assert np.isnan(warp_affine3(V, far, np.nan, 2, method)[:, 0, :]).all()
    # the corners of the bordered slices are 0 (addBorder method 3): a sample in the corner region
    corner = np.eye(4)
    corner[:3, 3] = [-1, -1, 0]
    c = warp_affine3(V, corner, np.nan, 2, "nearest")
    assert (c[0, 0, 1:-1] == 0).all() and c[0, 1, 1] == V[0, 0, 1]


def test_warp_affine3_border_cubic_interior_equals_no_border():
    V = np.random.default_rng(17).normal(size=(9, 10, 8))
    A = A_ROT.copy()
    a = warp_affine3(V, A, np.nan, 0, "cubic")
    b = warp_affine3(V, A, np.nan, 3, "cubic")
    inner = (slice(3, 6), slice(3, 7), slice(3, 5))
    ok = ~np.isnan(a)
    sel = np.zeros(a.shape, bool)
    sel[inner] = True
    np.testing.assert_allclose(a[sel & ok], b[sel & ok], atol=1e-11)


def test_warp_affine3_border_nearest_rounds_the_unshifted_coordinate():
    """warpAffine3 with a border interpolates on MATLAB's grid 1-B .. n+B: 'nearest' rounds the
    warped coordinate itself (interp_check.m #34: 6.499999999999999 took the voxel at 6 -- shifted
    by B = 2 first, it rounds to 8.5 and takes the one at 7)."""
    rng = np.random.default_rng(35)
    V = rng.normal(size=(6, 7, 5))
    eps = np.finfo(float).eps
    A = np.eye(4)
    A[:3, 3] = [0.5 - 4 * eps, 0.5 + 4 * eps, -0.5]                  # x: just below .5, y: above, z: ties
    a = warp_affine3(V, A, np.nan, 0, "nearest")
    # output (r, c, s) samples x = c + 0.4999999999999991 -> c, y = r + 0.5000000000000009 -> r + 1,
    # z = s - 0.5 -> s (ties up); outside: the last row and column, the first slice
    np.testing.assert_array_equal(a[:5, :6, 1:], V[1:, :6, 1:])
    assert np.isnan(a[5]).all() and np.isnan(a[:, 6]).all() and np.isnan(a[:, :, 0]).all()
    for B in (1, 2, 3):
        b = warp_affine3(V, A, np.nan, B, "nearest")
        np.testing.assert_array_equal(b[:5, :6, 1:], a[:5, :6, 1:])
        np.testing.assert_array_equal(b[:5, 6, 1:], V[1:, 6, 1:])     # column 7 + 0.4999...: inside the border
    # a NaN transform: NaN, unless another coordinate is outside (badVal)
    An = A.copy()
    An[0, 3] = np.nan
    for m in ("nearest", "linear", "cubic", "spline"):
        out = warp_affine3(V, An, -5.0, 0, m)
        assert np.isnan(out[:5, :, 1:]).all() and (out[5] == -5.0).all() and (out[:, :, 0] == -5.0).all()
        assert np.isnan(warp_affine3(V, An, -5.0, 2, m)).all()           # with the border: all inside


# ----------------------------------------------------------------------------------------------
# warpAffineInterp3
# ----------------------------------------------------------------------------------------------
def _ts_poly(shape, nt, tdeg):
    y, x, z = _grid(shape)
    out = np.zeros(shape + (nt,))
    for t in range(1, nt + 1):
        out[..., t - 1] = 10 + y + 0.5 * x - z + 0.2 * y * x + (3 * t if tdeg == 1 else 3 * t + 0.4 * t ** 2 - 0.02 * t ** 3)
    return out


def _literal_warp_interp_linear(tseries, frame, A, slice_times, bad_val):
    """warpAffineInterp3.m with 'linear', literally (copies the frames; interpn_linear on the array)."""
    ts = np.asarray(tseries, dtype=float)
    st = np.asarray(slice_times, dtype=float)
    if ts.shape[3] > 1 and frame == 1 and np.any(st > 0):
        ts = np.concatenate([ts[..., :1], ts], axis=3)
        frame = 2
    if ts.shape[3] > 1 and frame == ts.shape[3] and np.any(st < 0):
        ts = np.concatenate([ts, ts[..., -1:]], axis=3)
    ny, nx, nz, _ = ts.shape
    yg, xg, zg = np.meshgrid(np.arange(1, ny + 1.0), np.arange(1, nx + 1.0), np.arange(1, nz + 1.0), indexing="ij")
    c = np.vstack([xg.ravel(order="F"), yg.ravel(order="F"), zg.ravel(order="F"), np.ones(xg.size)])
    w = np.asarray(A, float)[:3] @ c
    tg = (frame - st[None, None, :]) * np.ones((ny, nx, nz))
    return interpn_linear(ts, [w[1], w[0], w[2], tg.ravel(order="F")], bad_val).reshape((ny, nx, nz), order="F")


@pytest.mark.parametrize("frame,st_kind", [(3, "neg"), (1, "pos"), (5, "neg"), (2, "mixed"), (1, "zero")])
def test_warp_affine_interp3_linear_is_the_literal_code_bit_for_bit(frame, st_kind):
    rng = np.random.default_rng(18)
    ts = (rng.normal(size=(6, 7, 5, 5)) * 20 + 300).astype(np.float32)
    st = {"neg": np.linspace(-0.5, 0.4, 5), "pos": np.linspace(0.05, 0.9, 5), "zero": np.zeros(5),
          "mixed": np.linspace(-0.3, 0.6, 5)}[st_kind]
    A = A_ROT
    got = warp_affine_interp3(ts, frame, A, st, np.nan, "linear")
    want = _literal_warp_interp_linear(ts, frame, A, st, np.nan)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(warp_affine_interp3(ts, frame, A, None, 0.0, "linear"),
                                  _literal_warp_interp_linear(ts, frame, A, np.zeros(5), 0.0))


@pytest.mark.parametrize("method", ["nearest", "linear", "cubic", "spline"])
def test_warp_affine_interp3_whole_frames_equal_warp_affine3(method):
    rng = np.random.default_rng(19)
    ts = rng.normal(size=(6, 7, 5, 6)) * 10 + 200
    for frame in (3, 6):
        a = warp_affine_interp3(ts, frame, A_ROT, np.zeros(5), np.nan, method)
        b = warp_affine3(ts[..., frame - 1], A_ROT, np.nan, 0, method)
        ok = ~np.isnan(b)
        assert np.array_equal(np.isnan(a), np.isnan(b))
        np.testing.assert_allclose(a[ok], b[ok], rtol=1e-9, atol=1e-8)


def test_warp_affine_interp3_time_polynomials():
    """Cubic convolution is exact for time courses that are quadratic, the spline for cubic ones
    (the middle frames; the slice at its own time)."""
    shape = (6, 7, 5)
    st = np.array([0.0, 0.2, -0.3, 0.45, -0.15])
    for method, tdeg, tol in (("cubic", 1, 1e-10), ("spline", 3, 1e-9)):
        ts = _ts_poly(shape, 9, tdeg)
        out = warp_affine_interp3(ts, 5, np.eye(4), st, np.nan, method)
        y, x, z = _grid(shape)
        t = 5 - st[None, None, :]
        want = 10 + y + 0.5 * x - z + 0.2 * y * x + (3 * t if tdeg == 1 else 3 * t + 0.4 * t ** 2 - 0.02 * t ** 3)
        np.testing.assert_allclose(out, want, atol=tol * 100)


def test_warp_affine_interp3_replicated_frames_and_memory():
    rng = np.random.default_rng(20)
    ts = rng.normal(size=(5, 6, 4, 5))
    st = np.array([0.1, 0.3, 0.6, 0.8])
    for m in ("cubic", "spline"):
        a = warp_affine_interp3(ts, 1, A_ROT, st, np.nan, m)               # frame 1 with st > 0: first frame repeated
        mapped = np.concatenate([ts[..., :1], ts], axis=3)
        b = warp_affine_interp3(mapped, 2, A_ROT, st * 0 + st, np.nan, m)
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11)
        last = warp_affine_interp3(ts, 5, A_ROT, -st, np.nan, m)           # last frame with st < 0: repeated
        mapped = np.concatenate([ts, ts[..., -1:]], axis=3)
        np.testing.assert_allclose(last, warp_affine_interp3(mapped, 5, A_ROT, -st, np.nan, m), rtol=1e-11, atol=1e-11)
    # an integer-typed series is never converted whole: frames are read as float one by one
    cnt = _Counting(ts.astype(np.float32))
    out = warp_affine_interp3(cnt, 3, A_ROT, st, np.nan, "linear")
    assert len(cnt.reads) <= 3 and np.isfinite(out).any()


def test_warp_methods_all_four_now():
    from mrpytools.analysis.average import warp_methods
    assert warp_methods() == ["nearest", "linear", "cubic", "spline"]


# ----------------------------------------------------------------------------------------------
# getNewSpaceOverlay
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["cubic", "spline"])
def test_get_new_space_overlay_smooth_methods(method):
    shape = (6, 7, 5)
    f, V = _poly_vol(shape)
    if method == "cubic":
        y, x, z = _grid(shape)
        f = lambda y, x, z: 100 + 3 * y - 2 * x + z + 0.05 * y * x     # noqa: E731
        V = f(y, x, z)
    two = np.stack([V, 2 * V], axis=3)
    X, Y, Z = np.meshgrid(np.arange(1.0, 7), np.arange(1.0, 8), np.arange(1.0, 6), indexing="ij")
    shift = np.eye(4)
    shift[:3, 3] = [0.25, -0.5, 0.0]
    out = B.get_new_space_overlay(two, shift, X, Y, Z, method, progress=lambda fr: None)
    assert out.shape == (6, 7, 5, 2)
    # xform [x y z 1]': the overlay is read at x + 0.25 (dim 1 of X is B's x...): check the identity instead
    ident = B.get_new_space_overlay(two, np.eye(4), X, Y, Z, method, progress=lambda fr: None)
    np.testing.assert_allclose(ident[..., 0], V, atol=1e-9)
    np.testing.assert_allclose(ident[..., 1], 2 * V, atol=1e-9)
    # positions are outside [1, n]? NaN where the shifted point leaves the overlay's [0, dims]
    assert np.isfinite(out).any()


def test_get_new_space_overlay_unknown_method_is_refused():
    X = np.ones((2, 2, 2))
    with pytest.raises(NotImplementedError, match="pchip"):
        B.get_new_space_overlay(np.ones((3, 3, 3)), np.eye(4), X, X, X, "pchip", progress=lambda f: None)


# ----------------------------------------------------------------------------------------------
# io/mlrimage.py: shift and rotation prepare a frame once, not once per block of slices
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["cubic", "spline"])
def test_mlrimage_shift_and_rotate_prepare_once(method, monkeypatch):
    from mrpytools.io import mlrimage as MI
    from mrpytools.render import interpn as IN
    rng = np.random.default_rng(22)
    f = rng.normal(size=(6, 7, 5))
    shift = MI._Shift(np.arange(1.5, 7.5), np.arange(0.5, 7.5), np.arange(1.0, 6.0), method)
    rot = MI._Rotate(np.array([[0.99, -0.1, 0, 0.3], [0.1, 0.99, 0, -0.2], [0, 0, 1, 0.1], [0, 0, 0, 1.0]]),
                     (6, 7, 5), method)
    whole = [op(f) for op in (shift, rot)]
    monkeypatch.setattr(MI, "_INTERP_BLOCK", 40)                     # several blocks of slices
    made = []
    init = IN.Gridded.__init__
    monkeypatch.setattr(IN.Gridded, "__init__", lambda self, *a, **k: (made.append(1), init(self, *a, **k))[1])
    for op, want in zip((shift, rot), whole):
        made.clear()
        np.testing.assert_allclose(op(f), want, rtol=1e-12, atol=1e-12, equal_nan=True)
        assert len(made) == 1
