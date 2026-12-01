import numpy as np
import pytest

from mrpytools.analysis.registration import warp_affine3


def _vol():
    v = np.zeros((4, 5, 3))
    for k in range(3):
        v[:, :, k] = np.arange(20).reshape(4, 5) + 100 * k
    return v


def test_identity_and_shifts():
    v = _vol()
    I = np.eye(4)
    # linear: the last column, row and slice take 1e-8 of their neighbours (myCinterp3's move,
    # test_linear_is_my_c_interp3); everything else is copied
    ident = warp_affine3(v, I)
    np.testing.assert_array_equal(ident[:-1, :-1, :-1], v[:-1, :-1, :-1])
    np.testing.assert_allclose(ident, v, rtol=0, atol=2e-6)
    assert not np.array_equal(ident, v)
    np.testing.assert_array_equal(warp_affine3(v, I, np.nan, 0, "nearest"), v)
    # sample half a voxel to the right (x = column): linear mean of neighbouring columns, NaN past the edge
    A = np.array([[1, 0, 0, 0.5], [0, 1, 0, 0], [0, 0, 1, 0]], float)
    out = warp_affine3(v, A, np.nan)
    np.testing.assert_allclose(out[:, :4, :], (v[:, :4] + v[:, 1:]) / 2)
    assert np.all(np.isnan(out[:, 4]))
    out0 = warp_affine3(v, A, -100.0)
    assert np.all(out0[:, 4] == -100.0)
    # nearest: ties round up
    np.testing.assert_array_equal(warp_affine3(v, A, np.nan, 0, "nearest")[:, :4], v[:, 1:])
    # shift along y (rows) by 1
    A = np.array([[1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    out = warp_affine3(v, A, 0.0)
    np.testing.assert_allclose(out[:3], v[1:], rtol=0, atol=2e-6)
    assert np.all(out[3] == 0)


def _my_c_interp3(vol, x, y, z, badval):
    """myCinterp3.c (mrUtilities/ImageProcessing, the MEX warpAffine3 runs for 'linear' without
    a border), line by line: vol is size1 x size2 x nslice, x the column, y the row, z the slice
    (1-based)."""
    size1, size2, nslice = vol.shape
    flat = np.asarray(vol, dtype=float).ravel(order="F")
    saglen = size1 * size2
    out = np.empty(len(x))
    for i in range(len(x)):
        xM, yM, zM = float(x[i]), float(y[i]), float(z[i])
        if xM == size2:
            xM = xM - 0.00000001
        if yM == size1:
            yM = yM - 0.00000001
        if zM == nslice:
            zM = zM - 0.00000001
        a = float(int(xM)); wa = xM - a; a -= 1                     # noqa: E702
        b = float(int(yM)); wb = yM - b; b -= 1                     # noqa: E702
        c = float(int(zM)); wc = zM - c; c -= 1                     # noqa: E702
        if xM < 1 or xM > size2 or yM < 1 or yM > size1 or zM < 1 or zM > nslice:
            out[i] = badval
            continue
        k = int(c * saglen + a * size1 + b)
        out[i] = ((1 - wc) * ((1 - wa) * ((1 - wb) * flat[k] + wb * flat[k + 1])
                              + wa * ((1 - wb) * flat[k + size1] + wb * flat[k + size1 + 1]))
                  + wc * ((1 - wa) * ((1 - wb) * flat[k + saglen] + wb * flat[k + saglen + 1])
                          + wa * ((1 - wb) * flat[k + saglen + size1]
                                  + wb * flat[k + saglen + size1 + 1])))
    return out


def _sample_points(A, shape):
    ny, nx, nz = shape
    xg, yg, zg = np.meshgrid(np.arange(1, nx + 1.0), np.arange(1, ny + 1.0), np.arange(1, nz + 1.0))
    coords = np.vstack([xg.ravel(order="F"), yg.ravel(order="F"), zg.ravel(order="F"),
                        np.ones(xg.size)])
    return (np.asarray(A, dtype=float)[:3] @ coords)


def test_linear_is_my_c_interp3():
    rng = np.random.default_rng(7)
    v = rng.normal(1000, 50, (6, 7, 5))
    c, s = np.cos(0.3), np.sin(0.3)
    cases = [np.eye(4),
             np.array([[1, 0, 0, 1], [0, 1, 0, -1], [0, 0, 1, 1], [0, 0, 0, 1.0]]),   # voxel shift
             np.array([[1, 0, 0, 0.25], [0, 1, 0, 0.5], [0, 0, 1, -0.75], [0, 0, 0, 1.0]]),
             np.array([[c, -s, 0, 1.5], [s, c, 0, -0.7], [0, 0, 1, 0.2], [0, 0, 0, 1.0]])]
    for A in cases:
        w = _sample_points(A, v.shape)
        want = _my_c_interp3(v, w[0], w[1], w[2], np.nan).reshape(v.shape, order="F")
        np.testing.assert_allclose(warp_affine3(v, A, np.nan), want, rtol=1e-13, atol=0,
                                   equal_nan=True)
    # an output grid of another size (concatTSeries' outSize)
    A = np.array([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    w = _sample_points(A, (5, 6, 5))
    np.testing.assert_allclose(warp_affine3(v, A, 0.0, 0, "linear", (5, 6, 5)),
                               _my_c_interp3(v, w[0], w[1], w[2], 0.0).reshape((5, 6, 5), order="F"),
                               rtol=1e-13, atol=0)


def test_linear_where_the_port_differs_from_my_c_interp3():
    """docs/differences.md, 'warpAffine3': a single slice (MATLAB: every point moved outside, all
    badVal) and a NaN neighbour of weight 0 (MATLAB: NaN)."""
    sl = np.arange(12, dtype=float).reshape(3, 4, 1)
    w = _sample_points(np.eye(4), sl.shape)
    assert np.all(np.isnan(_my_c_interp3(sl, w[0], w[1], w[2], np.nan)))
    np.testing.assert_allclose(warp_affine3(sl, np.eye(4), np.nan), sl, rtol=0, atol=1e-6)
    v = _vol()
    v[1, 2, 1] = np.nan
    A = np.array([[1, 0, 0, 0], [0, 1, 0, -1], [0, 0, 1, 0], [0, 0, 0, 1.0]])   # one row down
    w = _sample_points(A, v.shape)
    mat = _my_c_interp3(v, w[0], w[1], w[2], np.nan).reshape(v.shape, order="F")
    port = warp_affine3(v, A, np.nan)
    # output row 2 samples input row 1, whose zero-weight neighbour (row 2) holds the NaN
    assert np.isnan(mat[1, 2, 1]) and port[1, 2, 1] == v[0, 2, 1]
    assert np.isnan(mat[2, 2, 1]) and np.isnan(port[2, 2, 1])            # the NaN itself
    keep = ~np.isnan(mat)
    np.testing.assert_allclose(port[keep], mat[keep], rtol=1e-13, atol=0)


def test_output_size_and_rotation_by_90():
    v = _vol()
    out = warp_affine3(v, np.eye(4), np.nan, 0, "nearest", (2, 3, 2))
    np.testing.assert_array_equal(out, v[:2, :3, :2])
    # x' = y, y' = x (swap in-plane axes) on a square slice
    sq = np.arange(16, dtype=float).reshape(4, 4, 1)
    swap = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]], float)
    np.testing.assert_array_equal(warp_affine3(sq, swap, np.nan, 0, "nearest")[:, :, 0], sq[:, :, 0].T)
    with pytest.raises(NotImplementedError):
        warp_affine3(v, np.eye(4), 0, 0, "pchip")           # MATLAB has it; 'cubic' and 'spline' are ported


def test_event_related_detrend_and_hipass():
    from mrpytools.analysis.signalproc import apply_hipass, event_related_detrend, hipass_filter
    n = 40
    t = np.arange(n)
    d = 5 + 0.3 * t + np.sin(2 * np.pi * 4 * t / n)
    out = event_related_detrend(d)
    # slope removed, mean kept; direct check of the regression on [t/(n-1), 1]
    A = np.column_stack([t / (n - 1), np.ones(n)])
    coef = np.linalg.lstsq(A, d, rcond=None)[0]
    np.testing.assert_allclose(out, d - A[:, 0] * coef[0], atol=1e-10)
    np.testing.assert_allclose(event_related_detrend(d, demean=True).mean(), 0, atol=1e-10)
    # matrix input: columns are voxels
    m = np.column_stack([d, 2 * d])
    np.testing.assert_allclose(event_related_detrend(m)[:, 1], 2 * out, atol=1e-10)
    # filter: DC kept, below-cutoff components zero, symmetric spectrum, smooth edge
    for n in (40, 41):
        f = hipass_filter(n, 1.5, 0.1)
        freqs = np.arange(n) / (n * 1.5)
        assert f[0] == 1 and np.all(f[1:][freqs[1:] < 0.1] == 0) and f.max() <= 1 and f.min() >= 0
        np.testing.assert_allclose(f[1:], f[1:][::-1], atol=1e-12)          # f(k) = f(n-k)
    assert hipass_filter(40, 1.5, 0.1, notch=2)[20] == 0
    # applying: a slow oscillation (below the cutoff) is removed, a fast one kept
    n, tr = 160, 1.5
    t = np.arange(n)
    slow, fast = np.sin(2 * np.pi * t / n * 2), np.sin(2 * np.pi * t / n * 40)      # 0.0125 Hz and 0.25 Hz (the Gaussian edge is wide: 20 cycles would be attenuated)
    y = apply_hipass(np.vstack([slow + fast]), hipass_filter(n, tr, 0.05))
    Y, X = np.fft.fft(y[0]), np.fft.fft(slow + fast)
    assert abs(Y[2]) < 1e-9 * abs(X[2]) and abs(abs(Y[40]) - abs(X[40])) < 0.05 * abs(X[40])   # slow gone, fast kept
