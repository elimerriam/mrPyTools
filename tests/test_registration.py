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
    np.testing.assert_array_equal(warp_affine3(v, I), v)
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
    np.testing.assert_array_equal(out[:3], v[1:])
    assert np.all(out[3] == 0)


def test_output_size_and_rotation_by_90():
    v = _vol()
    out = warp_affine3(v, np.eye(4), np.nan, 0, "nearest", (2, 3, 2))
    np.testing.assert_array_equal(out, v[:2, :3, :2])
    # x' = y, y' = x (swap in-plane axes) on a square slice
    sq = np.arange(16, dtype=float).reshape(4, 4, 1)
    swap = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]], float)
    np.testing.assert_array_equal(warp_affine3(sq, swap, np.nan, 0, "nearest")[:, :, 0], sq[:, :, 0].T)
    with pytest.raises(NotImplementedError):
        warp_affine3(v, np.eye(4), 0, 0, "cubic")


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
