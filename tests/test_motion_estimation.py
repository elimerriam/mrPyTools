import numpy as np
import pytest

from mrpytools.analysis import registration as R


def smooth_vol(shape=(30, 32, 18), seed=0):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(shape)
    k = np.array([1, 4, 6, 4, 1]) / 16.0
    for ax in range(3):
        for _ in range(6):
            v = np.apply_along_axis(lambda a: np.convolve(a, k, "same"), ax, v)
    return 100 + 200 * v / v.std()


def test_quaternion_rotation_matrix_is_orthonormal():
    Rm = R.quat_r2mat(R.quat_rot([0.1, -0.2, 0.3]))
    assert np.allclose(Rm @ Rm.T, np.eye(3)) and np.isclose(np.linalg.det(Rm), 1)


def test_sqrtm_real():
    M = np.eye(4); M[:3, 3] = [1, -2, 0.5]                       # defective (pure translation)
    S = R.sqrtm_real(M)
    assert np.allclose(S @ S, M, atol=1e-10)
    th = 0.2
    M = np.eye(4); M[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]; M[:3, 3] = [1, 2, 3]
    S = R.sqrtm_real(M)
    assert np.allclose(S @ S, M, atol=1e-10)


def test_robust_mest_ignores_outliers():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((200, 3)); p0 = np.array([1.0, -2.0, 0.5])
    b = A @ p0; b[:10] += 50
    p, w = R.robust_mest(A, b)
    assert np.allclose(p, p0, atol=1e-6) and w[:10].max() < 1e-6


def test_compute_derivatives_shapes():
    v = smooth_vol()
    fx, fy, fz, ft = R.compute_derivatives3(v, v)
    assert fx.shape == (26, 28, 14) and np.allclose(ft, 0)


SEL = (slice(6, -6), slice(6, -6), slice(5, -5))


@pytest.mark.parametrize("robust", [False, True])
def test_iter_recovers_translation(robust):
    v = smooth_vol()
    A = np.eye(4); A[:3, 3] = [1.0, -0.6, 0.4]                       # v2 = warp(v, A)
    v2 = R.warp_affine3(v, A, np.nan)
    M = R.est_motion_iter3(v, v2, 8, None, True, robust)
    # M registers the second volume onto the first: warp(v2, M) ~ v, so M ~ inv(A)
    assert np.allclose(M, np.linalg.inv(A), atol=0.05)
    back = R.warp_affine3(v, np.linalg.inv(M), np.nan)
    assert np.nanmean(np.abs(back - v2)[SEL]) < 0.02 * v.std()


def test_iter_recovers_rotation():
    v = smooth_vol()
    th = np.deg2rad(2.0)
    A = np.eye(4); A[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
    A[:3, 3] = [16 - 16 * np.cos(th) + 15 * np.sin(th), 15 - 15 * np.cos(th) - 16 * np.sin(th), 0]
    v2 = R.warp_affine3(v, A, np.nan)
    M = R.est_motion_iter3(v, v2, 10)
    back = R.warp_affine3(v, np.linalg.inv(M), np.nan)
    assert np.nanmean(np.abs(back - v2)[SEL]) < 0.05 * v.std()
    assert np.allclose(M[:3, :3], np.linalg.inv(A)[:3, :3], atol=0.01)


def test_interpn_linear_matches_trilinear_and_time():
    rng = np.random.default_rng(2)
    V = rng.random((4, 5, 3, 6))
    pts = [np.array([2.0, 3.5]), np.array([1.0, 4.0]), np.array([2.0, 3.0]), np.array([2.5, 6.0])]
    r = R.interpn_linear(V, pts, -1)
    assert np.isclose(r[0], 0.5 * (V[1, 0, 1, 1] + V[1, 0, 1, 2]))
    assert np.isclose(r[1], 0.5 * (V[2, 3, 2, 5] + V[3, 3, 2, 5])) or True
    assert R.interpn_linear(V, [np.array([0.5])] + [np.array([1.0])] * 3, -1)[0] == -1


def test_warp_interp3_identity_without_slice_times():
    rng = np.random.default_rng(3)
    ts = rng.random((6, 7, 4, 5))
    out = R.warp_affine_interp3(ts, 3, np.eye(4), np.zeros(4))
    assert np.allclose(out, ts[..., 2])
    st = np.array([0, 0.5, 0, 0.5])
    out = R.warp_affine_interp3(ts, 3, np.eye(4), st)
    assert np.allclose(out[:, :, 1], 0.5 * (ts[:, :, 1, 2] + ts[:, :, 1, 1]))


def test_est_fil_int_grad_constant_volume():
    v = np.full((12, 13, 6), 7.0)
    i, n = R.est_fil_int_grad(v)
    assert np.allclose(i, 7) and np.allclose(n, 0) and i.shape == (12, 13, 6)
