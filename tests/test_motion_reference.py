"""Compare the motion-estimation pieces with MATLAB (validation/motion_check.m). Skipped until
validation/reference_motion.mat exists. The inputs are closed-form volumes rebuilt here."""

import os

import numpy as np
import pytest

from _phase1 import VALIDATION_DIR
from mrpytools.analysis import registration as R
from mrpytools.io import matfile

REF = os.path.join(VALIDATION_DIR, "reference_motion.mat")


@pytest.fixture(scope="module")
def ref():
    if not os.path.isfile(REF):
        pytest.skip("validation/reference_motion.mat not found (run validation/motion_check.m in MATLAB)")
    return matfile.loadmat(REF)["ref"]


def _vol(dx=0.0, dy=0.0, dz=0.0):
    Y, X, Z = np.meshgrid(np.arange(1, 31.0), np.arange(1, 33.0), np.arange(1, 13.0), indexing="ij")
    return (1000 + 200 * np.sin((X + dx) / 5) * np.cos((Y + dy) / 6) + 150 * np.sin((Z + dz) / 3 + (X + dx) / 9)
            + 100 * np.cos((Y + dy) / 4 - (Z + dz) / 5))


CROP = np.array([[2, 2, 2], [28, 30, 10]], float)


def _cmp(name, got, want, rtol=1e-8, atol=1e-8):
    got, want = np.asarray(got, float), np.asarray(want, float)
    assert got.shape == want.shape, f"{name}: shape {got.shape} vs {want.shape}"
    assert np.array_equal(np.isnan(got), np.isnan(want)), f"{name}: NaN pattern differs"
    d = np.nanmax(np.abs(got - want)) if got.size else 0
    print(f"{name}: max |diff| = {d:.3g}")
    np.testing.assert_allclose(got, want, rtol=rtol, atol=atol, err_msg=name)


def test_warps(ref):
    v1 = _vol()
    _cmp("warp linear", R.warp_affine3(v1, ref.A, np.nan, 0, "linear"), ref.warp)
    _cmp("warp nearest", R.warp_affine3(v1, ref.A, np.nan, 0, "nearest"), ref.warpNearest)


def test_derivatives_and_single_step(ref):
    v1, v2 = _vol(), _vol(*ref.shift)
    fx, fy, fz, ft = R.compute_derivatives3(v1, v2)
    for n, g, w in (("fx", fx, ref.fx), ("fy", fy, ref.fy), ("fz", fz, ref.fz), ("ft", ft, ref.ft)):
        _cmp(n, g, w, 1e-7, 1e-7)
    _cmp("estMotion3", R.est_motion3(v1, v2, True, False, False, CROP), ref.M3, 1e-7, 1e-9)
    _cmp("estMotion3 robust", R.est_motion3(v1, v2, True, True, False, CROP), ref.M3robust, 1e-6, 1e-8)


def test_iterations(ref):
    v1, v2 = _vol(), _vol(*ref.shift)
    _cmp("estMotionIter3", R.est_motion_iter3(v1, v2, 5, np.eye(4), True, False, False, CROP), ref.Miter, 1e-6, 1e-8)
    _cmp("estMotionIter3 robust", R.est_motion_iter3(v1, v2, 5, np.eye(4), True, True, False, CROP), ref.MiterRobust,
         1e-5, 1e-7)
    Mi = np.eye(4); Mi[0, 3] = 0.5
    _cmp("estMotionIter3 Minitial", R.est_motion_iter3(v1, v2, 3, Mi, True, False, False, CROP), ref.MiterInitial,
         1e-6, 1e-8)


def _series():
    return np.stack([_vol(0.3 * t, -0.2 * t, 0.1 * t) + 20 * t for t in range(1, 6)], axis=3)


def test_slice_time_interpolation(ref):
    ts, st = _series(), np.ravel(ref.sliceTimes)
    _cmp("warpAffineInterp3", R.warp_affine_interp3(ts, 3, ref.A, st, np.nan, "linear"), ref.warpInterp, 1e-8, 1e-6)
    _cmp("warpAffineInterp3 frame 1", R.warp_affine_interp3(ts, 1, ref.A, 0 * st + 0.25, np.nan, "linear"),
         ref.warpInterpFirst, 1e-8, 1e-6)
    _cmp("estMotionInterp3 A", R.est_motion_interp3(ts, ts, 2, 4, 4, np.eye(4), st, True, False, False, CROP),
         ref.MinterpA, 1e-5, 1e-7)
    _cmp("estMotionInterp3 B", R.est_motion_interp3(_vol(), ts, 1, 4, 4, np.eye(4), st, True, False, False, CROP),
         ref.MinterpB, 1e-5, 1e-7)


def test_intensity_gradient_and_robust(ref):
    Y, X, Z = np.meshgrid(np.arange(1, 31.0), np.arange(1, 33.0), np.arange(1, 13.0), indexing="ij")
    v = _vol(*ref.shift) + 30 * np.sin(X * Y / 50)
    i, n = R.est_fil_int_grad(v, False)
    _cmp("estFilIntGrad int", i, ref.int, 1e-8, 1e-7); _cmp("estFilIntGrad noise", n, ref.noise, 1e-7, 1e-6)
    i, n = R.est_fil_int_grad(v, True)
    _cmp("estFilIntGrad PbyP int", i, ref.intPbyP, 1e-8, 1e-7); _cmp("estFilIntGrad PbyP noise", n, ref.noisePbyP, 1e-7, 1e-6)
    p, w = R.robust_mest(np.asarray(ref.robustA), np.ravel(ref.robustB))
    _cmp("robustMest p", p, np.ravel(ref.robustP), 1e-6, 1e-8); _cmp("robustMest w", w, np.ravel(ref.robustW), 1e-6, 1e-8)
