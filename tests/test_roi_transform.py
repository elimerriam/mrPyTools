"""Tests for roi/transform.py: ROI > Transform (GLM_v2's transformROIs) with expandROI and divideROI.

expandROI and divideROI are compared with literal transcriptions of the MATLAB code (below: the
MATLAB lines as numpy, convn 'same' computed from the full convolution as MATLAB defines it), with
MATLAB's arithmetic (``matlab=True``) and with the fixed kernels; transformROIs runs on a
synthetic session (an ROI on a 1 mm base, a 2 x 2 x 3 mm scan) and, read only, on the example
session's lV1."""

import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.roi_coords import get_roi_coordinates
from mrpytools.core.validate import isbase
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list
from mrpytools.plugins import registry as R
from mrpytools.roi import ops
from mrpytools.roi import transform as T


# ==============================================================================================
# literal transcriptions of the MATLAB code
# ==============================================================================================
def convn_same(A, K):
    """MATLAB convn(A,K,'same'): C(c) = sum_j A(j) K(c-j+1) over the full size, then the central
    part from floor(size(K)/2)+1 (1-based). An empty kernel (a cube's ones(2*0)) gives zeros the
    size of A (assumed: glmv2tools_check.m section A records MATLAB's expandROI with such
    kernels)."""
    A = np.asarray(A, float)
    K = np.asarray(K, float)
    K = K.reshape(K.shape + (1,) * (A.ndim - K.ndim))
    if K.size == 0:
        return np.zeros(A.shape)
    full = np.zeros(tuple(a + k - 1 for a, k in zip(A.shape, K.shape)))
    for idx in np.ndindex(K.shape):
        if K[idx]:
            full[tuple(slice(i, i + a) for i, a in zip(idx, A.shape))] += K[idx] * A
    off = [k // 2 for k in K.shape]
    return full[tuple(slice(o, o + a) for o, a in zip(off, A.shape))]


def fixed_ellipsoid(m):
    """mrPyTools' sphere or disc kernel for the whole-number margins ``m`` (2 or 3), computed
    point by point with exact fractions: (x/m1)^2 + ... <= 1 over the axes whose margin is not 0
    (an axis of margin 0 has only x = 0)."""
    from fractions import Fraction
    m = [int(k) for k in m]
    kernel = np.zeros(tuple(2 * k + 1 for k in m), dtype=bool)
    for idx in np.ndindex(kernel.shape):
        s = sum((Fraction(i - k, k) ** 2 for i, k in zip(idx, m) if k), Fraction(0))
        kernel[idx] = s <= 1
    return kernel


def matlab_expand(coords, margin, kernel_type="sphere", fixed=False):
    """expandROI.m:31-104 (after its argument checks), line by line; ``fixed``: mrPyTools'
    kernels (cube/square 2m+1 wide; spheres and discs <= 1 with no extent along an axis of
    margin 0, :func:`fixed_ellipsoid`; a disc's or square's margin [m m 0] without the sign
    refusal). Returns 3 x N coordinates."""
    margin = np.ravel(np.asarray(margin, float))
    if margin.size == 1:
        margin = np.repeat(margin, 3) if kernel_type in ("sphere", "cube") else \
            np.array([margin[0], margin[0], 0.0])
    elif margin.size == 2:
        margin = np.array([margin[0], margin[1], 0.0])
    trim = np.any(margin < 0)
    margin = np.abs(margin)
    c = np.asarray(coords, float)[:3]
    boxCoords = np.column_stack([c.min(axis=1) - margin, c.max(axis=1) + margin])
    voxelShift = -boxCoords[:, 0] + 1
    boxCoords = boxCoords + voxelShift[:, None]
    roiCoords = c + voxelShift[:, None]
    volume = np.zeros(tuple(int(x) for x in boxCoords[:, 1]))
    volume[tuple((roiCoords - 1).astype(int))] = 1
    if trim:
        volume = 1 - volume
    m = margin.astype(int)
    with np.errstate(divide="ignore", invalid="ignore"):
        if kernel_type == "sphere" and fixed:
            kernel = fixed_ellipsoid(m)
        elif kernel_type == "sphere":
            X, Y, Z = np.meshgrid(np.arange(-m[0], m[0] + 1), np.arange(-m[1], m[1] + 1),
                                  np.arange(-m[2], m[2] + 1), indexing="ij")
            kernel = np.zeros((2 * m[0] + 1, 2 * m[1] + 1, 2 * m[2] + 1))
            kernel[np.sqrt((X / margin[0]) ** 2 + (Y / margin[1]) ** 2
                           + (Z / margin[2]) ** 2) < 1] = 1
        elif kernel_type == "cube":
            kernel = np.ones(tuple(2 * m + (1 if fixed else 0)))
        elif kernel_type == "square":
            kernel = np.ones(tuple(2 * m[:2] + (1 if fixed else 0)))
        elif fixed:
            kernel = fixed_ellipsoid(m[:2])
        else:
            X, Y = np.meshgrid(np.arange(-m[0], m[0] + 1), np.arange(-m[1], m[1] + 1),
                               indexing="ij")
            kernel = np.zeros((2 * m[0] + 1, 2 * m[1] + 1))
            kernel[np.sqrt((X / margin[0]) ** 2 + (Y / margin[1]) ** 2) < 1] = 1
    volume = convn_same(volume, kernel) != 0
    if trim:
        volume = ~volume
    x, y, z = np.unravel_index(np.flatnonzero(volume.ravel(order="F")), volume.shape, order="F")
    return np.vstack([x + 1 - voxelShift[0], y + 1 - voxelShift[1], z + 1 - voxelShift[2]])


def matlab_sortrows(a, cols):
    out = a
    for col in reversed(cols):              # stable sorts, last key first
        out = out[np.argsort(out[:, col - 1], kind="stable")]
    return out


def matlab_divide(coords, nX, nY, nZ, match=1, rand_values=None):
    """divideROI.m:32-74 on 3 x N coordinates, line by line. Returns the list of coordinate
    arrays (the parts in order)."""
    roisCoords = np.unique(np.asarray(coords, float).T, axis=0).T
    total = roisCoords.shape[1]
    extra = total % (nX * nY * nZ)
    if extra:
        if match:
            roisCoords = roisCoords[:, extra:]
        else:
            added = nX * nY * nZ - extra
            idx = np.ceil(total * np.asarray(rand_values[:added])).astype(int) - 1
            roisCoords = np.hstack([roisCoords, roisCoords[:, idx]])
            roisCoords = matlab_sortrows(roisCoords.T, [1, 2, 3]).T
        total = roisCoords.shape[1]
    rc = roisCoords.reshape((3, total // nX, nX), order="F").copy()
    for x in range(nX):
        rc[:, :, x] = matlab_sortrows(rc[:, :, x].T, [2, 3, 1]).T
    rc = rc.reshape((3, total // nX // nY, nY, nX), order="F").copy()
    for x in range(nX):
        for y in range(nY):
            rc[:, :, y, x] = matlab_sortrows(rc[:, :, y, x].T, [3, 1, 2]).T
    rc = rc.reshape((3, total // (nX * nY * nZ), nZ * nY * nX), order="F")
    return [np.unique(rc[:, :, i].T, axis=0).T for i in range(rc.shape[2])]


@pytest.fixture(autouse=True)
def _transform_table():
    """What a test registers in the table of transform functions ends with the test."""
    saved = dict(T.TRANSFORM_FUNCTIONS)
    yield
    T.TRANSFORM_FUNCTIONS.clear()
    T.TRANSFORM_FUNCTIONS.update(saved)


def _blob(seed, n=40, extent=(9, 8, 6), offset=(3, -2, 5)):
    """An ROI of ``n`` distinct voxels (4 x n, homogeneous) at random in a box."""
    rng = np.random.default_rng(seed)
    pts = set()
    while len(pts) < n:
        pts.add(tuple(int(rng.integers(0, e)) + o for e, o in zip(extent, offset)))
    c = np.array(sorted(pts), float).T
    return MatStruct(name=f"blob{seed}", coords=np.vstack([c, np.ones((1, c.shape[1]))]),
                     xform=np.eye(4), voxelSize=np.array([[1.0, 1.0, 1.0]]), color="red")


def _set(c):
    return {tuple(int(v) for v in col[:3]) for col in np.asarray(c).T}


# ==============================================================================================
# convn 'same' and expandROI
# ==============================================================================================
@pytest.mark.parametrize("kshape", [(3, 3, 3), (2, 2, 2), (4, 3, 1), (5, 2), (1, 1, 1), (2, 4, 3)])
def test_dilation_is_convn_same(kshape):
    rng = np.random.default_rng(sum(kshape))
    vol = (rng.random((7, 6, 5)) > 0.85).astype(float)
    kernel = (rng.random(kshape) > 0.3).astype(float)
    np.testing.assert_array_equal(T._dilate_same(vol, kernel), convn_same(vol, kernel) != 0)


@pytest.mark.parametrize("margin,kernel", [
    (1, "sphere"), (2, "sphere"), (3, "sphere"), ([2, 3, 1], "sphere"), (-1, "sphere"),
    (-2, "sphere"), (1, "cube"), (2, "cube"), ([1, 2, 1], "cube"), (-1, "cube"), (-2, "disc"),
    (-1, "square"), ([-2, -1], "disc"), (0, "sphere"), (0, "cube"), ([2, 2, 1], "sphere"),
    ([3, 3, 3], "sphere"), ([-2, -2, 0], "sphere"), ([-1, -1, 0], "cube"), ([-2, 0], "disc"),
    ([-1, 0], "square"), ([0, 0, -2], "sphere"), (0, "disc"), (0, "square")])
@pytest.mark.parametrize("seed", [1, 2])
def test_expand_roi_is_matlabs(margin, kernel, seed, headless_ui):
    roi = _blob(seed)
    got = T.expand_roi(roi, margin, kernel, matlab=True)
    want = matlab_expand(roi.coords, margin, kernel)
    np.testing.assert_array_equal(got.coords, want)
    assert got.coords.shape[0] == 3 and got.name == roi.name and got is not roi
    assert roi.coords.shape[0] == 4                       # the ROI given is not changed
    fixed = T.expand_roi(roi, margin, kernel)
    np.testing.assert_array_equal(fixed.coords, matlab_expand(roi.coords, margin, kernel,
                                                              fixed=True))
    if np.all(np.ravel(margin) == 0):                     # a margin of 0 changes nothing
        assert _set(fixed.coords) == _set(roi.coords)
        assert got.coords.shape[1] == 0                   # (MATLAB: its kernel is empty)


@pytest.mark.parametrize("m", [(1, 1, 1), (2, 2, 2), (3, 2, 1), (2, 2, 1), (3, 3, 3), (4, 3, 2),
                               (2, 0, 1), (0, 0, 3), (0, 0, 0), (5, 3, 0), (3, 3), (2, 0)])
def test_the_fixed_kernels_compare_in_integers(m):
    """The sphere and disc kernels: (x/m1)^2 + ... <= 1 exactly (integers, no rounding ties such
    as 1/9 + 4/9 + 4/9 for a radius of 3), no extent along an axis of margin 0."""
    kind = "sphere" if len(m) == 3 else "disc"
    got = T._expand_kernel(kind, np.array(m + (0,) * (3 - len(m)), float))
    np.testing.assert_array_equal(got, fixed_ellipsoid(m))
    assert got.dtype == bool and got.shape == tuple(2 * k + 1 for k in m)
    # MATLAB's: strictly < 1, and an element of 0 empties the kernel (0/0)
    matlab_kernel = T._expand_kernel(kind, np.array(m + (0,) * (3 - len(m)), float), matlab=True)
    if 0 in m:
        assert not matlab_kernel.any()
    else:
        assert (matlab_kernel <= got).all() and matlab_kernel.sum() < got.sum()


@pytest.mark.parametrize("margin,kernel", [(1, "disc"), (2, "disc"), (1, "square"), (2, "square"),
                                           ([2, 1], "disc"), ([1, 2], "square")])
def test_positive_disc_and_square_are_fixed(margin, kernel, headless_ui):
    """MATLAB refuses every positive margin of a disc or square: its sign check sees the third
    element, 0, as not positive. mrPyTools expands in the x-y plane."""
    roi = _blob(3)
    assert T.expand_roi(roi, margin, kernel, matlab=True) is None
    assert headless_ui.warnings == ["(expandROI) All elements of margin must have the same sign"]
    got = T.expand_roi(roi, margin, kernel)
    np.testing.assert_array_equal(got.coords, matlab_expand(roi.coords, margin, kernel, True))
    assert set(np.unique(got.coords[2])) == set(np.unique(roi.coords[2]))     # in the plane
    assert _set(roi.coords) <= _set(got.coords)


def test_expand_known_answers(headless_ui):
    one = MatStruct(name="v", coords=np.array([[5.0], [6.0], [7.0], [1.0]]))
    box1 = {(5 + a, 6 + b, 7 + c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)}
    # sphere: the voxels at a distance <= margin -- a margin of 1 adds the 6 neighbours, 2 the
    # 33 voxels of x^2+y^2+z^2 <= 4; MATLAB's '<': 1 adds nothing, 2 gives 3x3x3
    assert _set(T.expand_roi(one, 1).coords) == {(5, 6, 7), (4, 6, 7), (6, 6, 7), (5, 5, 7),
                                                 (5, 7, 7), (5, 6, 6), (5, 6, 8)}
    assert len(_set(T.expand_roi(one, 2).coords)) == 33
    assert _set(T.expand_roi(one, 1, matlab=True).coords) == {(5, 6, 7)}
    assert _set(T.expand_roi(one, 2, matlab=True).coords) == box1
    # a sphere of margin [2 2 1]: 13 voxels in its plane and one above and below; MATLAB's is a
    # flat 3x3 square
    assert len(_set(T.expand_roi(one, [2, 2, 1]).coords)) == 15
    assert _set(T.expand_roi(one, [2, 2, 1], matlab=True).coords) == \
        {(5 + a, 6 + b, 7) for a in (-1, 0, 1) for b in (-1, 0, 1)}
    # cube of half-side 1: 3x3x3 centred; MATLAB's 2x2x2 kernel adds the voxels below only
    assert _set(T.expand_roi(one, 1, "cube").coords) == box1
    assert _set(T.expand_roi(one, 1, "cube", matlab=True).coords) == \
        {(5 + a, 6 + b, 7 + c) for a in (-1, 0) for b in (-1, 0) for c in (-1, 0)}
    # disc and square in the x-y plane
    assert _set(T.expand_roi(one, 1, "square").coords) == {(5 + a, 6 + b, 7) for a in (-1, 0, 1)
                                                          for b in (-1, 0, 1)}
    assert len(_set(T.expand_roi(one, 2, "disc").coords)) == 13
    # trimming a 5x5x5 cube: a cube of half-side 1 removes one layer on every side
    cube = MatStruct(name="c", coords=np.array([[x, y, z, 1.0] for x in range(1, 6)
                                                for y in range(1, 6) for z in range(1, 6)]).T)
    inner = {(x, y, z) for x in range(2, 5) for y in range(2, 5) for z in range(2, 5)}
    assert _set(T.expand_roi(cube, -1, "cube").coords) == inner
    # (MATLAB's 2x2x2 kernel: only the upper layer goes)
    assert _set(T.expand_roi(cube, -1, "cube", matlab=True).coords) == \
        {(x, y, z) for x in range(1, 5) for y in range(1, 5) for z in range(1, 5)}
    # a sphere of margin 1 trims a layer too (a voxel goes when one of its 6 neighbours is out);
    # MATLAB's removes nothing
    assert _set(T.expand_roi(cube, -1).coords) == inner
    assert _set(T.expand_roi(cube, -1, matlab=True).coords) == _set(cube.coords)
    # MATLAB's order: find over the box, x fastest
    c = T.expand_roi(one, 2, matlab=True).coords
    np.testing.assert_array_equal(c[:, :3], [[4, 5, 6], [5, 5, 5], [6, 6, 6]])
    np.testing.assert_array_equal(T.expand_roi(one, 2).coords[:, :2], [[5, 4], [6, 5], [5, 6]])
    assert headless_ui.warnings == []


def test_zero_margins(headless_ui):
    """A margin of 0 along an axis gives the kernel no extent along it: a margin of 0 changes
    nothing; a negative margin with a 0 trims in the other axes only. MATLAB's 0 empties every
    kernel (0/0 in a sphere or disc, ones(2*0) for a cube or square): a margin of 0 empties the
    ROI, and a trim with a 0 -- which its sign check lets through -- returns the whole box."""
    cube = MatStruct(name="c", coords=np.array([[x, y, z, 1.0] for x in range(1, 6)
                                                for y in range(1, 6) for z in range(1, 6)]).T)
    all_voxels = _set(cube.coords)
    for kernel in T.EXPAND_KERNELS:
        assert _set(T.expand_roi(cube, 0, kernel).coords) == all_voxels, kernel
        assert T.expand_roi(cube, 0, kernel, matlab=True).coords.shape == (3, 0), kernel
    # [-2 -2 0]: a disc of radius 2 trims each slice down to its centre (a voxel stays when
    # every point within 2 voxels in its plane is inside); MATLAB: the 9 x 9 x 5 box
    assert _set(T.expand_roi(cube, [-2, -2, 0]).coords) == {(3, 3, z) for z in range(1, 6)}
    whole = T.expand_roi(cube, [-2, -2, 0], matlab=True)
    assert whole.coords.shape[1] == 405 and _set(whole.coords) == \
        {(x, y, z) for x in range(-1, 8) for y in range(-1, 8) for z in range(1, 6)}
    # [-1 -1 0] cube: one layer off in x and y only; MATLAB's ones(2,2,0): the 7 x 7 x 5 box
    assert _set(T.expand_roi(cube, [-1, -1, 0], "cube").coords) == \
        {(x, y, z) for x in range(2, 5) for y in range(2, 5) for z in range(1, 6)}
    assert T.expand_roi(cube, [-1, -1, 0], "cube", matlab=True).coords.shape[1] == 245
    # a disc of margin [-2 0]: a line of 5 along x; MATLAB: the box
    assert _set(T.expand_roi(cube, [-2, 0], "disc").coords) == \
        {(3, y, z) for y in range(1, 6) for z in range(1, 6)}
    assert T.expand_roi(cube, [-2, 0], "disc", matlab=True).coords.shape[1] == 9 * 5 * 5
    # positive margins with a 0 are refused for a sphere or cube (MATLAB's sign check: a 0 is
    # not positive), and for a disc or square in its plane
    for margin, kernel in (([2, 2, 0], "sphere"), ([1, 0, 1], "cube"), ([2, 0], "disc"),
                           ([0, 1], "square")):
        assert T.expand_roi(cube, margin, kernel) is None
    assert headless_ui.warnings == ["(expandROI) All elements of margin must have the same "
                                    "sign"] * 4


def test_expand_refusals_and_errors(headless_ui):
    roi = _blob(4)
    assert T.expand_roi(roi, 1, "ball") is None
    assert T.expand_roi(roi, [1, 2, 3, 4]) is None
    assert T.expand_roi(roi, [1, 2], "sphere") is None
    assert T.expand_roi(roi, [1, -1, 1]) is None
    assert T.expand_roi(roi, [2, 2, 0]) is None                  # a 0 counts as not positive
    assert headless_ui.warnings == [
        "(expandROI) unknown kernel type ball",
        "(expandROI) margin must be a 1, 2 or 3 element vector",
        "(expandROI) margin must be a 1 or 3 element vector",
        "(expandROI) All elements of margin must have the same sign",
        "(expandROI) All elements of margin must have the same sign"]
    headless_ui.calls.clear()
    # a 3-element margin of a disc: the third element ignored (MATLAB fails after its warning)
    got = T.expand_roi(roi, [1, 1, 5], "square")
    np.testing.assert_array_equal(got.coords, T.expand_roi(roi, 1, "square").coords)
    with pytest.raises(ValueError, match="incompatible sizes"):
        T.expand_roi(roi, [1, 1, 5], "square", matlab=True)
    assert headless_ui.warnings == ["(expandROI) Ignoring third element of margin"] * 2
    assert T.expand_roi(roi, 1, None).coords.shape == T.expand_roi(roi, 1, "").coords.shape
    with pytest.raises(TypeError, match="ismember"):
        T.expand_roi(roi, 1, 3.0)
    with pytest.raises(ValueError, match="whole number"):
        T.expand_roi(roi, 1.5)
    with pytest.raises(IndexError, match="no coordinates"):
        T.expand_roi(MatStruct(name="e", coords=None), 1)
    with pytest.raises(ValueError, match="there were 2 results"):
        T.expand_roi(MatStructArray([roi, _blob(5)]), 1)
    np.testing.assert_array_equal(T.expand_roi(MatStructArray([roi]), 2).coords,
                                  T.expand_roi(roi, 2).coords)
    with pytest.raises(TypeError):
        T.expand_roi(roi)                                         # (MATLAB: nargin 1)


# ==============================================================================================
# divideROI
# ==============================================================================================
@pytest.mark.parametrize("n", [(2, 1, 1), (1, 2, 1), (1, 1, 3), (2, 2, 2), (3, 2, 1), (4, 1, 2)])
@pytest.mark.parametrize("seed", [6, 7])
def test_divide_roi_is_matlabs(n, seed, headless_ui):
    roi = _blob(seed, n=41)
    c3 = roi.coords[:3]
    roi3 = roi.copy(deep=False)
    roi3.coords = c3
    parts = T.divide_roi(roi3, *n)
    want = matlab_divide(c3, *n)
    assert [p.name for p in parts] == ["%s_%03d" % (roi.name, i + 1) for i in range(len(want))]
    for p, w in zip(parts, want):
        np.testing.assert_array_equal(p.coords, w)
        assert p.color == "red" and p.xform is roi.xform
    k = 41 % (n[0] * n[1] * n[2])
    assert headless_ui.messages == ([f"(divideROI) Discarding {k} voxels in order to divide in "
                                     "equal rois"] if k else [])
    # the native ROI (4-row coordinates: MATLAB's reshape fails) gives the same parts
    native = T.divide_roi(roi, *n)
    for p, w in zip(native, want):
        np.testing.assert_array_equal(p.coords, w)
    with pytest.raises(ValueError, match="Number of elements must not change"):
        T.divide_roi(roi, *n, matlab=True)
    # matchNumberVoxels = 0: random voxels duplicated (MATLAB's rand: numpy's MT19937 stream)
    if k:
        draws = np.random.RandomState(seed).random_sample(64)
        parts0 = T.divide_roi(roi3, *n, 0, rand=lambda m: draws[:m])
        want0 = matlab_divide(c3, *n, match=0, rand_values=draws)
        for p, w in zip(parts0, want0):
            np.testing.assert_array_equal(p.coords, w)
        assert set().union(*(_set(p.coords) for p in parts0)) == _set(c3)


def test_divide_known_answer(headless_ui):
    """A 4x4x4 cube in 2x2x2: eight 2x2x2 cubes, z fastest, then y, then x."""
    cube = MatStruct(name="c", coords=np.array([[x, y, z] for x in range(1, 5)
                                                for y in range(1, 5) for z in range(1, 5)], float).T)
    parts = T.divide_roi(cube, 2, 2, 2)
    corners = [(1, 1, 1), (1, 1, 3), (1, 3, 1), (1, 3, 3), (3, 1, 1), (3, 1, 3), (3, 3, 1),
               (3, 3, 3)]
    for p, (x, y, z) in zip(parts, corners):
        assert _set(p.coords) == {(x + a, y + b, z + c) for a in (0, 1) for b in (0, 1)
                                  for c in (0, 1)}
    assert [p.name for p in parts] == [f"c_{i:03d}" for i in range(1, 9)]
    with pytest.raises(ValueError, match="NaN"):
        T.divide_roi(cube, 0, 1, 1)
    with pytest.raises(ValueError, match="real integers"):
        T.divide_roi(cube, 1.5, 1, 1)
    with pytest.raises(ValueError, match="there were 2 results"):
        T.divide_roi(MatStructArray([cube, cube]), 2, 1, 1)
    assert headless_ui.warnings == ["(divideROI) pass only one ROI at a time"]


@pytest.mark.parametrize("coords", [np.zeros((4, 0)), np.zeros((3, 0)), None])
def test_divide_an_roi_without_voxels(coords, headless_ui):
    """An ROI without voxels is skipped with a warning; MATLAB divides it into numberX*numberY*
    numberZ ROIs without voxels (unique of nothing, rem(0,n) and reshapes of no elements are
    valid -- also for 4-row coordinates)."""
    empty = MatStruct(name="e", coords=coords, color="red")
    assert T.divide_roi(empty, 2, 3, 1) is None
    assert headless_ui.warnings == ["(divideROI) ROI e has no voxels: nothing to divide, "
                                    "skipping it"]
    parts = T.divide_roi(empty, 2, 3, 1, matlab=True)
    assert [p.name for p in parts] == [f"e_{i:03d}" for i in range(1, 7)]
    assert all(p.coords.shape == (3, 0) and p.color == "red" for p in parts)
    assert empty.coords is coords                         # (the ROI given is not changed)
    assert len(headless_ui.warnings) == 1
    # the number of divisions is checked first, as MATLAB's rem and reshape do
    with pytest.raises(ValueError, match="NaN"):
        T.divide_roi(empty, 2, 0, 1)
    with pytest.raises(ValueError, match="real integers"):
        T.divide_roi(empty, 2.5, 1, 1, matlab=True)


# ==============================================================================================
# the table of functions, the arguments
# ==============================================================================================
def _preference_folder(tmp_path, monkeypatch):
    """A 'roiTransformPaths' folder (the preference patched to name it, with an empty name and a
    missing folder around it): shrinkROI.py, matlabOnly.m, expandROI.m (a registered name),
    countROI.py -- which appends 'x' to runs.txt whenever the file is run --, nodocROI.py and
    brokenROI.py. Returns (folder, the runs file)."""
    folder = tmp_path / "transforms"
    folder.mkdir()
    (folder / "shrinkROI.py").write_text(
        'def shrinkROI(roi, n=1):\n    """Shrinks."""\n    roi.coords = roi.coords[:, :int(n)]\n'
        '    return roi\n')
    (folder / "matlabOnly.m").write_text("function roi = matlabOnly(roi)\n")
    (folder / "expandROI.m").write_text("function roi = expandROI(roi)\n")   # (registered wins)
    runs = tmp_path / "runs.txt"
    (folder / "countROI.py").write_text(
        '"""The module\'s help."""\n'
        f'open({str(runs)!r}, "a").write("x")\n'
        'def countROI(roi, *args):\n    """Counts.\n\n    More text."""\n    return None\n')
    (folder / "nodocROI.py").write_text('"""Only the module says."""\ndef nodocROI(roi):\n'
                                        '    return roi\n')
    (folder / "brokenROI.py").write_text("def brokenROI(roi:\n")
    from mrpytools.core import prefs
    real = prefs.get_pref
    monkeypatch.setattr(T, "get_pref", lambda name: f",{folder},,~/nowhere"
                        if name == "roiTransformPaths" else real(name))
    return folder, runs


def test_the_table_and_the_preference_folders(tmp_path, monkeypatch, headless_ui):
    assert T.transform_function_names() == ["divideROI", "expandROI"]
    assert T.find_transform_function("expandROI") is T.expand_roi
    assert T.transform_function_help("expandROI").startswith("expandROI.m")
    assert "usage: rois = divideROI" in T.transform_function_help("divideROI")
    with pytest.raises(NameError, match="Unrecognized function or variable 'nothing'"):
        T.find_transform_function("nothing")
    folder, runs = _preference_folder(tmp_path, monkeypatch)
    assert T.transform_function_names() == ["brokenROI", "countROI", "divideROI", "expandROI",
                                            "matlabOnly", "nodocROI", "shrinkROI"]
    fn = T.find_transform_function("shrinkROI")
    assert fn(MatStruct(coords=np.ones((4, 5))), 2).coords.shape == (4, 2)
    assert T.transform_function_help("shrinkROI") == "Shrinks."
    assert T.find_transform_function("expandROI") is T.expand_roi
    with pytest.raises(RuntimeError, match="MATLAB code cannot run"):
        T.find_transform_function("matlabOnly")
    assert "MATLAB code cannot run" in T.transform_function_help("matlabOnly")
    # the help of a folder's name.py is read, not run
    assert T.transform_function_help("countROI") == "Counts.\n\nMore text."
    assert T.transform_function_help("nodocROI") == "Only the module says."
    assert T.transform_function_help("brokenROI").startswith("(transformROIs) cannot read")
    assert not runs.exists()
    # a plugin's function: one registration
    T.register_transform_function("mirrorROI", lambda roi: roi, help="Mirrors.")
    try:
        assert "mirrorROI" in T.transform_function_names(include_folders=False)
        with pytest.raises(ValueError, match="already registered"):
            T.register_transform_function("mirrorROI", lambda roi: roi)
        with pytest.raises(ValueError, match="MATLAB-style name"):
            T.register_transform_function("not a name", lambda roi: roi)
    finally:
        T.TRANSFORM_FUNCTIONS.pop("mirrorROI")


def test_a_folders_function_is_loaded_once_per_command(tmp_path, monkeypatch, headless_ui):
    """transformROIs calls the function once per ROI: a folder's name.py is run once."""
    folder, runs = _preference_folder(tmp_path, monkeypatch)
    v = make_session(str(tmp_path / "s"), [np.ones((6, 6, 4, 2), np.float32)], junk=0)
    try:
        for name in ("a", "b", "c"):
            ops.new_roi(v, name=name, xform=np.eye(4), voxel_size=[1, 1, 1],
                        coords=np.array([[1.0], [1.0], [1.0], [1.0]]))
        headless_ui.calls.clear()
        assert T.transform_rois(v, {"transformFunction": "countROI"}, [1, 2, 3]) == []
        assert runs.read_text() == "x"
        assert [m for m in headless_ui.messages if m.startswith("(transformROI) Calling")] == \
            [f"(transformROI) Calling countROI for ROI {n}" for n in "abc"]
    finally:
        close_session()


def test_parse_arguments():
    """transformROIs' parseArguments: strtok at commas; what str2num reads is code, the rest
    text (MATLAB's quotes)."""
    parsed = T.parse_arguments("2,cube,'sphere',[2 1 1],1 2,-1,pi/2,")
    assert [(type(a).__name__, str(a)) for a in parsed] == [
        ("_Code", "2"), ("str", "cube"), ("_Code", "'sphere'"), ("_Code", "[2 1 1]"),
        ("_Code", "1 2"), ("_Code", "-1"), ("_Code", "pi/2"), ("str", "")]
    assert T._function_string(parsed) == ",2,'cube','sphere',[2 1 1],1 2,-1,pi/2,'');"
    values = T._evaluate_args([parsed[i] for i in (0, 1, 2, 3, 5, 6, 7)])
    assert float(values[0]) == 2 and values[1] == "cube" and values[2] == "sphere"
    np.testing.assert_array_equal(values[3], [[2, 1, 1]])
    assert float(values[4]) == -1 and np.isclose(float(values[5]), np.pi / 2) and values[6] == ""
    with pytest.raises(Exception):
        T._evaluate_args([parsed[4]])                # '1 2' is no argument (MATLAB's eval fails)
    assert T.parse_arguments("") == [] and T.parse_arguments(None) == []
    assert [str(a) for a in T.parse_arguments(",,3")] == ["3"]      # leading commas skipped
    assert T._function_string([]) == ");"


# ==============================================================================================
# transformROIs on a session
# ==============================================================================================
BASE = np.array([[1.0, 0, 0, -1.5], [0, 1.0, 0, 2.0], [0, 0, 1.0, 0.5], [0, 0, 0, 1]])


@pytest.fixture
def tv(tmp_path, headless_ui):
    """A session with one 12 x 14 x 8 scan (2 x 2 x 3 mm) and a 1 mm base (24 x 28 x 24) whose
    sform is shifted from the scan's; two ROIs drawn on the base. What making it said is
    forgotten."""
    data = np.ones((12, 14, 8, 3), dtype=np.float32)
    v = make_session(str(tmp_path / "s"), [data], junk=0)
    pd = np.array([[1.0], [1.0], [1.0], [1.0], [1.0], [0], [0], [0]])
    hdr = MatStruct(sform44=BASE, qform44=BASE.copy(), sform_code=1.0, pixdim=pd)
    base = isbase(MatStruct(data=np.zeros((24, 28, 24)), hdr=hdr, name="anat",
                            permutationMatrix=np.eye(3), curCoords=np.array([[12.0, 14.0, 12.0]]),
                            sliceOrientation=3.0))[1]
    v.s.baseVolumes = MatStructArray([base])
    v.s.curBase = 1.0
    for seed, name in ((11, "left"), (12, "right")):
        ops.new_roi(v, name=name, coords=_blob(seed, n=30, offset=(6, 6, 6)).coords)
    view_set(v, "currentROI", 1)
    headless_ui.calls.clear()
    yield v
    close_session()


def _record(monkeypatch):
    """A registered transform function that records what it was given and returns it."""
    seen = []

    def recorder(roi, *args):
        seen.append((roi, args))
        return None
    T.register_transform_function("recordROI", recorder, replace=True)
    return seen


def test_native_expand_asks_for_a_new_name(tv, headless_ui, monkeypatch):
    v = tv
    before = view_get(v, "roiCoords", 1).copy()
    asked = []

    def rename(title, info, default):
        asked.append((title, default))
        return {"roiName": "left_big", "replace": 0}
    monkeypatch.setattr(mlr.ui, "ask_params", rename)
    names = T.transform_rois(v, {"transformFunction": "expandROI", "additionalArgs": "1,cube"},
                             [1])
    assert names == ["left_big"]
    assert asked == [("Non unique ROI name, please change", {"roiName": "left", "replace": 0})]
    assert view_get(v, "roiNames") == ["left", "right", "left_big"]
    assert view_get(v, "currentROI") == 1                         # (newROI does not select)
    want = matlab_expand(before, 1, "cube", fixed=True)
    np.testing.assert_array_equal(view_get(v, "roiCoords", 3)[:3], want)
    np.testing.assert_array_equal(view_get(v, "roiCoords", 3)[3], 1)
    np.testing.assert_array_equal(view_get(v, "roiCoords", 1), before)   # the original stays
    assert ("refresh_display", (view_get(v, "viewNum"),)) in \
        [(c.name, c.args) for c in headless_ui.calls]
    assert "(transformROI) Calling expandROI for ROI left" in headless_ui.messages


def test_replace_puts_the_new_roi_in_place(tv, headless_ui, monkeypatch):
    v = tv
    monkeypatch.setattr(mlr.ui, "ask_params", lambda t, i, d: {"roiName": d["roiName"],
                                                                "replace": 1})
    names = T.transform_rois(v, {"transformFunction": "expandROI", "additionalArgs": "2"}, [2])
    assert names == ["right"] and view_get(v, "roiNames") == ["left", "right"]
    assert view_get(v, "roiCoords", 2).shape[1] > 30
    # without an answer (no GUI: the dialog's defaults) the ROI is not added, with a warning
    monkeypatch.undo()
    assert T.transform_rois(v, {"transformFunction": "expandROI", "additionalArgs": "2"},
                            [1]) == []
    assert headless_ui.warnings[-1] == "(viewSet:newROI) ROI name left is not unique; ROI not added"


def test_divide_in_scan_and_base_space(tv, headless_ui, monkeypatch):
    v = tv
    seen = _record(monkeypatch)
    T.transform_rois(v, {"transformFunction": "recordROI", "roiSpace": "Current scan"}, [1, 2])
    for (roi, args), r in zip(seen, (1, 2)):
        coords, _ = get_roi_coordinates(v, r, None)
        np.testing.assert_array_equal(roi.coords, coords)
        np.testing.assert_array_equal(roi.xform, view_get(v, "scanXform"))
        np.testing.assert_array_equal(roi.voxelSize, view_get(v, "scanVoxelSize"))
        assert roi.sformCode == view_get(v, "scanSformCode") and args == ()
    assert headless_ui.messages[0] == ("(convertROI) Converting ROI 1:left to Current scan "
                                       "coordinate space")
    seen.clear()
    space = "Current Base (anat)"
    T.transform_rois(v, {"transformFunction": "recordROI", "roiSpace": space,
                         "additionalArgs": "3"}, [2])
    coords, _ = get_roi_coordinates(v, 2, 0, base_num=1)
    np.testing.assert_array_equal(seen[0][0].coords, coords)
    np.testing.assert_array_equal(seen[0][0].xform, view_get(v, "baseXform", 1))
    assert float(seen[0][1][0]) == 3
    # divideROI on the scan's voxels: unique names, the parts of MATLAB's division
    names = T.transform_rois(v, {"transformFunction": "divideROI", "additionalArgs": "2,1,1",
                                 "roiSpace": "Current scan"}, [1])
    assert names == ["left_001", "left_002"]
    scan_coords, _ = get_roi_coordinates(v, 1, None)
    for k, part in enumerate(matlab_divide(scan_coords, 2, 1, 1)):
        np.testing.assert_array_equal(view_get(v, "roiCoords", 3 + k)[:3], part)
        np.testing.assert_array_equal(view_get(v, "roi", 3 + k).xform, view_get(v, "scanXform"))


def test_all_at_once_and_errors_stop_the_command(tv, headless_ui, monkeypatch):
    v = tv
    seen = _record(monkeypatch)
    T.transform_rois(v, {"transformFunction": "recordROI", "passRoiMode": "All ROIs at once"},
                     [1, 2])
    assert len(seen) == 1 and isinstance(seen[0][0], MatStructArray) and len(seen[0][0]) == 2
    assert "(transformROI) Calling" not in " ".join(headless_ui.messages)
    seen.clear()
    T.transform_rois(v, {"transformFunction": "recordROI", "passRoiMode": "All ROIs at once"},
                     [2])
    assert isinstance(seen[0][0], MatStruct) and seen[0][0].name == "right"
    # expandROI of two ROIs at once fails: a warning naming the arguments, nothing installed
    assert T.transform_rois(v, {"transformFunction": "expandROI", "additionalArgs": "1,cube",
                                "passRoiMode": "All ROIs at once"}, [1, 2]) == []
    assert headless_ui.warnings[-1].startswith(
        "(transformROI) There was an error evaluating function ,1,'cube');:\nValueError:")
    # an unknown function, an argument that does not parse: the same warning
    assert T.transform_rois(v, {"transformFunction": "noSuchFunction"}, [1]) == []
    assert "Unrecognized function or variable 'noSuchFunction'" in headless_ui.warnings[-1]
    assert T.transform_rois(v, {"transformFunction": "expandROI", "additionalArgs": "1 2"},
                            [1]) == []
    assert view_get(v, "roiNames") == ["left", "right"]
    # an ROI without voxels: divideROI skips it with a warning and the command goes on with the
    # next ROI (MATLAB divides it into two ROIs without voxels, which it installs)
    ops.new_roi(v, name="empty")
    names = T.transform_rois(v, {"transformFunction": "divideROI", "additionalArgs": "2,1,1"},
                             [1, 3, 2])
    assert names == ["left_001", "left_002", "right_001", "right_002"]
    assert ("(divideROI) ROI empty has no voxels: nothing to divide, skipping it"
            in headless_ui.warnings)
    T.register_transform_function(
        "divideROI", lambda roi, *a: T.divide_roi(roi, *a, matlab=True), replace=True)
    assert T.transform_rois(v, {"transformFunction": "divideROI", "additionalArgs": "2,1,1"},
                            [3]) == ["empty_001", "empty_002"]
    assert [view_get(v, "roiCoords", n).shape[1] for n in (8, 9)] == [0, 0]
    # an error stops the command: what the calls before it returned stays installed, the ROIs
    # after it are not passed
    calls = []

    def fails_second(roi, *args):
        calls.append(roi.name)
        if len(calls) == 2:
            raise RuntimeError("the second call fails")
        out = roi.copy(deep=False)
        out.name = roi.name + "_x"
        return out
    T.register_transform_function("failSecond", fails_second)
    assert T.transform_rois(v, {"transformFunction": "failSecond"}, [1, 2, 3]) == ["left_x"]
    assert calls == ["left", "right"]
    assert headless_ui.warnings[-1].endswith("RuntimeError: the second call fails")
    with pytest.raises(ValueError, match="unknown roiSpace"):
        T.transform_rois(v, {"transformFunction": "expandROI", "roiSpace": "Talairach"}, [1])
    with pytest.raises(ValueError, match="there is no ROI 99"):
        T.transform_rois(v, {"transformFunction": "expandROI"}, [99])


def test_the_dialog(tv, headless_ui, monkeypatch):
    v = tv
    asked = {}

    def dialog(title, info, defaults=None, **k):
        asked["title"], asked["info"] = title, info
        return {"transformFunction": "User Defined", "customTransformFunction": "divideROI",
                "passRoiMode": "One ROI at a time", "roiSpace": "Native",
                "additionalArgs": "1,1,2", "printHelp": 0}
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    picked = []
    monkeypatch.setattr(mlr.ui, "select_from_list",
                        lambda title, items, pre=None, **k: picked.append((title, items, pre))
                        or [2])
    assert T.transform_rois_command(v) == ["right_001", "right_002"]
    assert asked["title"] == "Choose an ROI transformation function"
    rows = {r[0]: r for r in asked["info"]}
    assert list(rows) == ["transformFunction", "customTransformFunction", "passRoiMode",
                          "roiSpace", "additionalArgs", "printHelp"]
    assert rows["transformFunction"][1] == ["User Defined", "divideROI", "expandROI"]
    assert rows["roiSpace"][1] == ["Native", "Current scan", "Current Base (anat)"]
    assert rows["passRoiMode"][1] == ["One ROI at a time", "All ROIs at once"]
    assert rows["printHelp"][1:4] == [0, "type=pushbutton", "callback"]
    assert picked == [("Choose ROIs", ["left", "right", "All"], [1])]
    # 'All' (the item after the four ROIs) chooses every ROI; Cancel in either dialog ends the
    # command
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda *a, **k: [5])
    seen = _record(monkeypatch)
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: {
        "transformFunction": "recordROI", "customTransformFunction": "", "passRoiMode":
        "One ROI at a time", "roiSpace": "Native", "additionalArgs": ""})
    assert T.transform_rois(v) == [] and [r.name for r, _ in seen] == ["left", "right",
                                                                      "right_001", "right_002"]
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda *a, **k: None)
    assert T.transform_rois(v) is None
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: None)
    assert T.transform_rois(v) is None


def test_the_help_button(headless_ui):
    T._print_help({"transformFunction": "User Defined"})
    assert headless_ui.warnings == ["(transformROIs) Please select a combination function"]
    T._print_help({"transformFunction": "expandROI"})
    call = headless_ui.calls_to("text_window")[-1]
    assert call.args[0] == T.EXPAND_HELP.strip() and call.kwargs["title"] == "Help: expandROI"
    T.register_transform_function("silentROI", lambda roi: roi, help="")
    try:
        T._print_help({"transformFunction": "silentROI"})
        assert headless_ui.warnings[-1] == "(transformROIs) No help available"
    finally:
        T.TRANSFORM_FUNCTIONS.pop("silentROI")


def test_no_rois_and_no_base(tmp_path, monkeypatch, headless_ui):
    v = make_session(str(tmp_path / "s"), [np.ones((4, 5, 3, 2), np.float32)], junk=0)
    try:
        monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: {
            "transformFunction": "expandROI", "customTransformFunction": "", "passRoiMode":
            "One ROI at a time", "roiSpace": "Native", "additionalArgs": "1"})
        assert T.transform_rois(v) is None
        assert headless_ui.warnings[-1] == "(selectInList) No ROIs found!"
        ops.new_roi(v, name="r", xform=np.eye(4), voxel_size=[1, 1, 1],
                    coords=np.array([[1.0], [1.0], [1.0], [1.0]]))
        with pytest.raises(RuntimeError, match="No base anatomy"):
            T.transform_rois(v, {"transformFunction": "expandROI", "roiSpace": "Current Base ()"},
                             [1])
    finally:
        close_session()


def test_the_menu_item(monkeypatch):
    e = R.menu_entry("transformRoiMenuItem")
    assert e.path == "/ROI/Transform" and e.title == "Transform ROIs" and R.entry_enabled(e)
    calls = []
    monkeypatch.setattr(T, "transform_rois", lambda v, *a: calls.append(v) or ["a", "b"])
    assert e.call("view") == ["a", "b"] and calls == ["view"]
    assert e.done_text(["a", "b"]) == "Installed ROIs: a, b"
    assert e.done_text(["a"]) == "Installed ROI: a"
    assert e.done_text([]) is None and e.done_text(None) is None


# ==============================================================================================
# the example session (read only)
# ==============================================================================================
@pytest.fixture
def example(session_dir, monkeypatch):
    from mrpytools.io.anat import load_anat
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    v = new_view()
    view_set(v, "curGroup", "Averages")
    lv = matfile.loadmat(os.path.join(session_dir, "mrLastView.mat"), variable_names=["view"])
    view_set(v, "newROI", as_list(lv["view"].ROIs)[0])
    view_set(v, "currentROI", 1)
    load_anat(v, "anat01_mr_0050.nii")
    yield v
    close_session()


@pytest.mark.session
def test_example_session_lv1(example, headless_ui):
    """lV1 of mrLastView.mat: expandROI as MATLAB's arithmetic gives it, and divideROI in the
    Averages scan's space (four parts of equal size that make up the scan's voxels)."""
    v = example
    roi = view_get(v, "roi", 1)
    assert roi.name == "lV1" and roi.coords.shape == (4, 1379)
    for margin, kernel in ((2, "sphere"), (1, "cube"), (-1, "sphere"), (-2, "disc")):
        np.testing.assert_array_equal(T.expand_roi(roi, margin, kernel, matlab=True).coords,
                                      matlab_expand(roi.coords, margin, kernel))
    names = T.transform_rois(v, {"transformFunction": "divideROI", "additionalArgs": "2,2,1",
                                 "roiSpace": "Current scan"}, [1])
    assert names == ["lV1_001", "lV1_002", "lV1_003", "lV1_004"]
    scan_coords, _ = get_roi_coordinates(v, 1, None)
    parts = [view_get(v, "roiCoords", n) for n in range(2, 6)]
    n = scan_coords.shape[1] // 4
    assert all(p.shape == (4, n) for p in parts)
    assert set().union(*(_set(p) for p in parts)) <= _set(scan_coords)
    for p, w in zip(parts, matlab_divide(scan_coords, 2, 2, 1)):
        np.testing.assert_array_equal(p[:3], w)
