"""Unit tests for the reference renderer (mrpytools.render): MATLAB primitives, blending, ROI
outlines, and smoke tests on the example session. The pixel comparison with MATLAB is in
tests/test_phase2_reference.py."""

from test_interrogators import sess  # noqa: F401
from test_roi import rv  # noqa: F401
import numpy as np
import pytest

from mrpytools.render.display import blend
from mrpytools.render.imgproc import (conv2_same, gaussian_kernel_2d, interp2, interp3, matlab_gray,
                                      mr_im_rotate, mround, rescale2rgb)
from mrpytools.render.rois import mr_sub2ind, roi_lines, xform_roi_coords


# ---------------------------------------------------------------------------- primitives
def test_mround_half_away_from_zero():
    np.testing.assert_array_equal(mround([0.5, 1.5, 2.5, -0.5, -2.5, 2.4]), [1, 2, 3, -1, -3, 2])
    assert np.isnan(mround(np.nan))


def test_interp2_nearest_linear_extrap():
    A = np.array([[1.0, 2, 3], [4, 5, 6]])
    # x = column, y = row
    assert interp2(A, 2, 1, "nearest") == 2
    assert interp2(A, 2.5, 1, "nearest") == 3                 # ties go up
    assert interp2(A, 1.5, 1.5, "linear") == pytest.approx(3.0)
    assert interp2(A, 3, 2, "linear") == 6                    # upper edge inside
    C = np.array([[1.0, 2, 3], [4, 5, 6], [7, 8, np.nan]])
    np.testing.assert_array_equal(interp2(C, [1, 2, 3, 2], [2, 2, 2, 3], "linear"), [4, 5, 6, 8])  # MATLAB
    assert np.isnan(interp2(A, 3.01, 2, "linear"))
    assert interp2(A, 0.9, 1, "nearest", 0) == 0              # outside [1, n] -> extrap
    B = A.copy(); B[0, 0] = np.nan
    assert np.isnan(interp2(B, 1.5, 1.5, "linear"))           # NaN corner propagates (non-zero weight)


def test_interp3():
    V = np.arange(24, dtype=float).reshape((2, 3, 4), order="F")
    # interp3(V, x=col, y=row, z=page)
    assert interp3(V, 2, 1, 3, "nearest") == V[0, 1, 2]
    assert interp3(V, 1.5, 1.5, 1.5, "linear") == pytest.approx(V[:, :2, :2].mean())
    assert np.isnan(interp3(V, 4, 1, 1, "linear"))
    C = V * np.exp(1j)
    assert interp3(C, 2, 2, 2, "linear") == pytest.approx(V[1, 1, 1] * np.exp(1j))


@pytest.mark.parametrize("shape", [(176, 256), (5, 7), (7, 7), (4, 6)])
def test_rotate_90_is_rot90(shape):
    A = np.random.default_rng(1).standard_normal(shape)
    np.testing.assert_array_equal(mr_im_rotate(A, 90, "nearest", "loose"), np.rot90(A, 1))


def test_rotate_crop_keeps_size_and_mask():
    A = np.ones((9, 9))
    B = mr_im_rotate(A, 30, "bilinear", "crop")
    assert B.shape == (9, 9)
    assert B[4, 4] == pytest.approx(1.0)
    assert B[0, 0] == 0                                        # corner rotated out -> extrap 0


def test_conv2_same_matches_full_convolution():
    rng = np.random.default_rng(2)
    A = rng.standard_normal((6, 5))
    for K in (np.ones((4, 4)), rng.standard_normal((3, 2)), gaussian_kernel_2d(3)):
        full = np.zeros((A.shape[0] + K.shape[0] - 1, A.shape[1] + K.shape[1] - 1))
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                full[i:i + K.shape[0], j:j + K.shape[1]] += A[i, j] * K
        r0, c0 = K.shape[0] // 2, K.shape[1] // 2
        np.testing.assert_allclose(conv2_same(A, K), full[r0:r0 + 6, c0:c0 + 5], atol=1e-12)


def test_gaussian_kernel():
    k = gaussian_kernel_2d(3)
    assert k.shape == (7, 7) and k.sum() == pytest.approx(1) and np.argmax(k) == 24


def test_rescale2rgb():
    cmap = matlab_gray(256)
    rgb = rescale2rgb(np.array([[0.0, 0.5, 1.0, np.nan, 2.0, -1.0]]), cmap, [0, 1])
    np.testing.assert_allclose(rgb[0, :, 0], [0, 128 / 255, 1, 0, 1, 0])   # round(127.5)=128
    np.testing.assert_allclose(rescale2rgb(np.array([[3.0]]), cmap, [2, 2]), 2.0)  # constant clip(2)
    g = rescale2rgb(np.array([[0.25]]), cmap, [0, 1], gamma=0.5)
    assert g[0, 0, 0] == pytest.approx(mround(255 * 0.5) / 255)


# ---------------------------------------------------------------------------- blending
def test_additive_single_overlay_equals_alpha_blend():
    rng = np.random.default_rng(3)
    base = rng.random((4, 5, 3))
    rgb = rng.random((4, 5, 3, 1))
    a = np.repeat(rng.random((4, 5, 1, 1)), 3, axis=2)
    np.testing.assert_allclose(blend(base, rgb, a, "Additive"), blend(base, rgb, a, "Alpha blend"))


def test_additive_closed_form_and_commutative():
    rng = np.random.default_rng(4)
    base = rng.random((3, 3, 3))
    rgb = rng.random((3, 3, 3, 3))
    a = np.repeat(rng.random((3, 3, 1, 3)), 3, axis=2)
    out = blend(base, rgb, a, "Additive")
    P = a * rgb
    closed = (1 - np.prod(1 - P, axis=3)) + np.prod(1 - a, axis=3) * base
    np.testing.assert_allclose(out, closed, atol=1e-12)
    np.testing.assert_allclose(out, blend(base, rgb[:, :, :, ::-1], a[:, :, :, ::-1], "Additive"), atol=1e-12)


# ---------------------------------------------------------------------------- ROIs
def test_mr_sub2ind():
    np.testing.assert_array_equal(mr_sub2ind([3, 4], [1, 3, 0], [1, 2, 1])[:2], [1, 6])
    assert np.isnan(mr_sub2ind([3, 4], [0], [1])[0])
    assert mr_sub2ind([2, 3, 4], [2], [3], [4])[0] == 24


def test_colon_matches_matlab_length():
    """xformROIcoords' sub-voxel offsets -.5+1/(2s):1/s:.5-1/(2s) are MATLAB's colon (mlab.mcolon:
    the module's own copy is gone; its middle offset for s = 3 was -5.6e-17 where MATLAB's colon
    gives (a+c)/2 = 0)."""
    import mrpytools.render.rois as R
    from mrpytools.mlab import mcolon
    assert not hasattr(R, "_colon")
    for s in (1, 3, 5, 9):
        vals = mcolon(-.5 + 1 / (2 * s), 1 / s, .5 - 1 / (2 * s)).ravel()
        assert len(vals) == s and vals[0] == pytest.approx(-.5 + 1 / (2 * s))
        assert vals[-1] == pytest.approx(.5 - 1 / (2 * s))
    assert mcolon(-.5 + 1 / 6, 1 / 3, .5 - 1 / 6)[0, 1] == 0.0


def test_roi_lines_single_pixel_and_perimeter():
    one = roi_lines([2], [3], [5, 5], perimeter=False)
    assert one.x.shape == (2, 4)
    # vertical edges at columns 2.5 and 3.5 (rows 1.5..2.5), horizontal at rows 1.5 and 2.5
    segs = {tuple(np.round(np.r_[one.x[:, k], one.y[:, k]], 2)) for k in range(4)}
    assert (2.5, 2.5, 1.5, 2.5) in segs and (3.5, 3.5, 1.5, 2.5) in segs
    two_all = roi_lines([2, 2], [3, 4], [5, 5], perimeter=False)
    two_per = roi_lines([2, 2], [3, 4], [5, 5], perimeter=True)
    # all: shared edge kept once; perimeter: shared edge dropped; collinear edges merged
    assert two_all.x.shape[1] == 5 and two_per.x.shape[1] == 4
    assert roi_lines([], [], [5, 5], True).x is None


def test_xform_roi_coords_identity_and_resample():
    c = np.array([[3.0, 3, 4], [5, 5, 5], [7, 7, 7], [1, 1, 1]])
    out = xform_roi_coords(c, np.eye(4), [1, 1, 1], [1, 1, 1])
    assert out.shape == (4, 2)                                 # duplicates removed
    # 2 mm ROI voxel centred at 5 -> 1 mm base voxels around 10: volume preserved (8 voxels),
    # the best-covered ones = centre + 6 face neighbours + 1 edge voxel (stable tie order)
    big = xform_roi_coords(np.array([[5.0], [5], [5], [1]]), np.diag([2.0, 2, 2, 1]), [2, 2, 2], [1, 1, 1])
    assert big.shape[1] == 8
    vox = set(map(tuple, big[:3].T.astype(int)))
    assert (10, 10, 10) in vox and all(9 <= c <= 11 for p in vox for c in p)
    faces = {(10 + d * (k == 0), 10 + d * (k == 1), 10 + d * (k == 2)) for k in range(3) for d in (-1, 1)}
    assert faces <= vox


# ---------------------------------------------------------------------------- session smoke tests
@pytest.mark.session
def test_session_render_each_base_type(session_dir, monkeypatch):
    from mrpytools.core.lastview import mr_open_window
    from mrpytools.core.mlr import mlr, open_session
    from mrpytools.core.view import view_set
    from mrpytools.render.display import refresh_display
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    try:
        v = mr_open_window()
        out = refresh_display(v)                               # flat
        assert out.img.shape == (361, 361, 3) and 0 <= out.img.min() and out.img.max() <= 1
        assert out.base.coords.shape == (361, 361, 3, 11)
        assert out.roi[0].lines.x.shape[0] == 2 and out.roi[0].lines.x.shape[1] > 0
        view_set(v, "curBase", 1)                              # surface
        out = refresh_display(v)
        assert out.img.shape == (1, 140663, 3) and out.roi[0].overlayImage.shape == (140663, 3)
        view_set(v, "curBase", 5)                              # volume
        view_set(v, "sliceOrientation", 2)
        view_set(v, "rotate", 90)
        out = refresh_display(v)
        assert out.img.shape == (204, 168, 3)
    finally:
        mlr.reset()


# ---------------------------------------------------------------------------- edge (gyrus/sulcus boundary)
def test_edge_sobel_properties():
    from mrpytools.render.imgproc import edge_sobel
    a = np.zeros((20, 20), bool)
    a[7:14, 7:14] = True
    e = edge_sobel(a)
    assert e.any() and not e[9:12, 9:12].any() and not e[:5].any() and not e[:, :5].any()   # thin ring at the boundary
    ys, xs = np.nonzero(e)
    assert ys.min() >= 6 and ys.max() <= 14 and xs.min() >= 6 and xs.max() <= 14
    assert np.array_equal(edge_sobel(~a), e)                    # same band for the complement
    assert not edge_sobel(np.ones((10, 10), bool)).any() and not edge_sobel(np.zeros((10, 10), bool)).any()
    b = np.zeros((15, 15), bool)
    b[:5] = True
    eb = edge_sobel(b)
    assert eb[3:7].any() and not eb[0].any() and not eb[-1].any()   # border ring is never an edge
    assert not edge_sobel(np.zeros((2, 5), bool)).any()


def test_mr_im_rotate_matches_the_unplanned_reference():
    """mrImRotate caches its sample grid and gather indices per (shape, angle, bbox). The result
    must stay bit-identical to computing them on every call, including NaN handling and .5 ties."""
    from mrpytools.render.imgproc import interp2, mr_im_rotate

    def reference(A, rotate, interp_method="nearest", bbox="loose", extrapval=0.0):
        A = np.asarray(A, dtype=float)
        if A.ndim == 1:
            A = A.reshape(1, -1)
        orig = np.array(A.shape[:2])
        margin = None
        if bbox == "loose":
            margin = np.ceil((max(orig) * np.sqrt(2) - orig) / 2).astype(np.int64)
            padded = extrapval * np.ones(tuple(margin * 2 + orig))
            padded[margin[0]:margin[0] + orig[0], margin[1]:margin[1] + orig[1]] = A
            A = padded
        nr, nc = A.shape
        x1, y1 = np.meshgrid(np.arange(1, nc + 1, dtype=float), np.arange(1, nr + 1, dtype=float))
        x0, y0, th = (nc + 1) / 2, (nr + 1) / 2, rotate / 180 * np.pi
        x2 = np.cos(th) * (x1 - x0) - np.sin(th) * (y1 - y0) + x0
        y2 = np.sin(th) * (x1 - x0) + np.cos(th) * (y1 - y0) + y0
        if bbox == "loose":
            ox, oy = x2 - margin[1], y2 - margin[0]
            outside = (ox < 0.5) | (ox > orig[1] + 0.5) | (oy < 0.5) | (oy > orig[0] + 0.5)
            x2 = x2[np.ix_(np.any(~outside, axis=1), np.any(~outside, axis=0))]
            y2 = y2[np.ix_(np.any(~outside, axis=1), np.any(~outside, axis=0))]
        return interp2(A, x2, y2, interp_method, extrapval)

    rng = np.random.default_rng(0)
    for shape in [(7, 9), (20, 20), (13, 31), (1, 5), (64, 48)]:
        A = rng.random(shape)
        A[rng.random(shape) < 0.1] = np.nan                   # NaNs must propagate identically
        for rot in (0, 45, 90, 13.7, 180, 270, -30, 360):
            for bbox in ("loose", "crop"):
                for method, extrap in (("nearest", 0.0), ("nearest", np.nan),
                                       ("bilinear", 0.0), ("bilinear", np.nan)):
                    got = mr_im_rotate(A, rot, method, bbox, extrap)
                    want = reference(A, rot, method, bbox, extrap)
                    assert got.shape == want.shape, (shape, rot, bbox, method)
                    np.testing.assert_array_equal(got, want, err_msg=f"{shape} {rot} {bbox} {method}")


def test_compute_base_cache_follows_its_inputs(rv):  # noqa: F811
    """compute_base is memoised so that overlay edits don't redo it. Anything it actually reads
    -- the slice, the rotation, the base clip/gamma and the base data -- must still get through."""
    import mrpytools.render.base as B
    from mrpytools.core.view import view_get
    v = rv
    shape = np.shape(v.s.baseVolumes[0].data)                      # the fixture's base is all zeros
    v.s.baseVolumes[0].data = np.arange(np.prod(shape), dtype=float).reshape(shape)
    v.s.baseVolumes[0].clip = np.array([[0.0, float(np.prod(shape) - 1)]])
    B._BASE_CACHE.clear()
    first = B.compute_base(v, 1, 2, 3, 0.0)
    assert B._BASE_CACHE
    assert B.compute_base(v, 1, 2, 3, 0.0) is first                 # warm hit

    def fresh(*a):
        B._BASE_CACHE.clear()
        return B.compute_base(v, *a)

    for args in ((1, 3, 3, 0.0), (1, 2, 1, 0.0), (1, 2, 3, 30.0)):   # slice, orientation, rotation
        cached, uncached = B.compute_base(v, *args), fresh(*args)
        np.testing.assert_array_equal(np.asarray(cached.RGB, float), np.asarray(uncached.RGB, float))
        assert not np.array_equal(np.asarray(cached.RGB, float), np.asarray(first.RGB, float))

    clip = np.ravel(np.asarray(view_get(v, "baseClip", 1), dtype=float))
    v.s.baseVolumes[0].clip = np.array([[clip[0], (clip[0] + clip[1]) / 2]])
    clipped = B.compute_base(v, 1, 2, 3, 0.0)
    assert not np.array_equal(np.asarray(clipped.RGB, float), np.asarray(first.RGB, float)), \
        "stale cache: the new base clip was ignored"
    np.testing.assert_array_equal(np.asarray(clipped.RGB, float),
                                  np.asarray(fresh(1, 2, 3, 0.0).RGB, float))

    v.s.baseVolumes[0].gamma = 0.4
    gamma = B.compute_base(v, 1, 2, 3, 0.0)
    assert not np.array_equal(np.asarray(gamma.RGB, float), np.asarray(clipped.RGB, float)), \
        "stale cache: the new gamma was ignored"


def test_compute_base_entry_holds_every_array_whose_id_is_in_its_key(rv):  # noqa: F811
    """An id() in a memo key is only safe while the entry holds the object: once it is freed, a
    new array at the same address would hit the stale entry. compute_base keys on the cortical
    depth coords as well as the base data, but held only the data until 2026-11-24."""
    import mrpytools.render.base as B
    from mrpytools.core.view import view_get
    from mrpytools.io.matfile import MatStructArray
    from test_roi import _flat_base_on_scan_grid
    v = rv
    flat, _ = _flat_base_on_scan_grid()
    v.s.baseVolumes = MatStructArray([flat])
    v.s.curBase = 1.0
    B._BASE_CACHE.clear()
    B.compute_base(v, 1, 1, 3, 0.0)
    (entry,) = B._BASE_CACHE.values()
    coords = view_get(v, "baseCoordMap", 1).coords        # the depth-coords memo's array
    assert any(x is coords for x in entry) and any(x is view_get(v, "baseData", 1) for x in entry)


def test_set_range_to_max_around_zero_scales_each_overlay_by_its_own_values(rv):  # noqa: F811
    """computeOverlay.m's setRangeToMaxAroundZero takes max(abs(overlayIm(mask))), which reads
    overlay 1's image whichever overlay it scales; the port uses each overlay's own values
    (docs/differences.md, "Fixed on purpose")."""
    from mrpytools.core.view import view_set
    from mrpytools.io.matfile import as_list
    from mrpytools.render.display import refresh_display
    v = rv
    ovs = as_list(v.s.analyses[0].overlays)
    shape = np.shape(np.asarray(ovs[0].data[0, 0]))
    rng = np.random.default_rng(3)
    co, amp = rng.uniform(0.0, 0.5, shape), rng.uniform(-3.0, 3.0, shape)
    for o, d, clip in ((ovs[0], co, [0.0, 1.0]), (ovs[1], amp, [-10.0, 10.0])):
        cell = np.empty((1, 1), dtype=object)
        cell[0, 0] = d
        o.data, o.clip, o.range = cell, np.array([clip]), np.array([clip])
    ovs[1].colormapType = "setRangeToMaxAroundZero"
    view_set(v, "curOverlay", [1, 2])
    out = refresh_display(v)
    cr = np.asarray(out.overlays.colorRange, dtype=float)
    m = np.abs(amp[:, :, 1]).max()                     # the displayed slice is z = 2
    np.testing.assert_allclose(cr[1], [-m, m])
    assert m > 1.0                                     # overlay 1's values (<= 0.5) would not do


def test_cortical_depths_are_matlabs_colon(monkeypatch):
    """refreshMLRDisplay.m:303-304 selects the depth bins of the view's cortical depth range from
    ``corticalDepths = 0:1/(corticalDepthBins-1):1`` -- MATLAB's colon (render/basespace.py
    flat_depths, getBaseSpaceOverlay's grid) -- within +-eps. The colon's 0.6666666666666667
    (counted back from 1) is not k/(bins-1)'s 0.6666666666666666 (the port's grid until
    2026-12-16): a depth 2 ulps below 2/3 picks no bin in MATLAB, and picked the third here.
    Away from such ties the two grids select the same bins."""
    from mrpytools.mlab import mcolon
    from mrpytools.render import basespace, overlay
    np.testing.assert_array_equal(basespace.flat_depths(4), mcolon(0, 1 / 3, 1))
    np.testing.assert_array_equal(basespace.flat_depths(1), [[0.0]])          # 0:Inf:1
    depth = {"value": None}
    monkeypatch.setattr(overlay, "_pref", lambda name: 4)
    monkeypatch.setattr(overlay, "_vg", lambda v, what, base: depth["value"])
    eps = np.finfo(float).eps
    for value, want in (([0.6666666666666664] * 2, [False] * 4),
                        ([1 / 3, 1.0], [False, True, True, True]),
                        ([0.5, 0.5], [False] * 4), ([0.0, 0.0], [True, False, False, False])):
        depth["value"] = np.array([value])
        assert overlay._depth_selection(None, 1, 4).tolist() == want, value
    old = np.arange(4) / 3                                     # (the grid before)
    assert ((old >= 0.6666666666666664 - eps) & (old <= 0.6666666666666664 + eps)).tolist() == [
        False, False, True, False]
