"""Tests for mrAlign's image (align/display.py: refreshAlignDisplay.m).

The port is compared with a literal transcription of refreshAlignDisplay.m written here in
MATLAB's own steps -- meshgrid in MATLAB's x/y order, the coordinates as a 4 x N matrix
multiplied by the transform and reshaped column-major, interp3 as a loop of scalar trilinear
interpolations (all eight corners: what interp3 does with a NaN corner of weight 0 only MATLAB's
output settles, so the transcription is compared only where that does not matter), ``max(1,
min(indices, N))`` with NaN-ignoring min/max (np.fmin / np.fmax are MATLAB's), the alpha map with
repmat, the per-channel transpose loop, flipud -- and with what the image must show by
construction (an identity alignment shows the inplanes' own voxels; NaN in the volume is white; a
constant clip is white; a singular xform shows the destination alone). The MATLAB comparison is
tests/test_align_display_reference.py (validation/mraligndisplay_check.m)."""

import time
import warnings

import numpy as np
import pytest

from mrpytools import mlab
from mrpytools.align import display as D
from mrpytools.align.state import new_state


# ==============================================================================================
# a literal transcription of refreshAlignDisplay.m
# ==============================================================================================
def _mround(x):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _ml_rescale2rgb(image, cmap, clip):
    image = np.array(image, dtype=float)
    clipMin, clipMax = float(clip[0]), float(clip[1])
    image[image < clipMin] = clipMin
    image[image > clipMax] = clipMax
    with np.errstate(invalid="ignore", divide="ignore"):
        indices = _mround(255 * (image - clipMin) / (clipMax - clipMin)) + 1
    indices = np.fmax(1, np.fmin(indices, cmap.shape[0]))      # MATLAB's max/min skip NaN
    k = indices.ravel(order="F").astype(int) - 1
    r = cmap[k, 0].reshape(image.shape, order="F")
    g = cmap[k, 1].reshape(image.shape, order="F")
    b = cmap[k, 2].reshape(image.shape, order="F")
    return np.stack([r, g, b], axis=2)


def _ml_interp3_point(V, X, Y, Z):
    """interp3(V, X, Y, Z, 'linear', NaN) at one point (X: column, Y: row): NaN outside [1, n]
    (a point on the last voxel is inside), else the trilinear sum over all eight corners, each
    weighted by the product of its distances, nothing left out.

    Independent of the port's NaN rule on purpose: a NaN corner of weight 0 (a point on the grid
    beside a NaN voxel) makes this sum NaN, while the port leaves such a corner out
    (render/imgproc.py interp3, the rule measured for interp2). Which of the two MATLAB's interp3
    does only MATLAB's own output settles -- tests/test_align_display_reference.py, case
    'nan_inplane' (validation/mraligndisplay_check.m). The tests here compare with this
    transcription only where the two rules agree: inplanes without NaN
    (test_matches_transcription asserts it), or NaN voxels with every point between the grid's
    nodes (test_nan_inplane_between_the_grid)."""
    nr, nc, npg = V.shape
    if not (1 <= X <= nc and 1 <= Y <= nr and 1 <= Z <= npg):
        return np.nan
    r0 = min(int(np.floor(Y)), nr - 1) if nr > 1 else 1
    c0 = min(int(np.floor(X)), nc - 1) if nc > 1 else 1
    p0 = min(int(np.floor(Z)), npg - 1) if npg > 1 else 1
    ty, tx, tz = Y - r0, X - c0, Z - p0
    total = 0.0
    for dr, wr in ((0, 1 - ty), (1, ty)):
        for dc, wc in ((0, 1 - tx), (1, tx)):
            for dp, wp in ((0, 1 - tz), (1, tz)):
                total += wr * wc * wp * V[min(r0 + dr, nr) - 1, min(c0 + dc, nc) - 1,
                                          min(p0 + dp, npg) - 1]
    return total


def _ml_transform_inplanes(inplanes, volSize, xform, sliceOrientation, slice_):
    shiftXform = np.eye(4)
    shiftXform[:3, 3] = -1
    xform = np.linalg.inv(shiftXform) @ np.linalg.inv(xform) @ shiftXform
    xform = 1e-7 * _mround(1e7 * xform)
    if sliceOrientation == 1:
        x = slice_ * np.ones((volSize[1], volSize[2]))
        z, y = np.meshgrid(np.arange(1, volSize[2] + 1), np.arange(1, volSize[1] + 1))
    elif sliceOrientation == 2:
        y = slice_ * np.ones((volSize[0], volSize[2]))
        z, x = np.meshgrid(np.arange(1, volSize[2] + 1), np.arange(1, volSize[0] + 1))
    else:
        z = slice_ * np.ones((volSize[0], volSize[1]))
        y, x = np.meshgrid(np.arange(1, volSize[1] + 1), np.arange(1, volSize[0] + 1))
    dims = x.shape
    numPixels = x.size
    coords = np.vstack([x.reshape(1, numPixels, order="F"), y.reshape(1, numPixels, order="F"),
                        z.reshape(1, numPixels, order="F"), np.ones((1, numPixels))])
    coordsXform = xform @ coords
    xi = coordsXform[0].reshape(dims, order="F")
    yi = coordsXform[1].reshape(dims, order="F")
    zi = coordsXform[2].reshape(dims, order="F")
    out = np.empty(dims)
    for i in range(dims[0]):
        for j in range(dims[1]):
            out[i, j] = _ml_interp3_point(inplanes, yi[i, j], xi[i, j], zi[i, j])
    return out


def _ml_refresh(state):
    """refreshAlignDisplay.m, statement by statement."""
    if state.volume is None:
        return None
    xform = state.gui_xform @ state.xform
    sliceOrientation = state.slice_orientation
    sliceNum = state.coords[sliceOrientation - 1]
    alpha = state.gui.alpha
    V = state.volume
    if sliceOrientation == 1:
        base = V[sliceNum - 1, :, :]
    elif sliceOrientation == 2:
        base = V[:, sliceNum - 1, :]
    else:
        base = V[:, :, sliceNum - 1]
    baseRGB = _ml_rescale2rgb(base, state.base_cmap, state.volume_clip)
    overlayRGB = None
    if state.inplanes is not None:
        overlay = _ml_transform_inplanes(state.inplanes, V.shape, xform, sliceOrientation,
                                         sliceNum)
        overlayRGB = _ml_rescale2rgb(overlay, state.overlay_cmap, state.inplanes_clip)
    if state.gui.overlay:
        if overlayRGB is not None:
            alphaMap = np.repeat((alpha * ~np.isnan(overlay))[:, :, None], 3, axis=2)
            img = (1 - alphaMap) * baseRGB + alphaMap * overlayRGB
        else:
            img = baseRGB
    else:
        img = baseRGB
    if state.gui.transpose:
        imgSize = img.shape
        imgTranspose = np.zeros((imgSize[1], imgSize[0], imgSize[2]))
        for c in range(3):
            imgTranspose[:, :, c] = img[:, :, c].T
        img = imgTranspose
    if state.gui.flip:
        img = np.flipud(img)
    return img


# ==============================================================================================
# fixtures
# ==============================================================================================
def _state(shape=(14, 16, 12), ishape=(11, 13, 7), seed=3, *, inplanes=True):
    rng = np.random.default_rng(seed)
    s = new_state()
    s.volume = np.round(rng.normal(500, 150, shape))
    s.volume_clip = np.array([250.0, 800.0])
    if inplanes:
        s.inplanes = np.round(rng.normal(300, 80, ishape))
        s.inplanes_clip = np.array([150.0, 450.0])
    s.coords = [5, 7, 4]
    return s


def _rot(axis, deg):
    a = np.deg2rad(deg)
    c, s_ = np.cos(a), np.sin(a)
    m = np.eye(4)
    i, j = [(1, 2), (0, 2), (0, 1)][axis]
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s_, s_, c
    return m


CASES = [
    dict(so=1, alpha=1.0),
    dict(so=2, alpha=0.5),
    dict(so=3, alpha=0.5, transpose=True),
    dict(so=3, alpha=1.0, flip=True),
    dict(so=1, alpha=0.3, transpose=True, flip=True),
    dict(so=2, alpha=0.7, overlay=False),
    dict(so=3, alpha=0.6, gui=_rot(2, 10.0), xform=np.array(
        [[1.25, 0, 0, 0.5], [0, 1.25, 0, -1.0], [0, 0, 1.5, 1.0], [0, 0, 0, 1.0]])),
    dict(so=1, alpha=0.8, gui=_rot(0, -17.0) @ _rot(1, 8.0), xform=np.array(
        [[0.9, 0.1, 0, 2.0], [-0.1, 0.9, 0, 1.0], [0, 0, 1.6, 0.3], [0, 0, 0, 1.0]])),
    dict(so=2, alpha=1.0, xform=np.array(                       # entirely outside: NaN
        [[1.0, 0, 0, 40.0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])),
]


def _apply(s, case):
    s.slice_orientation = case["so"]
    s.gui.alpha = case["alpha"]
    s.gui.overlay = case.get("overlay", True)
    s.gui.transpose = case.get("transpose", False)
    s.gui.flip = case.get("flip", False)
    s.gui_xform = case.get("gui", np.eye(4))
    s.xform = case.get("xform", np.eye(4))


# ==============================================================================================
# against the transcription
# ==============================================================================================
@pytest.mark.parametrize("k", range(len(CASES)))
def test_matches_transcription(k):
    s = _state()
    _apply(s, CASES[k])
    assert not np.isnan(s.inplanes).any()      # (_ml_interp3_point's NaN rule is not the port's)
    got = D.refresh_align_display(s)
    want = _ml_refresh(s)
    assert got.shape == want.shape and got.dtype == np.float64
    assert np.allclose(got, want, rtol=0, atol=1e-12), np.abs(got - want).max()


def test_nan_inplane_between_the_grid():
    """NaN inplane voxels with every point of the slice strictly between the inplanes' grid nodes
    (a shift of 0.5, 0.25 and 0.375 voxel): every corner has a weight above 0, so under either
    rule a NaN voxel makes the points around it NaN (four in a slice through it) -- compared with
    the transcription."""
    s = _state()
    clean = s.inplanes
    inp = clean.copy()
    inp[4, 6, 3] = np.nan                      # reached from volume x 4-5, y 6-7, z 3-4
    inp[0, 0, 0] = np.nan                      # the inplanes' corner: from x 1, y 1, z 1
    s.inplanes = inp
    s.xform = np.array([[1.0, 0, 0, -0.5], [0, 1, 0, -0.25], [0, 0, 1, -0.375], [0, 0, 0, 1]])
    s.gui.alpha = 0.8
    reached = 0
    for so, coords in ((1, [4, 7, 4]), (2, [5, 6, 4]), (3, [5, 7, 3]), (3, [5, 7, 4]),
                       (3, [5, 7, 1])):
        s.slice_orientation = so
        s.coords = coords
        args = (s.volume.shape, s.composed_xform, so, coords[so - 1])
        ov = D.transform_inplanes(inp, *args)
        want = _ml_transform_inplanes(inp, *args)
        assert np.array_equal(np.isnan(ov), np.isnan(want))
        assert np.allclose(ov, want, rtol=0, atol=1e-12, equal_nan=True)
        assert np.allclose(D.refresh_align_display(s), _ml_refresh(s), rtol=0, atol=1e-12)
        reached += int(np.count_nonzero(np.isnan(want)
                                        & ~np.isnan(_ml_transform_inplanes(clean, *args))))
    assert reached == 4 + 4 + 4 + 4 + 1        # (each NaN voxel's points in those slices)


def test_nan_inplane_on_the_grid_is_the_ports_rule():
    """With an identity alignment every point lies on a grid node, so a NaN inplane voxel is a
    corner of weight 0 of its neighbours. The port leaves such a corner out: only the NaN voxel's
    own pixel is NaN (render/imgproc.py interp3, the rule measured for interp2; a plain trilinear
    sum would make the neighbours NaN too). The port's rule, NOT checked against MATLAB here:
    only tests/test_align_display_reference.py's case 'nan_inplane' (validation/
    mraligndisplay_check.m) tests it."""
    s = _state(inplanes=False)
    inp = s.volume.copy()
    inp[4, 6, 3] = np.nan
    ov = D.transform_inplanes(inp, s.volume.shape, np.eye(4), 3, 4)
    assert np.count_nonzero(np.isnan(ov)) == 1 and np.isnan(ov[4, 6])
    plain = _ml_transform_inplanes(inp, s.volume.shape, np.eye(4), 3, 4)
    assert np.count_nonzero(np.isnan(plain)) > 1      # (the other rule: why it is the port's)


def test_shapes_follow_the_orientation_and_toggles():
    s = _state(shape=(14, 16, 12))
    for so, shape in ((1, (16, 12)), (2, (14, 12)), (3, (14, 16))):
        s.slice_orientation = so
        s.gui.transpose = False
        assert D.refresh_align_display(s).shape == shape + (3,)
        s.gui.transpose = True
        assert D.refresh_align_display(s).shape == (shape[1], shape[0], 3)


def test_identity_alignment_shows_the_inplanes_own_voxels():
    """With the same array as volume and inplanes and an identity xform, the overlay of slice k
    is that slice of the inplanes, voxel for voxel (no NaN at the edges: a point on the last
    voxel is inside)."""
    s = _state(inplanes=False)
    s.inplanes = s.volume.copy()
    s.inplanes_clip = s.volume_clip
    s.overlay_cmap = s.base_cmap
    for so in (1, 2, 3):
        s.slice_orientation = so
        s.coords = [1, 16, 12]                 # first / last slices: the edges themselves
        img = D.refresh_align_display(s)
        base = D.rescale2rgb(D.volume_slice(s.volume, so, s.coords[so - 1]), s.base_cmap,
                             s.volume_clip)
        assert np.array_equal(img, base)
        ov = D.transform_inplanes(s.inplanes, s.volume.shape, s.composed_xform, so,
                                  s.coords[so - 1])
        assert not np.isnan(ov).any()
        assert np.array_equal(ov, D.volume_slice(s.volume, so, s.coords[so - 1]))


def test_the_rounding_keeps_identical_frames_whole():
    """xform = sform_volume \\ sform_inplanes of the same oblique sform is the identity up to
    rounding errors; transformInplanes' 1e-7 rounding makes it exact, so no edge voxel is lost
    (MATLAB's comment: 'This avoids missing voxels')."""
    sform = np.array([[-0.93, 0.27, 0.12, 91.3], [0.25, 0.95, -0.31, -127.7],
                      [-0.17, 0.29, 1.21, -71.9], [0, 0, 0, 1]])
    x = np.linalg.solve(sform, sform)
    m = D.display_xform(x)
    assert np.array_equal(m, np.eye(4))
    s = _state(inplanes=False)
    s.inplanes = s.volume + 1.0
    s.inplanes_clip = s.volume_clip
    s.xform = x
    s.slice_orientation = 2
    s.coords = [1, 16, 1]
    ov = D.transform_inplanes(s.inplanes, s.volume.shape, s.composed_xform, 2, 16)
    assert not np.isnan(ov).any()


def test_nan_is_the_last_colour_and_a_constant_clip_too():
    """max(1, min(NaN, N)) is N in MATLAB: a NaN voxel of the volume shows the colormap's last
    colour (white for gray); with clipMin = clipMax every pixel is 0/0 = NaN: white too."""
    cmap = mlab.gray(256)
    img = np.array([[np.nan, 250.0], [800.0, 1000.0]])
    rgb = D.rescale2rgb(img, cmap, [250.0, 800.0])
    assert np.array_equal(rgb[0, 0], [1, 1, 1])
    assert np.array_equal(rgb[0, 1], [0, 0, 0])
    assert np.array_equal(rgb[1, 0], [1, 1, 1]) and np.array_equal(rgb[1, 1], [1, 1, 1])
    rgb = D.rescale2rgb(np.array([[3.0, 7.0, np.nan]]), cmap, [7.0, 7.0])
    assert np.array_equal(rgb, np.ones((1, 3, 3)))
    # hot(272)(17:end): its last row is white as well; its first is not black
    hot = new_state().overlay_cmap
    assert hot.shape == (256, 3) and np.array_equal(hot[-1], [1, 1, 1])
    assert np.array_equal(D.rescale2rgb(np.array([[np.nan]]), hot, [0, 1])[0, 0], [1, 1, 1])
    # the steps: round(255*t)+1
    vals = np.array([[0.0, 0.5 / 255, 1.49 / 255, 1.0]])
    rgb = D.rescale2rgb(vals, cmap, [0.0, 1.0])
    assert np.allclose(rgb[0, :, 0], cmap[[0, 1, 1, 255], 0])


def test_nan_volume_voxel_shows_white_and_nan_overlay_lets_the_base_through():
    s = _state()
    v = s.volume.copy()
    v[4, 3, 2] = np.nan
    s.volume = v
    s.slice_orientation = 1
    s.coords = [5, 1, 1]
    s.gui.overlay = False
    img = D.refresh_align_display(s)
    assert np.array_equal(img[3, 2], [1.0, 1.0, 1.0])
    # an overlay entirely outside: alpha 0 everywhere, the base exactly
    s.gui.overlay = True
    s.xform = np.array([[1.0, 0, 0, 100.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    s.gui.alpha = 0.6
    img2 = D.refresh_align_display(s)
    assert np.array_equal(img2, img)


def test_overlay_toggle_and_alpha():
    s = _state()
    s.slice_orientation = 3
    s.coords = [1, 1, 4]
    base = D.rescale2rgb(D.volume_slice(s.volume, 3, 4), s.base_cmap, s.volume_clip)
    ov = D.transform_inplanes(s.inplanes, s.volume.shape, s.composed_xform, 3, 4)
    ovrgb = D.rescale2rgb(ov, s.overlay_cmap, s.inplanes_clip)
    s.gui.overlay = False
    assert np.array_equal(D.refresh_align_display(s), base)
    s.gui.overlay = True
    s.gui.alpha = 1.0
    img = D.refresh_align_display(s)
    inside = ~np.isnan(ov)
    assert inside.any() and (~inside).any()
    assert np.array_equal(img[inside], ovrgb[inside])
    assert np.array_equal(img[~inside], base[~inside])
    s.gui.alpha = 0.25
    img = D.refresh_align_display(s)
    assert np.array_equal(img[inside], (1 - 0.25) * base[inside] + 0.25 * ovrgb[inside])
    s.gui.alpha = 0.0
    assert np.array_equal(D.refresh_align_display(s), base)
    # no inplanes: the base, whatever the toggle
    s.inplanes = None
    s.gui.alpha = 1.0
    assert np.array_equal(D.refresh_align_display(s), base)


def test_transpose_then_flip():
    s = _state()
    s.slice_orientation = 2
    s.gui.alpha = 0.5
    plain = D.refresh_align_display(s)
    s.gui.transpose = True
    assert np.array_equal(D.refresh_align_display(s), np.transpose(plain, (1, 0, 2)))
    s.gui.flip = True
    assert np.array_equal(D.refresh_align_display(s), np.transpose(plain, (1, 0, 2))[::-1])
    s.gui.transpose = False
    assert np.array_equal(D.refresh_align_display(s), plain[::-1])


def test_single_precision_is_scaled_in_single():
    """MATLAB computes single - double in single: the indices of a single volume come from
    single arithmetic (a value just below a half step can round the other way)."""
    s = _state()
    s.volume = s.volume.astype(np.float32) + np.float32(0.37)
    s.inplanes = s.inplanes.astype(np.float32)
    s.slice_orientation = 1
    img = D.refresh_align_display(s)
    base = s.volume[s.coords[0] - 1].astype(np.float32)
    cmin, cmax = np.float32(250.0), np.float32(800.0)
    x = np.minimum(np.maximum(base, cmin), cmax)
    idx = mlab.mround(np.float32(255) * (x - cmin) / (cmax - cmin)) + 1
    want = s.base_cmap[idx.astype(int) - 1]
    s.gui.overlay = False
    assert np.array_equal(D.refresh_align_display(s), want)
    assert img.dtype == np.float64
    ov = D.transform_inplanes(s.inplanes, s.volume.shape, s.composed_xform, 1, s.coords[0])
    assert ov.dtype == np.float32


def test_singular_xform_shows_the_destination(headless_ui):
    """A singular ``guiXform * xform`` (a degenerate sform): MATLAB's inv warns and returns Inf,
    the display xform is all NaN and every overlay pixel NaN -- alpha 0, so only the destination
    shows (Overlay on as off), and every redraw prints MATLAB's warning. (numpy's inv raises:
    before the fix every redraw failed and not even the destination showed.)"""
    s = _state()
    s.xform = np.diag([1.0, 1.0, 0.0, 1.0])
    s.gui.alpha = 0.7
    warning = "Warning: Matrix is singular to working precision."
    m = D.display_xform(s.composed_xform)
    assert m.shape == (4, 4) and np.isnan(m).all()
    assert headless_ui.messages == [warning]
    for so in (1, 2, 3):
        s.slice_orientation = so
        k = s.coords[so - 1]
        base = D.rescale2rgb(D.volume_slice(s.volume, so, k), s.base_cmap, s.volume_clip)
        with warnings.catch_warnings():
            warnings.simplefilter("error")             # (no RuntimeWarning from Inf * 0 either)
            ov = D.transform_inplanes(s.inplanes, s.volume.shape, s.composed_xform, so, k)
            s.gui.overlay = True
            img = D.refresh_align_display(s)
            s.gui.overlay = False
            off = D.refresh_align_display(s)
        assert ov.shape == base.shape[:2] and np.isnan(ov).all()
        assert np.array_equal(img, base) and np.array_equal(off, base)
    assert headless_ui.messages == [warning] * 10    # (once per inv: the overlay is computed
    #                                                   whatever the toggle, as MATLAB does)
    # the composed matrix is what is inverted: a singular guiXform (which the rotation and
    # translation fields cannot make) shows the destination the same way
    s.xform = np.eye(4)
    s.gui_xform = np.diag([0.0, 1.0, 1.0, 1.0])
    s.gui.overlay = True
    assert np.array_equal(D.refresh_align_display(s), base)


def test_no_volume_and_odd_slices():
    s = new_state()
    assert D.refresh_align_display(s) is None
    s = _state()
    s.slice_orientation = 3
    s.coords = [1, 1, 99]                     # beyond the volume: the last slice
    s.gui.overlay = False
    img = D.refresh_align_display(s)
    want = D.rescale2rgb(s.volume[:, :, -1], s.base_cmap, s.volume_clip)
    assert np.array_equal(img, want)
    s.slice_orientation = 4
    with pytest.raises(ValueError):
        D.refresh_align_display(s)
    # an integer volume is scaled as doubles
    s = _state()
    s.volume = s.volume.astype(np.int16)
    s.slice_orientation = 1
    assert D.refresh_align_display(s).shape == (16, 12, 3)


def test_it_reads_only():
    s = _state()
    before = (s.volume.copy(), s.inplanes.copy(), s.xform.copy(), list(s.coords))
    s.volume.setflags(write=False)
    s.inplanes.setflags(write=False)
    for so in (1, 2, 3):
        s.slice_orientation = so
        D.refresh_align_display(s)
    assert np.array_equal(s.volume, before[0]) and np.array_equal(s.inplanes, before[1])
    assert np.array_equal(s.xform, before[2]) and s.coords == before[3]


def test_to_rgb8():
    img = np.array([[[0.0, 0.5, 1.0], [1 / 255, 0.499 / 255, np.nan]]])
    out = D.to_rgb8(img)
    assert out.dtype == np.uint8
    assert out.tolist() == [[[0, 128, 255], [1, 0, 0]]]


def test_fast_enough_for_a_256_cube():
    """One redraw of a 256^3 volume with inplanes: well under 100 ms in each orientation -- the
    best of three tries per orientation, the slowest orientation counted (the sandbox, shared
    with other work, gets some slack)."""
    rng = np.random.default_rng(0)
    s = new_state()
    s.volume = rng.random((256, 256, 256), dtype=np.float64) * 1000
    s.volume_clip = np.array([100.0, 900.0])
    s.inplanes = rng.random((128, 128, 24)) * 500
    s.inplanes_clip = np.array([50.0, 450.0])
    s.xform = np.diag([2.0, 2.0, 4.0, 1.0])
    s.coords = [128, 128, 128]
    s.gui.alpha = 0.5
    bests = {}
    for so in (1, 2, 3):
        s.slice_orientation = so
        best = np.inf
        for _ in range(3):
            t = time.perf_counter()
            D.refresh_align_display(s)
            best = min(best, time.perf_counter() - t)
        bests[so] = best
    assert max(bests.values()) < 0.1, bests
