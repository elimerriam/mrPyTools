"""Tests for roi/ops.py and roi/draw.py (ROI creation, drawing geometry, combine, restrict, undo,
copy/paste, save/load) on the synthetic session of test_interrogators."""

import os

import numpy as np
import pytest

from mrpytools.core.mlr import mlr
from mrpytools.core.validate import isbase
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io.matfile import MatStruct, MatStructArray, loadmat
from mrpytools.roi import draw, ops

from test_interrogators import DIMS, sess  # noqa: F401  (fixture)

Q = np.diag([2.0, 2.0, 3.0, 1.0])


@pytest.fixture
def rv(sess):  # noqa: F811
    """The synthetic session plus a base volume on the scan's grid (base voxel == scan voxel)."""
    v, data = sess
    hdr = MatStruct(sform44=Q, qform44=Q.copy(), sform_code=1.0,
                    pixdim=np.array([[1.0], [2.0], [2.0], [3.0], [1], [0], [0], [0]]))
    base = isbase(MatStruct(data=np.zeros(DIMS), hdr=hdr, name="b", permutationMatrix=np.eye(3),
                            curCoords=np.array([[2.0, 3.0, 2.0]]), sliceOrientation=3.0,
                            curCorticalDepth=np.array([[0.5, 0.5]])))[1]
    v.s.baseVolumes = MatStructArray([base])
    v.s.curBase = 1.0
    set_slice(v, 2)
    return v


def set_slice(v, z):
    """cursliceBaseCoords of an axial slice z: pixel (row r, col c) -> base voxel (r, c, z)."""
    nr, nc = DIMS[0], DIMS[1]
    rr, cc = np.meshgrid(np.arange(1, nr + 1.0), np.arange(1, nc + 1.0), indexing="ij")
    view_set(v, "cursliceBaseCoords", np.stack([rr, cc, np.full_like(rr, z)], axis=2))


def vox(v, roi=None):
    c = view_get(v, "roiCoords", roi) if roi else view_get(v, "roiCoords")
    return set() if c is None else {tuple(int(x) for x in col[:3]) for col in np.asarray(c).T}


def test_new_roi_defaults_and_numbering(rv):
    v = rv
    n = ops.new_roi(v)
    assert n == 1 and view_get(v, "roiName") == "ROI1" and view_get(v, "currentROI") == 1
    roi = view_get(v, "roi", 1)
    np.testing.assert_array_equal(roi.xform, Q)
    np.testing.assert_array_equal(roi.voxelSize, [[2.0, 2.0, 3.0]])
    assert roi.coords is None and roi.createdOnBase == "b" and roi.viewType == "Volume"
    assert ops.new_roi(v, color="red") == 2 and view_get(v, "roiName") == "ROI2"
    assert view_get(v, "roiColor") == "red"
    assert ops.new_roi(v, name="V1", notes="x") == 3
    assert ops.new_roi(v) == 4 and view_get(v, "roiName") == "ROI3"     # numbering skips non-ROI<n> names


def test_new_roi_needs_base(sess):  # noqa: F811
    v, _ = sess
    with pytest.raises(RuntimeError, match="base anatomy"):
        ops.new_roi(v)


def test_rectangle_add_subtract_undo(rv):
    v = rv
    ops.new_roi(v)
    assert draw.draw_roi(v, "rectangle", 1, region=[(2.2, 1.0), (3.0, 2.4)])      # cols 2-3, rows 1-2
    assert vox(v) == {(r, c, 2) for r in (1, 2) for c in (2, 3)}
    assert draw.draw_roi(v, "rectangle", 1, region=[(3, 2), (4, 3)])             # overlaps at (2,3)
    assert len(vox(v)) == 4 + 4 - 1
    assert draw.draw_roi(v, "rectangle", 0, region=[(2, 1), (3, 1)])             # remove row 1, cols 2-3
    assert vox(v) == {(2, 2, 2), (2, 3, 2), (3, 3, 2), (2, 4, 2), (3, 4, 2)}
    assert ops.undo_roi(v)                                                       # back to before the subtraction
    assert len(vox(v)) == 7
    assert ops.undo_roi(v) and len(vox(v)) == 5                                  # undo toggles (redo)
    assert view_get(v, "roiCoords").shape[0] == 4


def test_rectangle_outside_image_is_refused(rv, monkeypatch):
    v = rv
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    ops.new_roi(v)
    assert not draw.draw_roi(v, "rectangle", 1, region=[(0, 1), (3, 2)])
    assert not draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (3, DIMS[0] + 1)])
    assert warned and "within image boundaries" in warned[0] and not vox(v)


def test_draw_requires_single_current_roi(rv, monkeypatch):
    v = rv
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    assert not draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (2, 2)])
    assert "No ROI currently selected" in warned[-1]
    ops.new_roi(v); ops.new_roi(v)
    view_set(v, "currentROI", np.array([[1.0, 2.0]]))
    assert not draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (2, 2)])
    assert "several ROIs" in warned[-1]


def test_poly_mask_and_polygon(rv):
    m = draw.poly_mask((4, 5), [1.5, 3.5, 3.5, 1.5], [1.5, 1.5, 3.5, 3.5])      # x = col, y = row
    assert np.array_equal(np.argwhere(m) + 1, [[2, 2], [2, 3], [3, 2], [3, 3]])
    m = draw.poly_mask((4, 5), [2, 3, 3, 2], [2, 2, 3, 3])                       # centres on the boundary:
    assert np.argwhere(m).tolist() == [[2, 2]]                                    # bottom/right in, top/left out (poly2mask)
    m = draw.poly_mask((12, 12), [2, 12, 12, 2], [3, 3, 12, 12])                  # MATLAB: 10 x 10 of the 11 x 10... square
    assert m.sum() == 9 * 10 and not m[2, 5] and m[3, 5]
    tri = draw.poly_mask((6, 6), [0.5, 6.5, 0.5], [0.5, 0.5, 6.5])
    assert tri[0, 0] and tri[0, 5] and not tri[4, 4] and tri.sum() == 21
    assert draw.poly_mask((4, 5), [1, 2], [1, 2]).sum() == 0                     # < 3 vertices
    v = rv
    ops.new_roi(v)
    draw.draw_roi(v, "polygon", 1, points=[(1.5, 1.5), (3.5, 1.5), (3.5, 3.5), (1.5, 3.5)])
    assert vox(v) == {(2, 2, 2), (2, 3, 2), (3, 2, 2), (3, 3, 2)}


def test_find_line_points_matches_matlab():
    x, y = draw.find_line_points((1, 1), (4, 1))
    np.testing.assert_array_equal(x, [1, 2, 3, 4]); np.testing.assert_array_equal(y, [1, 1, 1, 1])
    x, y = draw.find_line_points((4, 1), (1, 1))                  # MATLAB returns nothing here (bug); fixed
    np.testing.assert_array_equal(x, [1, 2, 3, 4])
    x, y = draw.find_line_points((2, 5), (2, 2))
    np.testing.assert_array_equal(y, [2, 3, 4, 5]); np.testing.assert_array_equal(x, [2, 2, 2, 2])
    x, y = draw.find_line_points((1, 1), (5, 3))                  # shallow: step in x, y = round(slope x + b)
    np.testing.assert_array_equal(x, [1, 2, 3, 4, 5]); np.testing.assert_array_equal(y, [1, 2, 2, 3, 3])
    x, y = draw.find_line_points((1, 1), (2, 5))                  # steep: step in y
    np.testing.assert_array_equal(y, [1, 2, 3, 4, 5]); np.testing.assert_array_equal(x, [1, 1, 2, 2, 2])
    with pytest.raises(ValueError):
        draw.find_line_points((1, 1), (1, 1))


def test_line_and_single_voxels(rv):
    v = rv
    ops.new_roi(v)
    draw.draw_roi(v, "line", 1, points=[(1, 1), (3, 1), (3, 3)])
    assert vox(v) == {(1, 1, 2), (1, 2, 2), (1, 3, 2), (2, 3, 2), (3, 3, 2)}
    draw.draw_roi(v, "single voxels", 0, selected=[(3, 1), (3, 2)])          # (x=col, y=row)
    assert vox(v) == {(1, 1, 2), (1, 2, 2), (3, 3, 2)}
    draw.draw_roi(v, "single voxels", 1, selected=[(5, 4), (99, 99)])         # outside the image: ignored
    assert (4, 5, 2) in vox(v)


def _set_overlay(v, arr):
    an = v.s.analyses[0]
    an.overlays[2].data[0, 0][...] = arr
    an.overlays[2].clip = np.array([[0.0, 1.0]])


def test_contiguous_follows_clip_and_connectivity(rv):
    v = rv
    d = np.full(DIMS, 5.0)                    # outside the clip [0, 1]
    d[1:3, 1:3, 0] = 0.5                      # blob A: x 2-3, y 2-3, z 1
    d[1:3, 1:3, 1] = 0.5                      # ... and z 2 (connected through z)
    d[3, 4, 2] = 0.5                          # blob B: far away, z 3
    _set_overlay(v, d)
    ops.new_roi(v)
    set_slice(v, 1)
    assert draw.draw_roi(v, "contiguous", 1, seed=(2, 2))
    assert vox(v) == {(x, y, z) for x in (2, 3) for y in (2, 3) for z in (1, 2)}
    set_slice(v, 3)
    ops.new_roi(v)
    assert draw.draw_roi(v, "contiguous", 1, seed=(4, 5), across_volume=False)
    assert vox(v) == {(4, 5, 3)}
    ops.new_roi(v)
    assert draw.draw_roi(v, "contiguous", 1, seed=(4, 5), across_volume=True)
    assert len(vox(v)) == 8 + 1
    assert vox(v) >= {(2, 2, 1), (4, 5, 3)}


def test_contiguous_on_clipped_voxel_warns(rv, monkeypatch):
    v = rv
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    _set_overlay(v, np.full(DIMS, 5.0))
    ops.new_roi(v)
    set_slice(v, 1)
    assert not draw.draw_roi(v, "contiguous", 1, seed=(2, 2))
    assert "non-zero voxel" in warned[-1]


def _two_rois(v):
    ops.new_roi(v, name="A")
    draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (3, 2)])                  # rows 1-2, cols 1-3
    ops.new_roi(v, name="B")
    draw.draw_roi(v, "rectangle", 1, region=[(3, 2), (4, 3)])                  # rows 2-3, cols 3-4


@pytest.mark.parametrize("action,expect", [
    ("Union", 6 + 4 - 1), ("Intersection", 1), ("XOR", 6 + 4 - 2), ("A not B", 5)])
def test_combine(rv, action, expect):
    v = rv
    _two_rois(v)
    ops.combine_rois(v, "A", "B", action)
    assert len(vox(v, 1)) == expect and view_get(v, "currentROI") == 1
    assert ops.undo_roi(v) and len(vox(v, 1)) == 6                              # combine is undoable
    ops.combine_rois(v, 1, 2, action, new_name="C")
    assert view_get(v, "nROIs") == 3 and view_get(v, "roiName") == "C" and len(vox(v)) == expect
    assert len(vox(v, 1)) == 6                                                  # A untouched


def test_combine_with_empty_and_invalid(rv):
    v = rv
    ops.new_roi(v, name="A"); ops.new_roi(v, name="E")
    view_set(v, "currentROI", 1)
    draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (2, 2)])
    ops.combine_rois(v, "A", "E", "Union")
    assert len(vox(v, 1)) == 4
    ops.combine_rois(v, "A", "E", "Intersection")                               # roi2 empty -> empty
    assert not vox(v, 1)
    with pytest.raises(RuntimeError):
        ops.combine_rois(v, "A", "nope", "Union")
    with pytest.raises(ValueError):
        ops.combine_rois(v, "A", "E", "bogus")


def test_restrict_keeps_unclipped_voxels(rv):
    v = rv
    d = np.full(DIMS, 5.0)
    d[0, :, 1] = 0.5                          # only row x=1 (z=2) passes the clip
    _set_overlay(v, d)
    ops.new_roi(v)
    draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (3, 2)])                  # z=2, rows 1-2, cols 1-3
    assert len(vox(v)) == 6
    ops.restrict_roi(v)
    assert vox(v) == {(1, 1, 2), (1, 2, 2), (1, 3, 2)}
    assert ops.undo_roi(v) and len(vox(v)) == 6


def test_copy_paste_and_clipboard(rv, monkeypatch):
    v = rv
    ops.new_roi(v, name="A")
    draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (2, 2)])
    ops.copy_rois(v)
    assert len(mlr.clipboard) == 1
    monkeypatch.setattr(mlr, "ask", lambda q, choices=None, default=None: default)
    assert ops.paste_rois(v) == 0                    # same name: viewSet newROI cancels without a GUI
    mlr.clipboard[0].name = "A2"
    assert ops.paste_rois(v) == 1
    mlr.clipboard[0].name = "A3"
    assert ops.paste_rois(v) == 1 and view_get(v, "roiNames") == ["A", "A2", "A3"]   # clipboard is reusable
    view_set(v, "deleteROI", 3)
    assert view_get(v, "roiNames") == ["A", "A2"]
    assert vox(v, 2) == vox(v, 1) and len(vox(v, 2)) == 4                      # pasted copy has the voxels


def test_save_and_load_roundtrip(rv, tmp_path, monkeypatch):
    v = rv
    ops.new_roi(v, name="my roi")
    draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (2, 2)])
    saved = ops.save_roi(v)
    assert saved == os.path.join(view_get(v, "roiDir"), "my_roi.mat") and os.path.isfile(saved)
    assert list(loadmat(saved)) == ["my_roi"]
    asked = []
    monkeypatch.setattr(mlr, "ask", lambda q, choices=None, default=None: asked.append(q) or "No")
    assert ops.save_roi(v) is None and "Overwrite" in asked[0]             # confirm before overwriting
    assert ops.save_roi(v, confirm=False) == saved
    view_set(v, "deleteROI", 1)
    assert view_get(v, "nROIs") == 0
    assert ops.load_roi(v, ["my_roi", "missing"]) == 1
    assert view_get(v, "roiName") == "my_roi" and len(vox(v)) == 4


def test_find_roi_moves_to_nearest_slice(rv):
    v = rv
    ops.new_roi(v)
    set_slice(v, 3)
    draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (2, 2)])                  # ROI only on z = 3
    view_set(v, "curCoords", [2.0, 3.0, 1.0])
    view_set(v, "curSlice", 1)
    assert ops.find_roi(v) == 3.0 and view_get(v, "curSlice") == 3


def _flat_base_on_scan_grid():
    """A 4 x 5 flat map whose pixel (r, c) is the voxel (r, c, 2) of the scan grid at every depth."""
    nr, nc = DIMS[0], DIMS[1]
    inner = np.zeros((nr, nc, 1, 3))
    for r in range(nr):
        for c in range(nc):
            inner[r, c, 0] = [r + 1, c + 1, 2]
    hdr = MatStruct(sform44=Q, qform44=Q.copy(), sform_code=1.0,
                    pixdim=np.array([[1.0], [2.0], [2.0], [3.0], [1], [0], [0], [0]]))
    cm = MatStruct(path="/nonexistent", flatFileName="f.off", innerCoordsFileName="i.off",
                   outerCoordsFileName="o.off", curvFileName="c.vff", anatFileName="a.hdr",
                   innerCoords=inner, outerCoords=inner.copy(), coords=inner,
                   dims=np.array([[float(DIMS[0]), float(DIMS[1]), float(DIMS[2])]]))
    b = MatStruct(data=np.ones((nr, nc)), hdr=hdr, name="flat", permutationMatrix=np.eye(3), coordMap=cm,
                  type=1.0, rotate=0.0, curCorticalDepth=np.array([[0.5, 0.5]]))
    return isbase(b)[1], inner


def test_contiguous_on_flat_map(rv, monkeypatch):  # noqa: F811
    v = rv
    flat, inner = _flat_base_on_scan_grid()
    v.s.baseVolumes = MatStructArray([flat])
    v.s.curBase = 1.0
    d = np.full(DIMS, 5.0)                    # outside the clip [0, 1]
    d[1:3, 1:3, 1] = 0.5                      # blob on the plane z = 2 that the flat map shows: x 2-3, y 2-3
    d[3, 4, 1] = 0.5                          # a second, separate blob
    _set_overlay(v, d)
    view_set(v, "cursliceBaseCoords", inner[:, :, 0, :])
    ops.new_roi(v)
    assert draw.draw_roi(v, "contiguous", 1, seed=(2, 2))
    assert vox(v) == {(2, 2, 2), (2, 3, 2), (3, 2, 2), (3, 3, 2)}
    ops.new_roi(v)
    assert draw.draw_roi(v, "contiguous", 1, seed=(4, 5), across_volume=True)
    assert vox(v) == {(2, 2, 2), (2, 3, 2), (3, 2, 2), (3, 3, 2), (4, 5, 2)}
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    ops.new_roi(v)
    assert not draw.draw_roi(v, "contiguous", 1, seed=(1, 1))               # clipped voxel
    assert "non-zero voxel" in warned[-1]


def test_contiguous_on_flat_map_asks_for_matlabs_depths(rv, monkeypatch):  # noqa: F811
    """drawROI's flat-map mask (getBaseSpaceOverlay) asks for the coordMap at
    0:1/(depthBins-1):1 with MATLAB's colon, as render/basespace.py flat_depths does -- bit for
    bit (its 4th of 11 values is 0.30000000000000004; the module's own arange(bins)/(bins-1)
    gave 3/10 = 0.3)."""
    from mrpytools.core.prefs import get_pref
    from mrpytools.render.basespace import flat_depths
    v = rv
    flat, inner = _flat_base_on_scan_grid()
    v.s.baseVolumes = MatStructArray([flat])
    v.s.curBase = 1.0
    d = np.full(DIMS, 5.0)
    d[1:3, 1:3, 1] = 0.5
    _set_overlay(v, d)
    view_set(v, "cursliceBaseCoords", inner[:, :, 0, :])
    asked = []
    real = draw.view_get

    def spy(view, param, *args):
        if str(param).lower() == "basecoordmap":
            asked.append(args[1])
        return real(view, param, *args)
    monkeypatch.setattr(draw, "view_get", spy)
    ops.new_roi(v)
    assert draw.draw_roi(v, "contiguous", 1, seed=(2, 2))
    bins = int(get_pref("corticalDepthBins"))
    assert asked and all(np.array_equal(a, flat_depths(bins)) for a in asked)
    if bins == 11:
        assert asked[0][0, 3] == 0.30000000000000004


def test_ismember_loc_matches_the_reference_loop():
    """_ismember_loc is vectorised for speed; it must still be MATLAB's [tf,loc] = ismember(a,b):
    loc = the LOWEST 1-based index in b, 0 when absent, NaN never a member."""
    from mrpytools.render.rois import _ismember_loc

    def reference(a, b):                      # the original straightforward implementation
        a, b = np.asarray(a, float), np.asarray(b, float)
        first = {}
        for i, x in enumerate(b):
            if not np.isnan(x) and x not in first:
                first[x] = i + 1
        loc = np.array([first.get(x, 0) if not np.isnan(x) else 0 for x in a], dtype=np.int64)
        return loc > 0, loc

    rng = np.random.default_rng(0)
    cases = [([], []), ([1.0], []), ([], [1.0]), ([np.nan], [np.nan]), ([1, 2, 3], [3, 2, 1]),
             ([2, 2, 5], [2, 2, 2, 5]),                       # duplicates: lowest index wins
             ([np.nan, 4, np.nan], [4, np.nan, 4]),
             ([-1.5, 0.0, 1e9], [1e9, 0.0, -1.5])]
    for _ in range(20):                                        # random, with ties and NaNs
        b = rng.integers(0, 8, rng.integers(0, 30)).astype(float)
        a = rng.integers(0, 10, rng.integers(0, 30)).astype(float)
        if b.size:
            b[rng.random(b.size) < 0.2] = np.nan
        if a.size:
            a[rng.random(a.size) < 0.2] = np.nan
        cases.append((a, b))
    for a, b in cases:
        tf, loc = _ismember_loc(a, b)
        rtf, rloc = reference(a, b)
        np.testing.assert_array_equal(loc, rloc, err_msg=f"a={a}, b={b}")
        np.testing.assert_array_equal(tf, rtf)


def test_coranal_complex_field_cache_follows_the_data(rv):  # noqa: F811
    """The amp*exp(i*phase) field of corAnalInterp is memoised on the stored overlay data cells.
    It must give the same values as computing it every time, and must notice replaced data."""
    import mrpytools.render.overlay as OV
    from mrpytools.core.view import view_set
    from mrpytools.render.display import refresh_display
    v = rv
    rng = np.random.default_rng(0)
    amp = rng.random(DIMS) * 3
    ph = rng.random(DIMS) * 2 * np.pi
    for name, data in (("amp", amp), ("ph", ph)):
        view_set(v, "curOverlay", view_get(v, "overlayNum", name))
        view_set(v, "overlayDataReplace", data)
    for name in ("co", "amp", "ph"):                          # corAnalInterp keys off the type
        view_set(v, "overlayType", name, view_get(v, "overlayNum", name))
    v.s.analyses[0].overlayInterpFunction = "corAnalInterp"
    view_set(v, "curOverlay", view_get(v, "overlayNum", "ph"))
    view_set(v, "overlayClip", np.array([[0.0, 2 * np.pi]]))

    OV._COMPLEX_FIELD_CACHE.clear()
    cold = np.asarray(refresh_display(v).img, dtype=float).copy()
    assert OV._COMPLEX_FIELD_CACHE, "the complex field should have been cached"
    warm = np.asarray(refresh_display(v).img, dtype=float)
    np.testing.assert_array_equal(cold, warm)                 # a cache hit changes nothing
    OV._COMPLEX_FIELD_CACHE.clear()
    np.testing.assert_array_equal(cold, np.asarray(refresh_display(v).img, dtype=float))

    # replacing the amplitude must be picked up even though the cache is warm
    view_set(v, "curOverlay", view_get(v, "overlayNum", "amp"))
    view_set(v, "overlayDataReplace", amp * 0 + 0.5)
    changed = np.asarray(refresh_display(v).img, dtype=float)
    assert not np.array_equal(cold, changed), "stale cache: the new amplitude was ignored"
    OV._COMPLEX_FIELD_CACHE.clear()
    np.testing.assert_array_equal(changed, np.asarray(refresh_display(v).img, dtype=float))


def test_roi_base_coords_cache_follows_edits(rv):  # noqa: F811
    """getROIBaseCoords is memoised (it does not depend on the slice). Editing the ROI, or
    moving the base, must still be reflected."""
    import mrpytools.render.rois as R
    v = rv
    ops.new_roi(v, name="c1")
    draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (2, 2)])
    R._ROI_BASE_COORDS_CACHE.clear()
    first = R.get_roi_base_coords(v, 1, 1)
    assert R._ROI_BASE_COORDS_CACHE
    np.testing.assert_array_equal(first, R.get_roi_base_coords(v, 1, 1))     # warm hit
    n_before = np.shape(first)[1]

    draw.draw_roi(v, "rectangle", 1, region=[(3, 3), (4, 4)])                # ROI grew
    grown = R.get_roi_base_coords(v, 1, 1)
    assert np.shape(grown)[1] > n_before, "stale cache: the edit was ignored"
    R._ROI_BASE_COORDS_CACHE.clear()
    np.testing.assert_array_equal(grown, R.get_roi_base_coords(v, 1, 1))

    # a different base->roi transform must not reuse the entry
    warm = R.get_roi_base_coords(v, 1, 1)
    view_set(v, "baseSform", np.diag([2.0, 2.0, 6.0, 1.0]))
    moved = R.get_roi_base_coords(v, 1, 1)
    R._ROI_BASE_COORDS_CACHE.clear()
    np.testing.assert_array_equal(moved, R.get_roi_base_coords(v, 1, 1))
    assert not np.array_equal(warm, moved), "the base transform is not part of the key"


def test_roi_on_a_base_with_a_singular_sform_shows_no_voxels(rv, headless_ui):  # noqa: F811
    """A base whose sform is degenerate makes base2roi singular: MATLAB's inv in getROIBaseCoords
    warns and gives Inf, so the ROI shows no voxel; numpy's inv raised, and refreshMLRDisplay
    stopped. Here the warning, no voxels, at every redraw, and the redraw goes on."""
    import mrpytools.render.rois as R
    from mrpytools.render.display import refresh_display
    v = rv
    ops.new_roi(v, name="c1")
    draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (2, 2)])
    assert R.get_roi_base_coords(v, 1, 1) is not None
    view_set(v, "baseSform", np.diag([2.0, 2.0, 0.0, 1.0]))
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.inv(view_get(v, "base2roi", 1, 1))
    n = len(headless_ui.messages)
    assert R.get_roi_base_coords(v, 1, 1) is None
    assert R.get_roi_base_coords(v, 1, 1) is None                        # warned again
    assert headless_ui.messages[n:] == ["Warning: Matrix is singular to working precision."] * 2
    out = refresh_display(v)                                             # no LinAlgError
    assert out.roi and all(r is None or np.size(r.x) == 0 for r in out.roi)


# ----------------------------------------------------------------------------------------------
# drawing around the other ROIs (draw_roi keep_out: the port's)
# ----------------------------------------------------------------------------------------------
def test_keep_out_leaves_the_voxels_other_shown_rois_hold(rv):
    """With keep_out the voxels another shown ROI holds are not added: two ROIs drawn over each
    other share no voxel. Which ROIs count is ROI > Show's: all, the selected one, none. (The
    image: 4 rows, 5 columns.)"""
    v = rv
    a = ops.new_roi(v, name="A")
    draw.draw_roi(v, "rectangle", 1, region=[(2, 1), (4, 3)])                    # A: columns 2-4, rows 1-3
    held = {(r, c, 2) for r in (1, 2, 3) for c in (2, 3, 4)}
    assert vox(v) == held
    b = ops.new_roi(v, name="B")
    view_set(v, "showROIs", "all perimeter")
    mask = draw.other_rois_mask(v)                                               # the pixels that show A's voxels
    assert mask.shape == DIMS[:2] and {(r + 1, c + 1, 2) for r, c in np.argwhere(mask)} == held
    wide = {(r, c, 2) for r in (2, 3, 4) for c in (3, 4, 5)}                     # B's rectangle overlaps A's
    everything = [(1, 1), (5, 4)]
    assert draw.draw_roi(v, "rectangle", 1, region=[(3, 2), (5, 4)], keep_out=True)
    assert vox(v) == wide - held and vox(v, a) == held and len(wide & held) == 4
    # the other tools too: a polygon, a line through A, single voxels
    draw.draw_roi(v, "polygon", 1, points=[(1.5, 0.5), (4.5, 0.5), (4.5, 3.5), (1.5, 3.5)], keep_out=True)
    assert vox(v) == wide - held                                                 # (all of it is A's)
    draw.draw_roi(v, "line", 1, points=[(1, 2), (5, 2)], keep_out=True)
    assert vox(v) == (wide - held) | {(2, 1, 2)}                                 # row 2: columns 2-4 are A's
    draw.draw_roi(v, "single voxels", 1, selected=[(2.0, 1.0), (1.0, 4.0)], keep_out=True)
    assert vox(v) == (wide - held) | {(2, 1, 2), (4, 1, 2)}
    # taking voxels out is not held back, and neither is drawing without the option
    assert draw.draw_roi(v, "rectangle", 0, region=everything, keep_out=True) and vox(v) == set()
    draw.draw_roi(v, "rectangle", 1, region=[(3, 2), (5, 4)])
    assert vox(v) == wide
    draw.draw_roi(v, "rectangle", 0, region=everything)
    # only the ROIs that are shown: with the selected ROI alone, or none, nothing is held back
    for show in ("selected", "selected perimeter", "hide"):
        view_set(v, "showROIs", show)
        assert not draw.other_rois_mask(v).any()
        draw.draw_roi(v, "rectangle", 1, region=[(3, 2), (5, 4)], keep_out=True)
        assert vox(v) == wide
        draw.draw_roi(v, "rectangle", 0, region=everything)
    view_set(v, "showROIs", "all")
    assert draw.other_rois_mask(v).sum() == 9
    # the current ROI's own voxels do not hold anything back
    view_set(v, "currentROI", a)
    assert not draw.other_rois_mask(v).any()
    draw.draw_roi(v, "rectangle", 1, region=[(2, 1), (5, 3)], keep_out=True)
    assert vox(v, a) == held | {(r, 5, 2) for r in (1, 2, 3)}
    # another slice: A's voxels are on slice 2
    view_set(v, "currentROI", b)
    set_slice(v, 3)
    assert not draw.other_rois_mask(v).any()
    draw.draw_roi(v, "rectangle", 1, region=[(2, 1), (4, 3)], keep_out=True)
    assert vox(v) == {(r, c, 3) for r in (1, 2, 3) for c in (2, 3, 4)}


def test_held_by_other_rois_judges_rounded_base_voxels(rv):
    v = rv
    ops.new_roi(v, name="A")
    draw.draw_roi(v, "single voxels", 1, selected=[(3.0, 2.0)])                  # the voxel (2, 3, 2)
    ops.new_roi(v, name="B")
    view_set(v, "showROIs", "all")
    coords = np.array([[2.0, 2.4, 1.6, 2.5, np.nan, 2.0, 2.0],
                       [3.0, 2.6, 3.4, 3.0, 3.0, 4.0, 3.0],
                       [2.0, 2.2, 1.8, 2.0, 2.0, 2.0, 3.0],
                       [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    assert draw.held_by_other_rois(v, coords).tolist() == [True, True, True, False, False, False, False]
    assert draw.held_by_other_rois(v, coords[:3]).tolist() == [True, True, True, False, False, False, False]
    assert draw.held_by_other_rois(v, np.zeros((4, 0))).shape == (0,)
    assert not draw.held_by_other_rois(v, np.array([[1e30], [3.0], [2.0]])).any()      # (no voxel at all)
    # no base image: no mask
    view_set(v, "cursliceBaseCoords", None)
    assert draw.other_rois_mask(v) is None


def test_keep_out_holds_on_the_rois_own_grid(rv):
    """ROIs that are not on the base's grid: the base's voxels are 2 x 2 x 3 mm, the ROIs' 3 mm,
    shifted by a millimetre. Leaving out the base voxels that show another ROI is not enough then
    -- two base voxels go into one ROI voxel --; with keep_out no voxel of the ROIs' own grid is
    in both, whatever the pair of rectangles (without it, some are)."""
    v = rv
    grid = np.array([[3.0, 0, 0, 1], [0, 3.0, 0, 0], [0, 0, 3.0, 0], [0, 0, 0, 1]])
    view_set(v, "showROIs", "all")
    rects = [[(c1, r1), (c2, r2)] for c1 in (1, 2, 3) for c2 in (c1 + 1, 5) for r1 in (1, 2) for r2 in (r1 + 1, 4)]
    shared = {True: 0, False: 0}
    for keep_out in (False, True):
        for k, first in enumerate(rects):
            second = rects[(3 * k + 5) % len(rects)]
            a = ops.new_roi(v, name=f"A{k}{keep_out}", xform=grid, voxel_size=[3.0, 3.0, 3.0])
            draw.draw_roi(v, "rectangle", 1, region=first)
            b = ops.new_roi(v, name=f"B{k}{keep_out}", xform=grid, voxel_size=[3.0, 3.0, 3.0])
            draw.draw_roi(v, "rectangle", 1, region=second, keep_out=keep_out)
            both = vox(v, a) & vox(v, b)
            shared[keep_out] += bool(both)
            assert vox(v, a) and not (keep_out and both), (first, second, both)
            for roi in (b, a):                                      # (the next pair starts with none shown)
                view_set(v, "currentROI", roi)
                draw.draw_roi(v, "rectangle", 0, region=[(1, 1), (5, 4)])
    assert shared[True] == 0 and shared[False] > 3
    # what is kept out: the other ROI's voxels on the current ROI's grid
    a = ops.new_roi(v, name="A", xform=grid, voxel_size=[3.0, 3.0, 3.0])
    draw.draw_roi(v, "rectangle", 1, region=[(1, 1), (2, 3)])
    b = ops.new_roi(v, name="B", xform=grid, voxel_size=[3.0, 3.0, 3.0])
    theirs = draw.other_rois_coords(v)                              # (every other ROI shown: A, and what the
    others = set().union(*(vox(v, r) for r in range(1, b)))         #  pairs above left behind)
    assert theirs.shape[0] == 3 and {tuple(int(x) for x in col) for col in theirs.T} == others >= vox(v, a) != set()
    view_set(v, "showROIs", "selected")
    assert draw.other_rois_coords(v) is None
    view_set(v, "showROIs", "all")
    view_set(v, "currentROI", np.array([[float(a), float(b)]]))     # (several current ROIs: none to draw on)
    assert draw.other_rois_coords(v) is None
