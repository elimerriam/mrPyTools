"""Plots > 3D Viewer (plot/render3d.py, GLM_v2's renderIn3D) and its voxel geometry
(plot/voxelmesh.py): the geometry against brute force and against the sphere's formulas, the
whole figure on a small synthetic session whose numbers are known, its controls (MATLAB's
callbacks), and read-only checks on the example session. The comparison with MATLAB's own
renderIn3D is tests/test_render3d_reference.py."""

import itertools
import math
import os
import time

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.core.mlr import mlr
from mrpytools.core.validate import isanalysis, isoverlay, isroi
from mrpytools.core.view import to_cell, view_get, view_set
from mrpytools.io import nifti
from mrpytools.io.anat import load_anat
from mrpytools.io.matfile import MatStruct, MatStructArray
from mrpytools.plot import render3d as R
from mrpytools.plot import voxelmesh as VM
from mrpytools.plot.scene3d import ImagePlane, Lines, lit_colors


# ==============================================================================================
# plot/voxelmesh.py against brute force
# ==============================================================================================
def _brute_edges(coords):
    """Every cube edge (a frozenset of its two corners) and how many voxels it belongs to."""
    count = {}
    for x, y, z in np.asarray(coords, dtype=float).T:
        corners = [(x + dx, y + dy, z + dz) for dx in (-.5, .5) for dy in (-.5, .5)
                   for dz in (-.5, .5)]
        for a, b in itertools.combinations(corners, 2):
            if sum(1 for i in range(3) if a[i] != b[i]) == 1:
                count[frozenset((a, b))] = count.get(frozenset((a, b)), 0) + 1
    return count


def _edge_set(rows6):
    return {frozenset(((r[0], r[2], r[4]), (r[1], r[3], r[5]))) for r in np.asarray(rows6)}


def _face_key(corners):
    return frozenset(tuple(float(x) for x in p) for p in np.round(corners, 9))


def _brute_faces(coords):
    count, first = {}, {}
    for k, (x, y, z) in enumerate(np.asarray(coords, dtype=float).T):
        for axis in range(3):
            for s in (-.5, .5):
                c = np.array([x, y, z])
                c[axis] += s
                others = [i for i in range(3) if i != axis]
                pts = []
                for d1, d2 in ((-.5, -.5), (-.5, .5), (.5, .5), (.5, -.5)):
                    p = c.copy()
                    p[others[0]] += d1
                    p[others[1]] += d2
                    pts.append(p)
                key = _face_key(np.array(pts))
                count[key] = count.get(key, 0) + 1
                first.setdefault(key, k)
    return count, first


VOXEL_SETS = {
    "one": [(5, 6, 7)],
    "pair": [(5, 6, 7), (6, 6, 7)],
    "slab": [(x, y, 3) for x in (1, 2) for y in (1, 2)],
    "L with a voxel on top": [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2)],
    "diagonal": [(1, 1, 1), (2, 2, 1), (3, 3, 2)],
    "random": [tuple(p) for p in np.random.default_rng(5).integers(1, 5, (25, 3))],
}


@pytest.mark.parametrize("name", list(VOXEL_SETS))
def test_cube_edges_grid_and_perimeter(name):
    """'Grid' is every cube edge once, 'Perimeter' the edges of one voxel only; both sorted as
    MATLAB's unique/setdiff rows."""
    coords = np.array(sorted(set(VOXEL_SETS[name])), dtype=float).T
    grid, perim = VM.cube_edges(coords)
    count = _brute_edges(coords)
    assert _edge_set(grid) == set(count) and len(grid) == len(count)
    assert _edge_set(perim) == {e for e, n in count.items() if n == 1}
    for rows in (grid, perim):
        assert [tuple(r) for r in rows] == sorted(tuple(r) for r in rows)


@pytest.mark.parametrize("name", list(VOXEL_SETS))
def test_cube_faces_shared_once_or_not_at_all(name):
    """makeCubeFaces: a face two cubes share is drawn once (the first cube's: its colour and
    alpha) or, opaque, not at all; alphas above .985 become 1."""
    coords = np.array(sorted(set(VOXEL_SETS[name])), dtype=float).T
    n = coords.shape[1]
    count, first = _brute_faces(coords)
    rgb = np.random.default_rng(1).uniform(0, 1, (n, 3))
    alpha = np.linspace(0.5, 0.99, n)
    corners, colors, alphas = VM.make_cube_faces(coords, rgb, alpha, opaque=False)
    keys = [_face_key(c) for c in corners]
    assert set(keys) == set(count) and len(keys) == len(count)
    for k, key in enumerate(keys):
        assert np.array_equal(colors[k], rgb[first[key]])
        a = alpha[first[key]]
        assert alphas[k] == (1.0 if a > 0.985 else a)
    corners, colors, alphas = VM.make_cube_faces(coords, opaque=True)
    assert colors is None and np.all(alphas == 1)
    assert {_face_key(c) for c in corners} == {k for k, c in count.items() if c == 1}
    rows = [tuple(np.concatenate([c[:, 0], c[:, 1], c[:, 2]])) for c in corners]
    assert rows == sorted(rows)                        # MATLAB's setdiff order


def test_unique_rows_first_occurrence_and_once_rows():
    a = np.array([[2, 1], [1, 5], [2, 1], [0, 0], [1, 5], [3, 3]])
    rows, idx = VM.unique_rows(a)
    assert rows.tolist() == [[0, 0], [1, 5], [2, 1], [3, 3]] and idx.tolist() == [3, 1, 0, 5]
    rows, idx = VM.once_rows(a)
    assert rows.tolist() == [[0, 0], [3, 3]] and idx.tolist() == [3, 5]
    assert VM.unique_rows(np.zeros((0, 6)))[0].shape == (0, 6)


def test_convert_to_base_is_base2scan_backslash():
    m = np.array([[0.9, 0.1, 0.0, 3.0], [0.0, 1.1, 0.2, -2.0], [0.05, 0.0, 0.8, 1.0],
                  [0, 0, 0, 1.0]])
    p = np.random.default_rng(2).uniform(0, 10, (7, 3))
    b = VM.convert_to_base(p, m)
    assert np.allclose((m @ np.c_[b, np.ones(7)].T)[:3].T, p)
    assert np.array_equal(VM.convert_to_base(p, None), p)


def test_quads_as_a_mesh_and_as_lines():
    q = np.arange(24, dtype=float).reshape(2, 4, 3)
    verts, faces = VM.quad_mesh(q)
    assert np.array_equal(verts, q.reshape(8, 3))
    assert faces.tolist() == [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]
    e = VM.quad_edges(q)
    assert e.shape == (16, 3) and np.array_equal(e[6], q[0, 3]) and np.array_equal(e[7], q[0, 0])
    pts = VM.segment_points(np.array([[1, 2, 3, 4, 5, 6]]))
    assert pts.tolist() == [[1, 3, 5], [2, 4, 6]]


@pytest.mark.parametrize("r", [3.0, 6.5, 9.0])
def test_a_voxel_sphere_encloses_its_voxels(r):
    """The opaque faces of a ball of voxels enclose exactly its number of voxels (also once
    mapped through an affine base2scan: times |det|), approach 4/3 pi r^3; their area is
    exactly twice the ball's projections onto the three planes (the staircase area of a convex
    voxel set), which approaches 6 pi r^2."""
    g = np.mgrid[-10:11, -10:11, -10:11].reshape(3, -1).astype(float)
    ball = g[:, (g ** 2).sum(axis=0) <= r * r] + 20
    n = ball.shape[1]
    corners, _, _ = VM.make_cube_faces(ball, opaque=True)
    owners = VM.voxel_face_owners(ball, corners)
    assert not np.isnan(owners).any()
    vol = VM.enclosed_volume(corners, VM.outward_normals(corners, owners))
    area = VM.quad_areas(corners).sum()
    proj = sum(len({tuple(np.delete(p, k)) for p in ball.T}) for k in range(3))
    assert vol == pytest.approx(n, abs=1e-9) and area == 2 * proj
    assert vol == pytest.approx(4 / 3 * math.pi * r ** 3, rel=0.12 if r < 5 else 0.05)
    assert area == pytest.approx(6 * math.pi * r * r, rel=0.15 if r < 5 else 0.05)
    m = np.array([[0.9, 0.1, 0.0, 3.0], [0.0, 1.1, 0.2, -2.0], [0.05, 0.0, 0.8, 1.0],
                  [0, 0, 0, 1.0]])
    cb, _, _ = VM.make_cube_faces(ball, opaque=True, base2scan=m)
    vb = VM.enclosed_volume(cb, VM.outward_normals(cb, VM.convert_to_base(owners, m)))
    assert vb == pytest.approx(n * abs(np.linalg.det(np.linalg.inv(m)[:3, :3])), rel=1e-12)


# ==============================================================================================
# the pure pieces of renderIn3D
# ==============================================================================================
def test_base_visibility_shows_the_far_side():
    """setBaseVisibility: view(3) (az -37.5, el 30) with XDir reversed shows the low x, high y
    and low z slices; turning XDir back moves x to the other side."""
    assert R.base_visibility(-37.5, 30, True) == {1: 1, 2: 2, 3: 1}
    assert R.base_visibility(-37.5, 30, False) == {1: 2, 2: 2, 3: 1}
    assert R.base_visibility(40, -20, True) == {1: 2, 2: 2, 3: 2}
    assert R.base_visibility(180, 10, True)[2] == 1          # -cos(180) > 0


def test_num2str_roundtrip_is_the_edit_boxes():
    assert R.num2str_roundtrip([0, 2 * math.pi]).tolist() == [0.0, 6.2832]
    assert R.num2str_roundtrip([1.19440087e-04, 2.45908883e+03]).tolist() == \
        [0.00011944009, 2459.0888]
    assert R.num2str_roundtrip([0.2, 1]).tolist() == [0.2, 1.0]


def _overlay_set(data, mask=None, rgb=None, alpha=None, roi_index=(), all_index=None):
    data = np.asarray(data, dtype=float)
    n_vox, n = data.shape
    return R.OverlaySet(
        names=[f"o{k}" for k in range(n)], numbers=list(range(1, n + 1)),
        alpha_numbers=[0] * n, clip=np.tile([0.0, 1.0], (n, 1)), alpha_clip=np.tile([-1.0, 1.0],
                                                                                    (n, 1)),
        data=data, mask=np.ones(data.shape, bool) if mask is None else np.asarray(mask),
        alpha=np.ones(data.shape) if alpha is None else np.asarray(alpha, float),
        alpha_data=np.zeros(data.shape), alpha_mask=np.ones(data.shape, bool),
        scan_coords=np.vstack([np.arange(1, n_vox + 1), np.ones(n_vox), np.ones(n_vox)]),
        rgb=rgb if rgb is not None else np.random.default_rng(0).uniform(0, 1, (n_vox, 3, n)),
        color_ranges=np.tile([0.0, 1.0], (n, 1)), roi_index=list(roi_index),
        all_rois_index=np.arange(n_vox) if all_index is None else np.asarray(all_index),
        alpha_value=1.0)


def test_blend_overlays_premultiplies_and_orders_by_alpha():
    """blendOverlays: c = c1*(1-c2) + c2 of colours premultiplied by alpha, a = a1*(1-a2) + a2,
    then c/a; a voxel masked in every chosen overlay goes; the cubes ordered by alpha."""
    rgb = np.zeros((3, 3, 2))
    rgb[:, :, 0] = [[1, 0, 0], [0.5, 0.5, 0.5], [0, 0, 1]]
    rgb[:, :, 1] = [[0, 1, 0], [0.2, 0.2, 0.2], [0, 0, 0]]
    alpha = np.array([[1.0, 0.5], [0.4, 1.0], [0.8, 0.3]])
    mask = np.array([[True, True], [True, False], [False, False]])
    ov = _overlay_set(np.ones((3, 2)), mask=mask, rgb=rgb, alpha=alpha,
                      roi_index=[np.array([2]), np.array([0, 1])])
    c, a, coords = R.blend_overlays(ov, [1, 2], R.OVERLAY_ROI_MODES[0], [True, True], mask,
                                    np.ones((3, 2), bool))
    c1 = 1.0 * rgb[0, :, 0]
    c2 = 0.5 * rgb[0, :, 1]
    a0 = 1.0 * (1 - 0.5) + 0.5
    expect0 = (c1 * (1 - c2) + c2) / a0
    assert coords[0].tolist() == [2.0, 1.0] and np.allclose(a, [0.4, a0])   # ordered by alpha
    assert np.allclose(c[1], expect0) and np.allclose(c[0], rgb[1, :, 0])
    # one overlay; the restricted modes; nothing chosen
    c, a, coords = R.blend_overlays(ov, [2], R.OVERLAY_ROI_MODES[0], [True, True], mask,
                                    np.ones((3, 2), bool))
    assert coords[0].tolist() == [1.0] and np.allclose(c, rgb[0:1, :, 1])
    c, a, coords = R.blend_overlays(ov, [1], R.OVERLAY_ROI_MODES[2], [False, True], mask,
                                    np.ones((3, 2), bool))
    assert sorted(coords[0].tolist()) == [1.0, 2.0]
    c, a, coords = R.blend_overlays(ov, [1], R.OVERLAY_ROI_MODES[2], [True, False], mask,
                                    np.ones((3, 2), bool))
    assert coords.shape == (3, 0)                       # voxel 3 is masked
    assert R.blend_overlays(ov, [], R.OVERLAY_ROI_MODES[0], [True, True], mask,
                            np.ones((3, 2), bool))[2].shape == (3, 0)


# ==============================================================================================
# a synthetic session: scans 2 x 2 x 3 mm, the scan itself as one base and an oblique 1.5 mm
# anatomy as another, an analysis with co (a ramp in x), amp and ph, a ball and a single-voxel
# ROI in scan voxels
# ==============================================================================================
DIMS = (12, 10, 8)
ANAT = (18, 16, 18)
ANAT_SFORM = np.array([[1.5, 0, 0, -0.5], [0, 1.5, 0, 0.25], [0, 0, 1.5, -1.0], [0, 0, 0, 1.0]])
BALL = [(x, y, z) for x in range(1, 13) for y in range(1, 11) for z in range(1, 9)
        if (x - 6) ** 2 + (y - 5) ** 2 + 4 * (z - 4) ** 2 <= 9]
SINGLE = [(10, 8, 6)]


def _scan_roi(v, voxels, name, color):
    """An ROI in the scan's own voxels (the scan's xform): getROICoordinates gives ``voxels``."""
    c = np.array([[float(p[i]) for p in voxels] for i in range(3)] + [[1.0] * len(voxels)])
    return isroi(MatStruct(name=name, voxelSize=np.asarray(view_get(v, "scanVoxelSize"),
                                                             float).reshape(1, 3),
                           xform=np.asarray(view_get(v, "scanXform"), float), coords=c,
                           color=color, sformCode=1.0))[1]


@pytest.fixture
def ses(tmp_path, monkeypatch):
    rng = np.random.default_rng(11)
    root = tmp_path / "s"
    v = make_session(str(root), [rng.normal(100, 5, DIMS + (4,)).astype(np.float32)],
                     monkeypatch=monkeypatch)
    del mlr.warn
    adir = root / "Anatomy"
    adir.mkdir()
    pd = np.ones((8, 1))
    pd[1:4, 0] = 1.5
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=ANAT_SFORM, qform_code=1.0,
                  sform44=ANAT_SFORM, sform_code=1.0)
    nifti.write_nifti(str(adir / "anat.nii"),
                      rng.uniform(0, 1000, ANAT).astype(np.float32), h, "float32")
    load_anat(v, "run01.nii", str(root / "Raw" / "TSeries"))         # base 1: the scan itself
    load_anat(v, "anat.nii", str(adir))                               # base 2: the anatomy
    x = np.arange(1, DIMS[0] + 1, dtype=float)
    co = np.broadcast_to(((x - 1) / (DIMS[0] - 1))[:, None, None], DIMS).copy()
    co[0, 0, 0] = np.nan
    amp = rng.uniform(0, 10, DIMS)
    ph = rng.uniform(0, 2 * np.pi, DIMS)
    ovs = MatStructArray([isoverlay(MatStruct(
        groupName="Raw", name=n, params=MatStruct(), range=np.array([rng_]),
        clip=np.array([clip]), data=to_cell([d])))[1] for n, d, rng_, clip in
        (("co", co, [0.0, 1.0], [0.25, 1.0]), ("amp", amp, [0.0, 10.0], [0.0, 10.0]),
         ("ph", ph, [0.0, 2 * np.pi], [0.0, 2 * np.pi]))])
    an = isanalysis(MatStruct(name="test", groupName="Raw", type="dummy", overlays=ovs,
                              curOverlay=1.0, params=MatStruct(), d=to_cell([None])))[1]
    view_set(v, "newAnalysis", an)
    view_set(v, "newROI", _scan_roi(v, BALL, "ball", "red"))
    view_set(v, "newROI", _scan_roi(v, SINGLE, "single", "green"))
    view_set(v, "showROIs", "all")
    view_set(v, "clipAcrossOverlays", 0)
    view_set(v, "curBase", 1)
    yield v, {"co": co, "amp": amp, "ph": ph}
    R._OPEN.clear()
    mlr.reset()


def test_synthetic_rois_are_their_scan_voxels_in_base_coordinates(ses):
    """On the scan as base (base2scan the identity) each ROI is drawn around its scan voxels:
    'Opaque' encloses exactly their number of voxels; on the oblique anatomy the same faces
    mapped by base2scan \\ (volume times |det|)."""
    from mrpytools.core.roi_coords import get_roi_coordinates
    v, _ = ses
    fig = R.render_in_3d(v, show=False)
    assert np.allclose(fig.d.base2scan, np.eye(4)) and len(fig.d.rois) == 2
    for roi, voxels in zip(fig.d.rois, (BALL, SINGLE)):
        assert {tuple(p) for p in roi.coords.T.astype(int)} == set(voxels)
        assert np.array_equal(roi.coords, get_roi_coordinates(v, roi.number)[0])
        grid, perim = VM.cube_edges(roi.coords)
        assert np.allclose(roi.grid, VM.segment_points(grid))
        assert np.allclose(roi.perimeter, VM.segment_points(perim))
        owners = VM.voxel_face_owners(roi.coords, roi.faces)
        vol = VM.enclosed_volume(roi.faces, VM.outward_normals(roi.faces, owners))
        assert vol == pytest.approx(len(voxels))
    assert fig.d.rois[1].color == (0.0, 1.0, 0.0)
    view_set(v, "curBase", 2)
    fig2 = R.render_in_3d(v, show=False)
    b2s = np.asarray(view_get(v, "base2scan"), float)
    det = abs(np.linalg.det(np.linalg.inv(b2s)[:3, :3]))
    for r1, r2 in zip(fig.d.rois, fig2.d.rois):
        assert np.allclose(r2.faces, VM.convert_to_base(r1.faces.reshape(-1, 3), b2s)
                           .reshape(-1, 4, 3))
        owners = VM.convert_to_base(VM.voxel_face_owners(r1.coords, r1.faces), b2s)
        vol = VM.enclosed_volume(r2.faces, VM.outward_normals(r2.faces, owners))
        assert vol == pytest.approx(r1.coords.shape[1] * det, rel=1e-9)


def test_synthetic_box_and_base_slices(ses):
    """The box is floor/ceil of the ROI voxels' base coordinates (inside the base); each of the
    six slices is the base's slice at a side of the box, cropped to it, through gray/clip/gamma,
    placed half a voxel outside the box with pixel centres on voxel centres."""
    from mrpytools.render.base import get_base_slice
    from mrpytools.render.imgproc import rescale2rgb
    from mrpytools import mlab
    v, _ = ses
    view_set(v, "curBase", 2)
    fig = R.render_in_3d(v, show=False)
    d = fig.d
    b2s = np.asarray(view_get(v, "base2scan"), float)
    allc = np.hstack([r.coords for r in d.rois])
    b = VM.convert_to_base(allc.T, b2s)
    dims = np.ravel(view_get(v, "baseDims")).astype(float)
    lo, hi = d.box
    assert np.array_equal(lo, np.maximum(np.floor(b.min(axis=0)), 1))
    assert np.array_equal(hi, np.minimum(np.ceil(b.max(axis=0)), dims))
    assert sorted(d.planes) == [(k, s) for k in (1, 2, 3) for s in (1, 2)]
    clip, gamma = view_get(v, "baseClip"), float(np.ravel(view_get(v, "baseGamma"))[0])
    for (dim, side), p in d.planes.items():
        o1, o2 = [k for k in (1, 2, 3) if k != dim]
        k = int((lo if side == 1 else hi)[dim - 1])
        im = get_base_slice(v, k, dim, 0, view_get(v, "curBase"), 0)[0]
        expect = rescale2rgb(im, mlab.gray(256), clip, gamma)
        expect = expect[int(lo[o1 - 1]) - 1:int(hi[o1 - 1]), int(lo[o2 - 1]) - 1:int(hi[o2 - 1])]
        assert np.array_equal(p.rgb, expect)
        first = p.transform @ [1, 1, 0, 1]
        assert first[dim - 1] == k + (-0.5 if side == 1 else 0.5)
        assert first[o1 - 1] == lo[o1 - 1] and first[o2 - 1] == lo[o2 - 1]
        last = p.transform @ [p.rgb.shape[1], p.rgb.shape[0], 0, 1]
        assert last[o1 - 1] == hi[o1 - 1] and last[o2 - 1] == hi[o2 - 1]
    # view(3) with XDir reversed: the low x, high y, low z slices
    tags = [it.tag for it in fig.scene().items if isinstance(it, ImagePlane)]
    assert tags == ["base:1:1", "base:2:2", "base:3:1"]


def test_synthetic_overlay_voxels_and_their_colours(ses):
    """The cubes are the scan voxels in the box that pass the clip (co >= .25; NaN out), in
    renderIn3D's colours -- each overlay's colormap over its rounded clip, the default -- or the
    main window's (colors='main window': compute_overlay's at those voxels); the dialog shows the
    range the colours span; 'Restrict to all ROIs' keeps the ROIs' voxels."""
    from mrpytools.core.prefs import set_pref
    from mrpytools.render.imgproc import rescale2rgb
    from mrpytools.render.overlay import compute_overlay
    v, data = ses
    set_pref("interpMethod", "nearest")
    fig = R.render_in_3d(v, show=False)
    ov = fig.d.overlay
    lo, hi = fig.d.box
    co = data["co"]
    expect = {(i + 1, j + 1, k + 1) for i, j, k in zip(*np.nonzero(co >= 0.25))
              if lo[0] <= i + 1 <= hi[0] and lo[1] <= j + 1 <= hi[1] and lo[2] <= k + 1 <= hi[2]}
    assert {tuple(p) for p in ov.scan_coords.T.astype(int)} == expect
    assert ov.names == ["co"] and ov.clip.tolist() == [[0.25, 1.0]]
    assert fig.d.colors == "matlab" and ov.color_ranges.tolist() == [[0.25, 1.0]]
    cmap = np.asarray(view_get(v, "overlayCmap", 1), float)
    assert np.array_equal(ov.rgb[:, :, 0], rescale2rgb(ov.data[:, 0], cmap, [0.25, 1.0]))
    info = {row[0]: row for row in fig.params_info()}
    assert info["colorRange"][1] == "co [0.25 1]" and "editable=0" in info["colorRange"]
    assert fig.defaults()["colorRange"] == "co [0.25 1]"
    # the main window's colours at the same voxels
    w = R.render_in_3d(v, show=False, colors="main window")
    assert w.d.colors == "main window" and w.d.overlay.color_ranges.tolist() == [[0.0, 1.0]]
    pts = np.vstack([ov.scan_coords, np.ones(ov.scan_coords.shape[1])])
    o = compute_overlay(v, np.eye(4), pts, [pts.shape[1], 1])
    assert np.array_equal(o.RGB[:, 0, :, 0], w.d.overlay.rgb[:, :, 0])
    assert w.color_range_text() == "co [0 1]"
    with pytest.raises(ValueError):
        R.render_in_3d(v, show=False, colors="fixed")
    # the reviewer's example: clip [0.2 1], range [0 1] -- 0.6 is colormap row 128 in MATLAB's
    # 3-D figure (round(255 * 0.4999...) + 1: (0.6 - 0.2)/0.8 is just below 0.5 in floating
    # point, in MATLAB's rescale2rgb as here), row 154 with the main window's scaling
    assert np.array_equal(rescale2rgb(np.array([0.6]), cmap, [0.2, 1.0]).reshape(3), cmap[127])
    assert np.array_equal(rescale2rgb(np.array([0.6]), cmap, [0.0, 1.0]).reshape(3), cmap[153])
    # the cubes: opaque (alpha 1), every voxel's colour; restricted to the ROIs
    corners, rgb, alphas = fig.cubes
    assert np.all(alphas == 1)
    cubes = {tuple(p) for p in ov.scan_coords.T.astype(int)}
    assert len(corners) == len(VM.make_cube_faces(ov.scan_coords, opaque=True)[0])
    fig.dialog_callback(dict(fig.params, overlayRoiMode="Restrict to all ROIs"))
    owners = VM.voxel_face_owners(ov.scan_coords, fig.cubes[0])
    roi_vox = {tuple(p) for r in fig.d.rois for p in r.coords.T.astype(int)}
    shown = {tuple(p) for p in owners[~np.isnan(owners[:, 0])].astype(int)}
    assert shown <= roi_vox & cubes and shown


def test_synthetic_alpha_overlay_makes_cubes_translucent(ses):
    """co with amp as its alpha overlay: each cube's alpha is the alpha slider times
    (amp - range1)/(range2 - range1) (renderIn3D's range: amp's clip [0 10]), shared faces drawn
    once, the mesh translucent with its faces ordered back to front and its opacities those of
    MATLAB's 64-level alphamap; 'Use Alpha Overlay' off: the slider's alpha only."""
    v, data = ses
    view_set(v, "alphaOverlay", 2, 1)
    fig = R.render_in_3d(v, show=False)
    ov = fig.d.overlay
    amp = data["amp"]
    idx = tuple((ov.scan_coords - 1).astype(int))
    assert ov.alpha_numbers == [2] and np.allclose(ov.alpha[:, 0], amp[idx] / 10.0)
    assert ov.alpha_ranges.tolist() == [[0.0, 10.0]]
    corners, rgb, alphas = fig.cubes
    assert alphas.min() < 1 and len(corners) > len(VM.make_cube_faces(ov.scan_coords,
                                                                        opaque=True)[0])
    mesh = fig.scene().item("overlay")
    assert mesh.translucent
    assert np.array_equal(np.sort(mesh.colors[::4, 3]), np.sort(R.displayed_alpha(alphas)))
    centres = mesh.vertices.reshape(-1, 4, 3).mean(axis=1) * fig._signs()
    depth = centres @ fig.view_direction()
    assert np.all(np.diff(depth) >= -1e-9)                # back to front
    fig.dialog_callback(dict(fig.params, useAlphaOverlay=0, overlayAlpha=1.0))
    assert np.all(fig.cubes[2] == 1) and not fig.scene().item("overlay").translucent


def test_synthetic_controls_are_matlabs_callbacks(ses):
    """drawRois, showRois, Show Overlay, the overlay list (several blended, none: no cubes),
    the clip boxes (clamped to the clip; the voxels at or beyond the new limit go), Show Base
    (also after a turn of the view), Reverse X Axis, the azimuth/elevation boxes and a turn
    with the mouse."""
    v, _ = ses
    view_set(v, "curOverlay", [1, 3])
    view_set(v, "curBase", 2)
    fig = R.render_in_3d(v, show=True)
    h = mlr.ui.current_scene(R.WINDOW)
    assert h is fig.handle and h.scene.name.startswith("RenderRois3D - ")
    kinds = lambda: [(type(i).__name__, i.tag) for i in h.scene.items]   # noqa: E731
    assert ("Lines", "roi:ball") in kinds() and ("Mesh", "overlay") in kinds()
    assert fig.params["oneOverlay"] == 0                  # two overlays: clip boxes disabled
    fig.dialog_callback(dict(fig.params, roiDisplay="Opaque"))
    assert ("Mesh", "roi:ball") in kinds() and ("Lines", "roi:ball:edges") in kinds()
    fig.dialog_callback(dict(fig.params, roiDisplay="Grid"))
    grid = h.scene.item("roi:ball")
    assert isinstance(grid, Lines) and len(grid.points) == len(fig.d.rois[0].grid)
    fig.dialog_callback(dict(fig.params, **{"ROI: single": 0}))
    assert ("Lines", "roi:single") not in kinds() and ("Lines", "roi:ball") in kinds()
    fig.dialog_callback(dict(fig.params, showROIs=0))
    assert not any(t.startswith("roi:") for _, t in kinds())
    fig.dialog_callback(dict(fig.params, showROIs=1, showOverlay=0))
    assert ("Mesh", "overlay") not in kinds() and ("Lines", "roi:ball") in kinds()
    fig.dialog_callback(dict(fig.params, showOverlay=1))
    two = len(fig.cubes[0])
    fig.dialog_callback(dict(fig.params, **{"overlay: ph": 0}))       # only co: clip boxes on
    assert fig.params["oneOverlay"] == 1 and fig.params["overlayMin"] == 0.25
    n_co = len(fig.cubes[0])
    assert n_co <= two
    fig.dialog_callback(dict(fig.params, overlayMin=0.0))             # below the clip: clamped
    assert fig.params["overlayMin"] == 0.25 and fig.current_clip[0, 0] == 0.25
    fig.dialog_callback(dict(fig.params, overlayMin=0.5))
    co = fig.d.overlay.data[:, 0]
    assert np.array_equal(fig.clipped_mask[:, 0], fig.d.overlay.mask[:, 0] & (co > 0.5)
                          & (co < 1.0))
    assert len(fig.cubes[0]) < n_co
    fig.dialog_callback(dict(fig.params, **{"overlay: co": 0}))       # nothing chosen
    assert fig.cubes[0].shape == (0, 4, 3) and ("Mesh", "overlay") not in kinds()
    fig.dialog_callback(dict(fig.params, **{"overlay: co": 1}))
    # the base: Show Base off stays off when the view turns
    assert sum(isinstance(i, ImagePlane) for i in h.scene.items) == 3
    fig.dialog_callback(dict(fig.params, showBase=0))
    assert not any(isinstance(i, ImagePlane) for i in h.scene.items)
    h.camera_moved(40.4, -20.6)
    assert not any(isinstance(i, ImagePlane) for i in h.scene.items)
    assert fig.params["azimuth"] == 40 and fig.params["elevation"] == -21
    assert h.scene.camera.azimuth == 40.4                 # the view stays where the mouse left it
    fig.dialog_callback(dict(fig.params, showBase=1))
    assert [i.tag for i in h.scene.items if isinstance(i, ImagePlane)] == \
        ["base:1:2", "base:2:2", "base:3:2"]
    fig.dialog_callback(dict(fig.params, reverseX=0))
    assert h.scene.xdir == "normal"
    assert [i.tag for i in h.scene.items if isinstance(i, ImagePlane)][0] == "base:1:1"
    fig.dialog_callback(dict(fig.params, azimuth=100.0, elevation=45.0))
    assert (h.scene.camera.azimuth, h.scene.camera.elevation) == (100.0, 45.0)
    assert fig.base_sides == R.base_visibility(100, 45, False)
    limits = h.scene.limits
    assert limits == fig.limits and all(a < b for a, b in limits)
    fig.close()
    assert h.closed and fig.closed


def test_synthetic_redraws_reuse_what_did_not_change(ses):
    """A redraw for something else hands the window the very same items; a turn of the view
    relights the opaque meshes with their geometry arrays kept (a recolour), and the slices."""
    v, _ = ses
    fig = R.render_in_3d(v, show=True)
    h = fig.handle
    before = list(h.scene.items)
    fig.dialog_callback(dict(fig.params, **{"ROI: single": 0}))
    after = h.scene.items
    assert all(any(a is b for b in before) for a in after)
    ov1 = h.scene.item("overlay")
    h.camera_moved(10, 20)
    ov2 = h.scene.item("overlay")
    assert ov2 is not ov1 and ov2.vertices is ov1.vertices and ov2.faces is ov1.faces
    assert not np.array_equal(ov1.colors, ov2.colors)
    fig.close()


def test_synthetic_lighting_of_the_slices_and_cubes(ses):
    """The base slices and the cubes are lit with MATLAB's model under the two camlights made
    for view(3): the colours are lit_colors of the stored colours with the face's normal."""
    v, _ = ses
    fig = R.render_in_3d(v, show=False)
    sc = fig.scene()
    plane = next(i for i in sc.items if isinstance(i, ImagePlane))
    p = fig.d.planes[(1, 1)]
    n = np.array([1.0, 0, 0])
    expect = lit_colors(np.tile(n, (p.rgb.size // 3, 1)), p.rgb.reshape(-1, 3),
                        fig.view_direction(), fig.lights(), R.DEFAULT_LIGHTING)
    assert np.allclose(plane.image.reshape(-1, 3), expect)
    L1, L2 = fig.lights()
    assert np.allclose(L1, -L2)
    mesh = sc.item("overlay")
    corners, rgb, _ = fig.cubes
    normals = VM.quad_normals(corners * fig._signs())
    lit = lit_colors(normals, rgb, fig.view_direction(), fig.lights(), R.OVERLAY_LIGHTING)
    assert np.allclose(mesh.colors[::4, :3], lit)
    fig.dialog_callback(dict(fig.params, reverseX=0))
    assert np.allclose(fig.lights()[0], L1 * [-1, 1, 1])     # fixed in the data


def test_synthetic_warnings_when_nothing_to_draw(ses, headless_ui):
    v, _ = ses
    view_set(v, "showROIs", "hide")
    assert R.render_in_3d(v) is None
    assert headless_ui.warnings[-1] == "(renderRois3D) Please make at least one ROI visible"
    view_set(v, "showROIs", "all")
    view_set(v, "deleteROI", 1)
    view_set(v, "deleteROI", 1)
    view_set(v, "newROI", _scan_roi(v, [(40, 40, 40)], "outside", "blue"))
    assert R.render_in_3d(v) is None
    assert "no voxel" in headless_ui.warnings[-1]
    assert mlr.ui.current_scene(R.WINDOW) is None


def test_synthetic_surface_base(ses):
    """A surface base: the inner and outer surfaces at the view's cortical depths, the vertices
    whose mid depth is in the box and the triangles among them, coloured by the base data;
    their depth and alpha follow the controls (translucent: ordered back to front)."""
    v, _ = ses
    fig = R.render_in_3d(v, show=False)
    lo, hi = fig.d.box
    # a little surface base: a grid of vertices across the box
    xs, ys = np.meshgrid(np.linspace(lo[0] - 2, hi[0] + 2, 9), np.linspace(lo[1] - 2, hi[1] + 2, 8),
                         indexing="ij")
    inner = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, (lo[2] + hi[2]) / 2)])
    outer = inner + [0, 0, 1.0]
    tris = []
    for i in range(8):
        for j in range(7):
            a = i * 8 + j + 1
            tris += [[a, a + 8, a + 9], [a, a + 9, a + 1]]
    curv = np.linspace(-1, 1, len(inner))
    s = R.BaseSurfaces                       # (built by hand: a grid across the box)
    mid = (inner + outer) / 2
    keep = np.all((mid >= lo) & (mid <= hi), axis=1)
    from mrpytools.render.imgproc import rescale2rgb
    from mrpytools import mlab
    ren = np.zeros(len(inner) + 1, int)
    ren[1:][keep] = np.arange(1, keep.sum() + 1)
    faces = ren[np.array(tris)]
    faces = faces[np.all(faces > 0, axis=1)] - 1
    surf = s(inner[keep], outer[keep], faces, rescale2rgb(curv[keep], mlab.gray(256), [-1.5, 1.5]),
             np.linspace(0, 1, 11), (0.2, 0.8))
    d = R.Render3D("t", 2, 1, fig.d.base2scan, (1.0, 1.0, 1.0), fig.d.box, fig.d.rois, {},
                   surf, fig.d.overlay)
    f2 = R.RenderIn3D(d)
    sc = f2.scene()
    inner_m, outer_m = sc.item("surface:inner"), sc.item("surface:outer")
    assert np.allclose(inner_m.vertices, surf.inner + 0.2 * (surf.outer - surf.inner))
    assert np.allclose(outer_m.vertices, surf.inner + 0.8 * (surf.outer - surf.inner))
    assert f2.params_info()[-9][0] == "showInnerSurface"
    f2.dialog_callback(dict(f2.defaults(), innerDepth=0.5, outerAlpha=0.5, showInnerSurface=1))
    sc = f2.scene()
    assert np.allclose(sc.item("surface:inner").vertices, surf.inner + 0.5 * (surf.outer -
                                                                             surf.inner))
    assert sc.item("surface:outer").translucent
    f2.dialog_callback(dict(f2.params, showInnerSurface=0))
    assert f2.scene().item("surface:inner") is None


# ==============================================================================================
# 3D Viewer review fixes (2026-11-25)
# ==============================================================================================
def test_set_range_to_max_alpha_overlay_uses_the_whole_scan(ses):
    """renderIn3D narrows a setRangeToMax alpha overlay's range to its values before it reduces
    the data to the box (renderIn3D.m:305-312): over the whole scan where the alpha overlay passes
    its own mask -- not over the voxels in the box; the main window's colours keep their own
    rule (the voxels shown, its range clamped)."""
    from mrpytools.core.viewset_analysis import _set_overlay_field
    v, data = ses
    view_set(v, "alphaOverlay", 2, 1)
    _set_overlay_field(v, view_get(v, "currentAnalysis"), 2, "colormapType", "setRangeToMax")
    view_set(v, "overlayMin", 0.5, 2)                     # amp's mask: 0.5 <= amp <= 9.5
    view_set(v, "overlayMax", 9.5, 2)
    amp = data["amp"]
    fig = R.render_in_3d(v, show=False)
    ov = fig.d.overlay
    passing = amp[(amp >= 0.5) & (amp <= 9.5)]
    whole = [max(0.5, passing.min()), min(passing.max(), 9.5)]
    assert np.allclose(ov.alpha_ranges[0], whole, rtol=0, atol=1e-6)    # (defaultPrecision)
    lo, hi = fig.d.box
    box = amp[int(lo[0]) - 1:int(hi[0]), int(lo[1]) - 1:int(hi[1]), int(lo[2]) - 1:int(hi[2])]
    in_box = box[(box >= 0.5) & (box <= 9.5)]
    assert (in_box.min(), in_box.max()) != (passing.min(), passing.max())   # (a real test)
    idx = tuple((ov.scan_coords - 1).astype(int))
    a = (amp[idx].astype(np.float32).astype(float) - ov.alpha_ranges[0, 0]) / np.diff(
        ov.alpha_ranges[0])
    assert np.allclose(ov.alpha[:, 0], a)                 # not clamped: renderIn3D's
    w = R.render_in_3d(v, show=False, colors="main window").d.overlay
    assert 0 <= w.alpha.min() and w.alpha.max() <= 1


def test_displayed_alpha_is_matlabs_64_level_alphamap():
    """FaceVertexAlphaData go through the figure's alphamap (64 opacities, ALim [0 1]): index
    fix(a*64)+1, so 0.5 shows as 32/63, 1 as 1, anything below 0 as 0."""
    a = R.displayed_alpha([0.0, 0.5, 0.984, 0.99, 1.0, 1.5, -0.2, np.nan, 0.3])
    assert np.allclose(a, [0, 32 / 63, 62 / 63, 1, 1, 1, 0, 0, 19 / 63])
    assert abs(R.displayed_alpha(0.5) - 0.508) < 1e-3


def test_opaque_roi_faces_lie_behind_their_edges(ses):
    """'Opaque': the lit faces and their edges are two items at the same depth (one patch in
    MATLAB, whose edges show over its faces): the faces carry a polygon offset, so that the
    window draws the edges in front instead of z-fighting with them."""
    from mrpytools.plot.scene3d import Mesh, draw_states
    v, _ = ses
    fig = R.render_in_3d(v, show=False)
    fig.dialog_callback(dict(fig.defaults(), roiDisplay="Opaque"))
    sc = fig.scene()
    faces, edges = sc.item("roi:ball"), sc.item("roi:ball:edges")
    assert isinstance(faces, Mesh) and faces.polygon_offset and isinstance(edges, Lines)
    states = dict(zip((it.tag for it in sc.items), draw_states(sc)))
    assert states["roi:ball"].polygon_offset and not states["roi:ball:edges"].polygon_offset
    assert not states["overlay"].polygon_offset and states["overlay"].depth_write


def test_too_many_cubes_are_not_drawn(ses, headless_ui):
    """More than max_cubes overlay cubes: none is drawn -- a warning the first time and a line
    under the view say why -- until the controls bring the number down."""
    v, _ = ses
    full = R.render_in_3d(v, show=False)
    n_all = full.d.overlay.data.shape[0]
    n_rois = len(full.d.overlay.all_rois_index)
    fig = R.render_in_3d(v, show=False, max_cubes=n_rois)
    assert fig.too_many == n_all > n_rois and fig.cubes[0].shape == (0, 4, 3)
    assert f"{n_all:,} voxels" in headless_ui.warnings[-1]
    sc = fig.scene()
    assert sc.item("overlay") is None and "not drawn" in sc.status
    n_warn = len(headless_ui.warnings)
    fig.dialog_callback(dict(fig.defaults(), overlayAlpha=0.5))           # still too many
    assert fig.too_many and len(headless_ui.warnings) == n_warn             # warned once
    fig.dialog_callback(dict(fig.params, overlayRoiMode="Restrict to all ROIs"))
    assert not fig.too_many and len(fig.cubes[0]) and fig.scene().status == ""
    assert R.render_in_3d(v, show=False, max_cubes=0).too_many == 0       # no limit
    assert R.MAX_CUBES == 250_000


def test_closing_the_figure_lets_it_go(ses):
    """A closed 3D Viewer is no longer kept as the open one, and lets go of its data; closing
    the main window closes it through its scene (QtUI.close_figures -> close_scenes)."""
    v, _ = ses
    fig = R.render_in_3d(v, show=True)
    assert R._OPEN[R.WINDOW] is fig
    fig.close()
    assert fig.closed and R.WINDOW not in R._OPEN and fig.d is None and fig.cubes is None
    fig2 = R.render_in_3d(v, show=True)
    mlr.ui.close_scenes()
    assert fig2.closed and not R._OPEN
    fig3 = R.render_in_3d(v, show=True)
    R.close_render_in_3d()
    assert fig3.closed and fig3.handle is None and not R._OPEN


class _FakeDialog:
    """A modeless params dialog as QtUI makes it, for the controls' rebuilds."""

    def __init__(self, info, values, cancel):
        self.info, self.values, self.cancel, self.closed = info, dict(values), cancel, False

    def set_values(self, values):
        self.values.update(values)

    def close(self):
        if not self.closed:
            self.closed = True
            self.cancel()                     # (QtUI: closing a dialog runs its cancel_callback)


def test_clip_arrows_step_through_the_overlay_chosen(ses, monkeypatch):
    """MATLAB's Min/Max sliders take the chosen overlay's clip as their range, and so their step
    (1%): choosing another overlay alone rebuilds the controls in place with that step (the old
    dialog's cancel does not close the figure)."""
    v, _ = ses
    made = []

    def params_dialog(title, info, defaults=None, *, callback=None, ok_callback=None,
                      cancel_callback=None, replace=None, **kw):
        dlg = _FakeDialog(info, defaults or {}, cancel_callback)
        made.append((dlg, replace))
        if replace is not None:
            replace.close()
        return dlg
    monkeypatch.setattr(mlr.ui, "params_dialog", params_dialog)
    view_set(v, "curOverlay", [1, 3])
    fig = R.render_in_3d(v, show=True)
    step = lambda info: next(r for r in info if r[0] == "overlayMin")[2]   # noqa: E731
    assert len(made) == 1 and step(made[0][0].info) == "incdec=[-0.0075 0.0075]"
    fig.dialog_callback(dict(fig.params, **{"overlay: co": 0}))           # ph alone
    assert len(made) == 2 and made[1][1] is made[0][0] and made[0][0].closed
    assert not fig.closed and fig.dialog is made[1][0]
    assert step(made[1][0].info) == f"incdec=[-{6.2832 / 100} {6.2832 / 100}]"
    assert made[1][0].values["overlayMin"] == 0.0 and made[1][0].values["oneOverlay"] == 1
    fig.dialog_callback(dict(fig.params, **{"overlay: co": 1, "overlay: ph": 0}))   # co alone
    assert len(made) == 3 and step(made[2][0].info) == "incdec=[-0.0075 0.0075]"
    fig.dialog_callback(dict(fig.params, overlayAlpha=0.5))               # nothing to rebuild
    assert len(made) == 3
    fig.close()


def test_rois_outside_the_base_are_named_as_such(ses, headless_ui):
    """On a base smaller than the scan, an ROI whose voxels all lie outside the base: the
    warning says so (not 'no voxel in this scan'), by the voxel centres or by MATLAB's test; an
    ROI partly drawn keeps the others, and the emptied one's row says why."""
    v, _ = ses
    rng = np.random.default_rng(3)
    pd = np.ones((8, 1))
    pd[1:4, 0] = 1.5
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=ANAT_SFORM, qform_code=1.0,
                  sform44=ANAT_SFORM, sform_code=1.0)
    adir = os.path.join(str(mlr.home_dir), "Anatomy")
    nifti.write_nifti(os.path.join(adir, "small.nii"),
                      rng.uniform(0, 1000, (5, 5, 5)).astype(np.float32), h, "float32")
    load_anat(v, "small.nii", adir)
    assert np.ravel(view_get(v, "baseDims")).tolist() == [5, 5, 5]
    fig = R.render_in_3d(v, show=False, fix_outside_voxels=False)    # the ball partly kept
    single = fig.d.rois[1]
    assert single.empty and single.outside == 1 and not fig.d.rois[0].empty
    row = next(r for r in fig.params_info() if r[0] == "ROI: single")
    assert "all its voxels are outside the base anatomy" in row[-1]
    view_set(v, "deleteROI", 1)                                      # only 'single' is left
    assert R.render_in_3d(v, show=False, fix_outside_voxels=False) is None
    assert "outside the base anatomy by MATLAB's test" in headless_ui.warnings[-1]
    assert R.render_in_3d(v, show=False) is None
    assert headless_ui.warnings[-1] == ("(renderRois3D) Every voxel of the visible ROIs lies "
                                        "outside the base anatomy: nothing to draw")


def test_reverse_x_keeps_the_axis_limits(ses):
    """Reverse X Axis mirrors the view but keeps MATLAB's axis limits in data coordinates (the
    window then keeps its zoom and mirrors its centre)."""
    from mrpytools.plot.scene3d import scene_bounds, scene_data_bounds
    v, _ = ses
    fig = R.render_in_3d(v, show=False)
    before = fig.scene()
    fig.dialog_callback(dict(fig.defaults(), reverseX=0))
    after = fig.scene()
    assert after.xdir == "normal" and before.xdir == "reverse" and after.limits == before.limits
    for a, b in zip(scene_data_bounds(before), scene_data_bounds(after)):
        assert np.allclose(a, b)
    assert not np.allclose(scene_bounds(before)[0], scene_bounds(after)[0])


# ==============================================================================================
# the menu item
# ==============================================================================================
def test_the_menu_item_runs_render_in_3d():
    from mrpytools.plugins.registry import menu_entry, resolve
    e = menu_entry("viewIn3DMenuItem")
    assert e.label == "3D Viewer" and e.menu == "/Plots" and e.concurrent
    assert resolve(e.run) is R.render_in_3d_command


# ==============================================================================================
# the example session (read only)
# ==============================================================================================
@pytest.fixture
def example(session_dir):
    from mrpytools.core.lastview import mr_open_window
    from mrpytools.core.mlr import close_session, open_session
    open_session(session_dir)
    v = mr_open_window(figure=1.0)
    view_set(v, "curOverlay", 1)
    yield v
    R._OPEN.clear()
    close_session()


@pytest.mark.session
def test_example_session_three_bases(example, headless_ui):
    """The restored flat base, the 0.7 mm anatomy and the left surface: lV1 drawn, the overlay
    cubes in renderIn3D's colours (the main window's with colors='main window'), in seconds; the
    flat's ROI voxels are its pixels (at the view's cortical depth) whose base voxel is in
    lV1."""
    from mrpytools.core.prefs import set_pref
    from mrpytools.core.roi_coords import get_roi_coordinates
    from mrpytools.render.base import get_base_slice
    from mrpytools.render.imgproc import rescale2rgb
    from mrpytools.render.overlay import compute_overlay
    from mrpytools.render.rois import mr_sub2ind
    from mrpytools import mlab
    v = example
    set_pref("interpMethod", "nearest")
    t = time.time()
    flat = R.render_in_3d(v, show=False)
    assert time.time() - t < 20
    d = flat.d
    assert d.base_type == 1 and d.base2scan is None and sorted(d.planes) == [(3, 1), (3, 2)]
    roi = d.rois[0]
    assert roi.name == "lV1" and roi.coords.shape[1] > 1000 and np.all(roi.coords[2] == 1)
    rc = get_roi_coordinates(v, 1, 0, None, base_num=view_get(v, "curBase"))[0]
    _, _, ch = get_base_slice(v, 1, 3, float(view_get(v, "rotate")), view_get(v, "curBase"), 1)
    cm = view_get(v, "baseCoordMap")
    k = int(np.flatnonzero(np.isclose(np.linspace(0, 1, 11), 0.5))[0])
    c = mlab.mround(ch[:, :, k])
    dims = np.ravel(cm.dims)
    lin = mr_sub2ind(dims, c[0], c[1], c[2])
    roi_lin = set(mr_sub2ind(dims, rc[0], rc[1], rc[2]).tolist())
    rows, cols = np.ravel(view_get(v, "baseDims"))[:2].astype(int)
    expect = {(i % rows + 1, i // rows + 1) for i in range(len(lin)) if lin[i] in roi_lin}
    assert {(int(a), int(b)) for a, b in roi.coords[:2].T} == expect
    # the volume base
    load_anat(v, "anat01_mr_0050.nii", os.path.join(str(mlr.home_dir), "Anatomy"))
    t = time.time()
    vol = R.render_in_3d(v, show=False, colors="main window")
    assert time.time() - t < 20
    d = vol.d
    assert d.base_type == 0 and len(d.planes) == 6 and d.overlay.n == 1
    assert np.array_equal(d.rois[0].coords, get_roi_coordinates(v, 1)[0])
    ov = d.overlay
    b2s = np.asarray(view_get(v, "base2scan"), float)
    pts = np.vstack([VM.convert_to_base(ov.scan_coords.T, b2s).T, np.ones(ov.data.shape[0])])
    o = compute_overlay(v, b2s, pts, [pts.shape[1], 1])
    assert np.array_equal(o.RGB[:, 0, :, 0], ov.rgb[:, :, 0])
    corners = vol.cubes[0]
    lo, hi = d.box
    assert len(corners) and np.all(np.asarray(pts[:3].T) >= lo) and np.all(pts[:3].T <= hi)
    # renderIn3D's colours (the default): co over its clip [0.2 1], not its range [0 1]
    m = R.render_in_3d(v, show=False).d.overlay
    cmap = np.asarray(view_get(v, "overlayCmap", 1), float)
    assert m.color_ranges.tolist() == [[0.2, 1.0]] and np.array_equal(m.scan_coords,
                                                                      ov.scan_coords)
    assert np.array_equal(m.rgb[:, :, 0], rescale2rgb(m.data[:, 0], cmap, [0.2, 1.0]))
    assert not np.array_equal(m.rgb, ov.rgb)
    # the surface base
    view_set(v, "curBase", 1)
    surf = R.render_in_3d(v, show=False)
    s = surf.d.surfaces
    assert surf.d.base_type == 2 and len(s.faces) > 1000 and s.depth == (0.5, 0.5)
    mid = (s.inner + s.outer) / 2
    assert np.all(mid >= surf.d.box[0]) and np.all(mid <= surf.d.box[1])
    assert not headless_ui.errors


@pytest.mark.session
def test_example_session_set_range_to_max_alpha_overlay(example, headless_ui):
    """co with amp (made setRangeToMax) as its alpha overlay, on the restored flat base and on the
    anatomy: renderIn3D's range is amp's clip narrowed to amp's values over the whole flat map at
    the depth shown (the whole scan on a volume base) where amp passes its mask -- so it reaches
    at least as far as the values of the voxels kept in the box."""
    from mrpytools.core.viewset_analysis import _set_overlay_field
    v = example
    view_set(v, "alphaOverlay", 2, 1)
    _set_overlay_field(v, view_get(v, "currentAnalysis"), 2, "colormapType", "setRangeToMax")
    clip = np.ravel(np.asarray(view_get(v, "overlayClip", 2), float))
    for base in ("flat", "volume"):
        if base == "volume":
            load_anat(v, "anat01_mr_0050.nii", os.path.join(str(mlr.home_dir), "Anatomy"))
        ov = R.render_in_3d(v, show=False).d.overlay
        lo_r, hi_r = ov.alpha_ranges[0]
        kept = ov.alpha_data[:, 0][ov.alpha_mask[:, 0]]
        kept = kept[~np.isnan(kept)]
        assert clip[0] <= lo_r <= kept.min() and kept.max() <= hi_r <= clip[1], base
        assert (lo_r, hi_r) != (kept.min(), kept.max()), base     # (the box is not the scan)
    assert not headless_ui.errors


@pytest.mark.session
def test_example_session_roi_voxels_outside_the_base(example, headless_ui):
    """On the tseries volume base (168 x 54 x 204; the scans are 168 x 204 x 54) every voxel of
    lV1 is inside the base, so all are drawn; MATLAB's test compares the scan coordinates with
    the base's dimensions and removes them all (then fails: fix_outside_voxels=False says there
    is nothing to draw -- because they are all outside the base by that test, not because the
    ROI has no voxel in the scan)."""
    from mrpytools.core.roi_coords import get_roi_coordinates
    v = example
    view_set(v, "curBase", 5)
    assert np.ravel(view_get(v, "baseDims")).tolist() == [168, 54, 204]
    fig = R.render_in_3d(v, show=False)
    assert np.array_equal(fig.d.rois[0].coords, get_roi_coordinates(v, 1)[0])
    assert fig.d.rois[0].outside == 0
    assert R.render_in_3d(v, show=False, fix_outside_voxels=False) is None
    assert "outside the base anatomy by MATLAB's test" in headless_ui.warnings[-1]
    assert "no voxel in this scan" not in headless_ui.warnings[-1]
