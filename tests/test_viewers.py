"""plot/viewers.py: Plots > Flat Viewer / Surface Viewer (mrFlatViewer.m, mrSurfViewer.m).

What the 3-D view shows is checked number by number against independent computations and the
example data: the vertices' array coordinates (against the bases MATLAB made), the curvature
colours (MATLAB's caxis rule, and mrFlatViewer's own stretch), getPatchColoring's colours and
titles, the patch-to-parent mapping, the 3-D anatomy's node dots, and the quick flat built when a
flat's .off is missing (against a set-based recomputation and the real patch)."""

import os

import numpy as np
import pytest

from mrpytools import mlab
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io.matfile import MatStruct
from mrpytools.io.surface import import_surface_off, load_surf_off, surf_viewer_params
from mrpytools.plot import viewers as VW
from mrpytools.plot.scene3d import ImagePlane, Mesh, Points, axis_signs, matlab_view_direction

from test_flat_import import _SHIFT, _flat_layout
from test_surface_import import _fs_layout, _surfrelax, _write_off
from _example_data import find_name, find_one

GRAY = mlab.gray(256)


# ----------------------------------------------------------------------------------------------
# what a viewer's window shows (the window draws what the scene says: tests/test_scene3d.py)
# ----------------------------------------------------------------------------------------------
def _screen_frame(scene, anatomy=False):
    """What the window shows of ``scene``, up to zoom and centre: a 3 x 3 matrix whose row i holds
    data axis i's (right, up, toward the viewer) components on the screen. The window draws the
    data mirrored on reversed axes (scene3d.mirror_points) and looks at them with MATLAB's
    view(az, el) and camup (vispy's camera from scene3d.turntable_angles, whose matrices
    tests/test_scene3d.py checks); a 2-D view (Camera.is_top_view) looks straight down -z with x
    to the right and y up in the window. ``anatomy``: the 3-D anatomy's scene, whose geometry
    puts imagesc's downward rows at -y; its frame is given in MATLAB's plot coordinates (x the
    second array axis, y the first), as MATLAB's axes hold them."""
    cam = scene.camera
    s = np.sign(axis_signs(scene))
    if cam.is_top_view:
        right, up, back = np.eye(3)
    else:
        back = matlab_view_direction(cam.azimuth, cam.elevation)
        right = np.cross(-back, np.asarray(cam.up, dtype=float))
        right /= np.linalg.norm(right)
        up = np.cross(right, -back)
    frame = np.column_stack([right * s, up * s, back * s])
    if anatomy:
        frame[1] = -frame[1]
    return frame


_DIRECTIONS = ("right", "left", "up", "down", "toward the viewer", "away from the viewer")


def _picture(frame):
    """A :func:`_screen_frame` in words -- 'x right, y down, z toward the viewer' --, an axis that
    is along no screen direction as its components."""
    words = []
    for name, row in zip("xyz", np.asarray(frame, dtype=float)):
        k = int(np.argmax(np.abs(row)))
        if abs(row[k]) > 0.999:
            words.append(f"{name} {_DIRECTIONS[2 * k + int(row[k] < 0)]}")
        else:
            words.append(f"{name} ({row[0]:+.2f} right, {row[1]:+.2f} up, {row[2]:+.2f} toward "
                         f"the viewer)")
    return ", ".join(words)


#: the pictures flatviewer_check recorded in MATLAB (its reference file, parts B and C;
#: tests/test_flatviewer_reference.py compares every step): a patch seen from above after
#: imagesc(0) on axes not held -- View [0 90], YDir 'reverse', CameraUpVector [0 -1 0], which is
#: imagesc's 2-D view: y increasing downward --, the same patch after the 3-D anatomy and a surface
#: (held axes: View [0 90], YDir 'normal', CameraUpVector [0 1 0]), and setViewAngle(0, 0)'s view
#: from the front
FROM_ABOVE_Y_DOWN = "x right, y down, z toward the viewer"
FROM_ABOVE_Y_UP = "x right, y up, z toward the viewer"
FROM_THE_FRONT = "x right, y away from the viewer, z up"


# ----------------------------------------------------------------------------------------------
# MATLAB pieces
# ----------------------------------------------------------------------------------------------
def test_set_view_angle_is_matlabs_set_view_angle():
    """view(-hPos, -vPos); 90 becomes 91; camup [0 0 -1] once the elevation passes +-90."""
    cases = {(0, 0): (0, 0, 1), (30, 45): (-30, -45, 1), (-90, 0): (91, 0, 1),
             (90, 10): (-91, -10, 1), (0, -90): (0, 91, -1), (0, 90): (0, -91, -1),
             (0, -89): (0, 89, 1), (0, 120): (0, -120, -1), (0, -180): (0, 180, -1),
             (179, 0): (-179, 0, 1)}
    for (h, v), (az, el, up) in cases.items():
        cam = VW.set_view_angle(h, v)
        assert (cam.azimuth, cam.elevation, cam.up[2]) == (az, el, up), (h, v)
        assert cam.interactive
        if abs(h) != 90 and abs(v) != 90:
            assert VW.slider_angles(cam.azimuth, cam.elevation, cam.up) == (h, v)
    assert [VW.wrap_angle(x) for x in (190, -190, 180, 540, 10.4, -180.5)] == \
        [-170, 170, -180, -180, 10, 180]


def test_surface_curvature_colours_follow_matlabs_caxis_rule():
    """mrSurfViewer: scaled CData through gray(256) with CLim [-1.2 1.2]: row
    fix((c+1.2)/2.4*256)+1, clamped."""
    c = np.array([-2.0, -1.2, 0.0, 1.19, 1.2, 3.0, np.nan, -0.5])
    rows = []
    for x in c:
        if np.isnan(x):
            rows.append(1)
            continue
        k = int(np.trunc((x + 1.2) / 2.4 * 256)) + 1
        rows.append(min(max(k, 1), 256))
    assert rows[:6] == [1, 1, 129, 255, 256, 256]
    np.testing.assert_array_equal(VW.surface_curvature_rgb(c), GRAY[np.array(rows) - 1])


def test_flat_curvature_is_clipped_then_stretched():
    """mrFlatViewer: clip at +-1.2, then round((256-1)*(c-min)/(max-min)+1) -- the patch's own
    range."""
    c = np.array([-2.0, -0.6, 0.0, 0.6, 0.15])
    lo, hi = -1.2, 0.6
    want = [int(np.floor(255 * (min(max(x, -1.2), 1.2) - lo) / (hi - lo) + 1 + 0.5)) for x in c]
    assert want[0] == 1 and want[3] == 256
    np.testing.assert_array_equal(VW.flat_curvature_index(c), want)
    assert np.all(VW.flat_curvature_index(np.zeros(3)) == 1)        # (MATLAB: an index error)


def test_flatten_distribution_keeps_matlabs_remainder_quirk():
    co = np.array([0.5, 0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6, 0.0, 0.05, 0.95])
    # ranks 1..10 get 0.1..1.0; the 11th and 12th smallest keep the *sorted* value at their own
    # position (0.9 at position 3 gets sorted(3) = 0.1)
    np.testing.assert_allclose(VW.flatten_distribution(co),
                               [0.7, 0.3, 0.1, 0.5, 0.9, 0.4, 1.0, 0.6, 0.8, 0.1, 0.2, 0.95])
    few = np.array([0.3, 0.1, 0.2])                     # fewer than 10: nothing binned
    np.testing.assert_allclose(VW.flatten_distribution(few), [0.1, 0.2, 0.3])


def test_triangle_area_and_intermediate_colours():
    rng = np.random.default_rng(1)
    v = rng.normal(size=(30, 3))
    t = rng.integers(0, 30, size=(20, 3)) + 1
    cross = 0.5 * np.linalg.norm(np.cross(v[t[:, 1] - 1] - v[t[:, 0] - 1],
                                          v[t[:, 2] - 1] - v[t[:, 0] - 1]), axis=1)
    np.testing.assert_allclose(VW.triangle_area(v, t), cross, rtol=1e-6, atol=1e-12)
    rgb = VW.intermediate_to_rgb([0.4, 0.6, 0.5, 0.2, 1.0, 0.0])
    np.testing.assert_allclose(rgb[:, 0], [0.3, 0.7, 0.5, 0.2, 1.0, 0.0])
    np.testing.assert_allclose(rgb[:, 1:], 1 - rgb[:, :1].repeat(2, axis=1))
    np.testing.assert_allclose(VW.brighten(GRAY, -0.5), GRAY ** 2)
    np.testing.assert_allclose(VW.brighten(GRAY, 0.5), GRAY ** 0.5)


def _grid_patch(n=4, n_extra=5, seed=2):
    """A flat n x n grid patch cut from a parent of n*n + n_extra vertices."""
    rng = np.random.default_rng(seed)
    g = np.arange(n, dtype=float)
    fx, fy = (a.ravel() for a in np.meshgrid(g, g))
    tris = []
    for r in range(n - 1):
        for c in range(n - 1):
            k = r * n + c
            tris += [[k, k + 1, k + n], [k + 1, k + n + 1, k + n]]
    tris = np.array(tris) + 1
    npatch = n * n
    which = rng.permutation(npatch + n_extra)[:npatch]
    outer = rng.uniform(0, 10, (npatch + n_extra, 3))
    inner = outer - rng.uniform(0.5, 1.5, outer.shape)
    curv = rng.uniform(-2, 2, npatch + n_extra)
    flat = MatStruct(vtcs=np.column_stack([fx * 1.1, fy * 0.9, np.zeros(npatch)]), tris=tris,
                     patch2parent=np.column_stack([np.arange(1, npatch + 1), which + 1]).astype(float),
                     Nvtcs=float(npatch))
    return flat, outer, inner, curv, which


def _f2(x):
    """MATLAB's %0.2f (NaN as NaN)."""
    return "NaN" if np.isnan(x) else "%0.2f" % x


def test_patch_colorings_are_get_patch_coloring():
    flat, outer, inner, curv, which = _grid_patch()
    n = len(which)

    def rgb(c):
        c = np.asarray(c, dtype=float).copy()
        c[(c > 0.3) & (c < 0.5)] = 0.3
        c[(c > 0.5) & (c < 0.7)] = 0.7
        return np.column_stack([c, 1 - c, 1 - c])

    def norm(x):
        return (x - x.min()) / (x.max() - x.min())
    co, alpha, title = VW.patch_coloring(1, flat, outer, inner, curv)
    assert alpha == 0.6 and title == "" and np.array_equal(co, np.tile([1.0, 0, 0], (n, 1)))
    for kind in (2, 3, 4):                        # Right / Rostral / Dorsal: x, y, z of the outer
        co, _, _ = VW.patch_coloring(kind, flat, outer, inner, curv)
        np.testing.assert_allclose(co, rgb(norm(outer[which, kind - 2])))
    co, _, _ = VW.patch_coloring(5, flat, outer, inner, curv)
    np.testing.assert_allclose(co, rgb(VW.flatten_distribution(norm(curv[which]))))
    co, _, _ = VW.patch_coloring(6, flat, outer, inner, curv)
    np.testing.assert_allclose(co, rgb(VW.flatten_distribution(1 - norm(curv[which]))))
    # areal distortion: the flat's triangle areas over the 3-D ones, the last triangle of a
    # vertex wins
    t = flat.tris.astype(int) - 1

    def areas(v):
        return 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]),
                                    axis=1)
    for kind, surface in ((7, inner), (8, inner), (9, outer), (10, inner)):
        ratio = areas(flat.vtcs) / areas(surface[which])
        d = np.ones(n)
        for col in range(3):
            for k in range(len(t)):
                d[t[k, col]] = ratio[k]
        co, _, title = VW.patch_coloring(kind, flat, outer, inner, curv)
        if kind in (7, 8):
            c = VW.flatten_distribution(norm(d))
            lg = np.log10(d)
            if kind == 8:
                c = 1 - c
                pos = lg[lg > 0]
                want = "Stretch: max=%sx median=%sx mean=%sx" % (
                    _f2(10 ** lg.max()), _f2(10 ** np.median(pos) if pos.size else np.nan),
                    _f2(10 ** np.mean(pos) if pos.size else np.nan))
            else:
                neg = lg[lg < 0]
                want = "Compression: max=%sx median=%sx mean=%sx" % (
                    _f2(10 ** abs(lg.min())), _f2(10 ** abs(np.median(neg)) if neg.size else np.nan),
                    _f2(10 ** abs(np.mean(neg)) if neg.size else np.nan))
        else:
            a = np.abs(np.log10(d))
            c = np.minimum(a, 1)
            want = "Distortion: max=%sx median=%sx mean=%sx" % (
                _f2((10 ** a).max()), _f2(np.median(10 ** a)), _f2(np.mean(10 ** a)))
        np.testing.assert_allclose(co, rgb(c), atol=1e-12)
        assert title == want, kind
    for kind in (7, 8, 9, 10):              # the 3-D areas in mm: array coordinates x voxel size
        mm = VW.patch_coloring(kind, flat, outer, inner, curv, voxel_size=(2.0, 2.0, 2.0))
        same = VW.patch_coloring(kind, flat, outer * 2, inner * 2, curv)
        np.testing.assert_allclose(mm[0], same[0])
        assert mm[2] == same[2]
    co, alpha, _ = VW.patch_coloring(0, flat, outer, inner, curv)          # 'None'
    assert np.all(np.isnan(co)) and co.shape == (n, 3)
    with pytest.raises(ValueError):
        VW.patch_coloring(11, flat, outer, inner, curv)                    # needs the view


# ----------------------------------------------------------------------------------------------
# the quick flat
# ----------------------------------------------------------------------------------------------
def _round(x):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _quick_flat_by_sets(coord_map, parent_vtcs, parent_tris, xform=None):
    """flatViewerMenuItem_Callback's quick flat recomputed with Python sets of voxels and plain
    loops (no linear indices, no masks)."""
    dims = [int(d) for d in np.ravel(coord_map.dims)]
    inner = np.asarray(coord_map.innerCoords, dtype=float).reshape(-1, 3)
    outer = np.asarray(coord_map.outerCoords, dtype=float).reshape(-1, 3)
    voxels = set()
    for k in range(41):                                   # -0.5:0.05:1.5
        depth = -0.5 + 0.05 * k
        for p in _round(inner + (outer - inner) * depth):
            if all(1 <= p[i] <= dims[i] for i in range(3)):
                voxels.add(tuple(int(x) for x in p))
    pv = np.asarray(parent_vtcs, dtype=float)
    if xform is not None:
        pv = (xform @ np.column_stack([pv, np.ones(len(pv))]).T)[:3].T
    member = {i + 1 for i, p in enumerate(_round(pv)) if tuple(int(x) for x in p) in voxels}
    tris = np.asarray(parent_tris, dtype=int)
    rows = [r for col in range(3) for r in range(len(tris)) if tris[r, col] in member]
    chosen = tris[rows]
    keep = sorted(set(chosen.ravel()))
    renum = {v: i + 1 for i, v in enumerate(keep)}
    return keep, np.array([[renum[v] for v in row] for row in chosen])


def test_quick_flat_surface_against_a_set_computation():
    rng = np.random.default_rng(7)
    n_parent = 60
    parent_vtcs = rng.uniform(1, 9, (n_parent, 3))
    parent_tris = rng.integers(1, n_parent + 1, (90, 3))
    parent = MatStruct(vtcs=parent_vtcs, tris=parent_tris.astype(float), Nvtcs=float(n_parent),
                       Ntris=90.0, filename="/x/parent.off")
    inner = rng.uniform(2, 7, (5, 4, 1, 3))
    inner[0, 0, 0] = 0                                   # a pixel outside the patch
    cm = MatStruct(innerCoords=inner, outerCoords=inner + 1.0, dims=np.array([[10, 10, 10]]),
                   path="/x")
    xform = np.eye(4)
    xform[:3, 3] = [2, 2, 2]
    for w2a in (None, xform):
        q = VW.quick_flat_surface(cm, parent, world2array=w2a)
        keep, tris = _quick_flat_by_sets(cm, parent_vtcs, parent_tris, w2a)
        assert keep, "the test should match some vertices"
        np.testing.assert_array_equal(q.patch2parent[:, 1], keep)
        np.testing.assert_array_equal(q.patch2parent[:, 0], np.arange(1, len(keep) + 1))
        np.testing.assert_array_equal(q.tris, tris)        # duplicated rows included
        np.testing.assert_array_equal(q.vtcs, parent_vtcs[np.array(keep) - 1])  # world coords
        assert q.Nvtcs == len(keep) and q.Ntris == len(tris) and q.filename == ""
        assert q.nParent.ravel().tolist() == [60.0, 90.0, 1.0]
        assert q.nPatch.ravel().tolist() == [len(keep), len(tris), 1.0]
        assert q.parentSurfaceName == "/x/parent.off" and q.path == "/x" and q.edges == 0
    assert len(VW.quick_flat_surface(cm, parent).tris) != \
        len(VW.quick_flat_surface(cm, parent, world2array=xform).tris)


# ----------------------------------------------------------------------------------------------
# the viewers on synthetic surfRelax directories
# ----------------------------------------------------------------------------------------------
def test_surf_viewer_on_a_small_freesurfer_subject(tmp_path, headless_ui):
    """mrSurfViewer as importSurfaceOFF calls it (one file): the WM/GM pair guessed, the
    surfaces in array coordinates as the surface base has them, curvature colours, the dialog
    driving the scene, the 3-D anatomy with its nodes and the voxel under the mouse."""
    params, v = _fs_layout(tmp_path)                     # 0.5 mm, 8^3, in a FreeSurfer subject
    path = params.path
    # one file: only .hdr anatomies are looked for; a .nii is asked for (uigetfile)
    assert VW.mr_surf_viewer(os.path.join(path, "s_left_WM.off")) is None
    assert headless_ui.calls_to("get_file")[-1].args[0] == "Find 3D anatomy file"
    mlr.ui.get_file = lambda *a, **k: os.path.join(path, "s_mprage_pp.nii")
    sv = VW.mr_surf_viewer(os.path.join(path, "s_left_WM.off"))
    assert sv is not None and sv.ok
    assert sv.lists["anatomy"] == ["s_mprage_pp.nii", "Find file"]
    assert sv.lists["outerSurface"] == ["s_left_GM.off", "s_left_WM.off", "Find file"]
    assert sv.lists["innerSurface"][0] == "s_left_WM.off"
    assert sv.lists["outerCoords"][0] == sv.lists["innerCoords"][0] == "Same as surface"
    assert sv.lists["curv"] == ["s_left_Curv.vff", "Find file"]
    base = import_surface_off(None, params=surf_viewer_params(os.path.join(path, "s_left_WM.off")))
    np.testing.assert_allclose(sv.arrays["innerSurface"].vtcs,
                               np.asarray(base.coordMap.innerCoords).reshape(-1, 3))
    np.testing.assert_allclose(sv.arrays["outerSurface"].vtcs,
                               np.asarray(base.coordMap.outerCoords).reshape(-1, 3))
    # the dialog and the window
    assert headless_ui.calls_to("params_dialog")[-1].args[0] == "View surface"
    scene = headless_ui.scenes[-1].scene
    (mesh,) = scene.items
    np.testing.assert_allclose(mesh.vertices, sv.arrays["outerSurface"].vtcs
                               - sv.arrays["outerSurface"].vtcs.mean(axis=0))
    np.testing.assert_array_equal(mesh.faces, [[0, 1, 2], [0, 2, 3]])
    np.testing.assert_array_equal(mesh.colors, np.tile(GRAY[128], (4, 1)))   # curvature 0
    assert scene.camera.interactive and scene.on_camera is not None
    sv.dialog_callback(dict(sv.params, rotate=200.0, tilt=-90.0))           # typed angles
    assert (sv.h_pos, sv.v_pos) == (-160.0, -90.0)
    cam = headless_ui.scenes[-1].scene.camera
    assert (cam.azimuth, cam.elevation, cam.up) == (160.0, 91.0, (0.0, 0.0, -1.0))
    sv.dialog_callback(dict(sv.params, whichSurface=VW.SURFACE_TYPES[2]))   # inner surface
    np.testing.assert_allclose(headless_ui.scenes[-1].scene.items[0].vertices,
                               sv.arrays["innerSurface"].vtcs
                               - sv.arrays["innerSurface"].vtcs.mean(axis=0))
    # the 3-D anatomy: slice 127 is beyond an 8-slice anatomy: the last one
    sv.dialog_callback(dict(sv.params, whichSurface=VW.SURFACE_TYPES[4]))
    assert sv.which == 5 and sv.slice == 8.0 and sv.params["slice"] == 8.0
    scene = headless_ui.scenes[-1].scene
    plane, inner_dots, outer_dots = scene.items
    assert isinstance(plane, ImagePlane) and plane.shape == (8, 8)
    assert scene.camera.is_top_view
    si = sv.slice_index
    o1, o2 = sv.other_dims
    want = [vv for vv in sv.arrays["innerSurface"].vtcs if _round(vv[si - 1]) == 8]
    assert len(inner_dots.points) == len(want)
    # the voxel under the mouse (getMouseCoords): x along o1, y counted down o2
    from mrpytools.plot.scene3d import Hit
    new = headless_ui.scenes[-1].move(Hit(0, x=3.2, y=2.6))
    vox = [0, 0, 0]
    vox[si - 1], vox[o1 - 1], vox[o2 - 1] = 8, 3, 8 - 3 + 1
    assert new.status == "%d,%d,%d" % tuple(vox)
    assert headless_ui.scenes[-1].move(Hit(0, x=30, y=2)).status == ""
    # back to a surface: the rotation is reset (switchToSurface)
    sv.dialog_callback(dict(sv.params, whichSurface=VW.SURFACE_TYPES[0]))
    assert (sv.h_pos, sv.v_pos) == (0.0, 0.0) and sv.params["rotate"] == 0.0
    # OK: MATLAB's return, 'Same as surface' replaced
    sv._ok(sv._generation, dict(sv.params))
    assert sv.result["outerCoords"] == sv.result["outerSurface"] == "s_left_GM.off"
    assert sv.closed and headless_ui.scenes[-1].closed


def test_surf_viewer_refuses_and_reverts_files(tmp_path, headless_ui, monkeypatch):
    params, _ = _fs_layout(tmp_path, inside_subject=False)
    path = params.path
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    assert VW.mr_surf_viewer(os.path.join(path, "nothing.off")) is None
    assert any("Could not find" in w for w in warned)
    _write_off(os.path.join(path, "small.off"), np.zeros((3, 3)), np.array([[0, 1, 2]]))
    sv = VW.mr_surf_viewer("s_left_GM.off", None, "s_left_WM.off", None, None,
                           "s_mprage_pp.nii", path=path)
    assert "small.off" not in sv.lists["outerSurface"]           # another number of vertices
    sv.dialog_callback(dict(sv.params, outerSurface="small.off"))
    assert any("does not match patch Nvtcs" in w for w in warned)
    assert sv.params["outerSurface"] == "s_left_GM.off"           # back to the first entry
    # 'Same as surface' as the coordinate surface: the display surface (MATLAB is left with none)
    sv.dialog_callback(dict(sv.params, outerCoords="s_left_WM.off"))
    assert sv.surfaces["outerCoords"][0] == "s_left_WM.off" and sv.which == 2
    sv.dialog_callback(dict(sv.params, outerCoords="Same as surface"))
    assert sv.surfaces["outerCoords"] is sv.surfaces["outerSurface"]
    # 'Find file': the chosen curvature joins the popup
    other = tmp_path / "elsewhere"
    other.mkdir()
    from mrpytools.io import freesurfer as fs
    fs.save_vff(str(other / "mine.vff"), np.ones(4))
    monkeypatch.setattr(mlr.ui, "get_file", lambda *a, **k: str(other / "mine.vff"))
    before = headless_ui.scenes[-1].scene.items[0]
    sv.dialog_callback(dict(sv.params, curv="Find file"))
    after = headless_ui.scenes[-1].scene.items[0]          # a new curvature: new colours only
    assert after is not before and after.vertices is before.vertices
    assert after.faces is before.faces
    rel = os.path.relpath(str(other / "mine.vff"), path)
    assert sv.lists["curv"][0] == rel and sv.lists["curv"][-1] == "Find file"
    from mrpytools.io.surface import load_vff
    np.testing.assert_array_equal(sv.curv, load_vff(str(other / "mine.vff"))[0])
    assert not headless_ui.errors


def test_flat_viewer_on_a_synthetic_patch(tmp_path, headless_ui):
    """mrFlatViewer as importFlatOFF calls it (the patch only): the parent and its partner
    found, the patch's parent vertices, the colours of the surfaces and of the patch, the 3-D
    anatomy's dots, the patch seen from above."""
    params, info = _flat_layout(tmp_path)
    path, which = info["path"], info["which"]
    fv = VW.mr_flat_viewer(os.path.join(path, params.flatFileName))
    assert fv is not None and fv.ok
    assert fv.flat_list == ["s_left_WM_Flat_5_6_7_Rad9"]
    assert fv.lists["innerCoordsFileName"] == ["s_left_WM.off", "s_left_Inf.off", "Find file"]
    # (MATLAB's outer list leaves out what the inner list offers: s_left_Inf.off is inner only)
    assert fv.lists["outerCoordsFileName"] == ["s_left_GM.off", "Find file"]
    assert fv.lists["curvFileName"] == ["s_left_Curv.vff", "Find file"]
    assert fv.lists["anatFileName"] == ["s_mprage_pp.nii", "Find file"]
    np.testing.assert_array_equal(fv.patch_vertices, which)
    assert fv.coloring_types[-1] == "None" and "Current overlay" not in fv.coloring_types
    names = [r[0] for r in fv.params_info()]
    assert names[:6] == ["whichSurface", "patchColoring", "path", "flatFileName",
                         "outerCoordsFileName", "innerCoordsFileName"]
    assert "displayROIs" not in names
    # outer surface, uniform colouring: the patch red at 0.6 over the stretched curvature
    scene = headless_ui.scenes[-1].scene
    (mesh,) = scene.items
    gm = load_surf_off(os.path.join(path, "s_left_GM.off"))
    world2array = np.linalg.inv(np.array([[1, 0, 0, -2], [0, 1, 0, -2], [0, 0, 1, -2],
                                          [0, 0, 0, 1.0]]))       # 1 mm, pixdim(6:8) = 1
    arr = (world2array @ np.column_stack([gm.vtcs, np.ones(len(gm.vtcs))]).T)[:3].T
    np.testing.assert_allclose(fv.arrays["outer"].vtcs, arr)
    np.testing.assert_allclose(mesh.vertices, arr - arr.mean(axis=0))
    gray = GRAY[VW.flat_curvature_index(info["curv"]) - 1]
    want = gray.copy()
    want[which] = 0.6 * np.array([1.0, 0, 0]) + 0.4 * gray[which]
    np.testing.assert_allclose(mesh.colors, want)
    # the patch, seen from above with y down (dispSurface leaves YDir reverse)
    fv.dialog_callback(dict(fv.params, whichSurface="Patch"))
    scene = headless_ui.scenes[-1].scene
    assert scene.camera.is_top_view and scene.ydir == "reverse" and scene.on_camera is None
    assert _picture(_screen_frame(scene)) == FROM_ABOVE_Y_DOWN
    (mesh,) = scene.items
    np.testing.assert_allclose(mesh.vertices[:, :2], np.column_stack([info["fx"], info["fy"]])
                               - np.column_stack([info["fx"], info["fy"]]).mean(axis=0))
    pc = GRAY[VW.flat_curvature_index(info["curv"][which]) - 1]
    np.testing.assert_allclose(mesh.colors, 0.6 * np.array([1.0, 0, 0]) + 0.4 * pc)
    # 'None': the curvature alone
    fv.dialog_callback(dict(fv.params, patchColoring="None"))
    np.testing.assert_allclose(headless_ui.scenes[-1].scene.items[0].colors, pc)
    # the 3-D anatomy (slice 127 of a 32-slice anatomy: 32) with the nodes on that slice
    fv.dialog_callback(dict(fv.params, patchColoring="Uniform", whichSurface="3D Anatomy"))
    assert fv.slice == 32.0
    scene = headless_ui.scenes[-1].scene
    kinds = [type(i).__name__ for i in scene.items]
    assert kinds == ["ImagePlane", "Points", "Points", "Points", "Points"]
    wm, gm_dots, pwm, pgm = scene.items[1:]
    inner_arr = fv.arrays["inner"].vtcs
    on = _round(inner_arr[:, 2]) == 32
    np.testing.assert_allclose(wm.points, np.column_stack([inner_arr[on, 1], -inner_arr[on, 0],
                                                           np.zeros(on.sum())]))
    assert wm.color[:3] == (1.0, 1.0, 1.0) and gm_dots.color[:3] == (1.0, 1.0, 0.0)
    pon = _round(inner_arr[which, 2]) == 32
    assert len(pwm.points) == pon.sum()
    if pon.any():                                    # uniform: magenta on the white matter
        np.testing.assert_allclose(pwm.colors, np.tile([1.0, 0, 1.0], (pon.sum(), 1)))
    # OK: the flat's name made a file name
    fv._ok(fv._generation, dict(fv.params))
    assert fv.result["flatFileName"] == "s_left_WM_Flat_5_6_7_Rad9.off" and fv.closed


def _views_along(fv, headless_ui, steps):
    """(the picture, top view?, YDir, azimuth, elevation) of the scene drawn after each (field,
    value) -- for the 3-D anatomy the picture in MATLAB's plot coordinates and the axes' YDir as
    modelled (its scene draws imagesc's downward rows in its own geometry)."""
    out = []
    for field, value in steps:
        fv.dialog_callback(dict(fv.params, **{field: value}))
        s = headless_ui.scenes[-1].scene
        volume = fv.which == 3
        out.append((_picture(_screen_frame(s, anatomy=volume)), s.camera.is_top_view or volume,
                    fv._ydir if volume else s.ydir, s.camera.azimuth, s.camera.elevation))
    return out


def test_a_real_flats_views_are_matlabs(tmp_path, headless_ui):
    """A real flat's views through the sequence flatviewer_check part C ran in MATLAB on the
    example subject's left flat *_left_WM_Flat_77_44_114_Rad45 (FlatViewer's ``_held`` / ``_top``
    / ``_ydir``; the same pictures MATLAB showed at each step,
    tests/test_flatviewer_reference.py): the patch from above
    with y down (dispSurface's view([0 90]), then imagesc(0) on axes not held: View [0 90], YDir
    'reverse', CameraUpVector [0 -1 0] -- imagesc's own 2-D view); the 3-D anatomy (dispVolume:
    'hold on', for good; its slice as imagesc shows it); a surface turned by setViewAngle (YDir
    'normal'); the patch again from above -- imagesc(0) on the held axes changes neither the view
    nor YDir, and view([0 90]) sets CameraUpVector [0 1 0]: y up --; a new colouring keeps it.
    Without the 3-D anatomy in between the patch is drawn y down each time (each of those states
    is one MATLAB recorded)."""
    params, info = _flat_layout(tmp_path)
    steps = [("whichSurface", "Patch"), ("whichSurface", "3D Anatomy"),
             ("whichSurface", "Inner (White matter) surface"), ("whichSurface", "Patch"),
             ("patchColoring", "Rostral in red")]
    fv = VW.mr_flat_viewer(os.path.join(info["path"], params.flatFileName), show=False)
    fv.params = fv.defaults()
    fv.draw()
    first = headless_ui.scenes[-1].scene
    assert not first.camera.is_top_view and first.ydir == "normal"     # setViewAngle(0, 0)
    assert _picture(_screen_frame(first)) == FROM_THE_FRONT
    views = _views_along(fv, headless_ui, steps)
    assert [v[0] for v in views] == [FROM_ABOVE_Y_DOWN, FROM_ABOVE_Y_DOWN, FROM_THE_FRONT,
                                     FROM_ABOVE_Y_UP, FROM_ABOVE_Y_UP]
    assert [v[1:3] for v in views] == [(True, "reverse"), (True, "reverse"), (False, "normal"),
                                       (True, "normal"), (True, "normal")]
    assert views[2][3:] == (0.0, 0.0)                      # switchToSurface: view(0, 0)
    assert fv._held
    fv.close()
    fv = VW.mr_flat_viewer(os.path.join(info["path"], params.flatFileName), show=False)
    fv.params = fv.defaults()
    views = _views_along(fv, headless_ui, [steps[0], steps[2], steps[3], steps[4]])
    assert [v[0] for v in views] == [FROM_ABOVE_Y_DOWN, FROM_THE_FRONT, FROM_ABOVE_Y_DOWN,
                                     FROM_ABOVE_Y_DOWN]
    assert [v[1:3] for v in views] == [(True, "reverse"), (False, "normal"), (True, "reverse"),
                                       (True, "reverse")]
    assert not fv._held
    fv.close()
    assert not headless_ui.errors


def test_the_screen_frame_reads_the_window_as_drawn():
    """:func:`_screen_frame` against the window's own arithmetic: a point moved along a data axis
    moves on the screen as the frame says -- the data mirrored by scene3d.axis_signs, then vispy's
    camera frame for scene3d.turntable_angles (the matrices tests/test_scene3d.py checks)."""
    from mrpytools.plot import scene3d as S
    from test_scene3d import _vispy_frame
    for camera, ydir in [(S.Camera(0, 90), "reverse"), (S.Camera(0, 90), "normal"),
                         (S.Camera(-30, 0, interactive=True), "normal"),
                         (S.Camera(20, -120, up=(0, 0, -1)), "normal"),
                         (S.Camera(15, 40), "reverse")]:
        scene = S.Scene("t", camera=camera, ydir=ydir)
        va, ve, vu = S.turntable_angles(camera)
        rows = _vispy_frame(va, ve, vu).reshape(3, 3)      # right, up, toward the camera
        expected = (rows * np.sign(S.axis_signs(scene))).T  # data axis i: (right, up, toward)
        np.testing.assert_allclose(_screen_frame(scene), expected, atol=1e-12)
    assert _picture(_screen_frame(S.Scene("t", camera=S.Camera(0, 90), ydir="reverse"))) == \
        FROM_ABOVE_Y_DOWN


def test_flat_viewer_distortion_title_and_file_switches(tmp_path, headless_ui, monkeypatch):
    params, info = _flat_layout(tmp_path)
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    fv = VW.mr_flat_viewer(params.flatFileName, path=info["path"])
    fv.dialog_callback(dict(fv.params, patchColoring="Stretched areas in red"))
    scene = headless_ui.scenes[-1].scene
    assert scene.title.startswith("Stretch: max=") and scene.title == fv.title
    fv.dialog_callback(dict(fv.params, innerCoordsFileName="s_left_Inf.off"))
    assert fv.which == 2 and fv.surfaces["inner"][0] == "s_left_Inf.off"
    fv.dialog_callback(dict(fv.params, curvFileName="other_Curv.vff"))       # wrong length
    assert any("does not match patch Nvtcs" in w for w in warned)
    assert fv.params["curvFileName"] == "s_left_Curv.vff"
    assert not headless_ui.errors


# ----------------------------------------------------------------------------------------------
# the example data: the session's bases and the example subject's surfRelax folder (files named by
# the part of their names after the subject's code: *_left_WM, *_left_WM_Flat_77_44_114_Rad45, ...)
# ----------------------------------------------------------------------------------------------
@pytest.fixture
def surfrelax():
    p = _surfrelax()
    if p is None:
        pytest.skip("the example subject's surfRelax folder not available (MRPY_TEST_SURFRELAX: "
                    "tests/_example_data.py)")
    return p


def _base_name(session_dir, pattern):
    """The session's base whose file in Anatomy matches ``pattern`` + '.hdr' (``'*_left_WM'``):
    its name (the file's, without the extension)."""
    return os.path.splitext(find_name(os.path.join(session_dir, "Anatomy"), pattern + ".hdr"))[0]


LEFT_FLAT = "*_left_WM_Flat_77_44_114_Rad45"     # the left flat MATLAB's makeFlat made


def _view_with(session_dir, names, surfrelax, monkeypatch):
    """A view with the session's bases ``names`` loaded, their coordMap path set to the local
    surfRelax (the stored one is the NFS mount's)."""
    from mrpytools.io.anat import load_anat
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    v = new_view()
    for name in names:
        load_anat(v, name + ".hdr", os.path.join(session_dir, "Anatomy"))
        view_set(v, "baseCoordMapPath", surfrelax)
    return v


def _link(src, dst, names):
    os.makedirs(dst, exist_ok=True)
    for n in names:
        os.symlink(os.path.join(src, n), os.path.join(dst, n))
    return dst


@pytest.mark.session
def test_surface_viewer_of_the_example_surface_base(session_dir, surfrelax, headless_ui,
                                                    monkeypatch):
    """Plots > Surface Viewer on the left white-matter surface base (*_left_WM): the four surfaces
    in array coordinates are the base's coordMap (made by MATLAB's importSurfaceOFF) exactly --
    MATLAB's own viewer puts them a voxel off on each axis (cbiReadNifti's pixdim(6:8) = 0 for
    this anatomy); the colours are the base's curvature through MATLAB's caxis rule."""
    try:
        v = _view_with(session_dir, [_base_name(session_dir, "*_left_WM")], surfrelax, monkeypatch)
        cm = view_get(v, "baseCoordMap")
        sv = VW.flat_viewer_command(v)
        assert isinstance(sv, VW.SurfViewer) and sv.ok
        assert sv.surfaces["outerSurface"][0] == find_name(surfrelax, "*_left_Inf.off")
        assert sv.surfaces["outerCoords"][0] == find_name(surfrelax, "*_left_GM.off")
        pairs = {"outerSurface": cm.outerVtcs, "outerCoords": cm.outerCoords,
                 "innerSurface": cm.innerVtcs, "innerCoords": cm.innerCoords}
        for field, stored in pairs.items():
            np.testing.assert_array_equal(sv.arrays[field].vtcs,
                                          np.asarray(stored, dtype=float).reshape(-1, 3))
        (mesh,) = headless_ui.scenes[-1].scene.items
        assert mesh.vertices.shape == (140663, 3) and mesh.faces.shape == (281322, 3)
        np.testing.assert_array_equal(mesh.colors, VW.surface_curvature_rgb(
            np.asarray(view_get(v, "base").data).ravel()))
        np.testing.assert_array_equal(mesh.faces, np.asarray(cm.tris, dtype=np.int64) - 1)
        # the 3-D anatomy (axial: the third array axis for this anatomy), slice 127
        sv.dialog_callback(dict(sv.params, whichSurface="3D Anatomy"))
        assert (sv.slice_index, sv.other_dims, sv.slice) == (3, (1, 2), 127.0)
        plane, inner_dots, outer_dots = headless_ui.scenes[-1].scene.items
        assert plane.shape == (256, 176)                  # flipud(img'): 256 rows, 176 columns
        ic = np.asarray(cm.innerCoords, dtype=float).reshape(-1, 3)
        oc = np.asarray(cm.outerCoords, dtype=float).reshape(-1, 3)
        assert len(inner_dots.points) == int((_round(ic[:, 2]) == 127).sum()) > 1000
        assert len(outer_dots.points) == int((_round(oc[:, 2]) == 127).sum()) > 1000
        on = _round(ic[:, 2]) == 127
        np.testing.assert_allclose(inner_dots.points[:, :2],
                                   np.column_stack([ic[on, 0], -(257 - ic[on, 1])]))
        sv.close()
        # MATLAB's coordinates: one voxel less on each axis
        mv = VW.flat_viewer_command(v, matlab_coords=True)
        np.testing.assert_allclose(mv.arrays["innerCoords"].vtcs, ic - 1, atol=1e-12)
        mv.close()
    finally:
        mlr.reset()
    assert not headless_ui.errors


@pytest.mark.session
def test_flat_viewer_of_the_example_flat_base(session_dir, surfrelax, headless_ui, monkeypatch):
    """Plots > Flat Viewer on the left flat base (*_left_WM_Flat_77_44_114_Rad45): the patch's
    parent vertices are its .off's patch2parent, the surfaces in the base's array coordinates,
    the patch red over the surface where those vertices are."""
    try:
        flat = _base_name(session_dir, LEFT_FLAT)
        v = _view_with(session_dir, [_base_name(session_dir, "*_left_WM"), flat],
                       surfrelax, monkeypatch)
        surf_cm = view_get(v, "baseCoordMap", 1)
        fv = VW.flat_viewer_command(v)
        assert isinstance(fv, VW.FlatViewer) and fv.ok and fv.view is v
        true = load_surf_off(find_one(surfrelax, LEFT_FLAT + ".off"))
        np.testing.assert_array_equal(fv.patch_vertices + 1, true.patch2parent[:, 1])
        np.testing.assert_array_equal(fv.arrays["inner"].vtcs,
                                      np.asarray(surf_cm.innerCoords).reshape(-1, 3))
        np.testing.assert_array_equal(fv.arrays["outer"].vtcs,
                                      np.asarray(surf_cm.outerCoords).reshape(-1, 3))
        assert fv.flat_list == [flat]                                    # parent has a path
        assert "Current overlay" in fv.coloring_types
        (mesh,) = headless_ui.scenes[-1].scene.items
        p = fv.patch_vertices
        curv = np.asarray(view_get(v, "base", 1).data).ravel()
        gray = GRAY[VW.flat_curvature_index(curv) - 1]
        np.testing.assert_allclose(mesh.colors[p], 0.6 * np.array([1.0, 0, 0]) + 0.4 * gray[p])
        outside = np.setdiff1d(np.arange(len(curv)), p)
        np.testing.assert_allclose(mesh.colors[outside], gray[outside])
        for name in fv.coloring_types[:10]:
            fv.dialog_callback(dict(fv.params, patchColoring=name))
            assert headless_ui.scenes[-1].scene.items[0].colors.shape == (140663, 3)
        fv.close()
    finally:
        mlr.reset()
    assert not headless_ui.errors


@pytest.mark.session
def test_quick_flat_of_the_example_flat_base(session_dir, surfrelax, monkeypatch):
    """The quick flat from the parent surface, against the real patch: in array coordinates it
    holds every one of the patch's vertices (and a border); MATLAB's comparison of array with
    world coordinates (two voxels apart here) misses some of them."""
    try:
        v = _view_with(session_dir, [_base_name(session_dir, LEFT_FLAT)], surfrelax,
                       monkeypatch)
        cm = view_get(v, "baseCoordMap")
        parent = load_surf_off(find_one(surfrelax, "*_left_WM.off"))
        true = set(np.asarray(load_surf_off(find_one(
            surfrelax, LEFT_FLAT + ".off")).patch2parent[:, 1], int))
        xform, _ = VW.anatomy_xform(find_one(surfrelax, "*_mprage_pp.hdr"))
        np.testing.assert_allclose(xform[:3, 3], [2, 2, 2])
        fixed = VW.quick_flat_surface(cm, parent, world2array=xform)
        matlab = VW.quick_flat_surface(cm, parent)
        keep, tris = _quick_flat_by_sets(cm, parent.vtcs, parent.tris, xform)
        np.testing.assert_array_equal(fixed.patch2parent[:, 1], keep)
        np.testing.assert_array_equal(fixed.tris, tris)
        got = set(fixed.patch2parent[:, 1].astype(int))
        assert true <= got and len(got - true) < 0.1 * len(true)
        mgot = set(matlab.patch2parent[:, 1].astype(int))
        assert len(true - mgot) > 0.01 * len(true)
    finally:
        mlr.reset()


@pytest.mark.session
def test_the_menu_builds_the_quick_flat_when_the_patch_is_missing(session_dir, surfrelax,
                                                                  headless_ui, monkeypatch,
                                                                  tmp_path):
    # the parent surface's files without the patch's .off (the first: the left white matter)
    linked = [find_name(surfrelax, "*" + end) for end in (
        "_left_WM.off", "_left_GM.off", "_left_Inf.off", "_left_Curv.vff", "_mprage_pp.hdr",
        "_mprage_pp.img")]
    work = _link(surfrelax, str(tmp_path / "surfRelax"), linked)
    try:
        v = _view_with(session_dir, [_base_name(session_dir, LEFT_FLAT)], work, monkeypatch)
        fv = VW.flat_viewer_command(v)
        assert isinstance(fv, VW.FlatViewer) and fv.ok
        assert fv.flat_name == "" and fv.flat.filename == "" and fv.path == work
        assert fv.flat.parentSurfaceName == os.path.join(work, linked[0])
        assert any("quick flat" in m for m in headless_ui.messages)
        assert 8096 <= len(fv.patch_vertices) < 9000
        names = [r[0] for r in fv.params_info()]
        assert "flatFileName" in names
        fv.dialog_callback(dict(fv.params, whichSurface="Patch"))       # the 3-D patch, from above
        assert headless_ui.scenes[-1].scene.items[0].vertices.shape[0] == len(fv.patch_vertices)
        fv.close()
    finally:
        mlr.reset()
    assert not headless_ui.errors


@pytest.mark.session
def test_the_menu_asks_for_a_missing_surface_folder(session_dir, surfrelax, headless_ui,
                                                    monkeypatch, tmp_path):
    try:
        v = _view_with(session_dir, [_base_name(session_dir, "*_left_WM")],
                       str(tmp_path / "gone"), monkeypatch)
        assert VW.flat_viewer_command(v) is None                    # headless: no folder chosen
        asked = headless_ui.calls_to("get_directory")
        assert asked and asked[-1].args[0] == "Find anatomy folder from which this flat was created"
        monkeypatch.setattr(mlr.ui, "get_directory", lambda *a, **k: surfrelax)
        sv = VW.flat_viewer_command(v)
        assert isinstance(sv, VW.SurfViewer) and sv.path == surfrelax
        assert view_get(v, "baseCoordMap").path == surfrelax         # viewSet baseCoordMapPath
        sv.close()
    finally:
        mlr.reset()


@pytest.mark.session
def test_current_overlay_and_rois_colour_the_patch(session_dir, surfrelax, headless_ui,
                                                   monkeypatch):
    """With the view (the menu's), the patch can show the current overlay (computeOverlay at the
    patch's vertices) and the ROIs (computeROIOverlay)."""
    from mrpytools.core.lastview import mr_open_window
    from mrpytools.render.rois import xform_roi_coords
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    try:
        v = mr_open_window(figure=1.0)
        assert view_get(v, "baseName") == _base_name(session_dir, LEFT_FLAT)
        view_set(v, "baseCoordMapPath", surfrelax)
        fv = VW.flat_viewer_command(v)
        fv.dialog_callback(dict(fv.params, patchColoring="Current overlay"))
        co, alpha, _ = fv._colors
        assert co.shape == (len(fv.patch_vertices), 3)
        assert np.isfinite(co).all(axis=1).any() and alpha == float(view_get(v, "alpha"))
        fv.dialog_callback(dict(fv.params, patchColoring="Current overlay with patch"))
        co2, alpha2, _ = fv._colors
        assert alpha2 == 1.0 and np.isfinite(co2).all()               # curvature where none
        fv.dialog_callback(dict(fv.params, patchColoring="Uniform", displayROIs=1))
        roi = fv.roi_overlays[1]
        hit = np.isfinite(roi[:, 0])
        assert hit.any()
        r = int(np.ravel(view_get(v, "currentROI"))[0])
        rb = xform_roi_coords(view_get(v, "roiCoords", r),
                              np.linalg.inv(view_get(v, "base2roi", r)),
                              view_get(v, "roiVoxelSize", r), [1, 1, 1])
        roi_voxels = {tuple(p) for p in _round(np.asarray(rb, float)[:3].T).astype(int)}
        vt = _round(fv.arrays["outer"].vtcs[hit]).astype(int)
        assert all(tuple(p) in roi_voxels for p in vt[:200])
        fv.close()
    finally:
        mlr.reset()
    assert not headless_ui.errors


def test_the_menu_item_is_registered_with_its_rules():
    """The Flat Viewer placeholder got its run and kept its rules (enabled for flats and
    surfaces, 'Surface Viewer' on a surface)."""
    from mrpytools.plugins.builtin import flat_or_surface_base, flat_viewer_label
    from mrpytools.plugins.registry import menu_entry, resolve
    e = menu_entry("flatViewerMenuItem")
    assert resolve(e.run) is VW.flat_viewer_command
    assert e.enable_if is flat_or_surface_base and e.label_for is flat_viewer_label
    assert e.concurrent and e.done_text(object()) is None


def test_surface_viewer_of_a_07mm_freesurfer_subject(headless_ui):
    """The 7T subject (0.7 mm, a FreeSurfer subject's surfRelax): the viewer removes MATLAB's
    FreeSurfer offset as the import does by default -- its coordinates are the corrected surface
    base's -- and puts the nodes 1/0.7 - 1 voxels further with MATLAB's coordinates."""
    from test_freesurfer_import import _fs_subject
    subject = _fs_subject()
    if subject is None or not os.path.isdir(os.path.join(subject, "surfRelax")):
        pytest.skip("the 7T subject's FreeSurfer folder not available (MRPY_TEST_FREESURFER: "
                    "tests/_example_data.py)")
    sr = os.path.join(subject, "surfRelax")
    wm = find_one(sr, "*_left_WM.off")
    wm_name = os.path.basename(wm)
    gm_name = find_name(sr, "*_left_GM.off")
    p = surf_viewer_params(wm)
    base = import_surface_off(None, params=p)
    assert np.allclose(np.ravel(base.coordMap.offsetCorrection), 1 / 0.7 - 1, atol=1e-4)
    sv = VW.mr_surf_viewer(gm_name, None, wm_name, None,
                           p.curv, p.anatomy, path=sr, show=False)
    assert sv is not None and sv.ok
    np.testing.assert_allclose(sv.arrays["innerSurface"].vtcs,
                               np.asarray(base.coordMap.innerCoords).reshape(-1, 3), atol=1e-9)
    np.testing.assert_allclose(sv.arrays["outerSurface"].vtcs,
                               np.asarray(base.coordMap.outerCoords).reshape(-1, 3), atol=1e-9)
    mv = VW.mr_surf_viewer(gm_name, None, wm_name, None,
                           p.curv, p.anatomy, path=sr, show=False, matlab_coords=True)
    shift = mv.arrays["innerSurface"].vtcs - sv.arrays["innerSurface"].vtcs
    np.testing.assert_allclose(shift, np.tile(np.ravel(base.coordMap.offsetCorrection), (len(shift), 1)),
                               atol=1e-6)


# ----------------------------------------------------------------------------------------------
# review fixes (2026-11-25): the base's header convention, ROIs, caches, closing, the cursor
# ----------------------------------------------------------------------------------------------
@pytest.fixture
def flat_view(tmp_path, monkeypatch):
    """A session view and the synthetic flat layout (1 mm) whose anatomy header stores
    pixdim(6:8) = 0, as the example subject's anatomy does."""
    from _session_factory import make_session
    from test_flat_import import _store_origin
    v = make_session(str(tmp_path / "sess"), [np.ones((4, 4, 3, 5), np.float32)], junk=0,
                     monkeypatch=monkeypatch)
    params, info = _flat_layout(tmp_path)
    _store_origin(info, 0.0)
    params.threshold, params.flatRes = 1.0, 2.0
    yield v, params, info
    mlr.reset()


def test_the_viewer_follows_the_bases_header_convention(flat_view, headless_ui, monkeypatch):
    """Plots > Flat Viewer puts the surfaces where the base has them: a flat made as makeFlat
    makes it (the default import; its header stores pixdim(6:8) = 1) with mlrImageReadNiftiHeader's
    world2array, a flat made by MATLAB's File > Import flat (fix_menu_import=False: the anatomy's
    raw header, pixdim(6:8) = 0, kept as the base's) one voxel lower on each axis, as its
    coordMap -- with a warning naming the base. ``matlab_coords``: MATLAB's viewer (the raw
    header) either way."""
    from mrpytools.io import flat as F
    from mrpytools.io import nifti
    from mrpytools.io.surface import world2array
    v, params, info = flat_view
    warned = []
    monkeypatch.setattr(mlr, "warn", warned.append)
    anat = os.path.join(info["path"], "s_mprage_pp.nii")
    raw = world2array(nifti.read_header(anat))
    from mrpytools.io.mlrimage import read_nifti_header
    mlr_xform = world2array(read_nifti_header(anat))
    np.testing.assert_allclose(raw[:3, 3] - mlr_xform[:3, 3], [-1, -1, -1])
    wm = load_surf_off(os.path.join(info["path"], "s_left_WM.off"))
    for fix, xform in ((True, mlr_xform), (False, raw)):
        base = F.import_flat_off(params, fix_menu_import=fix, disp=lambda m: None)
        base.name = "makeFlat_placed" if fix else "menu_imported"
        view_set(v, "newBase", base)
        assert view_get(v, "baseName") == base.name
        warned.clear()
        fv = VW.flat_viewer_command(v)
        assert isinstance(fv, VW.FlatViewer) and fv.ok
        np.testing.assert_allclose(fv.xform, xform, atol=1e-12)
        arr = (xform @ np.column_stack([wm.vtcs, np.ones(len(wm.vtcs))]).T)[:3].T
        np.testing.assert_allclose(fv.arrays["inner"].vtcs, arr, atol=1e-12)
        assert any("File > Import flat" in w and "fix-base-origin" in w for w in warned) == (not fix)
        fv.close()
        mv = VW.flat_viewer_command(v, matlab_coords=True)      # MATLAB's viewer: the raw header
        np.testing.assert_allclose(mv.xform, raw, atol=1e-12)
        mv.close()
    assert not headless_ui.errors


def test_roi_overlay_with_several_or_no_rois_selected(monkeypatch):
    """computeROIOverlay: several ROIs selected (viewGet currentROI is an array) colour the
    selected ones in selectedROIColor (it crashed); with none selected MATLAB's ``roinum ~= []``
    is false, so every ROI takes selectedROIColor (kept); 'none' keeps the ROIs' own colours;
    showROIs 'selected...' draws the selected ones only."""
    from mrpytools.core import view as core_view
    coords = {1: [[2, 2, 2]], 2: [[3, 3, 3]], 3: [[4, 4, 4]]}
    own = {1: (1.0, 0.0, 0.0), 2: (0.0, 1.0, 0.0), 3: (0.0, 0.0, 1.0)}
    state = {"numberofROIs": 3, "showROIs": "all", "currentROI": None}

    def fake_view_get(v, param, *args):
        if param in state:
            return state[param]
        r = args[0]
        if param == "roiCoords":
            c = np.asarray(coords[r], dtype=float).T
            return np.vstack([c, np.ones((1, c.shape[1]))])
        if param == "base2roi":
            return np.eye(4)
        if param == "roiVoxelSize":
            return np.array([[1.0, 1.0, 1.0]])
        if param == "roiColorRGB":
            return np.array([own[r]])
        raise KeyError(param)
    monkeypatch.setattr(core_view, "view_get", fake_view_get)
    pref = {"selectedROIColor": "black"}
    monkeypatch.setattr(VW, "get_pref", lambda name: pref[name])
    verts = np.array([[2.0, 2, 2], [3, 3, 3], [4, 4, 4], [9, 9, 9]])
    black = (0.0, 0.0, 0.0)

    def colours():
        out = VW.compute_roi_overlay(object(), verts)
        assert np.all(np.isnan(out[3]))
        return [tuple(out[k]) for k in range(3)]
    state["currentROI"] = np.array([1.0, 3.0])                 # two selected (crashed)
    assert colours() == [black, own[2], black]
    state["currentROI"] = 2.0                                  # one
    assert colours() == [own[1], black, own[3]]
    state["currentROI"] = None                                 # none: all in the selected colour
    assert colours() == [black, black, black]
    pref["selectedROIColor"] = "none"
    assert colours() == [own[1], own[2], own[3]]
    pref["selectedROIColor"] = "black"
    state["currentROI"], state["showROIs"] = np.array([1.0, 3.0]), "selected perimeter"
    out = VW.compute_roi_overlay(object(), verts)
    assert tuple(out[0]) == black and np.all(np.isnan(out[1])) and tuple(out[2]) == black


def test_current_overlay_colours_are_computed_again_at_each_redraw(flat_view, headless_ui):
    """'Current overlay' depends on the view: every redraw but a turn of the view or a slice
    step computes it again (MATLAB's dispSurface calls getPatchColoring each time); the other
    colourings are kept until what they depend on changes."""
    v, params, info = flat_view
    fv = VW.mr_flat_viewer(params.flatFileName, path=info["path"], view=v)
    calls = []
    real = fv._current_overlay

    def counting(with_patch):
        calls.append(with_patch)
        return real(with_patch)
    fv._current_overlay = counting
    fv.dialog_callback(dict(fv.params, patchColoring="Current overlay"))
    assert len(calls) == 1
    fv.dialog_callback(dict(fv.params, rotate=30.0))
    fv.dialog_callback(dict(fv.params, tilt=-15.0))
    assert len(calls) == 1                                   # a turn of the view: kept
    fv.dialog_callback(dict(fv.params, displayROIs=1))       # the overlay may have changed
    assert len(calls) == 2
    fv.dialog_callback(dict(fv.params, whichSurface="3D Anatomy"))
    assert len(calls) == 3
    fv.dialog_callback(dict(fv.params, slice=20.0))          # a slice step: kept
    assert len(calls) == 3
    patch = fv.patch_colors
    seen = []
    fv.patch_colors = lambda: seen.append(1) or patch()
    fv.dialog_callback(dict(fv.params, patchColoring="Uniform"))
    fv.dialog_callback(dict(fv.params, displayROIs=0))
    assert len(seen) == 1                                    # uniform: computed once
    fv.close()
    assert not headless_ui.errors


def test_closed_viewers_leave_open_and_let_go(flat_view, headless_ui):
    """A closed viewer is no longer the open one of its kind and keeps only its result (not the
    surfaces, the anatomy or the view); close_viewers closes them all (the main window closes)."""
    v, params, info = flat_view
    fv = VW.mr_flat_viewer(params.flatFileName, path=info["path"], view=v)
    assert VW._OPEN[VW.FLAT_WINDOW] is fv
    fv._ok(fv._generation, dict(fv.params))
    assert fv.closed and VW.FLAT_WINDOW not in VW._OPEN and fv.result is not None
    assert fv.view is None and fv.anat is None and fv.curv is None and fv.flat is None
    assert fv.surfaces == {"outer": None, "inner": None} and not fv._cache
    assert fv.draw() is False                                # (a late edit does nothing)
    assert fv._from_dialog(fv._generation, dict(fv.params)) is None
    sv = VW.mr_surf_viewer("s_left_GM.off", None, "s_left_WM.off", None, "s_left_Curv.vff",
                           "s_mprage_pp.nii", path=info["path"])
    fv2 = VW.mr_flat_viewer(params.flatFileName, path=info["path"], view=v)
    assert VW._OPEN == {VW.SURF_WINDOW: sv, VW.FLAT_WINDOW: fv2}
    VW.close_viewers()
    assert sv.closed and fv2.closed and not VW._OPEN
    assert all(h.closed for h in headless_ui.scenes)
    assert not headless_ui.errors


def test_file_dialogs_while_loading_have_the_normal_cursor(tmp_path, headless_ui, monkeypatch):
    """mrFlatViewer's initHandler asks for a missing outer surface half-way: the wait cursor is
    taken off while the file dialog is open and put back for the loading that follows."""
    params, info = _flat_layout(tmp_path)
    path = info["path"]
    os.rename(os.path.join(path, "s_left_GM.off"), os.path.join(path, "moved_GM.off"))
    cursor = []
    monkeypatch.setattr(headless_ui, "_set_wait_cursor", cursor.append)
    asked = []

    def get_file(title, start=None, spec=None, **k):
        asked.append((title, bool(cursor) and cursor[-1]))
        return os.path.join(path, "moved_GM.off")
    monkeypatch.setattr(headless_ui, "get_file", get_file)
    fv = VW.mr_flat_viewer(params.flatFileName, path=path, show=False)
    assert fv is not None and fv.ok and fv.surfaces["outer"][0] == "moved_GM.off"
    assert asked == [("Find outer surface", False)]          # not under the wait cursor
    assert cursor and cursor[0] is True and cursor[-1] is False
    assert cursor.count(True) == cursor.count(False) == 2    # loading, paused, loading again
    # outside a load (a dialog's 'Find file') nothing is touched
    cursor.clear()
    with VW._BUSY.paused():
        pass
    assert cursor == []


def test_the_flat_viewer_reads_each_surface_once_and_loads_the_anatomy_given(tmp_path,
                                                                              headless_ui,
                                                                              monkeypatch):
    """initHandler loads the inner and outer surfaces once each; given an anatomy (from the menu:
    the base's own) it loads that one -- MATLAB loads every valid anatomy in turn and keeps the
    last, here another file; without one the list is MATLAB's."""
    from test_flat_import import _store_origin
    params, info = _flat_layout(tmp_path)
    path = info["path"]
    _store_origin(info, 1.0, 1.0)
    import shutil
    shutil.copyfile(os.path.join(path, "s_mprage_pp.nii"), os.path.join(path, "z_other.nii"))
    loads = []
    real = VW._load_surface
    monkeypatch.setattr(VW, "_load_surface", lambda p, n: loads.append(n) or real(p, n))
    fv = VW.mr_flat_viewer(params.flatFileName, None, None, None, "s_mprage_pp.nii",
                           path=path, show=False)
    assert fv.ok
    for name in ("s_left_WM.off", "s_left_GM.off"):
        assert loads.count(name) == 1, (name, loads)
    assert fv.anat.filename.endswith("s_mprage_pp.nii")
    assert fv.lists["anatFileName"][:2] == ["s_mprage_pp.nii", "z_other.nii"]
    matlab = VW.mr_flat_viewer(params.flatFileName, path=path, show=False)
    assert matlab.anat.filename.endswith("z_other.nii")      # MATLAB's: the last valid one
    assert matlab.lists["anatFileName"][0] == "z_other.nii"
    # matlab_anatomy_order: MATLAB's choice although an anatomy is given
    given = VW.mr_flat_viewer(params.flatFileName, None, None, None, "s_mprage_pp.nii",
                              path=path, show=False, matlab_anatomy_order=True)
    assert given.anat.filename.endswith("z_other.nii")
    assert given.lists["anatFileName"][:2] == ["z_other.nii", "s_mprage_pp.nii"]


def test_same_as_surface_follows_a_new_display_surface(tmp_path, headless_ui, monkeypatch):
    """mrSurfViewer: with 'Same as surface' as the outer coordinate surface, choosing another
    outer display surface makes it the coordinate surface too (MATLAB keeps the copy made at
    init, though importSurfaceOFF then takes the new one)."""
    params, _ = _fs_layout(tmp_path, inside_subject=False)
    path = params.path
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    sv = VW.mr_surf_viewer("s_left_GM.off", None, "s_left_WM.off", None, None,
                           "s_mprage_pp.nii", path=path)
    assert sv.params["outerCoords"] == "Same as surface"
    sv.dialog_callback(dict(sv.params, outerSurface="s_left_WM.off"))
    assert sv.surfaces["outerSurface"][0] == "s_left_WM.off"
    assert sv.surfaces["outerCoords"] is sv.surfaces["outerSurface"]
    sv._ok(sv._generation, dict(sv.params))
    assert sv.result["outerCoords"] == "s_left_WM.off"
