"""Tests for gui/mainscene.py: the main window's 3-D views as plot/scene3d.py Scenes -- the surface
display with its multiDisplay bases and ROI patches, the multi-axis display's 3-D panel, the
camera of setMLRViewAngle, rotate3d and mlrSetRotate3d's conversion back, item and array identity
across redraws, and translucent faces ordered back to front. No Qt."""

import dataclasses
import os
import subprocess
import sys

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.core.mlr import close_session
from mrpytools.core.mlrutil import color2rgb
from mrpytools.core.prefs import get_pref
from mrpytools.core.view import view_get, view_set
from mrpytools.gui import mainscene as MS
from mrpytools.gui import multiaxis as M
from mrpytools.io.matfile import MatStruct
from mrpytools.plot import scene3d as S3
from mrpytools.render.display import refresh_display
from mrpytools.render.multibase import get_base_surface
from test_surfcontours import CENTRE, octahedron, surface_base, volume_base

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


@pytest.fixture
def view3(tmp_path):
    """Base 1 a 20 x 24 x 16 volume with voxels 1 x 1.5 x 2 mm; base 2 surface 's1' in its frame;
    base 3 surface 's2' in a frame of 2 mm voxels. The current base: s1, Rotate 215, Tilt 23."""
    v = make_session(str(tmp_path / "s"), [np.zeros((4, 4, 3, 5), np.float32)])
    view_set(v, "newBase", volume_base(vox=(1.0, 1.5, 2.0),
                                       sform=np.diag([1.0, 1.5, 2.0, 1.0])))
    wm, tris = octahedron(radius=4.0)
    gm, _ = octahedron(radius=6.0)
    view_set(v, "newBase", surface_base("s1", wm, gm, tris, sform=np.diag([1.0, 1.5, 2.0, 1.0]),
                                        vox=(1.0, 1.5, 2.0)))
    wm2, _ = octahedron((3.0, 3.0, 3.0), radius=1.0)
    gm2, _ = octahedron((3.0, 3.0, 3.0), radius=2.0)
    view_set(v, "newBase", surface_base("s2", wm2, gm2, tris, sform=np.diag([2.0, 2.0, 2.0, 1.0]),
                                        vox=(2.0, 2.0, 2.0)))
    view_set(v, "curBase", 2)
    view_set(v, "rotate", 215)
    view_set(v, "tilt", 23)
    yield v
    close_session()


def test_module_is_qt_free():
    env = dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""))
    code = ("import sys, mrpytools.gui.mainscene, mrpytools.gui.multiaxis; "
            "print(sorted({m.split('.')[0] for m in sys.modules} & "
            "{'PySide6', 'vispy', 'pyqtgraph', 'PyQt5', 'PyQt6'}))")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                         check=True).stdout.strip()
    assert out == "[]"


# ----------------------------------------------------------------------------------------------
# the camera
# ----------------------------------------------------------------------------------------------
def test_view_camera_is_setmlrviewangle(view3):
    v = view3
    assert MS.view_camera(v) == S3.Camera(145.0, -23.0, (0.0, 0.0, 1.0), interactive=True)
    view_set(v, "tilt", 90)                                   # nudged off the pole
    c = MS.view_camera(v, interactive=False)
    assert (c.azimuth, c.up, c.interactive) == (145.0, (0.0, 0.0, 1.0), False)
    assert c.elevation == pytest.approx(-89.9)
    view_set(v, "tilt", 120)                                  # cos(tilt) < 0: camup [0 0 -1]
    assert MS.view_camera(v).up == (0.0, 0.0, -1.0)


def test_view_camera_takes_a_dragged_slider_value(view3):
    """While a Rotate or Tilt thumb is dragged the camera shows the value under it, the other
    angle the view's (the window's live slider: setMLRViewAngle in this one place)."""
    v = view3                                                 # Rotate 215, Tilt 23
    assert MS.view_camera(v, rotate=150.0) == S3.Camera(210.0, -23.0, interactive=True)
    assert MS.view_camera(v, False, tilt=120.0) == \
        S3.Camera(145.0, -120.0, (0.0, 0.0, -1.0), interactive=False)
    c = MS.view_camera(v, rotate=0.0, tilt=90.0)             # the pole: nudged as the view's
    assert (c.azimuth, c.up) == (360.0, (0.0, 0.0, 1.0)) and c.elevation == pytest.approx(-89.9)
    assert MS.view_camera(v, rotate=None, tilt=None) == MS.view_camera(v)
    assert float(view_get(v, "rotateSurface")) == 215.0      # (the view is not changed)


@pytest.mark.parametrize("rot, tilt", [(215, 23), (90, 300), (10, 45), (359, 1), (180, 330)])
def test_rotate_tilt_round_trip_through_the_camera(rot, tilt):
    """A view set from the sliders and reported back unchanged gives the sliders' values."""
    az, el, up = M.view_angles(rot, tilt)
    assert MS.rotate_tilt_from_camera(az, el, (0.0, 0.0, up)) == (float(rot), float(tilt))


def test_rotate_tilt_from_camera_follows_matlabs_view_property():
    # el 0 is tilt 360 and az 0 is rotate 360 (az < 0 ? -az : 360 - az)
    assert MS.rotate_tilt_from_camera(0.0, 0.0) == (360.0, 360.0)
    assert MS.rotate_tilt_from_camera(-30.0, -10.0) == (30.0, 10.0)
    # rounded to whole degrees: round(get(evd.Axes,'View'))
    assert MS.rotate_tilt_from_camera(29.5, 20.4) == (330.0, 340.0)
    # beyond the pole MATLAB's View is the same direction with el in [-90 90]: view(30,-120) is
    # View [-150 -60]
    assert MS.rotate_tilt_from_camera(30.0, -120.0, (0.0, 0.0, -1.0)) == (150.0, 60.0)
    # what the window reports for a camera turned upside down (scene3d.camera_from_turntable)
    az, el, up = S3.camera_from_turntable(40.0, 30.0, "-z")
    d = S3.matlab_view_direction(az, el)
    rot, tilt = MS.rotate_tilt_from_camera(az, el, up)
    el_view = -tilt if tilt < 180 else 360 - tilt
    assert el_view == pytest.approx(np.degrees(np.arcsin(d[2])), abs=0.5)


# ----------------------------------------------------------------------------------------------
# the surface scene
# ----------------------------------------------------------------------------------------------
def test_surface_scene_items(view3):
    v = view3
    out = refresh_display(v)
    mark = S3.Points(np.zeros((1, 3)), on_top=False, tag="mark")
    sc = MS.surface_scene(v, out, [mark])
    surf = view_get(v, "baseSurface")
    m = sc.items[0]
    assert isinstance(m, S3.Mesh) and m.tag == MS.SURFACE_TAG
    assert m.vertices is surf.vtcs                            # viewGet's very array
    np.testing.assert_array_equal(m.faces, np.asarray(surf.tris, np.int64) - 1)
    assert m.faces is MS.surface_faces(surf.tris)
    np.testing.assert_array_equal(m.colors, np.asarray(out.img).reshape(-1, 3))
    assert m.alpha == 1.0 and m.pickable and m.polygon_offset and not m.lighting
    assert sc.items[-1] is mark and len(sc.items) == 2
    assert sc.xdir == "reverse" and sc.ydir == sc.zdir == "normal" and sc.aspect == (1, 1, 1)
    assert sc.camera == S3.Camera(145.0, -23.0, (0.0, 0.0, 1.0), interactive=True)
    # centred on mean(vtcs) (camtarget), holding the surface
    lim = np.asarray(sc.limits)
    np.testing.assert_allclose(lim.mean(axis=1), surf.vtcs.mean(axis=0))
    assert np.all(lim[:, 0] <= surf.vtcs.min(axis=0)) and np.all(lim[:, 1] >= surf.vtcs.max(axis=0))
    assert sc.on_camera is not None


def test_surface_scene_alt_bases(view3):
    v = view3
    view_set(v, "baseMultiDisplay", 1, 3)
    view_set(v, "baseAlpha", 0.4, 3)
    out = refresh_display(v)
    sc = MS.surface_scene(v, out)
    alt = sc.items[1]
    assert alt.tag == "altBase:s2" and not alt.pickable and alt.alpha == 0.4 and alt.translucent
    assert alt.vertices is out.altBases[0].surface.vtcs
    np.testing.assert_array_equal(np.sort(alt.faces, axis=0),
                                  np.sort(np.asarray(view_get(v, "baseVolume", 3).coordMap.tris,
                                                     np.int64) - 1, axis=0))
    np.testing.assert_array_equal(alt.colors, np.asarray(out.altBases[0].img).reshape(-1, 3))
    # its ROI patches lie on it: drawn in front of it as on the current surface
    assert alt.polygon_offset and S3.draw_states(sc)[1].polygon_offset
    # the limits hold both, still centred on the current surface
    lim = np.asarray(sc.limits)
    np.testing.assert_allclose(lim.mean(axis=1), view_get(v, "baseSurface").vtcs.mean(axis=0))
    assert np.all(lim[:, 0] <= alt.vertices.min(axis=0))
    # picking: only the current surface
    assert [it.pickable for it in sc.items] == [True, False]


def test_alt_base_faces_with_non_finite_vertices_are_not_drawn(view3):
    """A singular base2base makes every vertex of the alt surface NaN (MATLAB: Inf, nothing
    drawn): no Mesh for it. Faces with some non-finite vertex are left out (MATLAB's patch draws
    nothing there)."""
    v = view3
    view_set(v, "baseMultiDisplay", 1, 3)
    out = refresh_display(v).copy(deep=False)
    alt = out.altBases[0].copy(deep=False)
    vtcs = np.array(alt.surface.vtcs, dtype=float)
    vtcs[0] = np.nan                                          # vertex 1: in faces 1-4 of 8
    alt.surface = MatStruct(vtcs=vtcs, tris=alt.surface.tris)
    out.altBases = [alt]
    m = MS.surface_scene(v, out).item("altBase:s2")
    assert m is not None and len(m.faces) == 4 and not np.any(m.faces == 0)
    alt.surface = MatStruct(vtcs=np.full(vtcs.shape, np.nan), tris=alt.surface.tris)
    sc = MS.surface_scene(v, out)
    assert sc.item("altBase:s2") is None and len(sc.items) == 1


# ----------------------------------------------------------------------------------------------
# ROIs on surfaces: displayROIs' patches
# ----------------------------------------------------------------------------------------------
def _roi(v, name, voxels, color):
    """An ROI of the given base voxels (dim1, dim2, dim3) in the frame of base 2 (s1)."""
    c = np.asarray(voxels, dtype=float).T
    view_set(v, "newROI", MatStruct(name=name, color=color, voxelSize=np.array([[1.0, 1.5, 2.0]]),
                                    xform=np.diag([1.0, 1.5, 2.0, 1.0]),
                                    coords=np.vstack([c, np.ones((1, c.shape[1]))])))


# the voxels each of s1's octahedron vertices passes through between its WM (radius 4) and GM
# (radius 6) surfaces, at every cortical depth (rounded): vertex 1 is +x, 2 -x, 3 +y, ...
_VERTEX_VOXELS = {1: [(x, 12, 8) for x in (14, 15, 16)], 2: [(x, 12, 8) for x in (4, 5, 6)],
                  3: [(10, y, 8) for y in (16, 17, 18)], 4: [(10, y, 8) for y in (6, 7, 8)],
                  5: [(10, 12, z) for z in (12, 13, 14)], 6: [(10, 12, z) for z in (2, 3, 4)]}


def _rois_on_s1(v):
    """ROI 1 'A' holds s1's vertices 1, 3, 5 (+x, +y, +z: face 1 of the octahedron), ROI 2 'B'
    vertices 2, 4, 6 (face 8), ROI 3 'C' vertices 1 and 3 only (no whole face)."""
    for name, verts, color in (("A", (1, 3, 5), "red"), ("B", (2, 4, 6), "green"),
                               ("C", (1, 3), "blue")):
        _roi(v, name, [p for k in verts for p in _VERTEX_VOXELS[k]], color)
    view_set(v, "showROIs", "all")


def test_roi_patches_are_matlabs_patches(view3):
    """displayROIs on a surface (refreshMLRDisplay.m:866-878): per visible ROI a patch of the
    whole surface, NaN colours outside the ROI, FaceAlpha 0.4 -- the faces whose three vertices
    are in the ROI tinted, nothing else (no halo: the surface's own colours are untouched)."""
    v = view3
    _rois_on_s1(v)
    view_set(v, "currentROI", 1)                              # displayROIs draws it last
    out = refresh_display(v)
    assert [sorted(int(x) for x in np.ravel(r.vertices)) for r in out.roi] == \
        [[1, 3, 5], [2, 4, 6], [1, 3]]
    mark = S3.Points(np.zeros((1, 3)), on_top=False, tag="mark")
    sc = MS.surface_scene(v, out, [mark])
    surf = sc.items[0]
    np.testing.assert_array_equal(surf.colors, np.asarray(out.img).reshape(-1, 3))
    assert surf.polygon_offset
    # after the extra items, in displayROIs' order (visibleROIs: the selected ROI last); C has
    # no face with its three vertices in it: no patch
    assert sc.items[1] is mark
    assert [it.tag for it in sc.items[2:]] == ["roiPatch:2:2", "roiPatch:2:1"]
    b, a = sc.items[2:]
    np.testing.assert_array_equal(a.faces, [[0, 2, 4]])        # tris [1 3 5] - 1
    np.testing.assert_array_equal(b.faces, [[1, 3, 5]])
    for patch, roi in ((a, out.roi[0]), (b, out.roi[1])):
        assert patch.vertices is surf.vertices and patch.colors is None
        assert patch.color == tuple(float(c) for c in np.ravel(roi.color))
        assert patch.alpha == MS.ROI_ALPHA == 0.4 and patch.translucent
        assert not patch.pickable and not patch.lighting and not patch.polygon_offset
    # the selected ROI in selectedROIColor (displayROIs), the others in their own colour
    assert a.color == tuple(float(c) for c in color2rgb(get_pref("selectedROIColor")))
    assert b.color == (0.0, 1.0, 0.0)
    states = S3.draw_states(sc)
    assert states[0].polygon_offset and states[0].depth_write
    assert all(not s.depth_write and s.order >= S3.TRANSLUCENT_ORDER for s in states[2:])
    assert [it.pickable for it in sc.items] == [True, False, False, False]
    # hidden ROIs draw no patch
    view_set(v, "showROIs", "hide")
    assert len(MS.surface_scene(v, refresh_display(v)).items) == 1


def test_roi_patches_are_kept_across_redraws_and_turns(view3):
    v = view3
    _rois_on_s1(v)
    a = MS.surface_scene(v, refresh_display(v))
    b = MS.surface_scene(v, refresh_display(v))
    assert all(x is y for x, y in zip(a.items, b.items)) and len(a.items) == 3
    view_set(v, "baseMin", 0.2)                               # new surface colours, same ROIs
    c = MS.surface_scene(v, refresh_display(v))
    assert c.items[0] is not b.items[0] and c.items[1:] == b.items[1:]
    # one colour, one alpha: the faces blend alike in any order -- a turn keeps the patches
    # even over a translucent surface (whose own faces are re-ordered)
    view_set(v, "baseAlpha", 0.5, 2)
    d = MS.surface_scene(v, refresh_display(v))
    turned = MS.scene_with_camera(d, S3.Camera(30.0, 60.0, interactive=True))
    assert turned.items[0].faces is not d.items[0].faces
    assert turned.items[1:] == d.items[1:]
    # the face subsets are memoised on the faces array and the ROI's vertices
    faces = MS.surface_faces(view_get(v, "baseSurface").tris)
    assert MS.roi_patch_faces(faces, [1, 3, 5]) is MS.roi_patch_faces(faces, np.array([1.0, 3, 5]))
    assert MS.roi_patch_faces(faces, [1, 3]).shape == (0, 3)


def test_roi_patches_on_alt_surfaces(view3):
    """An alt base's dispBase draws its ROIs too: its patches follow the current surface's."""
    v = view3
    _rois_on_s1(v)
    view_set(v, "baseMultiDisplay", 1, 3)
    out = refresh_display(v).copy(deep=False)
    alt = out.altBases[0].copy(deep=False)
    # (s2 lies elsewhere: give it the ROIs' vertex lists of s1, as displayROIs would for its own)
    alt.roi = [MatStruct(vertices=np.array([[2.0, 4.0, 6.0]]), color=np.array([0.0, 0.0, 1.0])),
               None,
               MatStruct(vertices=np.array([[1.0, 3.0, 5.0]]), color=np.array([1.0, 0.0, 1.0]))]
    out.altBases = [alt]
    sc = MS.surface_scene(v, out)
    tags = [it.tag for it in sc.items]
    assert tags == ["surface", "altBase:s2", "roiPatch:2:1", "roiPatch:2:2", "roiPatch:3:1",
                    "roiPatch:3:3"]
    m = sc.item("roiPatch:3:1")
    assert m.vertices is sc.item("altBase:s2").vertices and m.color == (0.0, 0.0, 1.0)
    np.testing.assert_array_equal(m.faces, [[1, 3, 5]])
    np.testing.assert_array_equal(sc.item("roiPatch:3:3").faces, [[0, 2, 4]])
    # and in the multi-axis 3-D panel (alt surfaces only)
    out = _multi_out(v, mode=1, rois=False).copy(deep=False)
    a2 = out.altBases[0].copy(deep=False)                     # s2
    a2.roi = alt.roi
    out.altBases = [a2]
    sc = MS.multi_axis_scene(v, out)
    assert [it.tag for it in sc.items][-3:] == ["altBase:s2", "roiPatch:3:1", "roiPatch:3:3"]


def test_surface_colors_keeps_the_old_blend_on_request():
    img = np.linspace(0, 1, 18).reshape(1, 6, 3)
    assert np.array_equal(MS.surface_colors(img), img.reshape(6, 3))
    assert MS.surface_colors(img) is not MS.surface_colors(img)       # a new array each time
    oc = np.full((6, 3), np.nan)
    oc[2] = [1.0, 0.0, 0.0]
    rgb = MS.surface_colors(img, [None, MatStruct(overlayImage=oc)])
    np.testing.assert_allclose(rgb[2], 0.6 * img[0, 2] + 0.4 * np.array([1.0, 0.0, 0.0]))
    np.testing.assert_array_equal(np.delete(rgb, 2, axis=0), np.delete(img[0], 2, axis=0))


def test_items_are_kept_while_nothing_changes(view3):
    v = view3
    view_set(v, "baseMultiDisplay", 1, 3)
    a = MS.surface_scene(v, refresh_display(v))
    b = MS.surface_scene(v, refresh_display(v))
    assert all(x is y for x, y in zip(a.items, b.items))     # the window keeps every visual
    view_set(v, "baseMin", 0.2)                               # new colours, same mesh
    c = MS.surface_scene(v, refresh_display(v))
    assert c.items[0] is not b.items[0] and S3.same_geometry(b.items[0], c.items[0])
    assert c.items[1] is b.items[1]


def test_translucent_surface_faces_back_to_front(view3):
    v = view3
    view_set(v, "baseAlpha", 0.5, 2)
    out = refresh_display(v)
    sc = MS.surface_scene(v, out)
    m = sc.items[0]
    assert m.translucent and S3.draw_states(sc)[0].depth_write is False

    def depths(scene, mesh):
        d = S3.matlab_view_direction(scene.camera.azimuth, scene.camera.elevation)
        return (mesh.vertices[mesh.faces].mean(axis=1) * S3.axis_signs(scene)) @ d

    assert np.all(np.diff(depths(sc, m)) >= 0)               # the farthest first
    turned = MS.scene_with_camera(sc, S3.Camera(30.0, 60.0, interactive=True))
    m2 = turned.items[0]
    assert m2.vertices is m.vertices and m2.colors is m.colors and m2.faces is not m.faces
    assert np.all(np.diff(depths(turned, m2)) >= 0)
    assert sorted(map(tuple, m2.faces)) == sorted(map(tuple, m.faces))
    # the same camera again: the same order array (identity: no upload)
    assert MS.scene_with_camera(sc, S3.Camera(30.0, 60.0, interactive=True)).items[0].faces is \
        m2.faces


def test_a_slider_turn_gives_the_mesh_the_next_redraw_builds(view3):
    """The Rotate / Tilt sliders turn a translucent surface with scene_with_camera, which orders
    the faces from the stored ones -- not from the order the last view gave them --, so the next
    refresh's scene for that view has the very same face array, and the very same Mesh: the
    window uploads neither faces nor colours again (it used to get a differently ordered array
    and a new colour array). Turning twice gives what turning once to the second view gives."""
    v = view3
    view_set(v, "baseAlpha", 0.5, 2)
    view_set(v, "baseMultiDisplay", 1, 3)
    view_set(v, "baseAlpha", 0.5, 3)                          # a translucent alt surface too
    sc = MS.surface_scene(v, refresh_display(v))
    faces = MS.surface_faces(view_get(v, "baseSurface").tris)
    view_set(v, "rotate", 100)
    view_set(v, "tilt", 10)
    turned = MS.scene_with_view(v, sc)
    nxt = MS.surface_scene(v, refresh_display(v))
    assert nxt.camera == turned.camera
    for k in (0, 1):                                          # the surface, the alt surface
        assert turned.items[k].faces is not sc.items[k].faces
        assert nxt.items[k].faces is turned.items[k].faces
        assert nxt.items[k] is turned.items[k]
    signs = S3.axis_signs(sc)
    assert nxt.items[0].faces is MS.ordered_faces(sc.items[0].vertices, faces, nxt.camera, signs)
    # two turns in a row: ordered from the stored faces each time
    view_set(v, "rotate", 40)
    twice = MS.scene_with_view(v, MS.scene_with_view(v, turned))
    once = MS.scene_with_view(v, sc)
    assert twice.items[0].faces is once.items[0].faces
    # back to the first view with new colours: the faces of that view again, the new colours
    view_set(v, "rotate", 215)
    view_set(v, "tilt", 23)
    view_set(v, "baseMin", 0.2)
    back = MS.surface_scene(v, refresh_display(v))
    assert back.items[0].faces is sc.items[0].faces
    assert not np.array_equal(back.items[0].colors, sc.items[0].colors)


def test_a_new_view_keeps_the_colour_array_of_a_translucent_surface(view3):
    """Only the view direction changed (the Rotate slider, then a redraw for another reason): the
    new Mesh has new faces and the very colour array of the last one, so the window uploads the
    faces alone."""
    v = view3
    view_set(v, "baseAlpha", 0.5, 2)
    a = MS.surface_scene(v, refresh_display(v))
    view_set(v, "rotate", 300)
    b = MS.surface_scene(v, refresh_display(v))
    assert b.items[0] is not a.items[0] and b.items[0].faces is not a.items[0].faces
    assert b.items[0].colors is a.items[0].colors and S3.same_vertices(a.items[0], b.items[0])


def test_on_camera_is_mlrsetrotate3ds_callback(view3):
    v = view3
    turns = []
    sc = MS.surface_scene(v, refresh_display(v), on_turn=lambda r, t: turns.append((r, t)))
    new = S3.dispatch_camera(sc, 30.4, 20.6, (0.0, 0.0, 1.0))
    assert new.camera == S3.Camera(30.4, 20.6, (0.0, 0.0, 1.0), interactive=True)
    assert all(x is y for x, y in zip(new.items, sc.items))   # opaque: nothing re-ordered
    assert turns == [(330.0, 339.0)]
    assert view_get(v, "baseRotate") == 330.0 and view_get(v, "baseTilt") == 339.0
    # the next redraw builds the camera from the rounded values, as setMLRViewAngle does:
    # view(360 - 330, -339), the direction of elevation 21
    assert MS.view_camera(v) == S3.Camera(30.0, -339.0, (0.0, 0.0, 1.0), interactive=True)
    # set_view=False: only on_turn
    sc2 = MS.surface_scene(v, refresh_display(v), set_view=False)
    S3.dispatch_camera(sc2, 100.0, 10.0)
    assert view_get(v, "baseRotate") == 330.0


def test_scene_with_view_changes_only_the_camera(view3):
    v = view3
    view_set(v, "baseMultiDisplay", 1, 3)
    sc = MS.surface_scene(v, refresh_display(v))
    view_set(v, "rotate", 100)
    view_set(v, "tilt", 10)
    new = MS.scene_with_view(v, sc)
    assert new.camera == S3.Camera(260.0, -10.0, (0.0, 0.0, 1.0), interactive=True)
    assert all(x is y for x, y in zip(new.items, sc.items))
    assert new.on_camera is sc.on_camera and new.limits == sc.limits


def test_surface_scene_needs_a_surface(view3):
    v = view3
    view_set(v, "curBase", 1)
    with pytest.raises(ValueError, match="not a surface"):
        MS.surface_scene(v, refresh_display(v))


def test_every_surface_type_is_drawn_rotate3d_only_for_type_2(view3):
    """dispBase draws a patch for every base of type >= 2 (refreshMLRDisplay.m:504); rotate3d is
    on only for baseType 2 (or multi-axis mode 2: :158-164) -- a type-3 base is not turned."""
    v = view3
    b = view_get(v, "baseVolume", 2).copy(deep=False)
    b.type = 3.0
    v.s.baseVolumes[1] = b
    assert view_get(v, "baseType") == 3
    sc = MS.surface_scene(v, refresh_display(v))
    assert sc.items[0].tag == MS.SURFACE_TAG and sc.items[0].pickable
    assert sc.items[0].vertices is view_get(v, "baseSurface").vtcs
    assert sc.camera.interactive is False
    assert MS.surface_scene(v, refresh_display(v), interactive=True).camera.interactive is True


def test_rotate3d_is_off_while_interrogating(view3):
    """mrInterrogator turns rotate3d off when it starts (mrInterrogator.m:337) and on again at
    its end (:313-315): the window passes interactive=False while Interrogate Overlay is on."""
    v = view3
    out = refresh_display(v)
    assert MS.surface_scene(v, out).camera.interactive is True          # MATLAB's rule
    sc = MS.surface_scene(v, out, interactive=False)
    assert sc.camera.interactive is False
    assert sc.camera == MS.view_camera(v, interactive=False)            # the same view
    assert MS.scene_with_view(v, sc).camera.interactive is False        # sliders keep it
    back = MS.scene_with_camera(sc, dataclasses.replace(sc.camera, interactive=True))
    assert back.camera.interactive and all(x is y for x, y in zip(back.items, sc.items))
    for mode, rule in ((1, False), (2, True)):
        out = _multi_out(v, mode=mode, rois=False)
        assert MS.multi_axis_scene(v, out).camera.interactive is rule
        assert MS.multi_axis_scene(v, out, interactive=False).camera.interactive is False
        assert MS.multi_axis_scene(v, out, interactive=True).camera.interactive is True


# ----------------------------------------------------------------------------------------------
# the multi-axis 3-D panel
# ----------------------------------------------------------------------------------------------
def _multi_out(v, mode=1, rois=True):
    view_set(v, "curBase", 1)
    view_set(v, "curCoords", [CENTRE[0] + 1, CENTRE[1] + 1, CENTRE[2] + 1])
    view_set(v, "baseMultiAxis", mode)
    out = refresh_display(v)
    if rois:                     # an ROI line segment on each part, from (x 2, y 3) to (x 4, y 3)
        parts = []
        for p in out.parts:
            p = p.copy(deep=False)
            p.roi = [MatStruct(lines=MatStruct(x=np.array([[2.0], [4.0]]),
                                               y=np.array([[3.0], [3.0]])),
                               color=np.array([[0.0, 1.0, 0.0]]))]
            parts.append(p)
        out = out.copy(deep=False)
        out.parts = parts
    return out


@pytest.mark.parametrize("k", [1, 2, 3])
def test_slice_planes_put_each_pixel_on_its_voxel(k):
    """Pixel (row r, column c) of part k is the voxel mlrGetMouseCoords gives for it; in the axes'
    data coordinates X = dim 2, Y = dim 1, Z = dim 3 (refreshMLRDisplay.m:94-130)."""
    cur = (4.0, 6.0, 8.0)
    t = MS.slice_plane_transform(k, cur)
    for r, c in ((1, 1), (3, 5), (7, 2)):
        x, y, z = (t @ [c, r, 0.0, 1.0])[:3]
        voxel = {1: (cur[0], r, c), 2: (r, cur[1], c), 3: (r, c, cur[2])}[k]
        np.testing.assert_allclose((y, x, z), voxel)          # (dim1, dim2, dim3)


def test_multi_axis_scene(view3):
    v = view3
    view_set(v, "baseMultiDisplay", 1, 2)
    out = _multi_out(v)
    sc = MS.multi_axis_scene(v, out)
    tags = [it.tag for it in sc.items]
    assert tags == ["slice:3", "roi:3:1", "slice:2", "roi:2:1", "slice:1", "roi:1:1",
                    "altBase:s1"]
    cur = np.ravel(view_get(v, "curCoords"))
    for k in (1, 2, 3):
        plane = sc.item(f"slice:{k}")
        assert plane.image is out.parts[k - 1].img or np.array_equal(plane.image,
                                                                    out.parts[k - 1].img)
        np.testing.assert_array_equal(plane.transform, MS.slice_plane_transform(k, cur))
        line = sc.item(f"roi:{k}:1")
        assert line.connect == "segments" and line.color == (0.0, 1.0, 0.0)
        np.testing.assert_allclose(line.points[0], (plane.transform @ [2, 3, 0, 1])[:3])
        np.testing.assert_allclose(line.points[1], (plane.transform @ [4, 3, 0, 1])[:3])
    # the alt surface in the same frame: s1's top WM vertex (10, 12, 12) is at X 12, Y 10, Z 12
    alt = sc.item("altBase:s1")
    assert alt.vertices is get_base_surface(v, 2).vtcs and not alt.pickable
    # nothing pickable; the camera turns only in the 3-D-only mode
    assert not any(getattr(it, "pickable", False) for it in sc.items)
    assert sc.camera.interactive is False and sc.xdir == "reverse"
    assert MS.multi_axis_scene(v, _multi_out(v, mode=2)).camera.interactive is True
    # centred on dims([2 1 3])/2 (camtarget)
    dims = np.ravel(view_get(v, "baseDims"))
    np.testing.assert_allclose(np.asarray(sc.limits).mean(axis=1), dims[[1, 0, 2]] / 2)


def test_multi_axis_planes_draw_their_roi_lines_in_front(view3):
    """Each slice plane has polygon_offset -- in the DrawState the window applies -- so the ROI
    lines lying in it are drawn in front of it (MATLAB draws the line objects over the
    texture-mapped surf); the lines have none, the alt surface has its own (its ROI patches)."""
    v = view3
    view_set(v, "baseMultiDisplay", 1, 2)
    sc = MS.multi_axis_scene(v, _multi_out(v))
    states = S3.draw_states(sc)
    kinds = [(type(it).__name__, s.polygon_offset, s.depth_test, s.depth_write)
             for it, s in zip(sc.items, states)]
    assert kinds == [("ImagePlane", True, True, True), ("Lines", False, True, True)] * 3 + \
        [("Mesh", True, True, True)]
    assert all(it.polygon_offset for it in sc.items if isinstance(it, S3.ImagePlane))


def test_multi_axis_scene_scales_each_axis_by_its_voxel_size(view3):
    """The 3-D panel's frame as the window draws it -- the scene's data coordinates mirrored and
    scaled (scene3d.mirror_points) --: X = -vox2*dim2 (XDir reverse), Y = vox1*dim1, Z =
    vox3*dim3, each dimension by its own voxel size (docs/differences.md: MATLAB's daspect
    gives X the voxel size of dim 1)."""
    v = view3
    sc = MS.multi_axis_scene(v, _multi_out(v, rois=False))
    vox = np.ravel(view_get(v, "baseVoxelSize"))
    assert sc.aspect == pytest.approx((1 / vox[1], 1 / vox[0], 1 / vox[2]))
    dims_pts = np.array([[3.0, 5.0, 7.0], [10.0, 2.0, 1.0]])           # (dim1, dim2, dim3)
    data = dims_pts[:, [1, 0, 2]]                                      # (X, Y, Z)
    world = np.column_stack([-vox[1] * dims_pts[:, 1], vox[0] * dims_pts[:, 0],
                             vox[2] * dims_pts[:, 2]])
    np.testing.assert_allclose(S3.mirror_points(sc, data), world)


def test_multi_axis_items_are_kept_while_nothing_changes(view3):
    v = view3
    view_set(v, "baseMultiDisplay", 1, 2)
    a = MS.multi_axis_scene(v, _multi_out(v, rois=False))
    b = MS.multi_axis_scene(v, _multi_out(v, rois=False))
    assert all(x is y for x, y in zip(a.items, b.items))
    view_set(v, "curCoords", [CENTRE[0] + 2, CENTRE[1] + 1, CENTRE[2] + 1])
    c = MS.multi_axis_scene(v, refresh_display(v))
    assert c.item("slice:1") is not b.item("slice:1")             # the sagittal plane moved
    assert c.item("altBase:s1") is b.item("altBase:s1")


def test_multi_axis_scene_needs_the_parts(view3):
    v = view3
    with pytest.raises(ValueError, match="three parts"):
        MS.multi_axis_scene(v, refresh_display(v))
