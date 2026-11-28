"""The main window's 3-D views as plot/scene3d.py Scenes, without Qt (never import Qt or vispy
here): the surface display -- a surface base, dispBase's patch (refreshMLRDisplay.m:504-535) --
and the 3-D panel of a volume in the multi-axis display (:86-146), each with the other bases
drawn into the same axes (the multiDisplay bases, :168-181; render/multibase.py) and the ROIs
drawn on every surface (displayROIs' patches, :842-878).

API
---
Build the scene from what ``refresh_display`` returned, at every redraw::

    out = refresh_display(v)                                  # render/display.py
    if view_get(v, 'baseType') >= 2:                          # a surface (type 2 or 3)
        scene = surface_scene(v, out, extra_items, on_click=..., on_move=...,
                              interactive=False if interrogating else None)
    elif multi-axis mode 1 or 2 (gui/logic.py multi_axis_mode):
        scene = multi_axis_scene(v, out, extra_items,         # the 3-D panel; mode 1's 2-D
                                 interactive=...)             # panels: multiaxis.panel_2d
    colour bar: out.colorbarCmap / out.colorbarRange          # (not out.cmap: render/display.py)

and show it with the scene machinery (gui/sceneview.py draws a Scene -- in the scene windows and
in the main window's views). The functions::

    surface_scene(v, out, extra_items=(), *, name='mrLoadRet', bgcolor=WINDOW_COLOR,
                  on_click=None, on_move=None, on_key=None, on_turn=None, set_view=True,
                  interactive=None) -> Scene
    multi_axis_scene(v, out, extra_items=(), *, name='mrLoadRet', bgcolor=WINDOW_COLOR,
                     line_width=None, on_click=None, on_move=None, on_key=None, on_turn=None,
                     set_view=True, interactive=None) -> Scene
    scene_with_view(v, scene) -> Scene              # the Rotate / Tilt sliders
    scene_with_camera(scene, camera) -> Scene       # any other camera, the same items
    view_camera(v, interactive=True, *, rotate=None, tilt=None) -> Camera   # setMLRViewAngle
    rotate_tilt_from_camera(azimuth, elevation, up=(0, 0, 1)) -> (rotate, tilt)

and, used by those and public for the window and tests: :func:`surface_faces`,
:func:`surface_colors`, :func:`roi_patch_faces`, :func:`ordered_faces`,
:func:`slice_plane_transform`; the constants :data:`WINDOW_COLOR` (the background), the tags
:data:`SURFACE_TAG`, :data:`ALT_BASE_TAG`, :data:`SLICE_TAG`, :data:`ROI_LINES_TAG`,
:data:`ROI_PATCH_TAG` (format strings) and :data:`ROI_ALPHA`.

``surface_scene`` raises ValueError when the current base is not a surface (baseType < 2) or
has no surface (no coordMap.innerVtcs); ``multi_axis_scene`` when ``out`` has no three
``parts`` (refresh_display of a volume in multi-axis mode). ``on_click``, ``on_move``,
``on_key`` are Scene's handlers; ``on_camera`` is always set (below: ``set_view``, ``on_turn``).

**Items** (``scene.items``, in this order; a Hit's ``item`` is an index into it):

* surface_scene: ``[0]`` the current surface -- tag ``'surface'``, **pickable**: a
  :class:`~mrpytools.plot.scene3d.Hit` with ``item == 0`` has ``vertex`` = the 0-based index into
  ``viewGet(v,'baseSurface').vtcs`` (MATLAB's vertex number minus 1, what gui/surfpick.py
  picks); vertices that very array, faces ``tris - 1``, the per-vertex colours ``out.img``,
  alpha ``out.alpha`` (baseAlpha), ``polygon_offset``. Then ``[1..k]`` a Mesh per multiDisplay
  base of ``out.altBases`` that has something to draw (tag ``'altBase:<name>'``: its
  getBaseSurface vertices, its colours, its baseAlpha, ``polygon_offset``; faces with a
  non-finite vertex left out -- all of them after a singular base2base, when the base is not
  drawn at all). Then ``extra_items`` in order (interrogator marks, the surface ROI tool's
  previews). Then the **ROI patches** (below): the current surface's, then each alt base's.
* multi_axis_scene: the three slices as ImagePlanes (tag ``'slice:<sliceIndex>'``, axial,
  coronal, sagittal -- MATLAB's order --, each followed by its ROI lines, ``Lines`` tagged
  ``'roi:<sliceIndex>:<roiNum>'``), then a Mesh per alt base (as above), then ``extra_items``,
  then the alt bases' ROI patches.
* Only item 0 of a surface scene is pickable (MATLAB picks on the current base's patch only;
  in the multi-axis 3-D panel nothing is: mlrGetMouseCoords reads only the slice axes).

**ROI patches** -- displayROIs on a surface (refreshMLRDisplay.m:866-878): each visible ROI is
a patch of the whole surface with FaceVertexCData NaN outside the ROI and the ROI's colour in
it, 'facecolor' 'interp', FaceAlpha 0.4; a face with a NaN vertex colour is not drawn, so the
faces tinted are those whose three vertices are in the ROI. Here: per visible ROI, in
displayROIs' order (viewGet 'visibleROIs': the selected ROI last), a Mesh tagged
``'roiPatch:<baseNum>:<roiNum>'`` with the surface's very vertex array, those faces
(:func:`roi_patch_faces`, memoised), one colour (the ROI's, the selected-ROI colour included:
``roi.color``) and alpha :data:`ROI_ALPHA` -- translucent, not pickable, unlit, drawn after the
opaque items; the surface under it has ``polygon_offset``, so the patch wins the depth test
where it lies on the surface's front faces and is hidden where the surface is in front of it.
Its faces are not ordered for the view: faces of one colour and one alpha blend alike in any
order (:func:`scene_with_camera` leaves such a mesh as it is). An ROI none of whose faces has
all three vertices in it draws nothing (no Mesh). (Until 2026-11-28 the ROIs were blended into
the surface's vertex colours, which also tinted a one-face halo around each ROI.)

**Rotate / Tilt sliders** (no refresh_display: rotating changes no colour, MATLAB's slider
callbacks only call setMLRViewAngle): ``scene = scene_with_view(v, scene)`` -- the same item
objects with the camera of the view's rotate/tilt (a translucent surface gets its faces
re-ordered for the new view, as a new Mesh with the same vertex array).

**rotate3d** (``scene.camera.interactive``): ``interactive=None`` is MATLAB's rule
(refreshMLRDisplay.m:158-164): on for a surface of baseType 2 and for the 3-D-only multi-axis
display (mode 2), off otherwise (a baseType-3 base, multi-axis mode 1). Pass
``interactive=False`` while Interrogate Overlay is on: mrInterrogator turns rotate3d off when it
starts (mrInterrogator.m:337) and on again when it ends (:313-315), and the scene's camera must
not turn (nor write rotate/tilt through ``on_camera``) while clicks go to the interrogator.
When the interrogator is switched on or off, rebuild the scene with the new value -- or keep
the items: ``scene_with_camera(scene, dataclasses.replace(scene.camera, interactive=flag))``.
``True`` forces rotate3d on.

**The user turned the view with the mouse** (an interactive camera): when the button is
released, the window calls ``scene.on_camera(az, el, up)`` (MATLAB's view and camup of the
turned camera; SceneWindow does it through ``handle.camera_moved``). That is mlrSetRotate3d's
ActionPostCallback: it sets ``viewSet(v,'tilt',...)`` and ``viewSet(v,'rotate',...)`` from the
view rounded to whole degrees (:func:`rotate_tilt_from_camera`) -- their ``mlr.gui_set`` calls
move the sliders, which must not redraw or move the camera -- calls ``on_turn(rotate, tilt)``
when given, and returns the scene to show: the same items with the turned camera (translucent
surfaces re-ordered). The next refresh builds the camera from the rounded values again, as
MATLAB's next setMLRViewAngle does. (``set_view=False``: no viewSet, only ``on_turn``.)

**What stays identical** (so that the window keeps its visuals: scene3d.same_vertices -- a mesh
with the same vertex array keeps its visual and gets only its new colours and/or faces): the
current surface's ``vertices`` are the very array viewGet 'baseSurface' returns (memoised
there) and its ``faces`` the 0-based copy of the stored tris, made once per tris array
(:func:`surface_faces`); an alt base's vertices are getBaseSurface's memoised array; an ROI
patch has its surface's vertex array and memoised faces. A Mesh (or ImagePlane) whose inputs
did not change since the last call for the same view is the very same object -- an ROI patch
too, while its ROI, colour and surface stay -- and a recolour gives a new Mesh with the same
vertex and face arrays. A translucent surface (alpha < 1) gets new faces whenever the view
direction changes (back to front for it: :func:`ordered_faces`), which the window has to upload
again -- only them: the new Mesh keeps the colour array -- and :func:`scene_with_camera`'s
turned Mesh is the one the next scene for that view has.

**Drawing**: every Mesh is unlit (refreshMLRDisplay creates no light). The surfaces --
current and alt -- have ``polygon_offset``: lines, dots and ROI patches lying on them
(MATLAB's plot3 / line / patch over the patch) are drawn in front of them. In the multi-axis
3-D panel each slice plane has ``polygon_offset`` (plot/scene3d.py ImagePlane): its ROI lines,
which lie in its plane, are drawn in front of it, and hidden by the planes in front of them,
as MATLAB draws them. Data coordinates and aspect: a surface scene is in the surface's own
coordinates (``vtcs``: x and y swapped, as viewGet gives them), XDir 'reverse', aspect 1:1:1,
the view centred on ``mean(vtcs)`` (camtarget); the multi-axis panel's are X = base dim 2, Y =
dim 1, Z = dim 3 (1-based voxels), XDir 'reverse', each axis scaled by its own dimension's
voxel size, centred on ``dims([2 1 3])/2`` (docs/differences.md: MATLAB's daspect differs).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from ..core import memo
from ..io.matfile import is_empty
from ..mlab import mround
from ..plot.scene3d import (Camera, ImagePlane, Lines, Mesh, Scene, axis_signs,
                            matlab_view_direction, plane_transform)
from .multiaxis import view_angles

__all__ = ["surface_scene", "multi_axis_scene", "scene_with_camera", "scene_with_view",
           "view_camera", "rotate_tilt_from_camera", "surface_faces", "surface_colors",
           "roi_patch_faces", "ordered_faces", "slice_plane_transform", "WINDOW_COLOR",
           "SURFACE_TAG", "ALT_BASE_TAG", "SLICE_TAG", "ROI_LINES_TAG", "ROI_PATCH_TAG",
           "ROI_ALPHA"]

#: the main window's background (gui/imageview.py, gui/multiview.py)
WINDOW_COLOR = (0.702, 0.702, 0.702)
#: item tags: the current surface; an alt base ('altBase:<name>'); a slice of the multi-axis
#: 3-D panel ('slice:<sliceIndex>'); the ROI lines on it ('roi:<sliceIndex>:<roiNum>'); an ROI
#: patch on a surface ('roiPatch:<baseNum>:<roiNum>')
SURFACE_TAG = "surface"
ALT_BASE_TAG = "altBase:{}"
SLICE_TAG = "slice:{}"
ROI_LINES_TAG = "roi:{}:{}"
ROI_PATCH_TAG = "roiPatch:{}:{}"
#: the FaceAlpha of displayROIs' surface patches (refreshMLRDisplay.m:876)
ROI_ALPHA = 0.4

_FACES_CACHE = memo.register("gui.mainscene.faces", limit=8)
_ORDER_CACHE = memo.register("gui.mainscene.face_order", limit=8)
_ITEMS_CACHE = memo.register("gui.mainscene.items", limit=24)
# one entry per ROI and surface: generous limits, cheap entries (a face subset; a Mesh sharing
# its surface's vertex array) -- a redraw with more ROI patches than the limit would miss every
# entry (least recently used first out)
_ROI_FACES_CACHE = memo.register("gui.mainscene.roi_faces", limit=64)
_ROI_MESHES_CACHE = memo.register("gui.mainscene.roi_meshes", limit=64)


def _vg(v, *a):
    from ..core.view import view_get
    return view_get(v, *a)


def _num(x, default=None):
    if is_empty(x):
        return default
    return float(np.ravel(np.asarray(x, dtype=float))[0])


# ----------------------------------------------------------------------------------------------
# the camera
# ----------------------------------------------------------------------------------------------
def view_camera(v, interactive=True, *, rotate=None, tilt=None) -> Camera:
    """setMLRViewAngle (GUI/setMLRViewAngle.m) as a scene Camera: ``view(360 - rotateSurface,
    -baseTilt)`` with the tilt nudged 0.1 off +-90 (rem(tilt,180) in [-90 90]) and ``camup``
    [0 0 -1] when cos(tilt) < 0 (gui/multiaxis.py view_angles); ``interactive``: rotate3d.
    ``rotate`` / ``tilt`` in place of the view's rotateSurface / baseTilt (None: the view's) --
    the value under a Rotate or Tilt slider's thumb while it is dragged."""
    rot = _num(_vg(v, "rotateSurface"), 0.0) if rotate is None else float(rotate)
    tl = _num(_vg(v, "baseTilt"), 0.0) if tilt is None else float(tilt)
    az, el, up_z = view_angles(rot, tl)
    return Camera(az, el, (0.0, 0.0, -1.0 if up_z < 0 else 1.0), interactive=bool(interactive))


def rotate_tilt_from_camera(azimuth, elevation, up=(0.0, 0.0, 1.0)) -> tuple:
    """mlrSetRotate3d's ActionPostCallback (GUI/mlrSetRotate3d.m:265-285): the Rotate and Tilt
    values for a view the user turned with the mouse, ``(rotate, tilt)``. ``azimuth``,
    ``elevation``, ``up``: MATLAB's view and camup of the turned camera (what the window passes
    to on_camera: scene3d.camera_from_turntable). MATLAB reads the axes' View -- the azimuth in
    (-180, 180] and the elevation in [-90, 90] of the camera's direction, whatever camup is --
    rounded to whole degrees, then ``tilt = el < 0 ? -el : 360 - el`` and ``rotate = az < 0 ?
    -az : 360 - az`` (a view from level, el 0, is tilt 360)."""
    d = matlab_view_direction(azimuth, elevation)            # from the target to the camera
    el = math.degrees(math.asin(max(-1.0, min(1.0, float(d[2])))))
    if math.hypot(float(d[0]), float(d[1])) < 1e-12:         # straight down or up: no azimuth
        az = math.fmod(float(azimuth), 360.0)
        az = az - 360.0 if az > 180.0 else (az + 360.0 if az <= -180.0 else az)
    else:
        az = math.degrees(math.atan2(float(d[0]), -float(d[1])))
    az, el = (float(x) for x in mround(np.array([az, el])))  # round(get(evd.Axes,'View'))
    tilt = -el if el < 0 else 360.0 - el
    rot = -az if az < 0 else 360.0 - az
    return rot + 0.0, tilt + 0.0


def _rotate3d(base_type, multi_axis, interactive) -> bool:
    """rotate3d of the main axes: ``interactive`` when given, else refreshMLRDisplay.m:158-164's
    rule -- on when ``(baseType == 2) || (baseMultiAxis == 2)`` (the interrogator's own switch
    is the caller's: module docstring)."""
    if interactive is not None:
        return bool(interactive)
    return base_type == 2 or multi_axis == 2


# ----------------------------------------------------------------------------------------------
# meshes
# ----------------------------------------------------------------------------------------------
def surface_faces(tris) -> np.ndarray:
    """The 0-based faces (int64, m x 3) of a stored 1-based ``coordMap.tris``, made once per tris
    array (memoised on its identity): the same array object at every call, so that a window can
    recolour the mesh instead of uploading it again."""
    hit = _FACES_CACHE.get(id(tris))
    if hit is not None and hit[0] is tris:
        return hit[1]
    faces = np.asarray(tris, dtype=np.int64).reshape(-1, 3) - 1
    _FACES_CACHE.put(id(tris), (tris, faces))
    return faces


def surface_colors(img, rois=None) -> np.ndarray:
    """The per-vertex colours of a surface: dispBase's ``squeeze(img)`` (1 x nVtx x 3 -> nVtx x 3).
    A new nVtx x 3 array. The scenes call it without ``rois``: an ROI is a mesh of its own (the
    ROI patches, module docstring). ``rois`` (a list of displayROIs structs, None entries
    skipped) blends ``0.4 * roi.overlayImage`` into the colours of each ROI's vertices -- what
    gui/mainwindow.py did before 2026-11-28, which also tints the faces around an ROI that have
    only some of their vertices in it (MATLAB draws none of those)."""
    rgb = np.asarray(img, dtype=float).reshape(-1, 3).copy()
    for roi in rois or []:
        if roi is not None and roi.get("overlayImage") is not None:
            oc = np.asarray(roi.overlayImage, dtype=float)
            m = ~np.isnan(oc[:, 0])
            rgb[m] = 0.6 * rgb[m] + 0.4 * oc[m]
    return rgb


def roi_patch_faces(faces, roi_vertices) -> np.ndarray:
    """The faces of an ROI patch: the rows of ``faces`` (0-based, m x 3: :func:`surface_faces`)
    whose three vertices are all in the ROI -- ``roi_vertices``: MATLAB's 1-based vertex numbers
    (displayROIs' ``roi.vertices``) -- in their order (MATLAB's patch does not draw a face with
    a NaN vertex colour, and the colours are NaN outside the ROI). A new k x 3 int64 array (k
    may be 0), memoised on the identity of ``faces`` and the vertex numbers, so a redraw gives
    the same array object while the ROI stays."""
    y = np.asarray(roi_vertices if roi_vertices is not None else [], dtype=float).ravel()
    key = (id(faces), y.tobytes())
    hit = _ROI_FACES_CACHE.get(key)
    if hit is not None and hit[0] is faces:
        return hit[1]
    f = np.asarray(faces, dtype=np.int64)
    inside = np.zeros(int(f.max()) + 1 if f.size else 0, dtype=bool)
    idx = y.astype(np.int64) - 1
    idx = idx[(idx >= 0) & (idx < len(inside))]
    inside[idx] = True
    sub = f[inside[f].all(axis=1)] if f.size else np.zeros((0, 3), dtype=np.int64)
    _ROI_FACES_CACHE.put(key, (faces, sub))
    return sub


def _drawable_faces(vertices, faces) -> np.ndarray:
    """``faces`` without those that have a non-finite vertex (MATLAB's patch draws nothing
    there): ``faces`` itself when every vertex is finite. Memoised on both arrays' identity."""
    key = ("finite", id(vertices), id(faces))
    hit = _FACES_CACHE.get(key)
    if hit is not None and hit[0] is vertices and hit[1] is faces:
        return hit[2]
    finite = np.all(np.isfinite(np.asarray(vertices, dtype=float)), axis=1)
    out = faces if finite.all() else faces[finite[faces].all(axis=1)]
    _FACES_CACHE.put(key, (vertices, faces, out))
    return out


def ordered_faces(vertices, faces, camera: Camera, signs) -> np.ndarray:
    """``faces`` ordered back to front for the view of ``camera`` -- the farthest first, by the
    centre of each face along the view direction in the window's coordinates (data times
    ``signs``, scene3d.axis_signs) -- so that a translucent mesh blends right (notes/05; as
    plot/render3d.py orders its translucent surfaces). Memoised on the arrays' identity and the
    view direction: the same array object while neither changes. ``faces`` already ordered by
    this function (for another view) are ordered from the faces they were made from instead
    (:func:`_unordered_faces`), so that every way of reaching a view gives the same array."""
    faces = _unordered_faces(vertices, faces)
    sig = tuple(float(s) for s in np.ravel(signs))
    key = (id(vertices), id(faces), float(camera.azimuth), float(camera.elevation), sig)
    hit = _ORDER_CACHE.get(key)
    if hit is not None and hit[0] is vertices and hit[1] is faces:
        return hit[2]
    f = np.asarray(faces, dtype=np.int64)
    if len(f):
        p = np.asarray(vertices, dtype=float) * np.asarray(sig)
        depth = p[f].mean(axis=1) @ matlab_view_direction(camera.azimuth, camera.elevation)
        f = f[np.argsort(depth, kind="stable")]
    _ORDER_CACHE.put(key, (vertices, faces, f))
    return f


def _unordered_faces(vertices, faces) -> np.ndarray:
    """The faces :func:`ordered_faces` made ``faces`` from (for ``vertices``), or ``faces`` itself
    when they are not such an ordering -- or no longer in its cache."""
    for hv, hf, f in _ORDER_CACHE.values():
        if f is faces and hv is vertices and hf is not faces:
            return hf
    return faces


def _needs_order(mesh: Mesh) -> bool:
    """A translucent mesh coloured per vertex: its faces must be drawn back to front. One of a
    single colour and alpha (an ROI patch) blends alike in any order."""
    return mesh.translucent and mesh.colors is not None


def _same_colors(a, b) -> bool:
    return a is b or (a is not None and b is not None and a.shape == b.shape
                      and np.array_equal(a, b, equal_nan=True))


def _mesh(view_num, role, vertices, faces, colors, alpha, camera, signs, *, tag, pickable,
          polygon_offset=False) -> Mesh:
    """A Mesh coloured per vertex for ``role`` in this view's scene -- the very object of the
    last call when its vertex and face arrays, colours, alpha (and, if translucent, view
    direction) are the same; when only the view direction changed, a new Mesh with the colour
    array of the last one (the window then uploads the faces alone)."""
    alpha = float(alpha)
    shown = ordered_faces(vertices, faces, camera, signs) if alpha < 1 else faces
    key = ("mesh", view_num, role)
    hit = _ITEMS_CACHE.get(key)
    if hit is not None:
        hv, hf, hc, mesh = hit
        if hv is vertices and float(mesh.alpha) == alpha and mesh.tag == tag and \
                mesh.pickable == pickable and mesh.polygon_offset == polygon_offset and \
                _same_colors(hc, colors):
            if hf is shown:
                return mesh
            colors = hc
    mesh = Mesh(vertices, shown, colors=colors, alpha=alpha, lighting=False, tag=tag,
                pickable=pickable, polygon_offset=polygon_offset)
    _ITEMS_CACHE.put(key, (vertices, shown, colors, mesh))
    return mesh


def _visible_rois(v) -> list:
    """viewGet 'visibleROIs' as ROI numbers: displayROIs' drawing order."""
    order = _vg(v, "visibleROIs")
    return [] if is_empty(order) else [int(r) for r in np.ravel(np.asarray(order, dtype=float))]


def _roi_patches(view_num, base_num, vertices, faces, rois, order) -> list:
    """The ROI patches of one surface (module docstring): for each ROI number in ``order`` whose
    displayROIs struct in ``rois`` (indexed by ROI number - 1) has vertices, a single-colour
    translucent Mesh of :func:`roi_patch_faces` -- the very object of the last redraw while its
    vertex and face arrays and colour are the same."""
    out = []
    rois = list(rois or [])
    base_num = int(_num(base_num))
    for r in order:
        roi = rois[r - 1] if 0 < r <= len(rois) else None
        if roi is None or roi.get("vertices") is None or np.size(roi.vertices) == 0:
            continue
        sub = roi_patch_faces(faces, roi.vertices)
        if not len(sub):
            continue
        color = tuple(float(c) for c in np.ravel(np.asarray(roi.color, dtype=float))[:3])
        tag = ROI_PATCH_TAG.format(base_num, int(r))
        key = (view_num, base_num, int(r))
        hit = _ROI_MESHES_CACHE.get(key)
        if hit is not None and hit[0] is vertices and hit[1] is sub and hit[2].color == color:
            out.append(hit[2])
            continue
        mesh = Mesh(vertices, sub, colors=None, color=color, alpha=ROI_ALPHA, lighting=False,
                    tag=tag, pickable=False)
        _ROI_MESHES_CACHE.put(key, (vertices, sub, mesh))
        out.append(mesh)
    return out


def _alt_meshes(view_num, out, camera, signs, order) -> tuple:
    """``(meshes, patches)``: a Mesh per multiDisplay base of ``out.altBases`` -- its
    getBaseSurface vertices (already in the frame of the current base's axes), its colours, its
    baseAlpha, ``polygon_offset`` (its ROI patches lie on it), not pickable; faces with a
    non-finite vertex left out, the base skipped when none remains -- and its ROI patches (its
    dispBase draws its ROIs too)."""
    meshes, patches = [], []
    for alt in out.get("altBases") or []:
        surf = alt.surface
        if surf is None or is_empty(surf.get("vtcs")) or is_empty(surf.get("tris")):
            continue
        vtcs = np.asarray(surf.vtcs, dtype=float)
        faces = _drawable_faces(vtcs, surface_faces(surf.tris))
        if not len(faces):
            continue
        meshes.append(_mesh(view_num, ("alt", int(alt.baseNum)), vtcs, faces,
                            surface_colors(alt.img), _num(alt.alpha, 1.0), camera, signs,
                            tag=ALT_BASE_TAG.format(alt.name), pickable=False,
                            polygon_offset=True))
        patches += _roi_patches(view_num, alt.baseNum, vtcs, faces, alt.get("roi"), order)
    return meshes, patches


def _limits_about(target, items) -> tuple:
    """Axis limits centred on ``target`` (MATLAB's camtarget) holding every item: the window fits
    its camera to the limits, so the view is centred on the target as MATLAB's."""
    from ..plot.scene3d import item_bounds
    target = np.asarray(target, dtype=float)
    boxes = [b for b in (item_bounds(it) for it in items) if b is not None]
    if not boxes or not np.all(np.isfinite(target)):
        return None
    lo = np.min([b[0] for b in boxes], axis=0)
    hi = np.max([b[1] for b in boxes], axis=0)
    h = np.maximum(np.maximum(target - lo, hi - target), 1e-6)
    return tuple((float(t - d), float(t + d)) for t, d in zip(target, h))


class _Turned:
    """A scene's ``on_camera``: mlrSetRotate3d's ActionPostCallback (module docstring)."""

    def __init__(self, v, set_view, on_turn):
        self.v, self.set_view, self.on_turn = v, bool(set_view), on_turn
        self.scene = None

    def __call__(self, azimuth, elevation, up=(0.0, 0.0, 1.0)):
        rot, tilt = rotate_tilt_from_camera(azimuth, elevation, up)
        if self.set_view:
            from ..core.view import view_set
            view_set(self.v, "tilt", tilt)
            view_set(self.v, "rotate", rot)
        if self.on_turn is not None:
            self.on_turn(rot, tilt)
        if self.scene is None:
            return None
        return scene_with_camera(self.scene, Camera(azimuth, elevation, up, interactive=True))


def _scene(name, items, camera, *, bgcolor, aspect, limits, on_click, on_move, on_key, v,
           set_view, on_turn) -> Scene:
    turned = _Turned(v, set_view, on_turn)
    scene = Scene(name, items, camera=camera, bgcolor=bgcolor, xdir="reverse", ydir="normal",
                  zdir="normal", aspect=aspect, limits=limits, on_click=on_click,
                  on_move=on_move, on_key=on_key, on_camera=turned)
    turned.scene = scene
    return scene


# ----------------------------------------------------------------------------------------------
# the scenes
# ----------------------------------------------------------------------------------------------
def surface_scene(v, out, extra_items=(), *, name="mrLoadRet", bgcolor=WINDOW_COLOR,
                  on_click=None, on_move=None, on_key=None, on_turn=None,
                  set_view=True, interactive=None) -> Scene:
    """The surface display (refreshMLRDisplay.m:504-535, :168-181 and displayROIs' patches,
    :866-878) as a Scene: item 0 the current surface -- ``viewGet(v,'baseSurface')``'s vertices
    and triangles, coloured with ``out.img``, FaceAlpha ``out.alpha`` (baseAlpha), pickable,
    ``polygon_offset`` --, then a Mesh per ``out.altBases`` (MATLAB's dispBase of each
    multiDisplay base: its colours, getBaseSurface's vertices, its baseAlpha), then
    ``extra_items``, then the ROI patches of ``out.roi`` and of each alt base (module
    docstring). XDir 'reverse', unlit, axis image (aspect 1:1:1), the camera of setMLRViewAngle
    (:func:`view_camera`), the view centred on ``mean(vtcs)`` of the current surface
    (camtarget). ``out`` is ``refresh_display(v)`` for a surface base (any baseType >= 2, as
    MATLAB's dispBase draws a patch for all of them). ``interactive``: rotate3d -- None for
    MATLAB's rule (on for baseType 2), False while the interrogator is on. Handlers as Scene's;
    ``on_camera`` is set (module docstring: ``set_view``, ``on_turn``)."""
    base_num = _vg(v, "currentBase")
    base_type = _num(_vg(v, "baseType"), 0.0)
    if is_empty(base_num) or base_type < 2:
        raise ValueError("surface_scene: the current base is not a surface (baseType >= 2)")
    view_num = int(_num(_vg(v, "viewNum"), 0))
    surf = _vg(v, "baseSurface", base_num)
    if surf is None or is_empty(surf.get("vtcs")) or is_empty(surf.get("tris")):
        raise ValueError("surface_scene: the current base has no surface (coordMap.innerVtcs)")
    camera = view_camera(v, interactive=_rotate3d(base_type, _num(_vg(v, "baseMultiAxis"), 0.0),
                                                  interactive))
    signs = np.array([-1.0, 1.0, 1.0])                # XDir reverse, daspect [1 1 1]
    vtcs = surf.vtcs
    faces = surface_faces(surf.tris)
    order = _visible_rois(v)
    items = [_mesh(view_num, "surface", vtcs, faces, surface_colors(out.img),
                   _num(out.get("alpha"), 1.0), camera, signs, tag=SURFACE_TAG, pickable=True,
                   polygon_offset=True)]
    alts, alt_patches = _alt_meshes(view_num, out, camera, signs, order)
    items += alts
    limits = _surface_limits(view_num, items)
    items += list(extra_items)
    items += _roi_patches(view_num, base_num, vtcs, faces, out.get("roi"), order)
    items += alt_patches
    return _scene(name, items, camera, bgcolor=bgcolor, aspect=(1.0, 1.0, 1.0), limits=limits,
                  on_click=on_click, on_move=on_move, on_key=on_key, v=v, set_view=set_view,
                  on_turn=on_turn)


def _surface_limits(view_num, meshes):
    """The limits about camtarget(mean(vtcs)) of the current surface, memoised on the meshes'
    vertex arrays (computing them is ~1 ms a redraw for a 140k-vertex surface)."""
    verts = tuple(m.vertices for m in meshes)
    key = ("limits", view_num)
    hit = _ITEMS_CACHE.get(key)
    if hit is not None and len(hit[0]) == len(verts) and all(a is b for a, b in zip(hit[0], verts)):
        return hit[1]
    v0 = np.asarray(verts[0], dtype=float)
    target = v0.mean(axis=0)                          # camtarget(hAxis,mean(baseSurface.vtcs))
    if not np.all(np.isfinite(target)):
        finite = v0[np.all(np.isfinite(v0), axis=1)]
        target = finite.mean(axis=0) if len(finite) else np.zeros(3)
    limits = _limits_about(target, meshes)
    _ITEMS_CACHE.put(key, (verts, limits))
    return limits


def slice_plane_transform(slice_index, cur_coords) -> np.ndarray:
    """The ImagePlane transform of part ``slice_index`` of the multi-axis display in its 3-D
    panel (refreshMLRDisplay.m:94-130): image axes coordinates (x = column, y = row of the part's
    image, pixel centres at integers) to the axes' data coordinates X = base dim 2, Y = dim 1,
    Z = dim 3 (1-based voxels), the plane at ``curCoords(slice_index)``. The same matrix places
    the ROI lines (MATLAB's ``line`` on each plane)."""
    c = np.ravel(np.asarray(cur_coords, dtype=float))
    k = int(slice_index)
    if k == 3:          # axial: rows dim1 -> Y, columns dim2 -> X, at Z = curCoords(3)
        return plane_transform((0.0, 0.0, c[2]), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    if k == 2:          # coronal: rows dim1 -> Y, columns dim3 -> Z, at X = curCoords(2)
        return plane_transform((c[1], 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))
    if k == 1:          # sagittal: rows dim2 -> X, columns dim3 -> Z, at Y = curCoords(1)
        return plane_transform((0.0, c[0], 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    raise ValueError(f"slice_index is 1, 2 or 3, got {slice_index}")


def _image_plane(view_num, k, img, transform) -> ImagePlane:
    key = ("plane", view_num, k)
    hit = _ITEMS_CACHE.get(key)
    if hit is not None:
        plane = hit[1]
        if np.array_equal(plane.transform, transform) and _same_colors(hit[0], img):
            return plane
    # polygon_offset: its ROI lines, which lie in its plane, are drawn in front of it
    plane = ImagePlane(img, transform, tag=SLICE_TAG.format(k), pickable=False,
                       polygon_offset=True)
    _ITEMS_CACHE.put(key, (img, plane))
    return plane


def _roi_lines(k, part, transform, width) -> list:
    """MATLAB's ``line(lines.x, lines.y, z, 'Color', color, 'LineWidth', roiContourWidth)`` on
    plane ``k``: each column of lines.x / lines.y (2 x n) a segment."""
    out = []
    for r, roi in enumerate(part.get("roi") or [], start=1):
        ln = roi.get("lines") if roi is not None else None
        if ln is None or ln.get("x") is None or np.size(ln.x) == 0:
            continue
        x = np.asarray(ln.x, dtype=float).reshape(2, -1)
        y = np.asarray(ln.y, dtype=float).reshape(2, -1)
        n = x.shape[1]
        xy = np.empty((2 * n, 4))
        xy[0::2, 0], xy[1::2, 0] = x[0], x[1]
        xy[0::2, 1], xy[1::2, 1] = y[0], y[1]
        xy[:, 2], xy[:, 3] = 0.0, 1.0
        pts = (transform @ xy.T)[:3].T
        out.append(Lines(pts, color=tuple(float(c) for c in np.ravel(roi.color)[:3]),
                         width=width, connect="segments", tag=ROI_LINES_TAG.format(k, r)))
    return out


def multi_axis_scene(v, out, extra_items=(), *, name="mrLoadRet", bgcolor=WINDOW_COLOR,
                     line_width=None, on_click=None, on_move=None, on_key=None, on_turn=None,
                     set_view=True, interactive=None) -> Scene:
    """The 3-D panel of a volume in the multi-axis display (refreshMLRDisplay.m:86-146, :168-186)
    as a Scene: the three slice images of ``out.parts`` (refresh_display in multi-axis mode) as
    ImagePlanes at ``curCoords`` (``polygon_offset``) -- axial, coronal, sagittal, each followed
    by its ROI lines, as MATLAB draws them -- then a Mesh per ``out.altBases`` (getBaseSurface
    puts them in this frame), then ``extra_items``, then the alt bases' ROI patches.

    Data coordinates are MATLAB's axes: X = base dim 2, Y = dim 1, Z = dim 3 (1-based voxels;
    :func:`slice_plane_transform`); XDir 'reverse'; the camera of setMLRViewAngle; the view
    centred on ``dims([2 1 3])/2`` (camtarget). ``interactive``: rotate3d -- None for MATLAB's
    rule (on in the 3-D-only mode 2, off in mode 1), False while the interrogator is on. The
    data aspect scales each axis by its own dimension's voxel size (X by voxel size 2), as the
    window always has -- MATLAB's ``daspect(1./baseVoxelSize)`` gives axis X (dim 2) the voxel
    size of dim 1 (docs/differences.md, "Fixed on purpose"). ``line_width``: the ROI lines'
    (default the roiContourWidth preference). Nothing is pickable (mlrGetMouseCoords reads only
    the slice axes)."""
    from ..core.prefs import get_pref
    base_num = _vg(v, "currentBase")
    parts = out.get("parts") if out is not None else None
    if is_empty(base_num) or not parts or len(parts) != 3:
        raise ValueError("multi_axis_scene: refresh_display did not return the three parts of "
                         "a multi-axis display")
    mode = int(_num(_vg(v, "baseMultiAxis"), 0))
    view_num = int(_num(_vg(v, "viewNum"), 0))
    cur = np.ravel(np.asarray(_vg(v, "curCoords"), dtype=float))
    dims = np.ravel(np.asarray(_vg(v, "baseDims", base_num), dtype=float))[:3]
    vox = np.ravel(np.asarray(_vg(v, "baseVoxelSize", base_num), dtype=float))[:3]
    vox = np.where(np.isfinite(vox) & (vox > 0), vox, 1.0)
    aspect = (1.0 / vox[1], 1.0 / vox[0], 1.0 / vox[2])      # X = dim 2, Y = dim 1, Z = dim 3
    if line_width is None:
        line_width = float(_num(get_pref("roiContourWidth"), 1.0) or 1.0)
    camera = view_camera(v, interactive=_rotate3d(_num(_vg(v, "baseType"), 0.0), mode,
                                                  interactive))
    signs = np.array([-1.0, 1.0, 1.0]) / np.asarray(aspect)
    items = []
    for k in (3, 2, 1):                                      # MATLAB's order (:93-130)
        part = parts[k - 1]
        t = slice_plane_transform(k, cur)
        img = np.asarray(part.img)
        if img.ndim == 3 and img.shape[2] in (3, 4):         # (not dispBase's blank 0)
            items.append(_image_plane(view_num, k, img, t))
        items += _roi_lines(k, part, t, line_width)
    alts, alt_patches = _alt_meshes(view_num, out, camera, signs, _visible_rois(v))
    items += alts
    # camtarget(gui.axis, baseDims([2 1 3])/2) (:183-186)
    limits = _limits_about(dims[[1, 0, 2]] / 2, items)
    items += list(extra_items)
    items += alt_patches
    return _scene(name, items, camera, bgcolor=bgcolor, aspect=aspect, limits=limits,
                  on_click=on_click, on_move=on_move, on_key=on_key, v=v, set_view=set_view,
                  on_turn=on_turn)


def scene_with_camera(scene: Scene, camera: Camera) -> Scene:
    """``scene`` seen from ``camera``: the same item objects -- but each translucent mesh coloured
    per vertex, whose faces are re-ordered back to front for the new view (a new Mesh with the
    same vertex array and colours; a single-colour mesh -- an ROI patch -- blends alike in any
    order and stays) -- and the same handlers. What the Rotate / Tilt sliders, a turn by the
    user and switching rotate3d need (no refresh_display: the colours do not depend on the
    view). The faces are ordered from the mesh's original faces (:func:`ordered_faces`), and the
    new Mesh is the one the next :func:`surface_scene` / :func:`multi_axis_scene` returns for
    that view while nothing else changed -- the very object, so the window uploads nothing
    again."""
    signs = axis_signs(scene)
    items = []
    for it in scene.items:
        if isinstance(it, Mesh) and _needs_order(it):
            faces = ordered_faces(it.vertices, it.faces, camera, signs)
            if faces is not it.faces:
                turned = dataclasses.replace(it, faces=faces)
                _recache_mesh(it, turned)
                it = turned
        items.append(it)
    new = dataclasses.replace(scene, items=items, camera=camera)
    if isinstance(scene.on_camera, _Turned):
        scene.on_camera.scene = new
    return new


def _recache_mesh(old: Mesh, new: Mesh):
    """``new`` -- ``old`` with its faces re-ordered for another view -- becomes the Mesh that
    :func:`_mesh` keeps for ``old``'s role (if it keeps ``old``): the next scene built for that
    view, with the same colours, has ``new`` itself."""
    for key, value in list(_ITEMS_CACHE.items()):
        if isinstance(key, tuple) and key and key[0] == "mesh" and value[3] is old:
            _ITEMS_CACHE.put(key, (value[0], new.faces, value[2], new))
            return


def scene_with_view(v, scene: Scene) -> Scene:
    """:func:`scene_with_camera` with the camera of the view's rotate/tilt (setMLRViewAngle;
    rotate3d stays as the scene had it): the Rotate / Tilt sliders' redraw."""
    return scene_with_camera(scene, view_camera(v, interactive=scene.camera.interactive))
