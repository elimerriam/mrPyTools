"""Drawing plot/scene3d.py Scenes with vispy: the one 3-D renderer of the program -- the scene
windows (gui/scenewindow.py: mrSurfViewer, mrFlatViewer, renderIn3D, the import previews) and the
main window's 3-D views (gui/imageview.py's surface display and gui/multiview.py's 3-D panel,
whose scenes gui/mainscene.py builds).

The renderer is a :class:`SceneDrawer` bound to one vispy ViewBox of a canvas rather than a
widget of its own: the multi-axis display draws its four panels into one canvas, as a grid of
ViewBoxes, and its 3-D panel is one of them (a widget cannot sit in a vispy grid, and four
canvases would be four OpenGL contexts). A :class:`SceneView` is the widget for a view alone --
a canvas with one ViewBox and its drawer -- which a scene window and the main window's surface
display embed. Every number comes from the Scene; the drawer only draws and maps the pointer and
keys over its view to the scene's handlers:

* items: a :class:`~mrpytools.plot.scene3d.Mesh` is a :class:`SurfaceMesh` -- an indexed
  triangle mesh (vertex positions, per-vertex colours or one colour, faces as an index buffer),
  unlit (a mesh with ``lighting`` is vispy's MeshVisual with smooth shading) --, :class:`Lines`
  a Line, :class:`Points` Markers, an :class:`ImagePlane` an Image placed by its transform
  (nearest-neighbour pixels). How each is drawn -- its draw order, depth test, depth writes,
  polygon offset -- comes from scene3d.draw_states (translucent meshes after the opaque items,
  back to front, writing no depth; a mesh with ``polygon_offset`` behind the lines on its faces;
  points and lines ``on_top`` last) and is set on every visual at every redraw: OpenGL keeps such
  state until it is set again, and the canvas turns depth writes back on before it clears the
  depth buffer (glClear does not clear depth while writes are off: :class:`_Canvas`; a canvas
  that hosts a drawer must be one). Visuals of equal draw order are drawn in the scene's order:
  vispy draws a view's visuals sorted by their ``order``, those of equal order in the order they
  were added to it, and keeps that sequence until its scene graph changes. When an order
  changes the drawer makes it sort again (an empty node added and taken away: no visual is
  touched), and it adds a visual to the scene graph again only when the visual is out of the
  scene's order among those of its own order (an item inserted before a kept one of the same
  order: rare) -- re-adding a visual detaches and attaches its clipping filter, which re-links
  its program. Reversed axes and the data aspect are applied to the coordinates uploaded. Dots
  with ``toward_viewer`` are placed nearer the viewer for the camera as it is
  (plot/mainimage.py toward_viewer), again whenever the camera moves.
* what a redraw uploads: items that are the very objects shown are kept as they are; a mesh
  whose ``vertices`` are the same array as those of the mesh it replaces -- the shown mesh with
  the same tag (untagged: the one at the same place; scene3d.same_vertices) -- keeps its visual,
  its vertex positions on the GPU and its picking arrays, and gets only what differs: new colours
  (n x 4 float32 into the colour buffer it has: 2.25 MB for a 140k-vertex hemisphere) and/or
  new faces (the index buffer: a translucent mesh re-ordered for a turned view). The vertex
  positions of one vertex array are uploaded once, into one buffer that every mesh drawn with
  that array shares (:class:`SharedVertices`: the main window's surface and each of its ROI
  patches; 1.7 MB for a 140k-vertex hemisphere), and only a pickable mesh keeps them for picking.
  vispy's own MeshVisual cannot do that: it draws face-indexed arrays, so any change of its data
  re-indexes and uploads the vertex positions and the colours of every face corner (24 MB for a
  281k-face hemisphere), in a new colour buffer, and gives its shader a new colour function (a
  recompile). A camera change uploads nothing.
* the safety valve: ``MRPY_SCENE_MESH=vispy`` in the environment -- read once, when this module
  is imported (:data:`SCENE_MESH`) -- draws every Mesh with vispy's own MeshVisual (shaded only
  with ``lighting``) instead of a SurfaceMesh, for a machine whose OpenGL cannot draw a
  SurfaceMesh (vispy logs and swallows an error in its draw loop: every surface, the multi-axis
  3-D panel, the viewers, the 3D Viewer and the import previews would stay blank). Everything
  else is the same, only slower and bigger: a recolour uploads the face-indexed data above
  again, new faces (a translucent surface turned) make a new visual, nothing is shared.
* the camera: a vispy TurntableCamera, orthographic, set from MATLAB's view(az, el) and camup
  (scene3d.turntable_angles; vispy's angles are MATLAB's) only when the scene's Camera changes,
  so that a turn of an interactive camera by the user stays. When the scene's extent (its
  ``limits`` if it has them) changes the camera is fitted to it -- but when only an axis
  direction changed (XDir: the data extent is the same) the camera's centre follows the mirror
  and its zoom stays, as in MATLAB; a 2-D view (Camera.is_top_view) is fitted exactly, also when
  the view is resized. Turning an interactive camera with the mouse is reported to the scene's
  ``on_camera`` when the button is released, in MATLAB's terms (scene3d.camera_from_turntable);
  a camera that is not interactive neither turns nor zooms.
* events (the host forwards its canvas widget's Qt events, :meth:`SceneDrawer.handle_event`): a
  click -- a press and a release without the pointer going more than CLICK_SLOP pixels from the
  press in between (a drag that comes back near its start turns the camera: no click) -- goes
  to the scene's ``on_click`` with a :class:`~mrpytools.plot.scene3d.Hit` -- the vertex of a
  mesh under the pointer (gui/surfpick.py: the front-most face; the vertices' screen positions
  and each face's screen box are kept while the camera and the view's size stay), the image
  coordinates on an image plane (the pointer's ray met with the plane), the nearest of a
  pickable set of points --, mouse moves without a button to ``on_move`` (at most ~30 a second,
  the last position; Qt hover events, which macOS delivers where vispy's do not), leaving the
  view to ``on_move(None)``, keys to ``on_key``. The handlers -- and the picking for them -- run
  through the drawer's ``handle`` -- a scene window's QtSceneHandle (core/ui.py SceneHandle) --
  or, without one (the main window), directly on the scene shown, whose returned scene is drawn;
  an error in either is reported (core/ui.py report_error). A redraw asked for while a handler
  runs is made just after it.
"""

from __future__ import annotations

import logging
import os
import time

import numpy as np
import vispy

vispy.use(app="pyside6")
from vispy import gloo  # noqa: E402
from vispy import scene as vscene  # noqa: E402
from vispy.scene.visuals import create_visual_node  # noqa: E402
from vispy.visuals import Visual  # noqa: E402
from vispy.visuals.shaders import Function  # noqa: E402
from vispy.visuals.transforms import MatrixTransform  # noqa: E402

from PySide6 import QtCore, QtWidgets  # noqa: E402

from ..core.ui import report_error  # noqa: E402
from .cameras import TurnCamera  # noqa: E402
from ..plot.scene3d import (MATLAB_FIGURE_COLOR, Camera, Hit, ImagePlane, Lines,  # noqa: E402
                            Mesh, Points, axis_signs, camera_from_turntable, dispatch_camera,
                            dispatch_click, dispatch_key, dispatch_move, draw_states,
                            same_vertices, scene_bounds, scene_data_bounds, turntable_angles)

__all__ = ["SceneDrawer", "SceneView", "SurfaceMesh", "SurfaceMeshVisual", "SharedVertices",
           "MeshArrays", "scene_key_name", "gl_state_of", "visual_gl_states", "SCENE_MESH",
           "MOVE_INTERVAL", "CLICK_SLOP", "POINT_PICK", "POLYGON_OFFSET", "FRONT_IS_MIN"]

log = logging.getLogger("mrpytools.gui")

MOVE_INTERVAL = 1 / 30          # seconds between two on_move calls
CLICK_SLOP = 3                  # pixels the pointer may go from the press, before the release, in
#                                 a click
POINT_PICK = 6                  # pixels: how near a pickable point must be
POLYGON_OFFSET = (1.0, 1.0)     # glPolygonOffset(factor, units) of a mesh with polygon_offset
FRONT_IS_MIN = True             # the nearer of two points has the smaller canvas depth (vispy's
#                                 TurntableCamera, orthographic)


def _scene_mesh_setting(value) -> str:
    """'vispy' for MRPY_SCENE_MESH=vispy (any case, spaces around), else 'surface'."""
    return "vispy" if str(value or "").strip().lower() == "vispy" else "surface"


#: How a scene3d Mesh is drawn: ``'surface'`` -- a :class:`SurfaceMesh` (vispy's MeshVisual for a
#: mesh with ``lighting``) -- or ``'vispy'``: vispy's MeshVisual for every mesh, the safety valve
#: of the module docstring. ``MRPY_SCENE_MESH=vispy`` in the environment, read once when the
#: module is imported; the drawer reads this attribute whenever it makes a mesh's visual (tests
#: set it).
SCENE_MESH = _scene_mesh_setting(os.environ.get("MRPY_SCENE_MESH"))
_ANNOUNCED = []                 # (the vispy setting is logged once, when it is first used)

_KEYS = {QtCore.Qt.Key.Key_Left: "left", QtCore.Qt.Key.Key_Right: "right",
         QtCore.Qt.Key.Key_Up: "up", QtCore.Qt.Key.Key_Down: "down",
         QtCore.Qt.Key.Key_Escape: "escape", QtCore.Qt.Key.Key_Return: "enter",
         QtCore.Qt.Key.Key_Enter: "enter", QtCore.Qt.Key.Key_Backspace: "backspace",
         QtCore.Qt.Key.Key_Delete: "delete", QtCore.Qt.Key.Key_Tab: "tab",
         QtCore.Qt.Key.Key_Space: "space", QtCore.Qt.Key.Key_Home: "home",
         QtCore.Qt.Key.Key_End: "end", QtCore.Qt.Key.Key_PageUp: "pageup",
         QtCore.Qt.Key.Key_PageDown: "pagedown"}

# five points in general position: a projective map of 3-D space is fixed by where it takes
# them, so they tell whether a visual's transform to the canvas changed (picking's cache)
_REF_POINTS = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
                        [1.0, 1.0, 1.0]])


def scene_key_name(key, text=""):
    """A Qt key code (and its text) as plot/figure.py names keys, or None (a modifier alone)."""
    name = _KEYS.get(key)
    if name is not None:
        return name
    return text if text and text.isprintable() else None


def _modifiers(modifiers, button=None, double=False) -> frozenset:
    m = QtCore.Qt.KeyboardModifier
    out = set()
    for flag, name in ((m.ShiftModifier, "shift"), (m.ControlModifier, "control"),
                       (m.AltModifier, "alt"), (m.MetaModifier, "meta")):
        if modifiers & flag:
            out.add(name)
    if button is not None and button == QtCore.Qt.MouseButton.RightButton:
        out.add("right")
    if double:
        out.add("double")
    return frozenset(out)


def _rgba(colors, alpha, n):
    """n x 4 float32 colours from n x 3 / n x 4 ones and an alpha."""
    c = np.asarray(colors, dtype=np.float32)
    out = np.ones((n, 4), np.float32)
    out[:, :3] = np.clip(np.nan_to_num(c[:, :3]), 0, 1)
    out[:, 3] = np.clip(c[:, 3], 0, 1) * float(alpha) if c.shape[1] == 4 else float(alpha)
    return out


def gl_state_of(state) -> dict:
    """The vispy gl state (``set_gl_state('translucent', **kw)``) of a scene3d.DrawState: every
    setting given -- depth test, depth writes, polygon offset fill -- since OpenGL keeps each
    until it is set again."""
    kw = dict(depth_test=bool(state.depth_test), cull_face=False,
              depth_mask=bool(state.depth_write), polygon_offset_fill=bool(state.polygon_offset))
    if state.polygon_offset:
        kw["polygon_offset"] = POLYGON_OFFSET
    return kw


def visual_gl_states(visual) -> list:
    """The gl state dicts a vispy visual draws with (a compound visual's -- a Line's -- of each
    of its parts)."""
    parts = getattr(visual, "_subvisuals", None)
    if parts is None:
        parts = [visual]
    return [dict(p._vshare.gl_state) for p in parts]


class _Canvas(vscene.SceneCanvas):
    """vispy's SceneCanvas with depth writes turned on before each frame clears its buffers:
    glClear leaves the depth buffer alone while writes are off (glDepthMask is global OpenGL
    state), so after a translucent mesh -- drawn without writing depth -- every later frame would
    keep the old depth, and the opaque items, drawn again at the same depth, would fail the depth
    test and vanish. (``render``, the offscreen drawing, goes through the same method.)"""

    def _draw_scene(self, bgcolor=None):
        self.context.set_depth_mask(True)
        super()._draw_scene(bgcolor=bgcolor)


# ----------------------------------------------------------------------------------------------
# an indexed triangle mesh whose colours or faces can be replaced alone
# ----------------------------------------------------------------------------------------------
_MESH_VERT = """
varying vec4 v_color;

void main(void) {
    gl_Position = $transform($to_vec4($position));
    v_color = $color;
}
"""

_MESH_FRAG = """
varying vec4 v_color;

void main() {
    gl_FragColor = v_color;
}
"""

_VEC3_TO_VEC4 = Function("""
    vec4 vec3to4(vec3 xyz) {
        return vec4(xyz, 1.0);
    }
""")


class MeshArrays:
    """The arrays a :class:`SurfaceMesh` has uploaded, with vispy MeshData's getters (one object
    for the visual's life): ``get_vertices()`` n x 3 float32 (the window's coordinates: data
    mirrored and scaled by scene3d.axis_signs), ``get_faces()`` m x 3 uint32,
    ``get_vertex_colors()`` n x 4 float32 (None for a mesh of one colour), ``get_color()``
    (that colour, RGBA; None for per-vertex colours)."""

    def __init__(self):
        self.vertices = None
        self.faces = None
        self.colors = None
        self.color = None

    def get_vertices(self):
        return self.vertices

    def get_faces(self):
        return self.faces

    def get_vertex_colors(self):
        return self.colors

    def get_color(self):
        return self.color


class SharedVertices:
    """Vertex positions on the GPU, uploaded once for every :class:`SurfaceMesh` drawn with them
    -- the main window's surface and each of its ROI patches, all with the surface's vertex
    array: one 1.7 MB buffer for a 140k-vertex hemisphere instead of one per mesh. ``vertices``
    n x 3 float32 (the window's coordinates: data times scene3d.axis_signs), ``buffer`` their
    gloo VertexBuffer (made when a SurfaceMesh first asks for it; vispy's MeshVisual draws from
    ``vertices`` alone), ``bounds`` their finite extent per axis (None: no finite vertex),
    ``source`` the array they were made from (the drawer's identity check: an entry holds it, so
    its id cannot be reused). Never modified once made."""

    __slots__ = ("vertices", "bounds", "source", "_buffer")

    def __init__(self, vertices, source=None):
        v = np.ascontiguousarray(vertices, dtype=np.float32).reshape(-1, 3)
        self.vertices = v
        self.source = source
        finite = v[np.all(np.isfinite(v), axis=1)] if len(v) else v
        self.bounds = ([(float(finite[:, k].min()), float(finite[:, k].max()))
                        for k in range(3)] if len(finite) else None)
        self._buffer = None

    @property
    def buffer(self):
        """The VertexBuffer holding :attr:`vertices` (the same object for the positions' life)."""
        if self._buffer is None:
            self._buffer = gloo.VertexBuffer(self.vertices)
        return self._buffer


class SurfaceMeshVisual(Visual):
    """A triangle mesh drawn with an index buffer (glDrawElements): the vertex positions (n x 3),
    their colours (n x 4, interpolated across the faces: MATLAB's 'FaceVertexCData' with
    'FaceColor' 'interp') or one colour, and the faces (m x 3), unlit. Unlike vispy's MeshVisual
    -- which draws three vertices per face (glDrawArrays), so that a change of its data uploads the
    positions and colours of every face corner again, in a new buffer, and recompiles its shader
    -- each part is replaced alone, in the buffer it has (:meth:`set_colors`, :meth:`set_color`,
    :meth:`set_faces`); the shader is that of vispy's GL lines. ``vertices``: an n x 3 array, or
    a :class:`SharedVertices` whose buffer other meshes draw too (nothing uploaded for them).
    ``colors`` given: per-vertex colours, for the visual's life (else ``color``).
    :attr:`mesh_data` holds what was uploaded."""

    def __init__(self, vertices, faces, colors=None, color=(0.7, 0.7, 0.7, 1.0)):
        self._shared = None
        self._color_vbo = gloo.VertexBuffer()
        self._faces_ibo = gloo.IndexBuffer()
        self._bounds = None
        self._per_vertex = colors is not None
        self._data = MeshArrays()
        Visual.__init__(self, vcode=_MESH_VERT, fcode=_MESH_FRAG)
        self.set_gl_state("translucent", depth_test=True, cull_face=False)
        self._draw_mode = "triangles"
        self._index_buffer = self._faces_ibo
        self.shared_program.vert["to_vec4"] = _VEC3_TO_VEC4
        self.set_vertices(vertices)
        self.set_faces(faces)
        if self._per_vertex:
            self.set_colors(colors)
        else:
            self.set_color(color)
        self.freeze()

    @property
    def mesh_data(self) -> MeshArrays:
        """What was uploaded (:class:`MeshArrays`): the same object for the visual's life."""
        return self._data

    @property
    def shared_vertices(self) -> SharedVertices:
        """The :class:`SharedVertices` the mesh is drawn with."""
        return self._shared

    def set_vertices(self, vertices):
        """The vertex positions -- an n x 3 array (uploaded) or a :class:`SharedVertices` (its
        buffer, uploaded once for every mesh that draws it) --: a mesh's geometry, set when it is
        made."""
        shared = vertices if isinstance(vertices, SharedVertices) else SharedVertices(vertices)
        self._shared = shared
        self.shared_program.vert["position"] = shared.buffer
        self._data.vertices = shared.vertices
        self._bounds = shared.bounds
        self.update()

    def set_faces(self, faces):
        """The faces (m x 3 vertex numbers, 0-based) into the index buffer: nothing else is
        uploaded."""
        f = np.ascontiguousarray(faces, dtype=np.uint32).reshape(-1, 3)
        self._faces_ibo.set_data(f)
        self._data.faces = f
        self.update()

    def set_colors(self, colors):
        """New per-vertex colours (n x 4, 0-1) into the colour buffer: nothing else is uploaded
        and the shader stays as it is."""
        if not self._per_vertex:
            raise ValueError("SurfaceMesh: this mesh has one colour (set_color)")
        c = np.ascontiguousarray(colors, dtype=np.float32).reshape(-1, 4)
        if self._data.vertices is not None and len(c) != len(self._data.vertices):
            raise ValueError(f"SurfaceMesh: {len(c)} colours for {len(self._data.vertices)} "
                             "vertices")
        self._color_vbo.set_data(c)
        if self._data.colors is None:                  # (the attribute, once)
            self.shared_program.vert["color"] = self._color_vbo
        self._data.colors = c
        self.update()

    def set_color(self, color):
        """The colour (RGBA, 0-1) of a mesh of one colour (a uniform)."""
        if self._per_vertex:
            raise ValueError("SurfaceMesh: this mesh has per-vertex colours (set_colors)")
        c = tuple(float(x) for x in np.ravel(np.asarray(color, dtype=float))[:4])
        if len(c) == 3:
            c = c + (1.0,)
        self.shared_program.vert["color"] = c
        self._data.color = c
        self.update()

    def _prepare_transforms(self, view):
        view.view_program.vert["transform"] = view.transforms.get_transform()

    def _prepare_draw(self, view):
        d = self._data
        return d.vertices is not None and len(d.vertices) > 0 and d.faces is not None \
            and len(d.faces) > 0

    def _compute_bounds(self, axis, view):
        if self._bounds is None:
            return None
        return self._bounds[axis] if axis < len(self._bounds) else (0, 0)


#: the scene-graph node of :class:`SurfaceMeshVisual` (``SurfaceMesh(vertices, faces, colors=...,
#: parent=view.scene)``)
SurfaceMesh = create_visual_node(SurfaceMeshVisual)


# ----------------------------------------------------------------------------------------------
# the drawer
# ----------------------------------------------------------------------------------------------
class _Drawn:
    """One item on the canvas: the scene item, its visual, what picking needs (the uploaded
    points -- of a mesh only when it is pickable --, the faces, their screen positions for the
    camera as it was: ``screen`` = (token, xy, depth), and the faces' screen boxes: ``boxes`` =
    (token, faces, boxes)), the :class:`SharedVertices` a mesh is drawn with (``shared``), how
    dots are drawn (``style`` = (colours, size); ``placed``: where they are drawn now -- toward
    the viewer for Points.toward_viewer) and the draw state applied (scene3d.DrawState)."""
    __slots__ = ("item", "visual", "points", "faces", "state", "screen", "boxes", "shared",
                 "style", "placed")

    def __init__(self, item, visual, points=None, faces=None, shared=None):
        self.item, self.visual, self.points, self.faces = item, visual, points, faces
        self.shared = shared
        self.state = None
        self.screen = None
        self.boxes = None
        self.style = None
        self.placed = None


class _Direct:
    """What the drawer runs the handlers through when no SceneHandle is bound (the main window's
    views): the handlers of the scene it shows (plot/scene3d.py dispatch_*), the scene they
    return drawn -- what core/ui.py SceneHandle does for a scene window."""

    def __init__(self, drawer):
        self._drawer = drawer

    @property
    def scene(self):
        return self._drawer.scene

    def _show(self, new):
        if new is not None:
            self._drawer.show_scene(new)
        return new

    def click(self, hit, modifiers=()):
        return self._show(dispatch_click(self.scene, hit, modifiers))

    def move(self, hit):
        return self._show(dispatch_move(self.scene, hit))

    def key(self, key):
        return self._show(dispatch_key(self.scene, key))

    def camera_moved(self, azimuth, elevation, up=(0.0, 0.0, 1.0)):
        return self._show(dispatch_camera(self.scene, azimuth, elevation, up))


class SceneDrawer:
    """Draws plot/scene3d.py Scenes into the vispy ViewBox ``view`` of ``canvas`` (a
    :class:`_Canvas`) and maps the pointer and keys over it to the scene's handlers (module
    docstring).

    ``handle``: the core/ui.py SceneHandle whose scene is shown (a scene window's): the drawer
    calls its ``click`` / ``move`` / ``key`` / ``camera_moved``, which run the handlers and show
    what they return; None (the main window's views): the drawer runs the handlers of the scene it
    shows and draws the scene they return. ``error_title``: a function giving the title of the
    error dialog of a failing handler. ``set_bgcolor``: the scene's ``bgcolor`` becomes the
    canvas's (False when the canvas has other views: the multi-axis display). ``on_drawn(scene,
    raise_window)`` is called after each drawing. ``parent``: the QObject that owns the drawer's
    timers (its host widget). The host forwards the Qt events of its canvas widget over the view
    to :meth:`handle_event`."""

    def __init__(self, canvas, view, *, error_title=None, set_bgcolor=True, on_drawn=None,
                 parent=None):
        self.canvas = canvas
        self.view = view
        self.cam = TurnCamera(fov=0, azimuth=0.0, elevation=0.0)    # (no key resets it: gui/cameras.py)
        self.view.camera = self.cam
        self.handle = None
        self.spec = None                     # the scene drawn
        self.on_drawn = on_drawn
        self._error_title = error_title
        self._set_bgcolor = bool(set_bgcolor)
        self._direct = _Direct(self)
        self._drawn = []                     # a _Drawn per item of self.spec
        self._camera = None                  # the scene Camera last applied
        self._bounds = None                  # the extent the camera was fitted to
        self._data_bounds = None             # the same in data coordinates (scene_data_bounds)
        self._signs = None
        self._dispatching = 0
        self._pending = None                 # (scene, raise_window) drawn after the handler
        self._closed = False
        self._draw_timer = QtCore.QTimer(parent)
        self._draw_timer.setSingleShot(True)
        self._draw_timer.setInterval(0)
        self._draw_timer.timeout.connect(self._draw_pending)
        self._move_timer = QtCore.QTimer(parent)
        self._move_timer.setSingleShot(True)
        self._move_timer.timeout.connect(self._deliver_move)
        self._pending_move = None
        self._last_move = float("-inf")
        self._press = None                   # (pos, button, modifiers) of the button pressed
        self._dragged = False                # the pointer went beyond CLICK_SLOP since the press
        self._shared = {}                    # (id(vertices), signs) -> SharedVertices drawn
        self.view.events.resize.connect(self._view_resized)

    # -- drawing ----------------------------------------------------------------------------
    @property
    def scene(self):
        """The newest scene: the one waiting to be drawn after a handler, else the one shown."""
        return self._pending[0] if self._pending is not None else self.spec

    @property
    def pressing(self) -> bool:
        """True from a press over the view until its release (a click or a drag)."""
        return self._press is not None

    def show_scene(self, spec, raise_window=False) -> bool:
        """Draw ``spec`` (only what changed: module docstring). Asked for while a handler runs,
        the drawing is made just after it (False returned); ``raise_window`` is passed on to
        ``on_drawn`` (a scene window comes to the front for a new scene)."""
        if self._dispatching:
            raise_window = bool(raise_window or (self._pending is not None and self._pending[1]))
            self._pending = (spec, raise_window)
            self._draw_timer.start()
            return False
        if self._pending is not None:
            raise_window = bool(raise_window or self._pending[1])
            self._pending = None
            self._draw_timer.stop()
        self._draw_now(spec, raise_window)
        return True

    def close(self):
        """The host goes: no drawing or handler call any more."""
        self._closed = True
        self._pending = self._pending_move = self._press = None
        self._dragged = False
        self.handle = None
        self._shared = {}
        for timer in (self._draw_timer, self._move_timer):
            try:
                timer.stop()
            except RuntimeError:             # (its owner is already gone)
                pass

    def _title(self) -> str:
        t = self._error_title
        try:
            return str(t() if callable(t) else (t or "mrLoadRet"))
        except Exception:  # noqa: BLE001  (a closing window)
            return "mrLoadRet"

    def _draw_pending(self):
        pending, self._pending = self._pending, None
        if pending is None or self._closed:
            return
        try:
            self._draw_now(*pending)
        except Exception as e:  # noqa: BLE001
            report_error(e, title=self._title())

    def _draw_now(self, spec, raise_window=False):
        if self._set_bgcolor:
            self.canvas.bgcolor = tuple(float(c) for c in spec.bgcolor[:3])
        signs = tuple(float(s) for s in axis_signs(spec))
        old_signs = self._signs
        if signs != self._signs:
            for d in self._drawn:
                d.visual.parent = None
            old = []
        else:
            old = list(self._drawn)
        self._signs = signs
        s = np.asarray(signs, dtype=float)
        new, reused = [], set()
        for i, item in enumerate(spec.items):
            d = self._reuse(item, i, old, reused)
            if d is None:
                d = self._make(item, s)
            reused.add(id(d))
            new.append(d)
        for o in old:
            if id(o) not in reused:
                o.visual.parent = None
        self._drawn = new
        self.spec = spec
        # the shared vertex positions that no drawn mesh uses any more go (their buffers with
        # the last visual that drew them)
        used = {id(d.shared) for d in new if d.shared is not None}
        self._shared = {k: sv for k, sv in self._shared.items() if id(sv) in used}
        moved = self._apply_states(spec)
        self._attach_in_order(moved)
        self._apply_camera(spec, old_signs)
        self._place_points()
        if self.on_drawn is not None:
            self.on_drawn(spec, raise_window)
        self.canvas.update()

    def _reuse(self, item, index, old, reused):
        """The shown item that can show ``item``: the very object, else (a mesh) the shown mesh
        with the same vertex array -- the one with the same tag, else (items without a tag, or
        with the same) the one at the same place -- updated with what differs
        (:meth:`_update_mesh`); None: a new visual."""
        for o in old:
            if o.item is item and id(o) not in reused:
                return o
        if not isinstance(item, Mesh) or not len(item.vertices) or not len(item.faces):
            return None
        candidates = [o for o in old if item.tag and getattr(o.item, "tag", "") == item.tag]
        if index < len(old) and old[index] not in candidates and \
                getattr(old[index].item, "tag", "") == item.tag:
            candidates.append(old[index])
        for o in candidates:
            if id(o) not in reused and same_vertices(o.item, item) and self._update_mesh(o, item):
                return o
        return None

    def _update_mesh(self, d, item) -> bool:
        """Show mesh ``item`` -- the same vertex array as ``d.item`` -- with ``d``'s visual,
        uploading only what differs: the faces into the index buffer, the colours into the colour
        buffer (scene3d.same_vertices); vispy's MeshVisual (a lit mesh, or any with
        :data:`SCENE_MESH` 'vispy') is recoloured -- vispy uploads its face-indexed data again
        -- and cannot take new faces. False if it cannot (``d`` is then dropped and ``item``
        drawn anew)."""
        old, vis = d.item, d.visual
        new_alpha = float(item.alpha) != float(old.alpha)
        new_color = tuple(item.color[:3]) != tuple(old.color[:3]) or new_alpha
        try:
            if isinstance(vis, SurfaceMesh):
                if item.faces is not old.faces:
                    vis.set_faces(item.faces)
                if item.colors is not None:
                    if item.colors is not old.colors or new_alpha:
                        vis.set_colors(_rgba(item.colors, item.alpha, len(item.vertices)))
                elif new_color:
                    vis.set_color(tuple(item.color[:3]) + (float(item.alpha),))
            elif isinstance(vis, vscene.visuals.Mesh):
                if item.faces is not old.faces:
                    return False                     # (it would re-index everything anyway)
                if item.colors is not None:
                    if item.colors is not old.colors or new_alpha:
                        vis.mesh_data.set_vertex_colors(_rgba(item.colors, item.alpha,
                                                              len(item.vertices)))
                        vis.mesh_data_changed()
                elif new_color:
                    vis.color = tuple(item.color[:3]) + (float(item.alpha),)
            else:
                return False
        except Exception:  # noqa: BLE001  (another vispy: upload it again)
            return False
        d.item = item
        d.faces = item.faces
        d.points = d.shared.vertices if (item.pickable and d.shared is not None) else None
        return True

    def _apply_states(self, spec) -> set:
        """Each visual's OpenGL state and draw order from scene3d.draw_states; the ids of the
        visuals whose order changed (:meth:`_attach_in_order` makes vispy sort them again)."""
        moved = set()
        for d, state in zip(self._drawn, draw_states(spec)):
            d.visual.set_gl_state("translucent", **gl_state_of(state))
            d.state = state
            if d.visual.order != state.order:
                d.visual.order = state.order
                moved.add(id(d.visual))
        return moved

    def _attach_in_order(self, moved=()):
        """Have vispy draw the visuals in their draw order and, among those of equal order, in the
        scene's order (on-top dots after on-top lines, as the scene lists them). vispy sorts a
        view's children by ``order`` -- stably: those of equal order in the order they were
        added -- and keeps that sequence until the scene graph changes (SceneCanvas._draw_order;
        a new ``order`` alone does not clear it). Adding a visual to the scene graph again would
        re-link its program (its clipping filter is detached and attached again), so only the
        visuals out of the scene's order among those of their own order (an item inserted before
        a kept one of the same order) are added again, from the first one out of place in that
        group on; when orders changed (``moved``) and nothing was added again, the cached
        sequence is dropped instead (:meth:`_resort`)."""
        parent = self.view.scene
        want = [d.visual for d in self._drawn]
        ids = {id(v) for v in want}
        have = [c for c in parent.children if id(c) in ids]
        wanted, held = {}, {}
        for vis in want:
            wanted.setdefault(vis.order, []).append(vis)
        for vis in have:
            held.setdefault(vis.order, []).append(vis)
        again = []
        for order, seq in wanted.items():
            got = held.get(order, [])
            k = 0
            while k < len(seq) and k < len(got) and got[k] is seq[k]:
                k += 1
            if k < len(seq):
                again += seq[k:]
        for vis in again:
            vis.parent = None
        for vis in again:
            vis.parent = parent
        if moved and not again:
            self._resort()

    def _resort(self):
        """Make the canvas sort its visuals again at the next frame: vispy keeps its drawing
        sequence until the scene graph changes, and an empty node added to the view and taken
        away again is such a change -- which, unlike re-adding a visual, re-links no program."""
        vscene.Node(parent=self.view.scene).parent = None

    def _vertices_of(self, item, signs) -> SharedVertices:
        """The :class:`SharedVertices` of ``item.vertices`` times ``signs`` (scene3d.axis_signs):
        made once per vertex array and drawn by every mesh with that array (a surface and its ROI
        patches), kept while a drawn mesh uses it."""
        key = (id(item.vertices), tuple(float(s) for s in np.ravel(signs)))
        sv = self._shared.get(key)
        if sv is None or sv.source is not item.vertices:
            sv = SharedVertices(np.asarray(item.vertices, dtype=float) * signs,
                                source=item.vertices)
            self._shared[key] = sv
        return sv

    @staticmethod
    def _vispy_mesh(item, shared, parent):
        """vispy's MeshVisual for ``item`` (positions from ``shared``), smoothly shaded only when
        the item has ``lighting``: what a lit mesh is drawn with, and every mesh when
        :data:`SCENE_MESH` is 'vispy'."""
        if SCENE_MESH == "vispy" and not _ANNOUNCED:
            _ANNOUNCED.append(True)
            log.info("MRPY_SCENE_MESH=vispy: scene meshes are drawn with vispy's MeshVisual")
        kw = {}
        if item.colors is not None:
            kw["vertex_colors"] = _rgba(item.colors, item.alpha, len(shared.vertices))
        else:
            kw["color"] = tuple(item.color[:3]) + (float(item.alpha),)
        return vscene.visuals.Mesh(vertices=shared.vertices,
                                   faces=np.asarray(item.faces, np.uint32),
                                   shading="smooth" if item.lighting else None, parent=parent,
                                   **kw)

    def _make(self, item, signs) -> _Drawn:
        """A visual for ``item`` (its gl state and order: :meth:`_apply_states`)."""
        parent = self.view.scene
        if isinstance(item, Mesh) and (not len(item.vertices) or not len(item.faces)):
            return _Drawn(item, vscene.visuals.Markers(parent=parent),
                          np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int64))
        if isinstance(item, Mesh):
            shared = self._vertices_of(item, signs)
            faces = item.faces                       # (0-based int64: scene3d.Mesh)
            if item.lighting or SCENE_MESH == "vispy":
                vis = self._vispy_mesh(item, shared, parent)
            elif item.colors is not None:
                vis = SurfaceMesh(shared, faces,
                                  colors=_rgba(item.colors, item.alpha, len(shared.vertices)),
                                  parent=parent)
            else:
                vis = SurfaceMesh(shared, faces, color=tuple(item.color[:3]) + (float(item.alpha),),
                                  parent=parent)
            return _Drawn(item, vis, shared.vertices if item.pickable else None, faces, shared)
        if isinstance(item, Lines):
            pts = (item.points * signs).astype(np.float32)
            if len(pts) < 2:                         # (nothing to draw)
                return _Drawn(item, vscene.visuals.Markers(parent=parent), pts)
            vis = vscene.visuals.Line(pos=pts, connect=item.connect, width=float(item.width),
                                      color=tuple(item.color[:3]) + (1.0,), parent=parent)
            return _Drawn(item, vis, pts)
        if isinstance(item, Points):
            pts = (item.points * signs).astype(np.float32)
            d = _Drawn(item, vscene.visuals.Markers(parent=parent), pts)
            if len(pts):
                colors = (_rgba(item.colors, 1.0, len(pts)) if item.colors is not None
                          else tuple(item.color[:3]) + (1.0,))
                d.style = (colors, float(item.size))
                self._set_dots(d, pts)
            return d
        if isinstance(item, ImagePlane):
            img = np.asarray(item.image)
            if img.dtype == np.uint8:
                img = img.astype(np.float32) / 255.0
            img = np.ascontiguousarray(np.clip(np.nan_to_num(img.astype(np.float32)), 0, 1))
            vis = vscene.visuals.Image(img, interpolation="nearest", clim=(0, 1), parent=parent)
            # vispy's pixel (r, c) spans [c, c+1] x [r, r+1]; MATLAB's axes put its centre at
            # (c+1, r+1): shift by half a pixel, place, mirror
            shift = np.eye(4)
            shift[:2, 3] = 0.5
            m = np.diag(list(signs) + [1.0]) @ item.transform @ shift
            vis.transform = MatrixTransform(m.T)      # (vispy maps row vectors)
            return _Drawn(item, vis)
        raise TypeError(f"cannot draw {type(item).__name__}")

    @staticmethod
    def _set_dots(d, pos):
        colors, size = d.style
        d.visual.set_data(pos, face_color=colors, edge_color=colors, size=size, edge_width=0)
        d.placed = pos

    def _place_points(self):
        """Dots drawn toward the viewer (Points.toward_viewer) placed for the camera as it is now
        (plot/mainimage.py toward_viewer: along each dot's line of sight); at the points if the
        transform cannot be inverted."""
        from ..plot.mainimage import toward_viewer
        for d in self._drawn:
            it = d.item
            if not isinstance(it, Points) or it.on_top or it.toward_viewer <= 0 \
                    or d.style is None or not len(d.points):
                continue
            try:
                tr = d.visual.get_transform("visual", "canvas")
                pos = np.asarray(toward_viewer(d.points, tr.map, tr.imap, it.toward_viewer,
                                               front_is_min=FRONT_IS_MIN), np.float32)
            except Exception:  # noqa: BLE001  (a degenerate camera: at the points)
                pos = d.points
            self._set_dots(d, pos)

    def _apply_camera(self, spec, old_signs=None):
        cam = spec.camera
        bounds = scene_bounds(spec)
        data = scene_data_bounds(spec)
        moved = cam != self._camera
        if moved:
            az, el, up = turntable_angles(cam)
            self.cam.up = up
            self.cam.azimuth = az
            self.cam.elevation = el
            self.cam.interactive = bool(cam.interactive)
            self._camera = cam
        changed = bounds is not None and (self._bounds is None or not (
            np.allclose(bounds[0], self._bounds[0]) and np.allclose(bounds[1], self._bounds[1])))
        flipped = (not cam.is_top_view and old_signs is not None
                   and tuple(old_signs) != tuple(self._signs)
                   and np.allclose(np.abs(old_signs), np.abs(self._signs))   # (not the aspect)
                   and data is not None and self._data_bounds is not None
                   and np.allclose(data[0], self._data_bounds[0])
                   and np.allclose(data[1], self._data_bounds[1]))
        self._data_bounds = data
        if flipped:
            # only an axis direction changed (MATLAB's XDir): the centre follows the data, the
            # zoom stays (MATLAB's camera view angle does not change)
            centre = np.asarray(self.cam.center, dtype=float)[:3]
            ratio = np.asarray(self._signs, dtype=float) / np.asarray(old_signs, dtype=float)
            self.cam.center = tuple(float(x) for x in centre * ratio)
            self._bounds = bounds
            return
        if changed or (moved and cam.is_top_view):
            self._bounds = bounds
            self._fit()

    def _fit(self):
        """Fit the camera to the scene: a 2-D view exactly, a 3-D one so that it fits whichever
        way it turns (vispy's set_range)."""
        if self._closed or self._bounds is None or self._camera is None:
            return
        lo, hi = (np.asarray(b, dtype=float) for b in self._bounds)
        if self._camera.is_top_view:
            w, h = (float(x) for x in self.view.size)
            if w <= 0 or h <= 0:
                return
            ext_x, ext_y = max(hi[0] - lo[0], 1e-9), max(hi[1] - lo[1], 1e-9)
            aspect = w / h
            sf = max(ext_y, ext_x / aspect) if aspect >= 1 else max(ext_x, ext_y * aspect)
            self.cam.center = tuple((lo + hi) / 2)
            self.cam.scale_factor = sf * 1.02
            return
        self.cam.set_range(x=(lo[0], hi[0]), y=(lo[1], hi[1]), z=(lo[2], hi[2]))

    def _view_resized(self, event=None):
        """The view changed size: a 2-D view is fitted again (after the resize settles)."""
        if not self._closed and self._camera is not None and self._camera.is_top_view:
            QtCore.QTimer.singleShot(0, self._fit)

    # -- picking ----------------------------------------------------------------------------
    def _screen(self, d):
        """The canvas positions (x, y) and depths of ``d``'s points, kept while the visual's
        transform to the canvas stays (the camera and the view's size)."""
        tr = d.visual.get_transform("visual", "canvas")
        try:
            token = np.asarray(tr.map(_REF_POINTS), dtype=float).tobytes()
        except Exception:  # noqa: BLE001
            token = None
        if token is not None and d.screen is not None and d.screen[0] == token:
            return d.screen[1], d.screen[2]
        p = np.asarray(tr.map(d.points), dtype=float)
        w = p[:, 3:4] if p.shape[1] >= 4 else np.ones((len(p), 1))
        w = np.where(w == 0, 1.0, w)
        xy, depth = p[:, :2] / w, p[:, 2] / w[:, 0]
        d.screen = (token, xy, depth) if token is not None else None
        return xy, depth

    @staticmethod
    def _boxes(d, xy):
        """The screen box of each of ``d``'s faces (gui/surfpick.py face_boxes) for the screen
        positions ``xy`` :meth:`_screen` just gave: kept with them while the faces stay the same
        array (a hover then tests the pointer against the boxes, not every face's corners)."""
        from .surfpick import face_boxes
        token = d.screen[0] if d.screen is not None else None
        kept = d.boxes
        if token is not None and kept is not None and kept[0] == token and kept[1] is d.faces:
            return kept[2]
        boxes = face_boxes(xy, d.faces)
        d.boxes = (token, d.faces, boxes) if token is not None else None
        return boxes

    def hit_at(self, pos):
        """The :class:`Hit` under canvas position ``pos`` (logical pixels), or None: the
        front-most vertex of a pickable mesh, else the image plane, else the nearest pickable
        point."""
        from .surfpick import pick_vertex
        best = None
        for i, d in enumerate(self._drawn):
            if isinstance(d.item, Mesh) and d.item.pickable and d.faces is not None \
                    and len(d.faces) and d.points is not None and len(d.points):
                xy, depth = self._screen(d)
                k = pick_vertex(xy, d.faces, (float(pos[0]), float(pos[1])), depth,
                                front_is_min=FRONT_IS_MIN, boxes=self._boxes(d, xy))
                if k is not None:
                    z = float(depth[k])
                    if best is None or z < best[0]:
                        best = (z, Hit(i, vertex=int(k),
                                       position=tuple(float(x) for x in d.item.vertices[k])))
        if best is not None:
            return best[1]
        for i, d in enumerate(self._drawn):
            if isinstance(d.item, ImagePlane) and d.item.pickable:
                xy = self._plane_xy(d, pos)
                if xy is not None:
                    h = d.item.transform @ np.array([xy[0], xy[1], 0.0, 1.0])
                    return Hit(i, x=xy[0], y=xy[1], position=tuple(float(x) for x in h[:3]))
        for i, d in enumerate(self._drawn):
            if isinstance(d.item, Points) and d.item.pickable and d.points is not None \
                    and len(d.points):
                xy, _ = self._screen(d)
                dist = np.hypot(xy[:, 0] - pos[0], xy[:, 1] - pos[1])
                k = int(np.argmin(dist))
                if dist[k] <= POINT_PICK:
                    return Hit(i, vertex=k, position=tuple(float(x) for x in d.item.points[k]))
        return None

    def _plane_xy(self, d, pos):
        """Image axes coordinates (x = column, y = row) of the pointer on image plane ``d``: the
        pointer's ray (two depths mapped back to the image's own coordinates) met with its z = 0
        plane; None off the image."""
        tr = d.visual.get_transform("canvas", "visual")
        a = np.asarray(tr.map([float(pos[0]), float(pos[1]), -1.0, 1.0]), dtype=float)
        b = np.asarray(tr.map([float(pos[0]), float(pos[1]), 1.0, 1.0]), dtype=float)
        a, b = a[:3] / (a[3] or 1.0), b[:3] / (b[3] or 1.0)
        dz = b[2] - a[2]
        if abs(dz) < 1e-12:
            p = a
        else:
            p = a + (b - a) * (-a[2] / dz)
        x, y = float(p[0]) + 0.5, float(p[1]) + 0.5
        rows, cols = d.item.shape
        if 0.5 <= x <= cols + 0.5 and 0.5 <= y <= rows + 0.5:
            return x, y
        return None

    # -- events -----------------------------------------------------------------------------
    def _dispatcher(self):
        return self.handle if self.handle is not None else self._direct

    def _handler(self, name):
        if self._closed:
            return None
        spec = getattr(self._dispatcher(), "scene", None)
        return getattr(spec, name, None) if spec is not None else None

    def _dispatch(self, fn, quiet=False, context=None):
        self._dispatching += 1
        try:
            fn()
        except Exception as e:  # noqa: BLE001  (the scene's handler failed)
            if quiet:
                report_error(e, context, quiet=True)
            else:
                report_error(e, title=self._title())
        finally:
            self._dispatching -= 1

    def handle_event(self, event) -> bool:
        """A Qt event on the canvas widget, over the drawer's view (the host's event filter
        passes it on): presses and releases make clicks (and the end of a turn of the camera),
        moves without a button the hover, a leave ``on_move(None)``, keys ``on_key``. A press and
        its release are a click only if the pointer stayed within CLICK_SLOP pixels of the press
        all along (moves with the button held are followed: a drag that comes back near its
        start is not a click). True: the event is used up (a key the scene took, the wheel over a
        view that does not zoom); otherwise vispy gets it too (its camera turns and zooms)."""
        t = event.type()
        E = QtCore.QEvent.Type
        if t == E.MouseButtonPress:
            p = event.position()
            self._press = ((p.x(), p.y()), event.button(), event.modifiers())
            self._dragged = False
        elif t == E.MouseButtonRelease:
            if self._press is None:
                return False
            (x0, y0), button, mods = self._press
            p = event.position()
            dragged = self._dragged or not self._near((p.x(), p.y()), (x0, y0))
            self._press, self._dragged = None, False
            if not dragged:
                self._clicked((p.x(), p.y()), button, mods)
            elif self._camera is not None and self._camera.interactive:
                self._camera_released()
        elif t == E.MouseButtonDblClick:
            p = event.position()
            self._clicked((p.x(), p.y()), event.button(), event.modifiers(), double=True)
        elif t == E.MouseMove:
            p = event.position()
            if self._press is not None and event.buttons():
                if not self._dragged and not self._near((p.x(), p.y()), self._press[0]):
                    self._dragged = True             # (a drag: no click at the release)
            elif self._handler("on_move") is not None and not event.buttons():
                self._pending_move = (p.x(), p.y())
                if not self._move_timer.isActive():
                    wait = MOVE_INTERVAL - (time.monotonic() - self._last_move)
                    self._move_timer.start(int(round(1000 * wait)) if wait > 0 else 0)
        elif t == E.Leave:
            self.leave()
        elif t == E.KeyPress:
            return self.key_event(event)
        elif t == E.Wheel and self._camera is not None and not self._camera.interactive:
            return True                      # (a fixed view does not zoom)
        return False

    @staticmethod
    def _near(pos, press) -> bool:
        """Is ``pos`` within CLICK_SLOP pixels of ``press`` on both axes?"""
        return abs(pos[0] - press[0]) <= CLICK_SLOP and abs(pos[1] - press[1]) <= CLICK_SLOP

    def leave(self):
        """The pointer left the view: ``on_move(None)``."""
        self._pending_move = None
        if self._handler("on_move") is None:
            return
        h = self._dispatcher()
        self._dispatch(lambda: h.move(None), quiet=True, context=f"({self._title()} on_move)")

    def _clicked(self, pos, button, mods, double=False):
        """A click at canvas position ``pos``: the scene's on_click with what is under it --
        picked inside the dispatch, so that a picking error is reported as a handler's is."""
        if self._handler("on_click") is None:
            return
        h = self._dispatcher()
        names = _modifiers(mods, button, double)
        self._dispatch(lambda: h.click(self.hit_at(pos), names))

    def _deliver_move(self):
        pos, self._pending_move = self._pending_move, None
        if pos is None or self._handler("on_move") is None:
            return
        self._last_move = time.monotonic()
        h = self._dispatcher()
        self._dispatch(lambda: h.move(self.hit_at(pos)), quiet=True,
                       context=f"({self._title()} on_move)")

    def _camera_released(self):
        """The user turned the camera: dots toward the viewer follow, and the scene is told, in
        MATLAB's view and camup. The turned view becomes the camera last applied, so that a scene
        asking for the view it had before the turn (a typed angle, a reset) moves it back, while
        one returning the turned camera (renderIn3D's relighting) leaves it where the mouse put
        it. (A scene without on_camera is not told, and its next redraws leave the turn alone.)"""
        try:
            self._place_points()
        except Exception as e:  # noqa: BLE001  (in the Qt event filter: reported, not raised)
            report_error(e, title=self._title())
        az, el, up = camera_from_turntable(self.cam.azimuth, self.cam.elevation, self.cam.up)
        if self._handler("on_camera") is None:
            return
        h = self._dispatcher()
        self._camera = Camera(az, el, up, interactive=True)
        self._dispatch(lambda: h.camera_moved(az, el, up))

    def key_event(self, ev) -> bool:
        """A key press: to the scene's ``on_key`` (True: taken). A key held down is dropped while
        the redraw its last press asked for is pending."""
        if self._handler("on_key") is None:
            return False
        name = scene_key_name(ev.key(), ev.text())
        if name is None:
            return False
        if ev.isAutoRepeat() and self._pending is not None:
            return True
        h = self._dispatcher()
        self._dispatch(lambda: h.key(name))
        return True


class SceneView(QtWidgets.QWidget):
    """A widget drawing plot/scene3d.py Scenes: a canvas (:class:`_Canvas`) with one ViewBox and
    its :class:`SceneDrawer` (``drawer``); the canvas's mouse and key events go to the drawer.
    ``take_focus``: a click gives the canvas the keyboard (a scene window's keys);
    ``error_title``: SceneDrawer's."""

    def __init__(self, parent=None, *, bgcolor=MATLAB_FIGURE_COLOR, error_title=None,
                 take_focus=False):
        super().__init__(parent)
        self.canvas = _Canvas(keys=None, show=False, bgcolor=bgcolor)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas.native, 1)
        self.view = self.canvas.central_widget.add_view()
        self.drawer = SceneDrawer(self.canvas, self.view, error_title=error_title, parent=self)
        self.canvas.native.setMouseTracking(True)
        if take_focus:
            self.canvas.native.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.canvas.native.installEventFilter(self)

    @property
    def scene(self):
        """The scene shown (or waiting to be drawn after a handler)."""
        return self.drawer.scene

    def show_scene(self, scene, raise_window=False) -> bool:
        """Draw ``scene`` (SceneDrawer.show_scene)."""
        return self.drawer.show_scene(scene, raise_window)

    def eventFilter(self, obj, event):  # noqa: N802
        if obj is self.canvas.native:
            return bool(self.drawer.handle_event(event))
        return False
