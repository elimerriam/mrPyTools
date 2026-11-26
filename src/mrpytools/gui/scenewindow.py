"""The window a 3-D scene is drawn in (plot/scene3d.py): one vispy canvas for every Scene --
mrSurfViewer's and mrFlatViewer's surfaces, patches and anatomy slices, renderIn3D's ROIs,
overlay cubes and base slices or surfaces.

Only drawing and event plumbing live here; every number (coordinates, colours, which view)
comes from the Scene, built and tested without Qt. A window shows the scene of one
:class:`~mrpytools.core.ui.SceneHandle` (``handle``):

* items: a :class:`~mrpytools.plot.scene3d.Mesh` is a vispy Mesh (per-vertex colours, unlit
  unless ``lighting``), :class:`Lines` a Line, :class:`Points` Markers, an :class:`ImagePlane` an
  Image placed by its transform (nearest-neighbour pixels). How each is drawn -- its draw order,
  depth test, depth writes, polygon offset -- comes from scene3d.draw_states (translucent meshes
  after the opaque items, back to front, writing no depth; a mesh with ``polygon_offset`` behind
  the lines on its faces) and is set on every visual at every redraw: OpenGL keeps such state
  until it is set again, and the canvas turns depth writes back on before it clears the depth
  buffer (glClear does not clear depth while writes are off). Reversed axes and the data aspect
  are applied to the coordinates uploaded (as gui/imageview.py mirrors x for a surface). A new
  scene redraws only what changed: items that are the very objects shown are kept, a mesh with
  the same vertex and face arrays keeps its visual and gets new colours (scene3d.same_geometry;
  imageview does the same for surfaces) -- no new vispy object and no new picking arrays, but
  vispy's MeshVisual uploads the face-indexed vertices and colours again on any change of its
  data (visuals/mesh.py _update_data: about 24 MB for a 281k-face hemisphere).
* the camera: a vispy TurntableCamera, orthographic, set from MATLAB's view(az, el) and camup
  (scene3d.turntable_angles; vispy's angles are MATLAB's) only when the scene's Camera changes,
  so that a turn of an interactive camera by the user stays. When the scene's extent (its
  ``limits`` if it has them) changes the camera is fitted to it -- but when only an axis
  direction changed (XDir: the data extent is the same) the camera's centre follows the mirror
  and its zoom stays, as in MATLAB; a 2-D view (Camera.is_top_view) is fitted exactly, also on
  resize.
  Turning an interactive camera with the mouse is reported to ``handle.camera_moved`` when the
  button is released, in MATLAB's terms (scene3d.camera_from_turntable).
* events: a click (press and release without moving) on a pickable item goes to
  ``handle.click`` with a :class:`~mrpytools.plot.scene3d.Hit` -- the vertex of a mesh under the
  pointer (gui/surfpick.py, the front-most face, as the main window picks surface vertices), the
  image coordinates on an image plane (the pointer's ray met with the plane), the nearest of a
  pickable set of points -- mouse moves to ``handle.move`` (at most ~30 a second; Qt hover
  events, which macOS delivers where vispy's do not), keys to ``handle.key``. A redraw asked for
  while a handler runs is made just after it.

The title is a label above the view (MATLAB's ``title``), the status line one below it.
"""

from __future__ import annotations

import time

import numpy as np
import vispy

vispy.use(app="pyside6")
from vispy import scene as vscene  # noqa: E402
from vispy.visuals.transforms import MatrixTransform  # noqa: E402

from PySide6 import QtCore, QtWidgets  # noqa: E402

from ..core.ui import report_error  # noqa: E402
from ..plot.scene3d import (Camera, Hit, ImagePlane, Lines, Mesh, Points,  # noqa: E402
                            axis_signs, camera_from_turntable, draw_states, same_geometry,
                            scene_bounds, scene_data_bounds, turntable_angles)

__all__ = ["SceneWindow", "scene_key_name", "gl_state_of", "visual_gl_states", "MOVE_INTERVAL",
           "CLICK_SLOP", "POLYGON_OFFSET"]

MOVE_INTERVAL = 1 / 30          # seconds between two on_move calls
CLICK_SLOP = 3                  # pixels the mouse may move between press and release of a click
POINT_PICK = 6                  # pixels: how near a pickable point must be
POLYGON_OFFSET = (1.0, 1.0)     # glPolygonOffset(factor, units) of a mesh with polygon_offset

_KEYS = {QtCore.Qt.Key.Key_Left: "left", QtCore.Qt.Key.Key_Right: "right",
         QtCore.Qt.Key.Key_Up: "up", QtCore.Qt.Key.Key_Down: "down",
         QtCore.Qt.Key.Key_Escape: "escape", QtCore.Qt.Key.Key_Return: "enter",
         QtCore.Qt.Key.Key_Enter: "enter", QtCore.Qt.Key.Key_Backspace: "backspace",
         QtCore.Qt.Key.Key_Delete: "delete", QtCore.Qt.Key.Key_Tab: "tab",
         QtCore.Qt.Key.Key_Space: "space", QtCore.Qt.Key.Key_Home: "home",
         QtCore.Qt.Key.Key_End: "end", QtCore.Qt.Key.Key_PageUp: "pageup",
         QtCore.Qt.Key.Key_PageDown: "pagedown"}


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
    test and vanish."""

    def _draw_scene(self, bgcolor=None):
        self.context.set_depth_mask(True)
        super()._draw_scene(bgcolor=bgcolor)


class _Drawn:
    """One item on the canvas: the scene item, its visual, what picking needs and the draw state
    applied (scene3d.DrawState)."""
    __slots__ = ("item", "visual", "points", "faces", "state")

    def __init__(self, item, visual, points=None, faces=None):
        self.item, self.visual, self.points, self.faces = item, visual, points, faces
        self.state = None


class SceneWindow(QtWidgets.QMainWindow):
    """A top-level window drawing a :class:`~mrpytools.plot.scene3d.Scene`; ``handle`` is the
    :class:`~mrpytools.core.ui.SceneHandle` whose scene it shows."""

    closed = QtCore.Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowTitle("Scene")
        self.resize(700, 650)
        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        lay.setContentsMargins(4, 4, 4, 4)
        self.title_label = QtWidgets.QLabel("")
        self.title_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
        self.title_label.setVisible(False)
        lay.addWidget(self.title_label)
        self.canvas = _Canvas(keys=None, show=False)
        lay.addWidget(self.canvas.native, 1)
        self.status_label = QtWidgets.QLabel("")
        lay.addWidget(self.status_label)
        self.setCentralWidget(central)
        self.view = self.canvas.central_widget.add_view()
        self.cam = vscene.TurntableCamera(fov=0, azimuth=0.0, elevation=0.0)
        self.view.camera = self.cam
        self.handle = None
        self.spec = None                     # the scene drawn
        self._drawn = []                     # a _Drawn per item of self.spec
        self._camera = None                  # the scene Camera last applied
        self._bounds = None                  # the extent the camera was fitted to
        self._data_bounds = None             # the same in data coordinates (scene_data_bounds)
        self._signs = None
        self._dispatching = 0
        self._pending = None                 # (scene, raise_window)
        self._draw_timer = QtCore.QTimer(self)
        self._draw_timer.setSingleShot(True)
        self._draw_timer.setInterval(0)
        self._draw_timer.timeout.connect(self._draw_pending)
        self._move_timer = QtCore.QTimer(self)
        self._move_timer.setSingleShot(True)
        self._move_timer.timeout.connect(self._deliver_move)
        self._pending_move = None
        self._last_move = float("-inf")
        self._press = None                   # (pos, button, modifiers) of the button pressed
        self.canvas.native.setMouseTracking(True)
        self.canvas.native.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.canvas.native.installEventFilter(self)

    # -- drawing ----------------------------------------------------------------------------
    def show_scene(self, spec, raise_window=True):
        """Draw ``spec`` and show the window (``raise_window``: also bring it to the front, as
        for a new scene; updates leave the windows' order alone). Asked for while a handler
        runs, the redraw is made just after it."""
        if self._dispatching:
            raise_window = bool(raise_window or (self._pending is not None and self._pending[1]))
            self._pending = (spec, raise_window)
            self._draw_timer.start()
            return
        if self._pending is not None:
            raise_window = bool(raise_window or self._pending[1])
            self._pending = None
            self._draw_timer.stop()
        self._draw_now(spec, raise_window)

    def _draw_pending(self):
        pending, self._pending = self._pending, None
        if pending is None or self.handle is None:
            return
        try:
            self._draw_now(*pending)
        except Exception as e:  # noqa: BLE001
            report_error(e, title=self.windowTitle())

    def _draw_now(self, spec, raise_window):
        bg = tuple(float(c) for c in spec.bgcolor[:3])
        self.canvas.bgcolor = bg
        signs = tuple(axis_signs(spec))
        old_signs = self._signs
        old = list(self._drawn) if signs == self._signs else []
        if signs != self._signs:
            for d in self._drawn:
                d.visual.parent = None
            self._drawn = []
        self._signs = signs
        new = []
        reused = set()
        for i, item in enumerate(spec.items):
            d = next((o for o in old if o.item is item and id(o) not in reused), None)
            if d is None and i < len(old) and id(old[i]) not in reused and \
                    same_geometry(old[i].item, item) and item.colors is not None:
                d = old[i]
                self._recolour(d, item)
            elif d is None:
                d = self._make(item, np.asarray(signs, dtype=float))
            reused.add(id(d))
            new.append(d)
        for o in old:
            if id(o) not in reused:
                o.visual.parent = None
        self._drawn = new
        self.spec = spec
        self._apply_states(spec)
        self._apply_camera(spec, old_signs)
        self.setWindowTitle(spec.name)
        self.title_label.setText(spec.title)
        self.title_label.setVisible(bool(spec.title))
        self.status_label.setText(spec.status)
        if raise_window or not self.isVisible():
            self.show()
        if raise_window:
            self.raise_()
            self.activateWindow()
            self.canvas.native.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)
        self.canvas.update()

    def _apply_states(self, spec):
        """Each visual's OpenGL state and draw order from scene3d.draw_states. vispy caches the
        order it draws in until the scene graph changes (SceneCanvas._draw_order; a new
        ``order`` alone does not clear it): a visual whose order changed is taken off the scene
        and put back, which does."""
        moved = []
        for d, state in zip(self._drawn, draw_states(spec)):
            d.visual.set_gl_state("translucent", **gl_state_of(state))
            d.state = state
            if d.visual.order != state.order:
                d.visual.order = state.order
                moved.append(d.visual)
        for vis in moved:
            parent = vis.parent
            if parent is not None:
                vis.parent = None
                vis.parent = parent

    def _make(self, item, signs) -> _Drawn:
        """A visual for ``item`` (its gl state and order: :meth:`_apply_states`)."""
        parent = self.view.scene
        if isinstance(item, Mesh) and (not len(item.vertices) or not len(item.faces)):
            return _Drawn(item, vscene.visuals.Markers(parent=parent),
                          np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int64))
        if isinstance(item, Mesh):
            vt = (item.vertices * signs).astype(np.float32)
            fc = np.asarray(item.faces, np.uint32)
            kw = {}
            if item.colors is not None:
                kw["vertex_colors"] = _rgba(item.colors, item.alpha, len(vt))
            else:
                kw["color"] = tuple(item.color[:3]) + (float(item.alpha),)
            vis = vscene.visuals.Mesh(vertices=vt, faces=fc,
                                      shading="smooth" if item.lighting else None,
                                      parent=parent, **kw)
            return _Drawn(item, vis, vt, np.asarray(item.faces, np.int64))
        if isinstance(item, Lines):
            pts = (item.points * signs).astype(np.float32)
            if len(pts) < 2:                         # (nothing to draw)
                return _Drawn(item, vscene.visuals.Markers(parent=parent), pts)
            vis = vscene.visuals.Line(pos=pts, connect=item.connect, width=float(item.width),
                                      color=tuple(item.color[:3]) + (1.0,), parent=parent)
            return _Drawn(item, vis, pts)
        if isinstance(item, Points):
            pts = (item.points * signs).astype(np.float32)
            vis = vscene.visuals.Markers(parent=parent)
            if len(pts):
                colors = (_rgba(item.colors, 1.0, len(pts)) if item.colors is not None
                          else tuple(item.color[:3]) + (1.0,))
                vis.set_data(pts, face_color=colors, edge_color=colors, size=float(item.size),
                             edge_width=0)
            return _Drawn(item, vis, pts)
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

    def _recolour(self, d, item):
        """Only the colours of a mesh changed (same vertices and faces): the visual and its
        picking arrays are kept (vispy still uploads the mesh's face-indexed data again; its gl
        state follows in :meth:`_apply_states`)."""
        try:
            d.visual.mesh_data.set_vertex_colors(_rgba(item.colors, item.alpha,
                                                       len(item.vertices)))
            d.visual.mesh_data_changed()
            d.item = item
        except Exception:  # noqa: BLE001  (another vispy: upload it again)
            d.visual.parent = None
            fresh = self._make(item, np.asarray(self._signs, dtype=float))
            d.item, d.visual, d.points, d.faces = fresh.item, fresh.visual, fresh.points, \
                fresh.faces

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
        if self._bounds is None or self._camera is None:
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

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        if self._camera is not None and self._camera.is_top_view:
            QtCore.QTimer.singleShot(0, self._fit)

    # -- picking ----------------------------------------------------------------------------
    def hit_at(self, pos):
        """The :class:`Hit` under canvas position ``pos`` (logical pixels), or None: the
        front-most mesh vertex, else the image plane, else the nearest pickable point."""
        from .surfpick import pick_vertex
        best = None
        for i, d in enumerate(self._drawn):
            if isinstance(d.item, Mesh) and d.item.pickable and len(d.faces):
                tr = d.visual.get_transform("visual", "canvas")
                p = np.asarray(tr.map(d.points), dtype=float)
                w = p[:, 3:4] if p.shape[1] >= 4 else np.ones((len(p), 1))
                w = np.where(w == 0, 1.0, w)
                xy, depth = p[:, :2] / w, p[:, 2] / w[:, 0]
                k = pick_vertex(xy, d.faces, (float(pos[0]), float(pos[1])), depth,
                                front_is_min=True)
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
            if isinstance(d.item, Points) and d.item.pickable and len(d.points):
                tr = d.visual.get_transform("visual", "canvas")
                p = np.asarray(tr.map(d.points), dtype=float)
                w = p[:, 3:4] if p.shape[1] >= 4 else np.ones((len(p), 1))
                xy = p[:, :2] / np.where(w == 0, 1.0, w)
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
    def _handler(self, name):
        h = self.handle
        spec = getattr(h, "scene", None) if h is not None else None
        return getattr(spec, name, None) if spec is not None else None

    def _dispatch(self, fn, quiet=False, context=None):
        self._dispatching += 1
        try:
            fn()
        except Exception as e:  # noqa: BLE001  (the scene's handler failed)
            if quiet:
                report_error(e, context, quiet=True)
            else:
                report_error(e, title=self.windowTitle())
        finally:
            self._dispatching -= 1

    def eventFilter(self, obj, event):  # noqa: N802
        t = event.type()
        E = QtCore.QEvent.Type
        if t == E.MouseButtonPress:
            p = event.position()
            self._press = ((p.x(), p.y()), event.button(), event.modifiers())
        elif t == E.MouseButtonRelease and self._press is not None:
            (x0, y0), button, mods = self._press
            self._press = None
            p = event.position()
            if abs(p.x() - x0) <= CLICK_SLOP and abs(p.y() - y0) <= CLICK_SLOP:
                self._clicked((p.x(), p.y()), button, mods)
            elif self._camera is not None and self._camera.interactive:
                self._camera_released()
        elif t == E.MouseButtonDblClick:
            p = event.position()
            self._clicked((p.x(), p.y()), event.button(), event.modifiers(), double=True)
        elif t == E.MouseMove:
            p = event.position()
            if self._handler("on_move") is not None and not event.buttons():
                self._pending_move = (p.x(), p.y())
                if not self._move_timer.isActive():
                    wait = MOVE_INTERVAL - (time.monotonic() - self._last_move)
                    self._move_timer.start(int(round(1000 * wait)) if wait > 0 else 0)
        elif t == E.Leave:
            if self._handler("on_move") is not None:
                self._pending_move = None
                h = self.handle
                self._dispatch(lambda: h.move(None), quiet=True,
                               context=f"({self.windowTitle()} on_move)")
        elif t == E.KeyPress:
            if self._key(event):
                return True
        elif t == E.Wheel and self._camera is not None and not self._camera.interactive:
            return True                      # (a fixed view does not zoom)
        return False                         # vispy sees the event too

    def _clicked(self, pos, button, mods, double=False):
        if self._handler("on_click") is None:
            return
        h = self.handle
        hit = self.hit_at(pos)
        names = _modifiers(mods, button, double)
        self._dispatch(lambda: h.click(hit, names))

    def _deliver_move(self):
        pos, self._pending_move = self._pending_move, None
        if pos is None or self._handler("on_move") is None:
            return
        self._last_move = time.monotonic()
        h = self.handle
        self._dispatch(lambda: h.move(self.hit_at(pos)), quiet=True,
                       context=f"({self.windowTitle()} on_move)")

    def _camera_released(self):
        """The user turned the camera: tell the scene, in MATLAB's view and camup. The turned
        view becomes the camera last applied, so that a scene asking for the view it had before
        the turn (a typed angle, a reset) moves it back, while one returning the turned camera
        (renderIn3D's relighting) leaves it where the mouse put it. (A scene without on_camera
        is not told, and its next redraws leave the turn alone, as before.)"""
        az, el, up = camera_from_turntable(self.cam.azimuth, self.cam.elevation, self.cam.up)
        h = self.handle
        if h is None or self._handler("on_camera") is None:
            return
        self._camera = Camera(az, el, up, interactive=True)
        self._dispatch(lambda: h.camera_moved(az, el, up))

    def _key(self, ev) -> bool:
        if self._handler("on_key") is None:
            return False
        name = scene_key_name(ev.key(), ev.text())
        if name is None:
            return False
        if ev.isAutoRepeat() and self._pending is not None:
            return True
        h = self.handle
        self._dispatch(lambda: h.key(name))
        return True

    def keyPressEvent(self, ev):  # noqa: N802
        if not self._key(ev):
            super().keyPressEvent(ev)

    def closeEvent(self, event):  # noqa: N802
        self._pending = self._pending_move = None
        self._draw_timer.stop()
        self._move_timer.stop()
        handle, self.handle = self.handle, None
        if handle is not None:
            handle.window_closed()
        self.closed.emit(self)
        event.accept()
