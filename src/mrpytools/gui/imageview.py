"""The image area: what refresh_display() computed, on one of three pages.

* 2-D bases (volumes, flats; page 0, a vispy canvas): the blended RGB image as a texture with
  nearest sampling, image rows going down (MATLAB ``image``), the data aspect ratio of
  refreshMLRDisplay (voxel sizes, rotated), the surface contours of a volume slice
  (displaySurfaceOnVolume) and the ROI outline segments as line visuals over it, optional labels,
  an interrogator's marks and the ROI tools' feedback.
* Surfaces (a page of its own, made when first shown): the surface display as a plot/scene3d.py
  Scene -- gui/mainscene.py ``surface_scene``: the current surface, the other bases drawn with it,
  its ROIs, and the marks and ROI-tool feedback the window adds (gui/surfpick.py) -- drawn by the
  program's 3-D renderer (gui/sceneview.py SceneView), which also maps the pointer on it to the
  scene's handlers (:meth:`ImageView.surface_handlers`: the picked vertex, as ``surface_pointer``).
* The multi-axis display of a volume (gui/multiview.py; a page of its own).
"""

from __future__ import annotations

import numpy as np
import vispy

vispy.use(app="pyside6")
from vispy import scene  # noqa: E402
from vispy.visuals.transforms import STTransform  # noqa: E402

from PySide6 import QtCore, QtWidgets  # noqa: E402

__all__ = ["ImageView", "image_aspect"]


def image_aspect(v, base_num, slice_index, rotate):
    """refreshMLRDisplay's data aspect for volumes: returns (sx, sy) so that a pixel is drawn
    sx wide and sy high (flats/surfaces: (1, 1))."""
    from ..core.view import view_get
    if int(view_get(v, "baseType", base_num)) != 0:
        return 1.0, 1.0
    vox = np.ravel(view_get(v, "baseVoxelSize", base_num)).astype(float)
    vox = vox[[k for k in range(3) if k != slice_index - 1]]
    th = np.pi * rotate / 180
    m = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    xr = m @ np.array([vox[0], 0.0])
    yr = m @ np.array([0.0, vox[1]])
    ar = np.maximum(np.abs(np.maximum(xr, yr)), np.abs(xr - yr))
    # daspect([ar(1) ar(2) 1]): one x unit is ar(2)/ar(1) times as long as one y unit
    return ar[1] / ar[0], 1.0


def _hit_vertex(hit) -> int:
    """The vertex of the current surface under the pointer: a Hit on item 0 of a surface scene
    (gui/mainscene.py: the current surface, the only pickable item), else -1."""
    if hit is None or hit.item != 0 or hit.vertex is None:
        return -1
    return int(hit.vertex)


class ImageView(QtWidgets.QWidget):
    """The 2-D canvas, the surface display and the multi-axis display (module docstring).
    ``mouse_pixel(row, col)`` (1-based, or (0, 0) when off the image) and ``clicked(row, col)``
    signals feed the status line / interrogator."""

    mouse_pixel = QtCore.Signal(int, int)
    clicked = QtCore.Signal(int, int)
    pointer = QtCore.Signal(str, float, float, int)  # ROI tools: kind ('press'|'move'|'release'|'double'),
    #                                                 x = column, y = row (MATLAB axes units), button (1 left, 2 right)
    surface_pointer = QtCore.Signal(str, int, int)   # surfaces: kind ('move'|'press'), picked vertex (0-based, -1 =
    #                                                  none), button -- from the surface scene's handlers
    #                                                  (surface_handlers): a move, or a click ('press')
    multi_pixel = QtCore.Signal(int, int, int)      # multi-axis display: (slice_index, row, col)
    multi_clicked = QtCore.Signal(int, int, int)

    def __init__(self, bgcolor=(0.702, 0.702, 0.702), parent=None):
        super().__init__(parent)
        self.canvas = scene.SceneCanvas(keys=None, show=False, bgcolor=bgcolor)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self._bgcolor = tuple(float(c) for c in bgcolor[:3])
        self.multi = None                       # MultiView, created on first use
        self.surface = None                     # SceneView of the surface display, created on first use
        self.stack = QtWidgets.QStackedLayout()
        lay.addLayout(self.stack)
        self.stack.addWidget(self.canvas.native)
        self.view = self.canvas.central_widget.add_view()
        self.cam2d = scene.PanZoomCamera(aspect=1, flip=(False, True, False))
        self.cam2d.interactive = False          # as in mrLoadRet: no pan/zoom
        self.view.camera = self.cam2d
        self.image = scene.visuals.Image(np.zeros((2, 2, 3), np.float32), interpolation="nearest",
                                         clim=(0, 1), parent=self.view.scene)
        self.image.transform = STTransform(scale=(1, 1, 1))
        # vispy's 'translucent' preset enables depth testing: lines at the image's z would be
        # hidden behind it, so 2-D visuals are drawn in order without depth test
        self.image.set_gl_state("translucent", depth_test=False, cull_face=False)
        self._lines, self._labels, self._contours = [], [], []
        self._shape = (0, 0)
        self.canvas.events.mouse_move.connect(self._on_move)
        self.canvas.events.mouse_press.connect(self._on_press)
        # also listen to Qt's own hover events on the canvas widget (in case vispy only reports
        # moves while a button is pressed): same logical-pixel coordinates as vispy's event.pos
        self.canvas.native.setMouseTracking(True)
        self.canvas.native.installEventFilter(self)
        self._last_pixel = None
        self.tool_active = False                # an ROI tool wants pointer events
        self._preview = []
        self._marks = []                        # interrogator marks (searchForVoxel's dots)
        self.canvas.events.mouse_release.connect(lambda e: self._pointer("release", e.pos, e.button))
        self.canvas.events.mouse_double_click.connect(lambda e: self._pointer("double", e.pos, e.button))

    @property
    def bgcolor(self) -> tuple:
        """The canvases' background (RGB): the window's colour."""
        return self._bgcolor

    # -- ROI tools ---------------------------------------------------------------------------
    def _axes_xy(self, pos):
        """Canvas position -> MATLAB axes units of the image (pixel centres at integers)."""
        x, y = self.canvas.scene.node_transform(self.image).map(pos)[:2]
        return float(x) + 0.5, float(y) + 0.5

    def _pointer(self, kind, pos, button=1):
        if not self.tool_active or self._shape == (0, 0) or not self.image.visible:
            return
        x, y = self._axes_xy(pos)
        self.pointer.emit(kind, x, y, int(button or 1))

    def set_tool_active(self, on: bool):
        self.tool_active = bool(on)
        if not on:
            self.set_preview([])

    def set_preview(self, shapes, color=(1.0, 1.0, 1.0), width=1.5):
        """Draw ROI-tool feedback: ``shapes`` = [(points Nx2 as (x = column, y = row), closed)];
        ``width`` in pixels (Calculate Distance draws its line 3 wide, as calcDist)."""
        for ln in self._preview:
            ln.parent = None
        self._preview = []
        sx, sy = self.image.transform.scale[:2]
        for pts, closed in shapes:
            pts = np.asarray(pts, float)
            if len(pts) < 2:
                continue
            if closed:
                pts = np.vstack([pts, pts[:1]])
            pos = np.column_stack([(pts[:, 0] - 0.5) * sx, (pts[:, 1] - 0.5) * sy]).astype(np.float32)
            ln = scene.visuals.Line(pos=pos, connect="strip", color=tuple(color) + (1.0,), width=width,
                                    parent=self.view.scene)
            ln.set_gl_state("translucent", depth_test=False)
            self._preview.append(ln)
        self.canvas.update()

    # -- interrogator marks (plot/mainimage.py ImageMarks: MATLAB's plot(x,y,'.') on the main
    #    axes after a redraw) ---------------------------------------------------------------------
    def set_marks(self, marks):
        """Draw ``marks`` (an ImageMarks, or None to remove the marks): its ``points`` (n x 2,
        x = column, y = row in the axes units of the 2-D image, pixel centres at integers) as
        dots on the image, always on top, in ``color`` and ``size`` (pixels). Only on a 2-D
        image: marks on a surface are items of its scene (gui/surfpick.py surface_mark_items),
        and nothing is drawn here then. Returns the number of dots drawn."""
        for vis in self._marks:
            vis.parent = None
        self._marks = []
        if marks is None or marks.points is None or not len(marks.points) \
                or not self.image.visible or self._shape == (0, 0):
            self.canvas.update()
            return 0
        sx, sy = self.image.transform.scale[:2]
        pts = np.asarray(marks.points, float).reshape(-1, 2)
        pos = np.column_stack([(pts[:, 0] - 0.5) * sx, (pts[:, 1] - 0.5) * sy]).astype(np.float32)
        rgba = tuple(float(c) for c in marks.color[:3]) + (1.0,)
        mk = scene.visuals.Markers(parent=self.view.scene)
        mk.set_data(pos, face_color=rgba, edge_color=rgba, size=float(marks.size))
        mk.set_gl_state("translucent", depth_test=False)
        self._marks.append(mk)
        self.canvas.update()
        return len(pos)

    # -- pages -----------------------------------------------------------------------------
    def _single(self):
        self.stack.setCurrentIndex(0)
        self.image.visible = True

    def _away(self, page):
        """Show ``page`` (the surface or multi-axis display): the 2-D image is not on screen."""
        self.stack.setCurrentWidget(page)
        self.image.visible = False
        self._shape = (0, 0)

    # -- multi-axis display ----------------------------------------------------------------------
    def show_multi(self, mode, panels, scene3d, line_width=1.0):
        """Multi-axis volume display (gui/multiview.py): ``panels`` the 2-D panels of mode 1,
        ``scene3d`` the 3-D panel's Scene (gui/mainscene.py multi_axis_scene)."""
        if self.multi is None:
            from .multiview import MultiView
            self.multi = MultiView(self._bgcolor)
            self.multi.mouse_pixel.connect(self.multi_pixel)
            self.multi.clicked.connect(self.multi_clicked)
            self.stack.addWidget(self.multi)
        self._away(self.multi)
        self.multi.show_multi(mode, panels, scene3d, line_width)

    def show_multi_scene(self, scene3d):
        """Only the multi-axis display's 3-D panel shows ``scene3d`` (its camera turned, ...)."""
        if self.multi is not None and self.stack.currentWidget() is self.multi:
            self.multi.show_scene(scene3d)

    def multi_scene(self):
        """The Scene of the multi-axis display's 3-D panel, or None when it is not on screen."""
        if self.multi is None or self.stack.currentWidget() is not self.multi:
            return None
        return self.multi.scene

    # -- surfaces --------------------------------------------------------------------------
    def show_surface_scene(self, scene3d):
        """Show the surface display: ``scene3d`` (gui/mainscene.py surface_scene, or the same
        scene seen from another camera: scene_with_view) drawn by the 3-D renderer -- only what
        changed (a recolour uploads the colours alone, a turn of the camera nothing)."""
        if self.surface is None:
            from .sceneview import SceneView
            self.surface = SceneView(bgcolor=self._bgcolor,
                                     error_title=lambda: self.window().windowTitle())
            self.stack.addWidget(self.surface)
        self._away(self.surface)
        self.surface.show_scene(scene3d)

    def surface_scene(self):
        """The surface display's Scene (the newest: drawn, or waiting for the end of a handler),
        or None when the surface display is not on screen."""
        if self.surface is None or self.stack.currentWidget() is not self.surface:
            return None
        return self.surface.scene

    def surface_handlers(self):
        """``(on_click, on_move)`` for a surface scene (gui/mainscene.py surface_scene's
        handlers): the vertex of the current surface under the pointer (item 0; -1 off it) is
        emitted as ``surface_pointer`` -- ``'move'`` for a move (and ``-1`` when the pointer leaves
        the display), ``'press'`` for a click (button 2 for the right button; a double click's
        second click is left out: its first counted) -- and the handlers return None (the window
        redraws through its own calls)."""
        def on_click(hit, modifiers):
            if "double" in modifiers:
                return None
            self.surface_pointer.emit("press", _hit_vertex(hit), 2 if "right" in modifiers else 1)
            return None

        def on_move(hit):
            self.surface_pointer.emit("move", _hit_vertex(hit), 1)
            return None
        return on_click, on_move

    def pick_surface_vertex(self, pos) -> int:
        """The vertex of the current surface under position ``pos`` of the surface display's
        canvas (logical pixels: the closest vertex of the front-most face), or -1."""
        if self.surface is None or self.stack.currentWidget() is not self.surface:
            return -1
        return _hit_vertex(self.surface.drawer.hit_at(pos))

    # -- 2-D -------------------------------------------------------------------------------
    def show_image(self, rgb, rois=None, aspect=(1.0, 1.0), labels=False, roi_names=None, line_width=1.0,
                   contours=None):
        """The 2-D image ``rgb`` with ``aspect`` (sx, sy); ``contours`` [(polyline k x 2 as (x =
        column, y = row), rgb)] -- the surface contours of a volume slice (refresh_display's
        ``surfaceContours``), drawn first, with line's default width -- then the ROI lines of
        ``rois`` (render/rois.py) ``line_width`` wide, and their names if ``labels``."""
        from ..render.surfcontours import CONTOUR_LINE_WIDTH
        from .surfpick import polyline_batches
        self._single()
        rgb = np.ascontiguousarray(np.clip(np.nan_to_num(np.real(rgb)), 0, 1), dtype=np.float32)
        self.image.set_data(rgb)
        sx, sy = aspect
        self.image.transform.scale = (sx, sy, 1)
        self._shape = rgb.shape[:2]
        for ln in self._lines + self._labels + self._contours:
            ln.parent = None
        self._lines, self._labels, self._contours = [], [], []
        # displaySurfaceOnVolume draws inside dispBase, before displayROIs: under the ROI lines
        for pos, connect, rgb3 in polyline_batches(contours or [], sx, sy):
            ln = scene.visuals.Line(pos=pos, connect=connect, color=tuple(rgb3) + (1.0,),
                                    width=CONTOUR_LINE_WIDTH, parent=self.view.scene)
            ln.set_gl_state("translucent", depth_test=False)
            self._contours.append(ln)
        for k, roi in enumerate(rois or []):
            if roi is None:
                continue
            lines = roi.get("lines")
            if lines is None or lines.x is None or np.size(lines.x) == 0:
                continue
            # MATLAB axes units: pixel centres at 1..n; vispy image pixels span [i, i+1]
            x = (np.asarray(lines.x, float) - 0.5) * sx
            y = (np.asarray(lines.y, float) - 0.5) * sy
            pos = np.empty((2 * x.shape[1], 2), np.float32)
            pos[0::2, 0], pos[1::2, 0] = x[0], x[1]
            pos[0::2, 1], pos[1::2, 1] = y[0], y[1]
            col = tuple(float(c) for c in np.ravel(roi.color)[:3]) + (1.0,)
            ln = scene.visuals.Line(pos=pos, connect="segments", color=col, width=line_width,
                                    parent=self.view.scene)
            ln.set_gl_state("translucent", depth_test=False)
            self._lines.append(ln)
            if labels and roi_names is not None:
                t = scene.visuals.Text(roi_names[k], pos=(float(np.median(x)), float(np.median(y))),
                                       color="white", font_size=10, parent=self.view.scene)
                self._labels.append(t)
        h, w = self._shape
        self.cam2d.set_range(x=(0, w * sx), y=(0, h * sy), margin=0)
        self.canvas.update()

    # -- mouse -----------------------------------------------------------------------------
    def _pixel(self, pos):
        if self._shape == (0, 0) or not self.image.visible:
            return 0, 0
        tr = self.canvas.scene.node_transform(self.image)
        x, y = tr.map(pos)[:2]
        col, row = int(np.floor(x)) + 1, int(np.floor(y)) + 1
        if 1 <= row <= self._shape[0] and 1 <= col <= self._shape[1]:
            return row, col
        return 0, 0

    def _emit_pixel(self, pos):
        rc = self._pixel(pos)
        if rc != self._last_pixel:          # both paths may report the same move
            self._last_pixel = rc
            self.mouse_pixel.emit(*rc)

    def _on_move(self, event):
        self._emit_pixel(event.pos)
        self._pointer("move", event.pos)

    def eventFilter(self, obj, event):  # noqa: N802
        t = event.type()
        if t == QtCore.QEvent.Type.MouseMove:
            p = event.position()
            self._emit_pixel((p.x(), p.y()))
            self._pointer("move", (p.x(), p.y()))
        elif t == QtCore.QEvent.Type.Leave:
            self._last_pixel = (0, 0)
            self.mouse_pixel.emit(0, 0)
        return False                         # never swallow the event

    def _on_press(self, event):
        if self.tool_active:
            self._pointer("press", event.pos, event.button)
            return
        r, c = self._pixel(event.pos)
        if r:
            self.clicked.emit(r, c)
