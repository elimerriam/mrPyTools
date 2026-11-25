"""The image area: a vispy canvas showing what refresh_display() computed.

2-D bases (volumes, flats): the blended RGB image as a texture with nearest sampling, image rows
going down (MATLAB ``image``), the data aspect ratio of refreshMLRDisplay (voxel sizes, rotated),
ROI outline segments as line visuals and optional labels. Surfaces: the mesh with the per-vertex
colours (unlit, orthographic camera; exact MATLAB camera angles are Phase 5).
"""

from __future__ import annotations

import numpy as np
import vispy

vispy.use(app="pyside6")
from vispy import scene  # noqa: E402
from vispy.visuals.transforms import STTransform  # noqa: E402

from PySide6 import QtCore, QtWidgets  # noqa: E402

__all__ = ["ImageView", "image_aspect", "SURFACE_FRONT_IS_MIN"]

# vispy canvas-transform depth of the surface vertices: is the front-most face the one with the smallest
# depth? (If clicks pick the far side of the brain, flip this.)
SURFACE_FRONT_IS_MIN = True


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


class ImageView(QtWidgets.QWidget):
    """vispy SceneCanvas embedded in Qt. ``mouse_pixel(row, col)`` (1-based, or (0, 0) when off
    the image) and ``clicked(row, col)`` signals feed the status line / interrogator."""

    mouse_pixel = QtCore.Signal(int, int)
    clicked = QtCore.Signal(int, int)
    pointer = QtCore.Signal(str, float, float, int)  # ROI tools: kind ('press'|'move'|'release'|'double'),
    #                                                 x = column, y = row (MATLAB axes units), button (1 left, 2 right)
    surface_pointer = QtCore.Signal(str, int, int)   # surfaces: kind ('move'|'press'), picked vertex (0-based, -1 =
    #                                                  none), button -- always emitted while a surface is shown
    multi_pixel = QtCore.Signal(int, int, int)      # multi-axis display: (slice_index, row, col)
    multi_clicked = QtCore.Signal(int, int, int)

    def __init__(self, bgcolor=(0.702, 0.702, 0.702), parent=None):
        super().__init__(parent)
        self.canvas = scene.SceneCanvas(keys=None, show=False, bgcolor=bgcolor)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self._bgcolor = bgcolor
        self.multi = None                       # MultiView, created on first use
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
        self.mesh = None
        self.cam3d = None
        self._lines, self._labels = [], []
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
        self._mark_vertices = None              # (vertex positions, rgba, size) of surface marks
        self._surf = None                       # (mirrored vertices, faces) of the displayed surface
        self._surf_key = None                   # identity of the uploaded geometry (colours-only updates)
        self._surf_src = None                   # the arrays in _surf_key, held so their ids stay unique
        self._surf_preview = []
        self._last_surf_pick = 0.0
        self.canvas.events.mouse_release.connect(lambda e: self._pointer("release", e.pos, e.button))
        self.canvas.events.mouse_double_click.connect(lambda e: self._pointer("double", e.pos, e.button))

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

    # -- interrogator marks (plot/mainimage.py ImageMarks: MATLAB's plot(x,y,'.') / plot3 on the
    #    main axes after a redraw) --------------------------------------------------------------
    def set_marks(self, marks):
        """Draw ``marks`` (an ImageMarks, or None to remove the marks): its ``points`` (n x 2,
        x = column, y = row in the axes units of the 2-D image, pixel centres at integers) as
        dots on the image, always on top; its ``vertices`` as dots at those vertices of the
        displayed surface, depth-tested -- hidden behind nearer parts of the surface, as
        MATLAB's plot3 point -- and moved half their size toward the viewer so that the surface
        around the vertex does not cut them (plot/mainimage.py toward_viewer; again whenever the
        camera turns). ``color`` and ``size`` (pixels). Points need a 2-D image on screen,
        vertices a surface; otherwise nothing is drawn. Returns the number of dots drawn."""
        for vis in self._marks:
            vis.parent = None
        self._marks = []
        self._mark_vertices = None
        if marks is None:
            self.canvas.update()
            return 0
        pos, on_surface = None, False
        if marks.points is not None and len(marks.points) and self.image.visible \
                and self._shape != (0, 0) and self._surf is None:
            sx, sy = self.image.transform.scale[:2]
            pts = np.asarray(marks.points, float).reshape(-1, 2)
            pos = np.column_stack([(pts[:, 0] - 0.5) * sx, (pts[:, 1] - 0.5) * sy]).astype(np.float32)
        elif len(marks.vertices) and self._surf is not None and self.mesh is not None \
                and self.mesh.visible:
            vt = self._surf[0]
            idx = np.asarray([k for k in marks.vertices if 0 <= k < len(vt)], dtype=np.int64)
            if idx.size:
                pos, on_surface = np.asarray(vt[idx], np.float32), True
        if pos is None or not len(pos):
            self.canvas.update()
            return 0
        rgba = tuple(float(c) for c in marks.color[:3]) + (1.0,)
        mk = scene.visuals.Markers(parent=self.view.scene)
        if on_surface:
            self._mark_vertices = (pos, rgba, float(marks.size))
            mk.set_data(self._toward_viewer(pos, marks.size), face_color=rgba, edge_color=rgba,
                        size=float(marks.size))
            mk.set_gl_state("translucent", depth_test=True)
        else:
            mk.set_data(pos, face_color=rgba, edge_color=rgba, size=float(marks.size))
            mk.set_gl_state("translucent", depth_test=False)
        self._marks.append(mk)
        self.canvas.update()
        return len(pos)

    def _toward_viewer(self, pos, size):
        """Surface mark positions moved ``size / 2`` pixels' worth toward the viewer (the
        camera's current line of sight); unmoved if the transform cannot be inverted."""
        from ..plot.mainimage import toward_viewer
        try:
            tr = self.mesh.get_transform("visual", "canvas")
            return toward_viewer(pos, tr.map, tr.imap, float(size) / 2,
                                 front_is_min=SURFACE_FRONT_IS_MIN).astype(np.float32)
        except Exception:  # noqa: BLE001  (a degenerate camera: draw at the vertex)
            return np.asarray(pos, np.float32)

    def _replace_surface_marks(self):
        """The camera turned: move the surface marks toward its new line of sight."""
        if self._mark_vertices is None or not self._marks or self.mesh is None:
            return
        pos, rgba, size = self._mark_vertices
        self._marks[0].set_data(self._toward_viewer(pos, size), face_color=rgba, edge_color=rgba,
                                size=size)

    # -- surface picking (mlrGetMouseCoords: select3d) ----------------------------------------
    def pick_surface_vertex(self, pos) -> int:
        """Vertex under canvas position ``pos`` (the closest vertex of the front-most face), or -1."""
        if self.mesh is None or self._surf is None or not self.mesh.visible:
            return -1
        from .surfpick import pick_vertex
        vt, faces = self._surf
        tr = self.mesh.get_transform("visual", "canvas")
        p = np.asarray(tr.map(vt), dtype=float)
        if p.shape[1] >= 4:
            w = p[:, 3:4]
            w = np.where(w == 0, 1.0, w)
            xy, depth = p[:, :2] / w, p[:, 2] / w[:, 0]
        else:
            xy, depth = p[:, :2], p[:, 2]
        k = pick_vertex(xy, faces, (float(pos[0]), float(pos[1])), depth, front_is_min=SURFACE_FRONT_IS_MIN)
        return -1 if k is None else int(k)

    def _surface_event(self, kind, pos, button=1):
        if self.mesh is None or self._surf is None or not self.mesh.visible:
            return
        if kind == "move":                       # picking is O(faces): at most every 60 ms
            import time
            now = time.monotonic()
            if now - self._last_surf_pick < 0.06:
                return
            self._last_surf_pick = now
        self.surface_pointer.emit(kind, self.pick_surface_vertex(pos), int(button or 1))

    def set_surface_preview(self, paths, marks=()):
        """ROI-tool feedback on the surface: ``paths`` = [vertex index lists] drawn as lines, ``marks`` =
        vertices drawn as dots (white)."""
        for vis in self._surf_preview:
            vis.parent = None
        self._surf_preview = []
        if self._surf is None:
            return
        vt = self._surf[0]
        for path in paths:
            if len(path) >= 2:
                ln = scene.visuals.Line(pos=vt[np.asarray(path)], connect="strip", color=(1, 1, 1, 1), width=2,
                                        parent=self.view.scene)
                ln.set_gl_state("translucent", depth_test=False)
                self._surf_preview.append(ln)
        if len(marks):
            mk = scene.visuals.Markers(parent=self.view.scene)
            mk.set_data(vt[np.asarray(list(marks))], face_color=(1, 1, 1, 1), size=8)
            mk.set_gl_state("translucent", depth_test=False)
            self._surf_preview.append(mk)
        self.canvas.update()

    # -- 2-D -------------------------------------------------------------------------------
    def _single(self):
        self.stack.setCurrentIndex(0)

    def show_multi(self, mode, panels, planes, bounds, angles, line_width=1.0):
        """Multi-axis volume display (see gui/multiview.py)."""
        if self.multi is None:
            from .multiview import MultiView
            self.multi = MultiView(self._bgcolor)
            self.multi.mouse_pixel.connect(self.multi_pixel)
            self.multi.clicked.connect(self.multi_clicked)
            self.stack.addWidget(self.multi)
        self.stack.setCurrentWidget(self.multi)
        self._shape = (0, 0)
        self.multi.show_multi(mode, panels, planes, bounds, angles, line_width)

    def show_image(self, rgb, rois=None, aspect=(1.0, 1.0), labels=False, roi_names=None, line_width=1.0):
        self._single()
        if self._surf is not None:
            self.set_surface_preview([])
        self._surf = None
        self._surf_key = None
        self._surf_src = None
        if self.mesh is not None:
            self.mesh.parent = None
            self.mesh = None
        self.view.camera = self.cam2d
        self.image.visible = True
        rgb = np.ascontiguousarray(np.clip(np.nan_to_num(np.real(rgb)), 0, 1), dtype=np.float32)
        self.image.set_data(rgb)
        sx, sy = aspect
        self.image.transform.scale = (sx, sy, 1)
        self._shape = rgb.shape[:2]
        for ln in self._lines + self._labels:
            ln.parent = None
        self._lines, self._labels = [], []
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

    # -- surfaces --------------------------------------------------------------------------
    def set_camera(self, rotate=None, tilt=None):
        """Move the 3-D camera without recomputing anything.

        Rotating or tilting a surface changes no pixel of the rendered image (``disp_base``
        forces ``rotate = 0`` for surfaces, and the colours are per vertex), so the whole
        display pipeline can be skipped. Returns False if there is no surface on screen, in
        which case the caller must do a full redraw.
        """
        if self._surf is None or self.mesh is None or self.cam3d is None:
            return False
        if rotate is not None:
            self.cam3d.azimuth = 360 - float(rotate)
        if tilt is not None:
            self.cam3d.elevation = max(-90.0, min(90.0, -float(tilt)))
        self._replace_surface_marks()
        self.canvas.update()
        return True

    def show_surface(self, vertices, faces, vertex_rgb, rotate=0.0, tilt=0.0):
        self._single()
        self.image.visible = False
        for ln in self._lines + self._labels:
            ln.parent = None
        self._lines, self._labels = [], []
        rgba = np.ones((vertex_rgb.shape[0], 4), np.float32)
        rgba[:, :3] = np.clip(np.nan_to_num(vertex_rgb), 0, 1)
        # The geometry only changes when the base or the cortical depth does, but the colours
        # change on every overlay edit; converting and re-uploading 140k vertices and 280k
        # triangles each time is the bulk of a surface redraw. viewGet baseSurface memoises its
        # vertex array, so identity is enough to tell that nothing moved -- provided the arrays
        # in the key stay alive: _surf_src holds them, because once the memo cache dropped one, a
        # new array could be allocated at the same address (same id) and show a stale mesh.
        key = (id(vertices), id(faces), np.shape(vertices), np.shape(faces))
        if self.mesh is not None and key == self._surf_key:
            self.set_surface_preview([])
            if self._set_vertex_colors(rgba):
                self._position_camera(rotate, tilt, recentre=False)
                self.canvas.update()
                return
        # XDir 'reverse': mirror x in the vertices (camera bounds ignore visual transforms)
        vt = np.asarray(vertices, np.float32).copy()
        vt[:, 0] *= -1
        fc = np.asarray(faces, np.uint32)
        self._surf = (vt, np.asarray(faces, np.int64))
        self._surf_key = key
        self._surf_src = (vertices, faces)      # keeps the key's ids from being reused
        self.set_surface_preview([])
        if self.mesh is None:
            self.mesh = scene.visuals.Mesh(vertices=vt, faces=fc, vertex_colors=rgba,
                                           shading=None, parent=self.view.scene)
        else:
            self.mesh.set_data(vertices=vt, faces=fc, vertex_colors=rgba)
        self._position_camera(rotate, tilt, recentre=True)
        self._shape = (0, 0)
        self.canvas.update()

    def _set_vertex_colors(self, rgba):
        """Replace only the per-vertex colours of the existing mesh. Returns False if this
        vispy version does not support it, so the caller re-uploads the whole mesh."""
        try:
            self.mesh.mesh_data.set_vertex_colors(rgba)
            self.mesh.mesh_data_changed()
            return True
        except Exception:  # noqa: BLE001  (older/newer vispy: fall back to a full set_data)
            return False

    def _position_camera(self, rotate, tilt, recentre):
        if self.cam3d is None:
            self.cam3d = scene.TurntableCamera(fov=0)
        # (exact MATLAB az/el conventions are verified in Phase 5)
        self.cam3d.azimuth = 360 - rotate
        self.cam3d.elevation = max(-90.0, min(90.0, -tilt))
        self.view.camera = self.cam3d
        if recentre and self._surf is not None:
            vt = self._surf[0]
            lo, hi = vt.min(axis=0), vt.max(axis=0)
            self.cam3d.set_range(x=(lo[0], hi[0]), y=(lo[1], hi[1]), z=(lo[2], hi[2]))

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
        self._surface_event("move", event.pos)

    def eventFilter(self, obj, event):  # noqa: N802
        t = event.type()
        if t == QtCore.QEvent.Type.MouseMove:
            p = event.position()
            self._emit_pixel((p.x(), p.y()))
            self._pointer("move", (p.x(), p.y()))
            self._surface_event("move", (p.x(), p.y()))
        elif t == QtCore.QEvent.Type.Leave:
            self._last_pixel = (0, 0)
            self.mouse_pixel.emit(0, 0)
        return False                         # never swallow the event

    def _on_press(self, event):
        if self._surf is not None and self.mesh is not None and self.mesh.visible:
            self._surface_event("press", event.pos, event.button)
            return
        if self.tool_active:
            self._pointer("press", event.pos, event.button)
            return
        r, c = self._pixel(event.pos)
        if r:
            self.clicked.emit(r, c)
