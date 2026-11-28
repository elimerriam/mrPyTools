"""The multi-axis display: a vispy canvas with the 2x2 layout of refreshMLRDisplay (coronal top-left,
sagittal top-right, axial bottom-left, 3-D bottom-right) or the 3-D panel alone.

Geometry (what is drawn where, how a pixel maps to a base voxel) lives in gui/multiaxis.py and is
tested without Qt; the 3-D panel's content is a plot/scene3d.py Scene (gui/mainscene.py
multi_axis_scene: the three slice planes, their ROI lines, the surfaces drawn with them), drawn
by the program's 3-D renderer bound to the panel's ViewBox (gui/sceneview.py SceneDrawer: its
camera, its turns with the mouse in the 3-D-only mode, reported to the scene's on_camera). This
widget turns the 2-D panels into vispy visuals -- each slice image, the surface contours over it
(displaySurfaceOnVolume) and its ROI lines -- and the mouse into signals.
"""

from __future__ import annotations

import numpy as np
import vispy

vispy.use(app="pyside6")
from vispy import scene  # noqa: E402
from vispy.visuals.transforms import STTransform  # noqa: E402

from PySide6 import QtCore, QtWidgets  # noqa: E402

from .multiaxis import PANEL_LAYOUT  # noqa: E402
from .sceneview import SceneDrawer, _Canvas  # noqa: E402

__all__ = ["MultiView"]


def _rgb32(a):
    return np.ascontiguousarray(np.clip(np.nan_to_num(np.real(a)), 0, 1), dtype=np.float32)


class MultiView(QtWidgets.QWidget):
    """``mouse_pixel(slice_index, row, col)`` / ``clicked(slice_index, row, col)``: displayed
    (rotated) pixel, 1-based, in the 2-D panel of that slice orientation; (0, 0, 0) = none.
    ``drawer``: the 3-D panel's SceneDrawer (made with the panels)."""

    mouse_pixel = QtCore.Signal(int, int, int)
    clicked = QtCore.Signal(int, int, int)

    def __init__(self, bgcolor=(0.702, 0.702, 0.702), parent=None):
        super().__init__(parent)
        # (the 3-D panel draws translucent surfaces: the canvas turns depth writes on before it
        # clears, gui/sceneview.py _Canvas)
        self.canvas = _Canvas(keys=None, show=False, bgcolor=bgcolor)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas.native)
        self._mode = None
        self._grid = None
        self._views = {}
        self._visuals = []
        self._images = {}                     # slice_index -> (Image visual, (rows, cols) displayed)
        self._contours = {}                   # slice_index -> its surface contours' Line visuals
        self.drawer = None
        self._last = None
        self.canvas.events.mouse_move.connect(lambda e: self._emit_pixel(e.pos))
        self.canvas.events.mouse_press.connect(self._on_press)
        self.canvas.native.setMouseTracking(True)         # as ImageView: Qt hover events too
        self.canvas.native.installEventFilter(self)

    # -- building ---------------------------------------------------------------------------
    def _build(self, mode):
        if self.drawer is not None:
            self.drawer.close()
        if self._grid is not None:
            self._grid.parent = None
        self._grid = self.canvas.central_widget.add_grid(margin=0, spacing=2)
        self._views = {}
        if mode == 1:
            for key, (r, c) in PANEL_LAYOUT.items():
                self._views[key] = self._grid.add_view(row=r, col=c)
            for k in (1, 2, 3):
                cam = scene.PanZoomCamera(aspect=1, flip=(False, True, False))
                cam.interactive = False
                self._views[k].camera = cam
        else:
            self._views["3d"] = self._grid.add_view(row=0, col=0)
        # the 3-D panel: its own camera, interactive only where the scene's camera is (rotate3d
        # in the 3-D-only mode, not while the interrogator is on)
        self.drawer = SceneDrawer(self.canvas, self._views["3d"], set_bgcolor=False,
                                  error_title=lambda: self.window().windowTitle(), parent=self)
        self._mode = mode
        self._visuals = []
        self._images = {}
        self._contours = {}

    def _clear(self):
        for vis in self._visuals:
            vis.parent = None
        self._visuals = []
        self._images = {}
        self._contours = {}

    # -- drawing ----------------------------------------------------------------------------
    def show_multi(self, mode, panels, scene3d, line_width=1.0):
        """``mode`` 1 (three slices + 3-D) or 2 (3-D only); ``panels``: {slice_index: Panel2D}
        (gui/multiaxis.py: the image, its surface contours and ROI lines); ``scene3d``: the 3-D
        panel's Scene (gui/mainscene.py multi_axis_scene); ``line_width``: the ROI lines'."""
        from ..render.surfcontours import CONTOUR_LINE_WIDTH
        from .surfpick import polyline_batches
        if mode != self._mode:
            self._build(mode)
        self._clear()
        if mode == 1:
            for k, p in panels.items():
                vb = self._views[k]
                h, w = p.img.shape[:2]
                sx, sy = p.aspect
                img = scene.visuals.Image(_rgb32(p.img), interpolation="nearest", clim=(0, 1), parent=vb.scene)
                img.transform = STTransform(scale=(sx, sy, 1))
                img.set_gl_state("translucent", depth_test=False, cull_face=False)
                self._visuals.append(img)
                self._images[k] = (img, (h, w))
                # surface contours (dispBase's displaySurfaceOnVolume) under the ROI lines,
                # with line's default width; MATLAB units: pixel centres at integers
                contours = [(np.column_stack([np.ravel(x), np.ravel(y)]), rgb)
                            for x, y, rgb in (getattr(p, "contours", None) or [])]
                self._contours[k] = []
                for pos, connect, rgb in polyline_batches(contours, sx, sy):
                    ln = scene.visuals.Line(pos=pos, connect=connect, color=tuple(rgb) + (1.0,),
                                            width=CONTOUR_LINE_WIDTH, parent=vb.scene)
                    ln.set_gl_state("translucent", depth_test=False)
                    self._visuals.append(ln)
                    self._contours[k].append(ln)
                for x, y, color in p.rois:                  # MATLAB units: pixel centres at integers
                    xs, ys = (np.asarray(x, float) - 0.5) * sx, (np.asarray(y, float) - 0.5) * sy
                    pos = np.empty((2 * xs.shape[1], 2), np.float32)
                    pos[0::2, 0], pos[1::2, 0] = xs[0], xs[1]
                    pos[0::2, 1], pos[1::2, 1] = ys[0], ys[1]
                    ln = scene.visuals.Line(pos=pos, connect="segments", color=color + (1.0,),
                                            width=line_width, parent=vb.scene)
                    ln.set_gl_state("translucent", depth_test=False)
                    self._visuals.append(ln)
                vb.camera.set_range(x=(0, w * sx), y=(0, h * sy), margin=0)
        self.drawer.show_scene(scene3d)
        self.canvas.update()

    @property
    def scene(self):
        """The 3-D panel's Scene, or None before the first drawing."""
        return self.drawer.scene if self.drawer is not None else None

    def show_scene(self, scene3d):
        """Only the 3-D panel shows ``scene3d`` (the 2-D panels stay)."""
        if self.drawer is not None:
            self.drawer.show_scene(scene3d)

    # -- mouse ------------------------------------------------------------------------------
    def _inside(self, vb, pos) -> bool:
        """Is canvas position ``pos`` inside ViewBox ``vb`` (its rect is in its own
        coordinates)?"""
        try:
            x, y = self.canvas.scene.node_transform(vb).map([float(pos[0]), float(pos[1])])[:2]
        except Exception:  # noqa: BLE001
            return False
        w, h = vb.size
        return 0 <= x <= w and 0 <= y <= h

    def _pixel(self, pos):
        """(slice_index, row, col) under canvas position ``pos``, or (0, 0, 0)."""
        for k, (img, (h, w)) in self._images.items():
            if not self._inside(self._views[k], pos):
                continue
            x, y = self.canvas.scene.node_transform(img).map(pos)[:2]
            col, row = int(np.floor(x)) + 1, int(np.floor(y)) + 1
            if 1 <= row <= h and 1 <= col <= w:
                return k, row, col
        return 0, 0, 0

    def _emit_pixel(self, pos):
        t = self._pixel(pos)
        if t != self._last:
            self._last = t
            self.mouse_pixel.emit(*t)

    def _for_drawer(self, event) -> bool:
        """Does the 3-D panel's drawer get ``event``: a press, double click, wheel or move over
        the panel, a move anywhere while a press it saw is held (a drag leaving the panel and
        coming back is still no click), any release (the end of a drag it saw start, or
        nothing), the pointer leaving, a key."""
        E = QtCore.QEvent.Type
        t = event.type()
        if t == E.MouseMove and self.drawer is not None and self.drawer.pressing:
            return True
        if t in (E.MouseButtonPress, E.MouseButtonDblClick, E.Wheel, E.MouseMove):
            p = event.position()
            return "3d" in self._views and self._inside(self._views["3d"], (p.x(), p.y()))
        return t in (E.MouseButtonRelease, E.Leave, E.KeyPress)

    def eventFilter(self, obj, event):  # noqa: N802
        t = event.type()
        if t == QtCore.QEvent.Type.MouseMove:
            p = event.position()
            self._emit_pixel((p.x(), p.y()))
        elif t == QtCore.QEvent.Type.Leave:
            self._last = (0, 0, 0)
            self.mouse_pixel.emit(0, 0, 0)
        if self.drawer is not None and self._for_drawer(event):
            return bool(self.drawer.handle_event(event))
        return False

    def _on_press(self, event):
        k, r, c = self._pixel(event.pos)
        if k:
            self.clicked.emit(k, r, c)
