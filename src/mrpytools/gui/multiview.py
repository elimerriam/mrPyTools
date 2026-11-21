"""The multi-axis display: a vispy canvas with the 2x2 layout of refreshMLRDisplay (coronal top-left,
sagittal top-right, axial bottom-left, 3-D bottom-right) or the 3-D panel alone.

Geometry (what is drawn where, how a pixel maps to a base voxel) lives in gui/multiaxis.py and is
tested without Qt; this widget only turns it into vispy visuals and mouse signals.
"""

from __future__ import annotations

import numpy as np
import vispy

vispy.use(app="pyside6")
from vispy import scene  # noqa: E402
from vispy.visuals.transforms import MatrixTransform, STTransform  # noqa: E402

from PySide6 import QtCore, QtWidgets  # noqa: E402

from .multiaxis import PANEL_LAYOUT  # noqa: E402

__all__ = ["MultiView"]


def _rgb32(a):
    return np.ascontiguousarray(np.clip(np.nan_to_num(np.real(a)), 0, 1), dtype=np.float32)


class MultiView(QtWidgets.QWidget):
    """``mouse_pixel(slice_index, row, col)`` / ``clicked(slice_index, row, col)``: displayed
    (rotated) pixel, 1-based, in the 2-D panel of that slice orientation; (0, 0, 0) = none."""

    mouse_pixel = QtCore.Signal(int, int, int)
    clicked = QtCore.Signal(int, int, int)

    def __init__(self, bgcolor=(0.702, 0.702, 0.702), parent=None):
        super().__init__(parent)
        self.canvas = scene.SceneCanvas(keys=None, show=False, bgcolor=bgcolor)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas.native)
        self._mode = None
        self._grid = None
        self._views = {}
        self._visuals = []
        self._images = {}                     # slice_index -> (Image visual, (rows, cols) displayed)
        self._cam3d = None
        self._last = None
        self.canvas.events.mouse_move.connect(lambda e: self._emit_pixel(e.pos))
        self.canvas.events.mouse_press.connect(self._on_press)
        self.canvas.native.setMouseTracking(True)         # as ImageView: Qt hover events too
        self.canvas.native.installEventFilter(self)

    # -- building ---------------------------------------------------------------------------
    def _build(self, mode):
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
        self._cam3d = scene.TurntableCamera(fov=0)
        self._cam3d.interactive = (mode == 2)               # free rotation in 3-D-only mode
        self._views["3d"].camera = self._cam3d
        self._mode = mode
        self._visuals = []
        self._images = {}

    def _clear(self):
        for vis in self._visuals:
            vis.parent = None
        self._visuals = []
        self._images = {}

    # -- drawing ----------------------------------------------------------------------------
    def show_multi(self, mode, panels, planes, bounds, angles, line_width=1.0):
        """``mode`` 1 (three slices + 3-D) or 2 (3-D only); ``panels``: {slice_index: Panel2D};
        ``planes``: [Plane3D]; ``bounds``: ((x0, x1), (y0, y1), (z0, z1)) of the 3-D world;
        ``angles``: (azimuth, elevation, up_z) from multiaxis.view_angles."""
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
        vb3 = self._views["3d"]
        for pl in planes:
            img = scene.visuals.Image(_rgb32(pl.img), interpolation="nearest", clim=(0, 1), parent=vb3.scene)
            img.transform = MatrixTransform(np.asarray(pl.matrix, float).T)   # vispy: row-vector convention
            img.set_gl_state("opaque", depth_test=True, cull_face=False)
            self._visuals.append(img)
            for pos, color in pl.lines:
                ln = scene.visuals.Line(pos=np.asarray(pos, np.float32), connect="segments",
                                        color=color + (1.0,), width=line_width, parent=vb3.scene)
                ln.set_gl_state("translucent", depth_test=False)
                self._visuals.append(ln)
        az, el, up_z = angles
        self._cam3d.azimuth, self._cam3d.elevation = az, el
        self._cam3d.up = "-z" if up_z < 0 else "+z"
        (x0, x1), (y0, y1), (z0, z1) = bounds
        self._cam3d.set_range(x=(x0, x1), y=(y0, y1), z=(z0, z1))
        self.canvas.update()

    # -- mouse ------------------------------------------------------------------------------
    def _pixel(self, pos):
        """(slice_index, row, col) under canvas position ``pos``, or (0, 0, 0)."""
        for k, (img, (h, w)) in self._images.items():
            vb = self._views[k]
            try:
                if not vb.rect.contains(pos[0], pos[1]):
                    continue
            except Exception:  # noqa: BLE001
                pass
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

    def eventFilter(self, obj, event):  # noqa: N802
        t = event.type()
        if t == QtCore.QEvent.Type.MouseMove:
            p = event.position()
            self._emit_pixel((p.x(), p.y()))
        elif t == QtCore.QEvent.Type.Leave:
            self._last = (0, 0, 0)
            self.mouse_pixel.emit(0, 0, 0)
        return False

    def _on_press(self, event):
        k, r, c = self._pixel(event.pos)
        if k:
            self.clicked.emit(k, r, c)
