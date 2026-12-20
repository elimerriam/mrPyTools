"""Zoom and pan of a 2-D image without Qt or vispy: which part of the image a canvas shows.

mrLoadRet's window always shows the whole image. The port's can zoom into it and move it
(gui/imageview.py: the mouse wheel, a pinch, a trackpad's scroll, drags, View > Zoom In ...).
What is shown is a :class:`Viewport`'s business -- the image's extent, the canvas' size, a zoom
(1: the whole image fitted) and the image's point at the middle of the canvas --, and its
:meth:`Viewport.rect` is what the camera is given. The widget is a shell around it, as
gui/mainwindow.py is around gui/logic.py; tests/test_viewport.py tests it without a window.

Units: the scene's -- an image pixel is ``aspect`` (sx, sy) wide and high there, the image's
top left corner is (0, 0), y goes down the screen -- and the canvas' logical pixels, (0, 0) its
top left corner.
"""

from __future__ import annotations

import math

__all__ = ["Viewport", "ZOOM_STEP", "ZOOM_FEWEST_PIXELS", "ZOOM_PER_SCROLL_PIXEL", "FIT_MARGIN"]

#: what a notch of the mouse wheel (and View > Zoom In) zooms by
ZOOM_STEP = 1.25
#: the closest view shows ZOOM_FEWEST_PIXELS image pixels along the canvas' smaller side
ZOOM_FEWEST_PIXELS = 8
#: a pixel of a trackpad's scroll with Command held zooms by exp(ZOOM_PER_SCROLL_PIXEL)
ZOOM_PER_SCROLL_PIXEL = 0.005
#: the border around the fitted image, in the scene's units: what vispy's ``set_range(margin=0)``
#: leaves (its ``r * margin or 0.1``), which the image had before it could be zoomed
FIT_MARGIN = 0.1


class Viewport:
    """The part of a 2-D image shown on a canvas.

    ``zoom``: how many times larger than fitted the image is shown -- from 1 (the whole image,
    with FIT_MARGIN around it, as large as the canvas takes it) to :meth:`zoom_max`; ``center``:
    the scene's point at the middle of the canvas -- kept where the canvas shows no more of the
    background than it has to (an axis along which the whole image is in view has the image's
    middle there). Both belong to the image :meth:`show` was told about and stay until it is
    told about another."""

    def __init__(self):
        self.zoom = 1.0
        self.center = (1.0, 1.0)
        self.extent = (2.0, 2.0)            # the image in the scene: (width, height)
        self.shape = (0, 0)                 # ... in pixels: (rows, columns)
        self.aspect = (1.0, 1.0)            # ... and a pixel's (width, height) in the scene
        self.canvas = (0.0, 0.0)            # the canvas: (width, height) in screen pixels
        self.key = None                     # what zoom and centre belong to (show)

    # -- what is shown -------------------------------------------------------------------------
    def show(self, shape, aspect=(1.0, 1.0), key=None) -> bool:
        """An image of ``shape`` (rows, columns) is shown, a pixel ``aspect`` (sx, sy) wide and
        high in the scene. The zoom and the centre stay while ``key`` (the caller's name for
        what is shown: the base and its orientation), the shape and the aspect are what they
        were; otherwise the whole image is shown again -- True."""
        h, w = int(shape[0]), int(shape[1])
        sx, sy = (float(a) if math.isfinite(float(a)) and float(a) > 0 else 1.0 for a in aspect[:2])
        self.shape, self.aspect, self.extent = (h, w), (sx, sy), (w * sx, h * sy)
        ident = (key, (h, w), (sx, sy))
        if ident == self.key:
            return False
        self.key, self.zoom, self.center = ident, 1.0, (self.extent[0] / 2, self.extent[1] / 2)
        return True

    def resize(self, size):
        """The canvas is ``size`` (width, height) screen pixels: the zoom and the centre stay, as
        far as the new canvas' limits allow."""
        self.canvas = (float(size[0]), float(size[1]))
        self._clamp()

    def zoom_max(self) -> float:
        """The largest zoom: the closest view shows ZOOM_FEWEST_PIXELS image pixels along the
        canvas' smaller side -- as many across or down, more the other way. 1 for an image that
        has fewer both ways: it cannot be zoomed. (A matter of the canvas' proportions, not of
        its size; while the canvas has none: of the image's smaller side.)"""
        fit = self.fit_unit()
        if fit is None:
            return max(1.0, min(self.shape) / ZOOM_FEWEST_PIXELS)
        pixels = fit * min(self.canvas[0] / self.aspect[0], self.canvas[1] / self.aspect[1])
        return max(1.0, pixels / ZOOM_FEWEST_PIXELS)

    def fit_unit(self):
        """The scene's units per screen pixel with the whole image fitted -- the image with
        FIT_MARGIN around it, as ``set_range(x=(0, w), y=(0, h), margin=0)`` shows it on a camera
        of aspect 1 -- or None while the canvas has no size."""
        cw, ch = self.canvas
        if cw < 2 or ch < 2:
            return None
        return max((self.extent[0] + 2 * FIT_MARGIN) / cw, (self.extent[1] + 2 * FIT_MARGIN) / ch)

    def unit(self):
        """The scene's units per screen pixel as shown (None while the canvas has no size)."""
        fit = self.fit_unit()
        return None if fit is None else fit / self.zoom

    def rect(self):
        """(x, y, width, height) of the scene the canvas shows, x and y its top left corner's --
        the camera's rectangle --, or None while the canvas has no size."""
        unit = self.unit()
        if unit is None:
            return None
        vw, vh = self.canvas[0] * unit, self.canvas[1] * unit
        return (self.center[0] - vw / 2, self.center[1] - vh / 2, vw, vh)

    def scene_xy(self, pos):
        """The scene's point at canvas position ``pos`` (None while the canvas has no size)."""
        r = self.rect()
        if r is None:
            return None
        unit = self.unit()
        return (r[0] + float(pos[0]) * unit, r[1] + float(pos[1]) * unit)

    def room(self):
        """How far the image can be moved in all, in screen pixels across and down: 0 along an
        axis whose whole extent is in view (the image stays in the middle there)."""
        unit = self.unit()
        if unit is None:
            return (0.0, 0.0)
        return tuple(max(0.0, (self.extent[k] + 2 * FIT_MARGIN) / unit - self.canvas[k]) for k in (0, 1))

    def _clamp(self):
        """Keep the zoom within its limits and move the centre back to where the canvas shows no
        more of the background than it has to: along an axis the view spans, the image's middle;
        else as far as the image's edge (and FIT_MARGIN)."""
        if self.fit_unit() is None:
            return
        self.zoom = min(max(self.zoom, 1.0), self.zoom_max())
        unit = self.unit()
        m, c = FIT_MARGIN, []
        for k in (0, 1):
            size, view = self.extent[k], self.canvas[k] * unit
            if view >= size + 2 * m:
                c.append(size / 2)
            else:
                c.append(min(max(self.center[k], view / 2 - m), size + m - view / 2))
        self.center = (c[0], c[1])

    # -- zoom and pan --------------------------------------------------------------------------
    def zoom_by(self, factor, pos=None) -> bool:
        """Zoom by ``factor`` (> 1: in), between the fitted image and :meth:`zoom_max`, keeping
        the image's point at canvas position ``pos`` where it is (None: the middle of the
        canvas) -- as far as the centre's limits allow. True if the zoom changed."""
        factor = float(factor)
        if not math.isfinite(factor) or factor <= 0:
            return False
        z0 = self.zoom
        z1 = min(z0 * factor, self.zoom_max())
        if z1 < 1.0 + 1e-9:
            z1 = 1.0                                     # (fitted is fitted, whatever the steps' rounding)
        if z1 == z0:
            return False
        if pos is not None and not (math.isfinite(float(pos[0])) and math.isfinite(float(pos[1]))):
            pos = None
        at = None if pos is None else self.scene_xy(pos)
        cx, cy = self.center
        px, py = (cx, cy) if at is None else at
        self.zoom = z1
        self.center = (px - (px - cx) * z0 / z1, py - (py - cy) * z0 / z1)
        self._clamp()
        return True

    def fit(self) -> bool:
        """The whole image again. True if the zoom changed."""
        if self.zoom == 1.0:
            return False
        self.zoom = 1.0
        self._clamp()
        return True

    def pan(self, dx, dy) -> bool:
        """Move the image by (dx, dy) screen pixels, to the right and down, as far as it goes.
        True if it moved."""
        unit = self.unit()
        dx, dy = float(dx), float(dy)
        if unit is None or self.zoom == 1.0 or not (math.isfinite(dx) and math.isfinite(dy)):
            return False
        before = self.center
        self.center = (before[0] - dx * unit, before[1] - dy * unit)
        self._clamp()
        return self.center != before
