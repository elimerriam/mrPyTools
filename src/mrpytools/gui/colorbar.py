"""Colorbar under the image (refreshMLRDisplay displayColorbar + GLM_v2's right-hand axis):
one row per displayed overlay; 5 ticks over the colour range for one row, min labels on the left
and max labels on the right for stacked rows. Hidden when cmap is empty (base overlays)."""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

__all__ = ["ColorbarView", "sig3"]


def sig3(x) -> str:
    """num2str(x, 3): 3 significant digits."""
    x = float(x)
    if x == 0:
        return "0"
    return f"{x:.3g}"


class ColorbarView(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(56)
        self._cmaps = []          # list of (256, 3) arrays
        self._ranges = []         # list of (lo, hi)
        self._images = []

    def set_colorbar(self, cmap, cbar_range):
        """``cmap``: (N, 3) or (N, 3, n) array, or None to hide; ``cbar_range``: (n, 2)."""
        if cmap is None or np.size(cmap) == 0:
            self._cmaps, self._ranges = [], []
        else:
            c = np.asarray(cmap, float)
            if c.ndim == 2:
                c = c[:, :, None]
            r = np.asarray(cbar_range, float).reshape(-1, 2)
            self._cmaps = [c[:, :, i] for i in range(c.shape[2])]
            self._ranges = [tuple(r[min(i, r.shape[0] - 1)]) for i in range(c.shape[2])]
        self._images = []
        for c in self._cmaps:
            a = np.ascontiguousarray((np.clip(c, 0, 1) * 255 + 0.5).astype(np.uint8).reshape(1, -1, 3))
            img = QtGui.QImage(a.data, a.shape[1], 1, 3 * a.shape[1], QtGui.QImage.Format.Format_RGB888).copy()
            self._images.append(img)
        self.setVisible(bool(self._cmaps))
        self.update()

    def paintEvent(self, event):  # noqa: N802
        if not self._images:
            return
        p = QtGui.QPainter(self)
        fm = p.fontMetrics()
        n = len(self._images)
        half = fm.horizontalAdvance("0.000") // 2 + 4
        margin_l = half if n == 1 else fm.horizontalAdvance("00000") + 8
        margin_r = half if n == 1 else fm.horizontalAdvance("00000") + 8
        w = self.width() - margin_l - margin_r
        bar_h = self.height() - (fm.height() + 6 if n == 1 else 4)
        row_h = bar_h / n
        for i, img in enumerate(self._images):
            rect = QtCore.QRectF(margin_l, 2 + i * row_h, w, row_h)
            p.drawImage(rect, img)
        p.setPen(QtGui.QPen(self.palette().color(QtGui.QPalette.ColorRole.WindowText)))
        p.drawRect(QtCore.QRectF(margin_l, 2, w, bar_h))
        if n == 1:
            lo, hi = self._ranges[0]
            for k in range(5):
                x = margin_l + w * k / 4          # xticks linspace(0.5,256.5,5) over the 0.5..256.5 image
                label = sig3(lo + k * (hi - lo) / 4)
                tw = fm.horizontalAdvance(label)
                p.drawLine(QtCore.QPointF(x, 2 + bar_h), QtCore.QPointF(x, 2 + bar_h + 3))
                p.drawText(QtCore.QPointF(x - tw / 2, 2 + bar_h + 3 + fm.ascent()), label)
        else:
            for i, (lo, hi) in enumerate(self._ranges):
                y = 2 + (i + 0.5) * row_h + fm.ascent() / 2 - 1
                p.drawText(QtCore.QPointF(margin_l - fm.horizontalAdvance(sig3(lo)) - 4, y), sig3(lo))
                p.drawText(QtCore.QPointF(margin_l + w + 4, y), sig3(hi))
        p.end()
