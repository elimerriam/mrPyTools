"""Mouse-driven ROI drawing tools as an event state machine (Qt-free, tested).

MATLAB's drawROI blocks on ``ginput``/``getpts``; a Qt window must stay responsive, so each tool
here consumes events and reports when it has what ``roi.draw.draw_roi`` needs:

    tool = RoiTool("polygon", sgn=1)
    tool.press(x, y); tool.press(x, y); ...; tool.key("enter")
    if tool.done: draw_roi(v, tool.descriptor, tool.sgn, **tool.result)

Coordinates are MATLAB axes units of the displayed image (x = column, y = row, pixel centres at
integers). Tools (drawROI.m):

* ``rectangle``  two clicks (the corners), or press-drag-release.
* ``polygon``/``line``  getpts: left click adds a point; Backspace/Delete removes the last one;
  double-click, right-click, shift-click or Enter/Return finishes (right/shift click add a final
  point, double-click and Enter do not); Escape cancels.
* ``single voxels``  left click toggles the voxel under the pointer; finish with Alt/Command-click,
  right-click or Enter (the finishing click itself is not used); Escape cancels.
* ``contiguous``  one click; with Alt/Command held all connected regions are taken.
* ``surface polygon``  (surfaces) click the boundary vertices; finish with a Control/Alt/Command- or
  right-click on a vertex *inside* the region (drawSurfaceROI); Backspace removes the last vertex,
  Escape cancels. Events are vertex numbers (``press_vertex``), not image positions.
"""

from __future__ import annotations

import numpy as np

from ..render.imgproc import mround

__all__ = ["RoiTool", "HINTS"]

HINTS = {
    "rectangle": "Click the two opposite corners of the rectangle (Esc cancels)",
    "polygon": "Click the polygon corners; double-click, right-click or Enter finishes, Backspace removes the "
               "last point, Esc cancels",
    "line": "Click the points of the line; double-click, right-click or Enter finishes, Backspace removes the "
            "last point, Esc cancels",
    "single voxels": "Click to add/remove a voxel. End the selection with Alt/Command-click, right-click or Enter "
                     "(Esc cancels)",
    "contiguous": "Click a voxel (hold Alt/Command to select all connected regions; Esc cancels)",
    "surface polygon": "Click each boundary vertex of the ROI. To finish, Alt/Command-click (or right-click) a "
                       "vertex inside the boundary (Backspace removes the last point, Esc cancels)",
}

_DRAG_MIN = 0.3        # axes units: a press-move-release longer than this is a drag


class RoiTool:
    def __init__(self, descriptor: str, sgn: int = 1):
        if descriptor not in HINTS:
            raise ValueError(f"Invalid descriptor: {descriptor}")
        self.descriptor = descriptor
        self.sgn = sgn
        self.done = False
        self.cancelled = False
        self.result: dict | None = None
        self._pts: list = []              # polygon/line vertices; rectangle: [corner 1]
        self._sel: list = []              # single voxels: toggled (x, y)
        self._cursor = None
        self._press_pos = None
        self._verts: list = []            # surface polygon: clicked vertices

    @property
    def draw_descriptor(self) -> str:
        """The ``draw_roi`` descriptor this tool's result is for."""
        return "polygon" if self.descriptor == "surface polygon" else self.descriptor

    @property
    def vertices(self) -> list:
        """Surface polygon: the vertices clicked so far (0-based)."""
        return list(self._verts)

    @property
    def hint(self) -> str:
        return HINTS[self.descriptor]

    @property
    def finished(self) -> bool:
        return self.done or self.cancelled

    # -- events -----------------------------------------------------------------------------
    def move(self, x, y):
        self._cursor = (float(x), float(y))

    def press(self, x, y, button: int = 1, alt: bool = False, shift: bool = False):
        if self.finished:
            return
        x, y = float(x), float(y)
        self._cursor = (x, y)
        self._press_pos = (x, y)
        d = self.descriptor
        if d == "rectangle":
            if button != 1:
                return
            if not self._pts:
                self._pts = [(x, y)]
            else:
                self._finish(region=[self._pts[0], (x, y)])
        elif d in ("polygon", "line"):
            if button != 1 or shift:
                self._pts.append((x, y))               # right/shift click: a final point
                self._finish(points=list(self._pts))
            else:
                self._pts.append((x, y))
        elif d == "single voxels":
            if button != 1 or alt:
                self._finish(selected=list(self._sel))  # the finishing click is not used
                return
            v = (float(mround(x)), float(mround(y)))
            if v in self._sel:
                self._sel.remove(v)
            else:
                self._sel.append(v)
        else:                                           # contiguous
            if button != 1:
                return
            self._finish(seed=(int(mround(y)), int(mround(x))), across_volume=bool(alt))

    def press_vertex(self, vertex: int, button: int = 1, alt: bool = False, shift: bool = False):
        """Surface polygon: a click on ``vertex`` (negative: not on the surface). Alt/Command/shift or a
        non-left button ends the selection, taking this vertex as the one inside the ROI."""
        if self.finished or self.descriptor != "surface polygon" or vertex < 0:
            return
        self._verts.append(int(vertex))
        if alt or shift or button != 1:
            self._finish(vertices=list(self._verts))

    def release(self, x, y):
        """Press-drag-release completes a rectangle."""
        if self.finished or self.descriptor != "rectangle" or not self._pts or self._press_pos is None:
            return
        x, y = float(x), float(y)
        p0 = self._pts[0]
        # only a drag that started at the first corner (the press that created it)
        if np.hypot(self._press_pos[0] - p0[0], self._press_pos[1] - p0[1]) < 1e-9 and \
                np.hypot(x - p0[0], y - p0[1]) > _DRAG_MIN:
            self._finish(region=[p0, (x, y)])

    def double_click(self, x, y):
        if self.finished:
            return
        if self.descriptor in ("polygon", "line"):
            self._finish(points=list(self._pts))        # the first click of the double-click added the point

    def key(self, name: str):
        n = name.lower()
        if self.finished:
            return
        if n == "escape":
            self.cancelled = True
        elif n in ("enter", "return"):
            if self.descriptor in ("polygon", "line"):
                self._finish(points=list(self._pts))
            elif self.descriptor == "single voxels":
                self._finish(selected=list(self._sel))
        elif n in ("backspace", "delete"):
            if self.descriptor in ("polygon", "line") and self._pts:
                self._pts.pop()
            elif self.descriptor == "surface polygon" and self._verts:
                self._verts.pop()

    def _finish(self, **result):
        self.result = result
        self.done = True

    # -- feedback ---------------------------------------------------------------------------
    def preview(self):
        """Shapes to draw while the tool is active: [(points Nx2 (x, y), closed)]."""
        out = []
        c = self._cursor
        d = self.descriptor
        if d == "rectangle" and self._pts and c is not None:
            (x1, y1), (x2, y2) = self._pts[0], c
            out.append((np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float), True))
        elif d in ("polygon", "line") and self._pts:
            pts = list(self._pts) + ([c] if c is not None and not self.finished else [])
            out.append((np.array(pts, float), d == "polygon" and len(pts) > 2))
        elif d == "single voxels":
            for (x, y) in self._sel:                    # the voxel outlines of drawROI ('w' squares)
                out.append((np.array([[x - .5, y - .5], [x + .5, y - .5], [x + .5, y + .5], [x - .5, y + .5]]), True))
        return out
