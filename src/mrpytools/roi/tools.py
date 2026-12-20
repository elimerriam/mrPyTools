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
  point, double-click and Enter do not); Escape cancels. In the window the points can be moved,
  added and removed until the tool finishes: "Editing" below.
* ``single voxels``  left click toggles the voxel under the pointer; finish with Alt/Command-click,
  right-click or Enter (the finishing click itself is not used); Escape cancels.
* ``contiguous``  one click; with Alt/Command held all connected regions are taken.
* ``freehand``  (the port's: "Freehand" below) press, trace the outline with the button held,
  let go: the trace becomes a closed polygon, to be adjusted and accepted as one.
* ``brush``  (the port's: "Brush" below) paint the voxels with the button held.
* ``surface polygon``  (surfaces) click the boundary vertices; finish with a Control/Alt/Command- or
  right-click on a vertex *inside* the region (drawSurfaceROI); Backspace removes the last vertex,
  Escape cancels. Events are vertex numbers (``press_vertex``), not image positions. The port's:
  a boundary vertex can be picked up (``pick_up``: the window's M key takes the one nearest the
  pointer), follows the pointer (``hover_vertex``) and is put down by the next click -- clicks,
  not a drag: a drag turns the surface, also while a vertex is carried. Escape puts it back,
  Backspace removes it.

Editing a polygon or line before it is accepted (the port's: MATLAB's getpts has none of it, its
roipoly a polygon that can be reshaped). It needs ``tool.scale``, the screen pixels per axes unit
that the window sets -- distances to the corners are measured on the screen. Without one nothing
is held, and with the default ``method`` every event means what it meant before. The rule: **a
click does what getpts does, a drag edits** (a drag: CLICK_PX or more between the press and where
the pointer goes with the button held -- ``move`` with ``down=True`` -- or is released).

* A press takes hold of what is under it until the ``release``: a corner within PICK_PX (of two
  at one place the later one), else an edge within EDGE_PX, else the corner it adds at the end.
  (A ``move`` with ``down=False`` while something is held says that the button is up: its release
  was not seen, and is made up for -- so does the next press, before its own work.)
* Dragged, a corner follows the pointer -- also the one just added: a corner can be placed by
  dragging --, and an edge gives a new corner at the place it was pressed, which follows the
  pointer. A dragged corner stays inside ``tool.bounds`` (the window gives the image's extent:
  beyond it there is no voxel, and beyond the canvas it could not be taken hold of again).
* Clicked, an edge adds a corner at the end, at the click, as anywhere else (getpts). A line's
  point does too: a path may come back to a point (Calculate Distance picks its points with this
  tool). A polygon's corner adds nothing -- so the corners of a polygon cannot be clicked closer
  than PICK_PX to one another: place the new one farther away and drag it in -- except the first
  corner, which closes the outline (with three corners or more).
* A closed outline (polygons): the rubber band to the pointer goes, a click on an edge (the
  closing edge too) adds a corner there, a press away from the outline adds nothing, and Return
  accepts. Backspace away from the corners -- and, right after the click that closed it, also on
  the first corner -- opens it again. **A drag that starts inside it moves the whole outline**
  (inside: by the even-odd rule, away from the corners and edges) -- as far as ``tool.bounds``
  lets all its corners go.
* The arrow keys (``nudge``; ``key('left')`` ..., ``key('shift+left')`` ... for ten) move the
  corner that is held or under the pointer by a screen pixel -- and go on moving that corner,
  though it leaves the pointer, until the pointer moves, a button is pressed or another key
  comes (Backspace removes that corner) --, else the whole outline, drawn or closed; inside
  ``tool.bounds``. An arrow key that cannot move a held corner (it is at the bounds) leaves
  its click a click.
* Backspace/Delete removes the corner that is dragged, else the one under the pointer -- the
  last one if that is in reach too (getpts' Backspace, also where a line came back to a point)
  --, else, while the outline is drawn, the last one (getpts). A click still held is done first.
* Escape while a press holds something undoes that press (the corner goes back to its place);
  otherwise it cancels the tool. Return accepts, a click still held done first.
* ``method`` (polygons; the roiPolygonMethod preference) says what else ends the drawing, as the
  three ways drawROI.m:268-285 takes a polygon:

  - ``'getpts'`` (MATLAB's default): a right-click or shift-click adds a final point (none on a
    corner) and finishes; so does a double click (below). Once the outline is closed a right- or
    shift-click, and a double click away from the outline (twice PICK_PX from the corners, twice
    EDGE_PX from the edges: a near miss of a corner does not count), finish too.
  - ``'roipoly'``: a double click (below) or a right-click (it adds no corner: roipoly's) closes
    the outline, which stays to be adjusted -- MATLAB's roipoly keeps its polygon until a
    double-click creates the mask --; Return, or a double click away from the outline, accepts
    it. A closed outline takes no right-click, and a shift-click is a click.
  - ``'getptsNoDoubleClick'``: every click is a single click and only Return finishes
    (getptsNoDoubleClick.m:263-265).

* The double click. A click that places a corner and a press on it at once -- to move the corner
  just placed -- reach the program as a double click. (So do two drags in quick succession: on
  a closed outline the double click that follows an edit -- a drag, an arrow key -- is a press.)
  So the second press of a double click
  takes hold of the corner under it, and getpts' double click ends the selection at the release,
  unless the corner was dragged (then it only moved); with no corner under the second press it
  ends at the press. A line's double click always ends the selection (getpts). A polygon's ends
  it (roipoly: closes the outline) only where getpts' would be meant to: its first click added a
  corner at the end on free ground, was on the last corner, or closed the outline -- or there
  was no click before it. On an older corner or on an edge, and after a drag, it is two clicks.
  Without a ``scale`` the double click ends the selection at its press, as before.

Freehand (the port's; drawROI has no such tool). A press starts a trace, which takes a point
whenever the pointer has gone TRACE_PX on (every move, without a ``scale``) -- kept inside
``tool.bounds`` --; the release ends it, and the trace becomes a polygon: its points thinned so
that the outline stays within SIMPLIFY_PX of the trace (:func:`simplify`), closed, and from then
on the tool is the polygon tool with a closed outline -- corners and edges to be dragged, the
whole to be moved, Return to accept (``method`` as for polygons) -- until Backspace has taken
its last corner: then it waits for a trace again. A click, or a trace that encloses nothing
(fewer than three points left, or -- a stroke out and back -- no area to speak of), leaves the
tool waiting for a trace; Escape during a trace drops the trace. (A trace that ends within
TRACE_PX of its start has one corner there: the trace's last point.)
``tool.outline`` says which outline a tool edits: 'polygon' or 'line', for a freehand tool
'polygon' once its trace has ended, None before -- and for every other tool.

Brush (the port's). Each press-drag-release paints a stroke: the pixels whose centres lie within
``tool.radius`` (image pixels; ``key('[')`` and ``key(']')`` step it through BRUSH_RADII) of the
pointer's path, inside ``tool.bounds``; with Alt/Command held at the press the stroke unpaints.
(The smallest radius takes the pixel under the pointer and, more often than not, a neighbour:
'single voxels' is the tool for one voxel.) A stroke that changes nothing is none.
Backspace takes back the last stroke, Escape during a stroke drops it and otherwise cancels,
Enter or a right-click ends: the result is the pixels painted, as ``selected`` -- what 'single
voxels' gives ``draw_roi``. With ROI > Subtract > Brush the tool is the eraser of the ROI.
"""

from __future__ import annotations

import numpy as np

from ..mlab import mround

__all__ = ["RoiTool", "HINTS", "METHODS", "PICK_PX", "EDGE_PX", "CLICK_PX", "TRACE_PX", "SIMPLIFY_PX",
           "BRUSH_RADII", "BRUSH_RADIUS", "simplify"]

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
                       "vertex inside the boundary (Backspace removes the last point, Esc cancels; M picks up "
                       "the point nearest the pointer, to be put down with a click)",
    "freehand": "Hold the mouse button and trace the outline; let go to close it (Esc cancels)",
    "brush": "Paint with the mouse button held (Alt/Command held: unpaint); [ and ] change the brush's size, "
             "Backspace takes back the last stroke; Enter or a right-click applies, Esc cancels",
}

#: the ways drawROI takes a polygon -- the values of the roiPolygonMethod preference (module
#: docstring, "Editing")
METHODS = ("getpts", "roipoly", "getptsNoDoubleClick")

_DRAG_MIN = 0.3        # axes units: a press-move-release longer than this is a drag (rectangle)
PICK_PX = 6.0          # screen pixels: a press this close to a corner takes hold of it
EDGE_PX = 4.0          # screen pixels: a press this close to an edge takes hold of the edge
CLICK_PX = 5.0         # screen pixels: a press and a release closer than this are a click
TRACE_PX = 2.0         # screen pixels: a freehand trace takes a point when the pointer has gone this far
SIMPLIFY_PX = 1.5      # screen pixels: how far the outline made of a freehand trace may lie from it
#: the brush's radii (image pixels) that [ and ] step through; the smallest reaches the pixel under
#: the pointer wherever in it the pointer is (half a pixel's diagonal), so no path has a gap
BRUSH_RADII = (0.71, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0)
BRUSH_RADIUS = 1.5     # ... and the one a brush starts with


def simplify(points, tolerance, scale=(1.0, 1.0)) -> list:
    """The points of the polyline ``points`` [(x, y)] that keep it within ``tolerance`` of all of
    them (Ramer-Douglas-Peucker; distances after x and y are multiplied by ``scale`` -- screen
    pixels with a tool's scale); the first and the last are kept."""
    pts = np.asarray(points, float).reshape(-1, 2)
    n = len(pts)
    keep = np.zeros(n, bool)
    keep[[0, n - 1] if n else []] = True
    q = pts * np.asarray(scale, float).reshape(1, 2)
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        seg, rel = q[b] - q[a], q[a + 1:b] - q[a]
        len2 = float(seg @ seg)
        if len2 > 0:
            rel = rel - np.clip(rel @ seg / len2, 0.0, 1.0)[:, None] * seg
        d = np.hypot(rel[:, 0], rel[:, 1])
        k = int(np.argmax(d))
        if d[k] > tolerance:
            keep[a + 1 + k] = True
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return [(float(x), float(y)) for x, y in pts[keep]]


class RoiTool:
    def __init__(self, descriptor: str, sgn: int = 1, method: str = "getpts"):
        if descriptor not in HINTS:
            raise ValueError(f"Invalid descriptor: {descriptor}")
        self.descriptor = descriptor
        self.sgn = sgn
        # drawROI.m:268-285: 'roipoly', 'getptsNoDoubleClick', anything else getpts -- for polygons;
        # its line (and calcDist) always call getpts
        self.method = method if (descriptor in ("polygon", "freehand") and method in METHODS) else "getpts"
        # the outline the editing works on ('polygon' | 'line' | None): the class's ``outline``
        self._kind = descriptor if descriptor in ("polygon", "line") else None
        #: screen pixels per axes unit (x, y), set by the window: with it the corners of a polygon
        #: or line can be taken hold of (module docstring, "Editing"); None: getpts alone
        self.scale = None
        #: (x0, y0, x1, y1) in axes units, set by the window (the image's extent): a dragged
        #: corner stays inside; None: anywhere
        self.bounds = None
        self.done = False
        self.cancelled = False
        self.result: dict | None = None
        self._pts: list = []              # polygon/line vertices; rectangle: [corner 1]
        self._sel: list = []              # single voxels: toggled (x, y)
        self._cursor = None
        self._press_pos = None
        self._verts: list = []            # surface polygon: clicked vertices
        self._held = None                 # ... the one picked up (pick_up): (its number, the vertex it was)
        self._hover = None                # ... the vertex under the pointer (hover_vertex)
        self._closed = False              # polygon: the outline is closed (being adjusted)
        # what a press took hold of, until its release: {'k': the corner, or None for an edge not
        # dragged yet ('edge': its first corner, 'q': the point on it); 'off': the corner's place
        # minus the pointer's; 'press'; 'moved'; 'click': what a click does -- None, 'corner' (on
        # a polygon's corner: nothing), 'close', 'append' --; 'ends': getpts' double click;
        # 'undo': (the corners, closed, _last) before the press, for Escape}
        self._drag = None
        self._hot = None                  # under the pointer: ('node', k) | ('edge', k, point) | None
        # what the last click did, for the double click it may be the first half of: None, or
        # ('append' -- a corner at the end on free ground --, 'edge' -- one at the end, clicked on
        # an edge --, 'close', 'edit' -- a drag --, or 'corner', the corner's number)
        self._last = None
        # what the arrow keys move, from the first press of one until the pointer moves: a corner's
        # number, 'all' (the whole outline) or None
        self._nudged = None
        self._trace = None                # freehand: the points of the trace under way
        #: brush: its radius in image pixels (``key('[')`` / ``key(']')``: BRUSH_RADII)
        self.radius = BRUSH_RADIUS
        self._strokes: list = []          # brush: [(+1 painted | -1 unpainted, {(x, y)})], in their order
        self._stroke = None               # ... the stroke under way: [sign, {(x, y)}, the pointer's last place]
        self._painted = None              # ... the pixels painted in all, sorted (a cache: _selection)

    @property
    def draw_descriptor(self) -> str:
        """The ``draw_roi`` descriptor this tool's result is for."""
        return {"surface polygon": "polygon", "freehand": "polygon", "brush": "single voxels"}.get(
            self.descriptor, self.descriptor)

    @property
    def outline(self):
        """The outline this tool edits -- 'polygon' or 'line'; a freehand tool's 'polygon' once
        its trace has ended --, or None."""
        return self._kind

    @property
    def vertices(self) -> list:
        """Surface polygon: the vertices clicked so far (0-based)."""
        return list(self._verts)

    @property
    def held_vertex(self):
        """Surface polygon: the number (0-based, in ``vertices``) of the vertex picked up, or None."""
        return None if self._held is None else self._held[0]

    @property
    def hover(self):
        """Surface polygon: the vertex under the pointer (``hover_vertex``), or None."""
        return self._hover

    @property
    def points(self) -> list:
        """Polygon / line: the corners so far, [(x, y)] in axes units."""
        return list(self._pts)

    def _scale(self):
        """``scale`` as (sx, sy) when it is a pair of positive numbers, else None."""
        try:
            sx, sy = (float(s) for s in self.scale)
        except (TypeError, ValueError):
            return None
        return (sx, sy) if (np.isfinite(sx) and np.isfinite(sy) and sx > 0 and sy > 0) else None

    @property
    def editable(self) -> bool:
        """The corners of this polygon / line can be taken hold of (a ``scale`` is set)."""
        return self._kind is not None and self._scale() is not None

    @property
    def closed(self) -> bool:
        """Polygon: the outline is closed and being adjusted (Return accepts it)."""
        return self._closed

    @property
    def dragging(self) -> bool:
        """A press holds a corner or an edge (until its release)."""
        return self._drag is not None

    @property
    def hot_corner(self):
        """The number (0-based) of the corner held, else of the one under the pointer, or None."""
        if self._drag is not None:
            return self._drag["k"]
        if isinstance(self._nudged, int):               # (the arrow keys' corner: it may have left the pointer)
            return self._nudged
        if self._hot is not None and self._hot[0] == "node":
            return self._hot[1]
        return None

    @property
    def moving(self) -> bool:
        """A press holds the whole outline (a drag that started inside a closed outline)."""
        return self._drag is not None and self._drag.get("whole") is not None

    @property
    def hot_inside(self) -> bool:
        """The pointer is inside a closed outline, where a drag moves the whole of it (or it is
        being moved)."""
        return self.moving or (self._hot is not None and self._hot[0] == "inside")

    @property
    def hint(self) -> str:
        """What the status bar says: the tool's clicks and keys, for its state."""
        d, m = self._kind, self.method
        if self._held is not None:
            return ("Point picked up: click where it goes (the surface can be turned meanwhile); Esc puts it "
                    "back, Backspace removes it")
        if self.descriptor == "brush":
            return "Brush, radius %g pixel%s: %s%s" % (self.radius, "" if self.radius == 1 else "s",
                                                      HINTS["brush"][0].lower(), HINTS["brush"][1:])
        if d is None:
            return HINTS[self.descriptor]
        if self._closed:
            if not self.editable:
                accept = "Return applies it" if m == "getptsNoDoubleClick" else "Return or a double-click applies it"
                return f"Outline closed: {accept}, Esc cancels"
            accept = {"getpts": "Return, a right-click or a double-click away from it applies it",
                      "roipoly": "Return or a double-click away from it applies it",
                      "getptsNoDoubleClick": "Return applies it"}[m]
            return (f"Outline closed: {accept}, Esc cancels; drag a corner to move it, click an edge to add one, "
                    "Backspace removes the corner under the pointer (elsewhere it opens the outline again); "
                    "drag inside it to move it all; the arrow keys move the corner under the pointer, else all")
        if not self.editable:
            if m == "getpts":
                return HINTS[d]
            end = ("double-click or right-click closes the outline, Enter applies it" if m == "roipoly"
                   else "Enter finishes")
            return f"Click the polygon corners; {end}, Backspace removes the last point, Esc cancels"
        end = {"getpts": "Return, a double-click or a right-click finishes",
               "roipoly": "a double-click or right-click closes the outline, Return applies it",
               "getptsNoDoubleClick": "Return finishes"}[m]
        if d == "polygon":
            return (f"Click the polygon corners; {end}, Esc cancels; drag a corner to move it or an edge to add "
                    "one, Backspace removes one, a click on the first corner closes the outline; the arrow keys "
                    "move the corner under the pointer, else all")
        return (f"Click the points of the line; {end}, Esc cancels; drag a point to move it or a segment to add "
                "one, Backspace removes one; the arrow keys move the point under the pointer, else all")

    @property
    def finished(self) -> bool:
        return self.done or self.cancelled

    # -- the corners of a polygon / line: what the pointer is on ---------------------------------
    def _px(self, a, b) -> float:
        """The distance on the screen (pixels) between two points in axes units."""
        sx, sy = self._scale() or (1.0, 1.0)
        return float(np.hypot((a[0] - b[0]) * sx, (a[1] - b[1]) * sy))

    def _edges(self) -> list:
        """The outline's edges: (corner, next corner) number pairs -- a polygon's closing edge only
        once it is closed (while it is drawn, a corner at the end is a corner on it)."""
        n = len(self._pts)
        edges = [(k, k + 1) for k in range(n - 1)]
        if self._closed and n > 2:
            edges.append((n - 1, 0))
        return edges

    def _hit(self, x, y, reach=1.0):
        """What a press at (x, y) would take hold of: ('node', k) -- the nearest corner within
        PICK_PX --, else ('edge', k, point) -- the nearest edge within EDGE_PX, from corner k, and
        the point on it nearest the pointer --, else None (also when the tool is not editable).
        ``reach``: times the two distances."""
        scale = self._scale()
        if scale is None or self._kind is None or not self._pts:
            return None
        p = (x, y)
        dist = [self._px(p, q) for q in self._pts]
        k = len(dist) - 1 - int(np.argmin(dist[::-1]))   # the nearest: of two at one place the later (on top)
        if dist[k] <= PICK_PX * reach:
            return ("node", k)
        sx, sy = scale
        best = None
        for a, b in self._edges():
            (ax, ay), (bx, by) = self._pts[a], self._pts[b]
            ux, uy = (bx - ax) * sx, (by - ay) * sy
            len2 = ux * ux + uy * uy
            if len2 <= 0:
                continue                                # two corners at one place
            t = ((x - ax) * sx * ux + (y - ay) * sy * uy) / len2
            if not 0 < t < 1:
                continue
            q = (ax + t * (bx - ax), ay + t * (by - ay))
            d = self._px(p, q)
            if d <= EDGE_PX * reach and (best is None or d < best[0]):
                best = (d, a, q)
        return None if best is None else ("edge", best[1], best[2])

    def _away(self, x, y) -> bool:
        """(x, y) is well away from the outline -- beyond twice the corners' and the edges' reach
        --, where a double click on a closed outline accepts it: a near miss of a corner, in a
        hurry to take hold of it again, does not."""
        return self._hit(x, y, reach=2.0) is None

    def _contains(self, x, y) -> bool:
        """(x, y) is inside the outline (the even-odd rule; three corners at least)."""
        pts = self._pts
        n = len(pts)
        if n < 3:
            return False
        inside = False
        for k in range(n):
            (ax, ay), (bx, by) = pts[k], pts[(k + 1) % n]
            if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
                inside = not inside
        return inside

    def _update_hot(self):
        c = self._cursor
        free = c is not None and self._drag is None and not self.finished
        self._hot = self._hit(*c) if free else None
        if free and self._hot is None and self._closed and self.editable and self._contains(*c):
            self._hot = ("inside",)                     # a drag from here moves the whole outline

    def _inside(self, x, y):
        """(x, y) kept inside ``bounds``."""
        b = self.bounds
        if b is None:
            return (x, y)
        return (min(max(x, b[0]), b[2]), min(max(y, b[1]), b[3]))

    def _shifted(self, pts, dx, dy) -> list:
        """The corners ``pts`` moved by (dx, dy), as far as ``bounds`` lets all of them go (the
        outline keeps its shape; one that reaches beyond the bounds one way is brought in, one
        larger than them is not moved that way)."""
        b = self.bounds
        if b is None or not pts:
            return [(q[0] + dx, q[1] + dy) for q in pts]
        fits = [False, False]
        xs, ys = [q[0] for q in pts], [q[1] for q in pts]
        for lo, hi, axis in ((b[0] - min(xs), b[2] - max(xs), 0), (b[1] - min(ys), b[3] - max(ys), 1)):
            d = (dx, dy)[axis]
            d = min(max(d, lo), hi) if lo <= hi else 0.0
            fits[axis] = lo <= hi
            dx, dy = (d, dy) if axis == 0 else (dx, d)
        # (m + (b - m) may be the next number after b: where the outline fits, each corner is kept inside)
        return [(min(max(q[0] + dx, b[0]), b[2]) if fits[0] else q[0] + dx,
                 min(max(q[1] + dy, b[1]), b[3]) if fits[1] else q[1] + dy) for q in pts]

    def _snapshot(self):
        """The corners as they are, for Escape while a press holds something."""
        return (list(self._pts), self._closed, self._last)

    def _hold(self, k, x, y, click=None, ends=False, undo=None):
        """A press at (x, y) takes hold of corner ``k``: dragged, it keeps its place under the
        pointer; ``click``: what the press does if it is only a click (the class's ``_drag``);
        ``ends``: it is a getpts double click's second press, which ends the selection unless the
        corner is dragged; ``undo``: the corners before the press (default: as they are)."""
        q = self._pts[k]
        self._drag = {"k": k, "off": (q[0] - x, q[1] - y), "press": (x, y), "moved": False,
                      "click": click, "ends": ends, "undo": undo or self._snapshot()}

    def _drag_to(self, x, y):
        g = self._drag
        whole = g.get("whole")
        if not g["moved"] and self._px((x, y), g["press"]) >= CLICK_PX:
            g["moved"] = True
            if whole is None and g["k"] is None:        # an edge: the drag takes a new corner out of it
                g["k"] = g["edge"] + 1
                self._pts.insert(g["k"], g["q"])
        if g["moved"] and whole is not None:            # the whole outline, from where it was pressed
            self._pts = self._shifted(whole, x - g["press"][0], y - g["press"][1])
        elif g["moved"]:
            self._pts[g["k"]] = self._inside(x + g["off"][0], y + g["off"][1])

    def _let_go(self) -> bool:
        """End the hold: the release, or an event that shows the release was not seen. A drag is
        over; a click does what its press was for. True if that finished the tool (getpts'
        double click)."""
        g, self._drag = self._drag, None
        if g is None:
            return False
        if g["moved"]:
            self._last = ("edit", g["k"])
        elif g["ends"]:
            self._finish(points=list(self._pts))
            return True
        elif g["click"] == "append":                    # getpts: a point at the click, at the end
            self._pts.append(g["press"])
            on_edge = g["k"] is None and self._kind == "polygon"
            self._last = ("edge" if on_edge else "append", len(self._pts) - 1)
        elif g["click"] == "close":
            self._last = ("close", 0) if self._close() else ("corner", 0)
        elif g["click"] == "corner":
            self._last = ("corner", g["k"])
        return False

    def _close(self) -> bool:
        """Close a polygon's outline (three corners at least); True if this closed it."""
        if self._kind == "polygon" and len(self._pts) > 2 and not self._closed:
            self._closed = True
            return True
        return False

    def _press_outline(self, x, y, button, shift):
        """A press of the polygon / line tools (module docstring, "Editing")."""
        if self._let_go():                              # (something was still held: its release was not seen)
            return
        poly = self._kind == "polygon"
        hit = self._hit(x, y)
        on_corner = hit is not None and hit[0] == "node"
        before = self._snapshot()
        if self.method == "roipoly":
            final = button != 1                         # roipoly: the right button closes; shift is nothing to it
        else:                                           # getpts: a shift- or right-click is the final point;
            final = (button != 1 or shift) and self.method != "getptsNoDoubleClick"   # ... NoDoubleClick: a click
        if final:
            self._last = None
            if self.method == "roipoly":
                self._close()                           # (without a new vertex)
            else:
                if not self._closed and not (poly and on_corner):
                    self._pts.append((x, y))            # (a polygon's corner under the click is the final point)
                self._finish(points=list(self._pts))
        elif self._closed:                              # its corners and edges take a press; its inside,
            if on_corner:                               # dragged, moves it all
                self._hold(hit[1], x, y, click="corner")
            elif hit is not None:
                self._pts.insert(hit[1] + 1, hit[2])
                self._hold(hit[1] + 1, x, y, undo=before)
            elif self.editable and self._contains(x, y):
                self._drag = {"k": None, "whole": list(self._pts), "off": (0.0, 0.0), "press": (x, y),
                              "moved": False, "click": None, "ends": False, "undo": before}
            self._last = ("edit", None) if hit is not None else None
        elif on_corner:                                 # a line may come back to a point; a polygon's first
            click = "append" if not poly else "close" if hit[1] == 0 else "corner"     # corner closes it
            self._hold(hit[1], x, y, click=click)
        elif hit is not None:                           # an edge: dragged, a corner of it; clicked, one at the end
            q = hit[2]
            self._drag = {"k": None, "edge": hit[1], "q": q, "off": (q[0] - x, q[1] - y), "press": (x, y),
                          "moved": False, "click": "append", "ends": False, "undo": before}
        else:                                           # a new corner at the end (getpts)
            self._pts.append((x, y))
            self._last = ("append", len(self._pts) - 1)
            if self.editable:
                self._hold(len(self._pts) - 1, x, y, undo=before)
        self._update_hot()

    def _under_pointer(self):
        """The corner Backspace takes: the one under the pointer -- while the outline is drawn the
        last one if it is in reach too (getpts' Backspace; where a line came back to a point, the
        point just added) --, or None."""
        c = self._cursor
        hit = self._hit(*c) if c is not None else None
        if hit is None or hit[0] != "node":
            return None
        last = len(self._pts) - 1
        if not self._closed and self._px(c, self._pts[last]) <= PICK_PX:
            return last
        return hit[1]

    def _remove_corner(self, nudged=None):
        """Backspace / Delete (module docstring, "Editing"). ``nudged``: the corner the arrow keys
        were moving (it is shown as the one under the pointer, though it may have left it)."""
        if self.moving:                                 # (the whole outline is held: no corner is meant)
            return
        g, self._drag = self._drag, None
        k = None
        if g is not None:
            if g["moved"] or g["ends"]:                 # the corner dragged (or held by a double click's
                k = g["k"]                              # second press: its click is not done)
            else:
                self._drag = g
                self._let_go()                          # a click still held: done first, as its release does
        if k is None:
            k = nudged if nudged is not None else self._under_pointer()
            if k == 0 and self._closed and self._last == ("close", 0):
                k = None                                # on the first corner, right after the click that
        if k is not None:                               # closed the outline: that click is undone
            del self._pts[k]
        elif self._closed:
            self._closed = False                        # away from the corners: the outline opens again
        elif self._pts:
            del self._pts[-1]                           # getpts: the last one
        if len(self._pts) < 3:
            self._closed = False
        if not self._pts and self.descriptor == "freehand":
            self._kind = None                           # (its outline is gone: the next press traces again)
        self._last = None
        self._update_hot()

    # -- events -----------------------------------------------------------------------------
    def move(self, x, y, down=None):
        """The pointer moved to (x, y). ``down``: whether the left button is held -- False lets go
        of what a press holds (its release was not seen); True, or None (not known), and a held
        corner follows the pointer."""
        x, y = float(x), float(y)
        if self._no_place(x, y):
            return
        if (x, y) != self._cursor:
            self._nudged = None                         # (the arrow keys' corner: until the pointer moves)
        self._cursor = (x, y)
        if self.finished:
            return
        if self._trace is not None:                     # a freehand trace under way
            if down is False:
                self._end_trace()                       # (its release was not seen)
            else:
                self._trace_to(x, y)
            return
        if self._stroke is not None:                    # a brush stroke under way
            if down is False:
                self._end_stroke()
            else:
                self._stamp(x, y)
            return
        if self._drag is not None:
            if down is not False:
                self._drag_to(x, y)
                return
            if self._let_go():
                return
        self._update_hot()

    # -- freehand: the trace ---------------------------------------------------------------------
    def _trace_to(self, x, y):
        """The pointer went to (x, y) with the button held: the trace takes the point when it is
        TRACE_PX on from its last one (every other place, without a scale)."""
        p = self._inside(x, y)
        if p != self._trace[-1] and (self._scale() is None or self._px(p, self._trace[-1]) >= TRACE_PX):
            self._trace.append(p)

    def _end_trace(self, x=None, y=None):
        """The trace ends (at (x, y), if given): it becomes a closed polygon -- its points thinned
        (:func:`simplify`) -- and the tool the polygon tool with a closed outline. A click, or a
        trace that encloses nothing (fewer than three points left), is dropped: no outline yet."""
        trace, self._trace = self._trace, None
        if x is not None and self._inside(x, y) != trace[-1]:
            trace.append(self._inside(x, y))
        scale = self._scale()
        pts = simplify(trace, SIMPLIFY_PX if scale else 0.0, scale or (1.0, 1.0))
        if len(pts) > 3 and self._px(pts[-1], pts[0]) < (TRACE_PX if scale else 1e-9):
            pts = pts[:-1]                              # (the trace came back to its start: one corner there)
        xs, ys = [q[0] for q in trace], [q[1] for q in trace]
        extent = self._px((min(xs), min(ys)), (max(xs), max(ys)))
        sx, sy = scale or (1.0, 1.0)                    # what the outline encloses, in screen pixels squared: a
        area = 0.5 * abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1]))) * sx * sy
        if (len(pts) < 3 or extent < (CLICK_PX if scale else _DRAG_MIN)      # stroke out and back along one line
                or area <= extent * (SIMPLIFY_PX if scale else 0.0) / 2):   # encloses nothing, whatever its corners
            return
        self._pts, self._closed, self._kind = pts, True, "polygon"
        self._last = ("edit", None)
        self._update_hot()

    # -- brush: the strokes ------------------------------------------------------------------------
    def _stamp(self, x, y):
        """The brush goes on to (x, y): the pixels whose centres are within ``radius`` of the way
        from where it was -- and inside ``bounds`` -- are the stroke's."""
        g = self._stroke
        (x0, y0), r = g[2], float(self.radius)
        g[2] = (x, y)
        lo = [int(np.floor(min(a, b) - r)) for a, b in ((x0, x), (y0, y))]
        hi = [int(np.ceil(max(a, b) + r)) for a, b in ((x0, x), (y0, y))]
        b = self.bounds
        if b is not None:
            lo = [max(lo[0], int(np.ceil(b[0]))), max(lo[1], int(np.ceil(b[1])))]
            hi = [min(hi[0], int(np.floor(b[2]))), min(hi[1], int(np.floor(b[3])))]
        if hi[0] < lo[0] or hi[1] < lo[1]:
            return
        gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1, dtype=float), np.arange(lo[1], hi[1] + 1, dtype=float))
        dx, dy = x - x0, y - y0
        len2 = dx * dx + dy * dy
        t = np.clip(((gx - x0) * dx + (gy - y0) * dy) / len2, 0.0, 1.0) if len2 > 0 else 0.0
        near = (gx - x0 - t * dx) ** 2 + (gy - y0 - t * dy) ** 2 <= r * r + 1e-9
        g[1].update(zip(gx[near].tolist(), gy[near].tolist()))
        self._painted = None

    def _end_stroke(self):
        """The stroke under way is done: kept if it changed what is painted (Backspace takes back
        a stroke that can be seen)."""
        g, self._stroke = self._stroke, None
        self._painted = None
        if g is not None and g[1]:
            before = set(self._selection())
            if (g[1] - before) if g[0] > 0 else (g[1] & before):
                self._strokes.append((g[0], g[1]))
                self._painted = None

    def _selection(self) -> list:
        """The pixels painted, [(x, y)] sorted: every stroke's in turn added or (unpainting) taken
        away, the one under way too."""
        if self._painted is None:
            sel: set = set()
            for sign, pixels in self._strokes + ([(self._stroke[0], self._stroke[1])] if self._stroke else []):
                sel = (sel | pixels) if sign > 0 else (sel - pixels)
            self._painted = sorted(sel)
        return self._painted

    def leave(self):
        """The pointer left the image: nothing is under it any more (what a press holds stays held)."""
        if self.finished or self._drag is not None:
            return
        self._cursor = None
        self._hot = None

    def _no_place(self, x, y) -> bool:
        """(x, y) is no place (not finite), for the freehand and brush tools: the event is dropped."""
        return self.descriptor in ("freehand", "brush") and not (np.isfinite(x) and np.isfinite(y))

    def press(self, x, y, button: int = 1, alt: bool = False, shift: bool = False):
        if self.finished:
            return
        x, y = float(x), float(y)
        if self._no_place(x, y):
            return
        self._cursor = (x, y)
        self._press_pos = (x, y)
        self._nudged = None
        d = self.descriptor
        if d == "rectangle":
            if button != 1:
                return
            if not self._pts:
                self._pts = [(x, y)]
            else:
                self._finish(region=[self._pts[0], (x, y)])
        elif d == "freehand" and self._kind is None:
            if self._trace is not None:                 # (a trace whose release was not seen: it ends)
                self._end_trace()
                if self._kind is not None:
                    self._press_outline(x, y, button, shift)
                    return
            if button == 1:
                self._trace = [self._inside(x, y)]
        elif self._kind is not None:
            self._press_outline(x, y, button, shift)
        elif d == "brush":
            self._end_stroke()                          # (one whose release was not seen)
            if button != 1:
                self._finish(selected=list(self._selection()))      # the finishing click is not used
                return
            self._stroke = [-1 if alt else 1, set(), (x, y)]
            self._stamp(x, y)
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
        if self._held is not None:                      # a vertex is carried: the click puts it down here
            self._verts[self._held[0]] = int(vertex)
            self._held = None
            return
        self._verts.append(int(vertex))
        if alt or shift or button != 1:
            self._finish(vertices=list(self._verts))

    def hover_vertex(self, vertex: int) -> bool:
        """Surface polygon: the pointer is over ``vertex`` (negative: off the surface). A vertex
        picked up goes with it. True if the vertices changed."""
        if self.finished or self.descriptor != "surface polygon":
            return False
        self._hover = int(vertex) if vertex >= 0 else None
        if self._held is None or self._hover is None or self._verts[self._held[0]] == self._hover:
            return False
        self._verts[self._held[0]] = self._hover
        return True

    def pick_up(self, k: int) -> bool:
        """Surface polygon: pick up boundary vertex number ``k`` (0-based, in ``vertices``): it
        goes with the pointer (``hover_vertex``) until the next click puts it down. True if it
        was picked up (False: no such vertex, or one is carried already)."""
        if (self.finished or self.descriptor != "surface polygon" or self._held is not None
                or not 0 <= int(k) < len(self._verts)):
            return False
        self._held = (int(k), self._verts[int(k)])
        if self._hover is not None:
            self._verts[int(k)] = self._hover
        return True

    def release(self, x, y):
        """The button's release: lets go of what a polygon's / line's press holds (a drag is over, a
        click does what the press was for); press-drag-release completes a rectangle."""
        if self.finished:
            return
        x, y = float(x), float(y)
        if self._no_place(x, y):
            x, y = self._cursor or (0.0, 0.0)           # (the button is up all the same: where the pointer was)
        if self._trace is not None:
            self._cursor = (x, y)
            self._end_trace(x, y)
            return
        if self._stroke is not None:
            self._cursor = (x, y)
            self._stamp(x, y)
            self._end_stroke()
            return
        if self._drag is not None:
            self._drag_to(x, y)
            self._cursor = (x, y)
            if not self._let_go():
                self._update_hot()
            return
        if self.descriptor != "rectangle" or not self._pts or self._press_pos is None:
            return
        p0 = self._pts[0]
        # only a drag that started at the first corner (the press that created it)
        if np.hypot(self._press_pos[0] - p0[0], self._press_pos[1] - p0[1]) < 1e-9 and \
                np.hypot(x - p0[0], y - p0[1]) > _DRAG_MIN:
            self._finish(region=[p0, (x, y)])

    def double_click(self, x, y, alt: bool = False, shift: bool = False):
        """The second press of a double click (Qt sends it in place of a press; the first click
        came as a ``press`` and a ``release``). Module docstring, "The double click"."""
        if self.finished:
            return
        if self._kind is None:
            if self.descriptor in ("freehand", "brush"):    # their second press is a press: a trace, a stroke
                self.press(x, y, alt=alt, shift=shift)      # (with its keys: Alt unpaints)
            return
        x, y = float(x), float(y)
        self._nudged = None
        if self.method == "getptsNoDoubleClick":
            self.press(x, y)                            # two single clicks
            return
        if self._let_go():                              # (the release of the click before was not seen)
            return
        last, self._last = self._last, None             # what the first click of this double click did
        did = None if last is None else last[0]
        self._cursor = (x, y)
        hit = self._hit(x, y)
        corner = hit[1] if hit is not None and hit[0] == "node" else None
        # getpts' double click, whose first click added the final point: a line's always; a
        # polygon's when that click added a corner at the end on free ground, was on the last
        # corner or closed the outline (or there was none) -- on an older corner or an edge, and
        # after a drag, it is two clicks
        final = (self._kind == "line" or did in (None, "append", "close")
                 or last == ("corner", len(self._pts) - 1))
        ends = False
        if self._closed and did == "edit":              # after a drag (a corner's, the whole outline's) or an
            self._press_outline(x, y, 1, False)         # arrow key it is two clicks: this one a press
            return
        if self._closed and did != "close":             # a closed outline: accepted away from it
            if self._away(x, y):
                self._finish(points=list(self._pts))
                return
        elif self.method == "roipoly":
            if final:
                self._close()                           # (the first click added the last corner)
        elif final:                                     # getpts: the selection ends -- at the release, unless
            if corner is None:                          # the corner under the press is dragged
                self._finish(points=list(self._pts))
                return
            ends = True
        if corner is not None:                          # the corner under the press is held
            self._hold(corner, x, y, click="corner", ends=ends)
        self._update_hot()

    def nudge(self, dx, dy) -> bool:
        """The arrow keys: move the corner that is held or under the pointer -- else the whole
        outline -- by (dx, dy) screen pixels, to the right and down, inside ``bounds``. The first
        press says which, and the following ones move the same until the pointer moves (a corner
        nudged leaves the pointer). Polygons and lines with a ``scale``; True if something moved."""
        scale = self._scale()
        if self.finished or scale is None or self._kind is None or not self._pts:
            return False
        ux, uy = float(dx) / scale[0], float(dy) / scale[1]
        if not (np.isfinite(ux) and np.isfinite(uy)):
            return False
        g, before = self._drag, list(self._pts)
        if g is not None and g.get("whole") is None:
            if g["k"] is None:                          # an edge held: the arrows take its corner out
                g["k"] = g["edge"] + 1
                self._pts.insert(g["k"], g["q"])
            k = g["k"]
            q = self._pts[k]
            self._pts[k] = self._inside(q[0] + ux, q[1] + uy)
            g["off"] = (g["off"][0] + self._pts[k][0] - q[0], g["off"][1] + self._pts[k][1] - q[1])
            if self._pts != before:
                g["moved"] = True                       # (no click any more: the corner was moved)
        elif g is not None:                             # the whole outline held: from where it now is
            now = self._shifted(self._pts, ux, uy)
            g["moved"] = g["moved"] or now != self._pts
            shift = (now[0][0] - self._pts[0][0], now[0][1] - self._pts[0][1])
            g["whole"] = [(q[0] + shift[0], q[1] + shift[1]) for q in g["whole"]]
            self._pts = now
        else:
            if self._nudged is None:
                hot = self._hot
                self._nudged = hot[1] if hot is not None and hot[0] == "node" else "all"
            if self._nudged == "all":
                self._pts = self._shifted(self._pts, ux, uy)
            else:
                q = self._pts[self._nudged]
                self._pts[self._nudged] = self._inside(q[0] + ux, q[1] + uy)
            self._last = ("edit", None)
            self._update_hot()                          # (what is under the pointer now)
        return self._pts != before

    #: the arrow keys' names for :meth:`key`, and what each moves by (screen pixels; ten with Shift)
    ARROWS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}

    def key(self, name: str):
        n = name.lower()
        if self.finished:
            return
        if n in self.ARROWS or (n.startswith("shift+") and n[6:] in self.ARROWS):
            dx, dy = self.ARROWS[n.split("+")[-1]]
            step = 10 if n.startswith("shift+") else 1
            self.nudge(dx * step, dy * step)
            return
        nudged, self._nudged = self._nudged, None
        if n == "escape":
            if self._drag is not None:                  # the press that holds something is undone
                (self._pts, self._closed, self._last), self._drag = self._drag["undo"], None
                self._pts = list(self._pts)
                self._update_hot()
            elif self._held is not None:                # the surface vertex carried goes back
                self._verts[self._held[0]] = self._held[1]
                self._held = None
            elif self._trace is not None:               # the trace under way is dropped
                self._trace = None
            elif self._stroke is not None:              # ... the stroke
                self._stroke = self._painted = None
            else:
                self.cancelled = True
                self._hot = None
        elif n in ("enter", "return"):
            if self._trace is not None:
                self._end_trace()                       # (the trace as it is: an outline, or none yet)
            if self._kind is not None:
                if self._drag is not None and not self._drag["moved"] and self._let_go():
                    return                              # (a click still held is done first: it ended the tool)
                self._finish(points=list(self._pts))
            elif self.descriptor == "single voxels":
                self._finish(selected=list(self._sel))
            elif self.descriptor == "brush":
                self._end_stroke()
                self._finish(selected=list(self._selection()))
        elif n in ("backspace", "delete"):
            if self._kind is not None and self._pts:
                self._remove_corner(nudged if isinstance(nudged, int) else None)
            elif self.descriptor == "surface polygon" and self._verts:
                if self._held is not None:              # the vertex carried, else the last one
                    del self._verts[self._held[0]]
                    self._held = None
                else:
                    self._verts.pop()
            elif self._stroke is not None:              # brush: the stroke under way, else the last one
                self._stroke = self._painted = None
            elif self._strokes:
                self._strokes.pop()
                self._painted = None
        elif n in ("[", "]") and self.descriptor == "brush":
            radii = [r for r in BRUSH_RADII if (r > self.radius if n == "]" else r < self.radius)]
            if radii:
                self.radius = radii[0] if n == "]" else radii[-1]

    def _finish(self, **result):
        self.result = result
        self.done = True
        self._drag = self._hot = self._nudged = self._trace = self._stroke = self._held = None

    # -- feedback ---------------------------------------------------------------------------
    def preview(self):
        """Shapes to draw while the tool is active: [(points Nx2 (x, y), closed)]. A polygon or
        line runs on to the pointer where a click would add a corner at its end -- not on a
        polygon's corner (a click there adds none), not while a press holds something, nor once
        the outline is closed."""
        out = []
        c = self._cursor
        d = self.descriptor
        if d == "rectangle" and self._pts and c is not None:
            (x1, y1), (x2, y2) = self._pts[0], c
            out.append((np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float), True))
        elif self._trace is not None:                   # a freehand trace: closed, as its release leaves it
            if len(self._trace) > 1:
                out.append((np.array(self._trace, float), len(self._trace) > 2))
        elif self._kind is not None and self._pts:
            on_corner = self._kind == "polygon" and self._hot is not None and self._hot[0] == "node"
            band = (c is not None and not self.finished and not self._closed
                    and self._drag is None and not on_corner)
            pts = list(self._pts) + ([c] if band else [])
            out.append((np.array(pts, float), self._kind == "polygon" and len(pts) > 2))
        elif d == "single voxels":
            for (x, y) in self._sel:                    # the voxel outlines of drawROI ('w' squares)
                out.append((np.array([[x - .5, y - .5], [x + .5, y - .5], [x + .5, y + .5], [x - .5, y + .5]]), True))
        elif d == "brush" and c is not None and not self.finished:      # the brush's reach around the pointer
            a = np.linspace(0, 2 * np.pi, 33)[:-1]
            out.append((np.column_stack([c[0] + self.radius * np.cos(a), c[1] + self.radius * np.sin(a)]), True))
        return out

    def pending(self):
        """What ``draw_roi`` would be given if the tool ended now, as its keyword input -- a
        rectangle to the pointer (``region``), a polygon's or line's corners without the rubber
        band (``points``), the voxels toggled (``selected``) --, or None when that would take
        nothing (no second corner, fewer than three corners of a polygon or two of a line, a
        tool whose click decides: 'contiguous', a surface's polygon); a freehand trace as the
        polygon it would become, a brush's pixels painted (``selected``). For the window's
        picture of the pixels inside (roi/draw.py ``pixel_mask``)."""
        d, c = self.descriptor, self._cursor
        if self.finished:
            return None
        if d == "rectangle" and self._pts and c is not None:
            return {"region": [self._pts[0], c]}
        if self._trace is not None:                     # a freehand trace: the polygon its release would leave,
            return {"points": list(self._trace)} if len(self._trace) > 2 else None     # before it is thinned
        if self._kind == "polygon" and len(self._pts) > 2:
            return {"points": list(self._pts)}
        if self._kind == "line" and len(self._pts) > 1:
            return {"points": list(self._pts)}
        if d == "single voxels" and self._sel:
            return {"selected": list(self._sel)}
        if d == "brush" and self._selection():
            return {"selected": list(self._selection())}
        return None

    def handles(self):
        """The corners to draw as handles while a polygon or line can be edited: ``{'points': N x 2
        (x, y), 'hot': the number of the corner held or under the pointer (or None), 'insert':
        the point of the edge held or under the pointer where a drag (a click, once the outline
        is closed) would add a corner (or None)}``; None when there is nothing to take hold of
        (no ``scale``, another tool, finished)."""
        if not self.editable or self.finished or not self._pts:
            return None
        g, insert = self._drag, None
        if g is not None:
            insert = g.get("q") if g["k"] is None else None
        elif self._hot is not None and self._hot[0] == "edge":
            insert = self._hot[2]
        return {"points": np.array(self._pts, float), "hot": self.hot_corner, "insert": insert}
