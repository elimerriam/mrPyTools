"""What an interrogator does to the main window's image, without Qt: marks drawn over it until
the next redraw, and functions called on mouse moves and clicks over it.

MATLAB draws on the main axes after a redraw (``refreshMLRDisplay(viewNum); hold on;
plot(x,y,'.')`` -- searchForVoxel's dots, which last until the next refreshMLRDisplay clears the
axes) and replaces the figure's mouse callbacks (``set(fignum,'WindowButtonMotionFcn',fn)`` --
searchForVoxel's continuous mode). Here both are per-view state that the window reads; it lives
in ``mlr.interrogator[viewNum]`` (MLR.interrogator{viewNum}, mrInterrogator's state for the view,
which the window resets when Plots > Interrogate Overlay is turned on or off):

* ``'marks'``: an :class:`ImageMarks` -- :func:`mark_image` puts it there; the window's next
  redraw draws it over the image (:func:`marks_to_draw`) and the redraw after that drops it.
* ``'mouseMoveFcn'``: ``fn(coords)``, called by the window on every mouse move over the main
  image after its coordinate readout, with the readout's coordinates (gui/logic.py
  mouse_coords / surface_mouse_coords / multi_mouse_coords: a dict whose 'base' is the base
  voxel under the pointer) or None off the image.
* ``'mouseDownFcn'``: ``fn(coords)``, called on a click over the main image *instead of* the
  interrogator (and of the multi-axis click that moves the cursor), as MATLAB's replaced
  WindowButtonDownFcn.

:func:`set_mouse_functions` installs them, :func:`clear_mouse_functions` removes them (only its
own: ``owner``); gui/logic.py reads them for the window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from ..core.mlr import mlr

__all__ = ["ImageMarks", "mark_image", "marks_to_draw", "current_marks", "clear_marks",
           "set_mouse_functions", "clear_mouse_functions", "mouse_functions"]


@dataclass
class ImageMarks:
    """Marks over the main image.

    * ``points``: n x 2 positions on a 2-D image in its axes units -- x = column, y = row of the
      displayed image, pixel centres at integers (MATLAB's ``plot(x, y, '.')`` on the image) --
      or None;
    * ``vertices``: 0-based vertex numbers of the displayed surface (MATLAB's ``plot3`` there), or
      ();
    * ``color``: RGB 0-1; ``size``: the marker's size in screen pixels (MATLAB's MarkerSize);
    * ``shown``: set when a redraw has drawn them (the next redraw drops them).
    """
    points: Optional[np.ndarray] = None
    vertices: tuple = ()
    color: tuple = (1.0, 1.0, 1.0)
    size: float = 6.0
    shown: bool = False
    owner: Any = field(default=None, compare=False)


def _state(v, create=True):
    from ..core.view import view_get
    vn = view_get(v, "viewNum")
    if vn is None:
        return None
    st = mlr.interrogator.get(vn)
    if not isinstance(st, dict):
        if not create:
            return None
        st = mlr.interrogator[vn] = {}
    return st


def mark_image(v, points=None, vertices=(), color=(1.0, 1.0, 1.0), size=6.0,
               owner=None) -> ImageMarks:
    """Mark ``points`` (n x 2, x = column, y = row) or surface ``vertices`` on the view's main
    image, drawn by the window's next redraw (``mlr.refresh_display`` asks for one) until the
    one after. Replaces marks not yet drawn. Returns the :class:`ImageMarks`."""
    pts = None if points is None else np.asarray(points, dtype=float).reshape(-1, 2)
    marks = ImageMarks(pts, tuple(int(k) for k in vertices),
                       tuple(float(c) for c in np.ravel(color)[:3]), float(size), owner=owner)
    st = _state(v)
    if st is not None:
        st["marks"] = marks
    return marks


def current_marks(v) -> Optional[ImageMarks]:
    """The view's marks (drawn or waiting), or None."""
    st = _state(v, create=False)
    return None if st is None else st.get("marks")


def marks_to_draw(v) -> Optional[ImageMarks]:
    """What the window draws over the image with this redraw (it calls this once per redraw):
    the marks put there since the last redraw, which are then 'shown'; marks an earlier redraw
    showed are dropped (MATLAB's plot on the main axes lasts until the next refreshMLRDisplay)."""
    st = _state(v, create=False)
    marks = None if st is None else st.get("marks")
    if marks is None:
        return None
    if marks.shown:
        st.pop("marks", None)
        return None
    marks.shown = True
    return marks


def clear_marks(v):
    """Remove the view's marks (the next redraw draws none)."""
    st = _state(v, create=False)
    if st is not None:
        st.pop("marks", None)


def set_mouse_functions(v, move: Optional[Callable] = None, down: Optional[Callable] = None,
                        owner=None):
    """Install ``move(coords)`` (every mouse move over the main image) and ``down(coords)`` (a
    click there, instead of the interrogator) on the view's window; ``owner`` tags them for
    :func:`clear_mouse_functions`."""
    st = _state(v)
    if st is None:
        return
    st["mouseMoveFcn"] = move
    st["mouseDownFcn"] = down
    st["mouseFcnOwner"] = owner


def clear_mouse_functions(v, owner=None):
    """Remove the mouse functions -- only if ``owner`` installed them (None: whoever did)."""
    st = _state(v, create=False)
    if st is None:
        return
    if owner is not None and st.get("mouseFcnOwner") is not owner:
        return
    for key in ("mouseMoveFcn", "mouseDownFcn", "mouseFcnOwner"):
        st.pop(key, None)


def mouse_functions(v) -> tuple:
    """``(move, down)``: the mouse functions installed on the view's window (None if not)."""
    st = _state(v, create=False)
    if st is None:
        return None, None
    return st.get("mouseMoveFcn"), st.get("mouseDownFcn")
