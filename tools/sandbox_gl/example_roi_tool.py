"""The ROI polygon tool run in the sandbox through the window's own code (fakeqt.py): a bare
MainWindow, a real offscreen ImageView, the mouse events as ImageView gets them -- presses,
releases and double clicks from vispy's canvas events, moves from Qt's event filter.

    timeout 170 xvfb-run -a python3 -I -B tools/sandbox_gl/example_roi_tool.py [picture.png]

It draws a polygon by clicks, drags a corner, drags a new corner out of an edge, closes the
outline on the first corner and accepts it with Return, checking the tool, the handles drawn,
the cursor and the status bar on the way; with a file name it also saves the canvas (the outline
with its handles) as a PNG, if Pillow is there. A smoke test of the logic, not of Qt: the GUI
tests (tests/test_gui.py, "the polygon tool's corners ...") run the same steps on real events.
"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fakeqt  # noqa: E402
fakeqt.install()
import numpy as np  # noqa: E402
from PySide6 import QtCore  # noqa: E402  (the fake)

MW = fakeqt.load("mainwindow")
IV = fakeqt.load("imageview")
import mrpytools.core.view as CV  # noqa: E402


class Status:
    def __init__(self):
        self.messages = []

    def showMessage(self, text, ms=0):
        self.messages.append(text)

    def clearMessage(self):
        self.messages.append(None)

    def setToolTip(self, text):                 # (the hint in full, for a pointer on the bar)
        self.tip = text


def bare_window(shape=(60, 80), size=(480, 360)):
    """A MainWindow without __init__: what the ROI tools' methods read, an ImageView showing a
    ``shape`` image on a ``size`` canvas, the view's answers and draw_roi stubbed."""
    w = MW.MainWindow.__new__(MW.MainWindow)
    w.v, w._ui, w._tool, w._picking, w._tool_shortcuts = object(), None, None, None, []
    w.status = Status()
    w.statusBar = lambda: w.status
    w.show_message = lambda m, ms=8000: w.status.messages.append(m)
    w.schedule_sync = w.schedule_refresh = w.sync = lambda: None
    w._set_surface_preview = lambda *a: None
    iv = IV.ImageView()
    iv.canvas.size = size
    rows, cols = shape
    yy, xx = np.mgrid[0:rows, 0:cols]
    iv.show_image(np.dstack([xx / cols, yy / rows, np.full(shape, 0.4)]), aspect=(1.0, 1.0))
    iv.setCursor = lambda c: setattr(iv, "shown_cursor", c)
    w.imageView = iv
    IV.ImageView.pointer._slots.clear()
    iv.pointer.connect(w._tool_pointer)
    MW.QtWidgets.QApplication.focusWidget = staticmethod(lambda: None)      # (no text field has the keyboard)
    answers = {"curBase": 1, "baseType": 0, "currentROI": 1}
    CV.view_get = MW.view_get = lambda v, what, *a: answers[what]
    MW.L.multi_axis_mode = lambda v: 0
    w.drawn = []
    MW.draw_roi = lambda v, descriptor, sgn, **result: w.drawn.append((descriptor, sgn, result))
    return w


class _Buttons:
    """Qt's buttons of a mouse event: ``buttons & LeftButton`` says whether the left one is held."""

    def __init__(self, left):
        self.left = left

    def __and__(self, other):
        return self.left


class QtMouse:
    """Qt's mouse event as ImageView reads it: type, position, buttons."""

    def __init__(self, pos, left=False, kind="MouseMove"):
        self._pos, self._left, self._kind = pos, left, kind

    def type(self):
        return getattr(QtCore.QEvent.Type, self._kind)

    def position(self):
        return types.SimpleNamespace(x=lambda: self._pos[0], y=lambda: self._pos[1])

    def buttons(self):
        return _Buttons(self._left)


class VispyMouse:
    """vispy's mouse event: its position rounded to whole pixels, Qt's event behind it."""

    def __init__(self, pos, button=1):
        self.pos, self.button, self.native = (round(pos[0]), round(pos[1])), button, QtMouse(pos)


def press(iv, x, y, button=1):
    iv._on_press(VispyMouse(iv.canvas_xy(x, y), button))


def release(iv, x, y):
    iv._pointer("release", iv._event_pos(VispyMouse(iv.canvas_xy(x, y))), 1)


def move(iv, x, y, left=False):
    iv.eventFilter(None, QtMouse(iv.canvas_xy(x, y), left))


def click(iv, x, y):
    press(iv, x, y)
    release(iv, x, y)


def main(picture=None):
    w = bare_window()
    iv = w.imageView
    w._start_tool("polygon", 1, create=False)
    t = w._tool
    assert t.editable and t.method == "getpts", "the window gives the tool its scale"
    assert w.status.messages[-1].startswith("Add: Click the polygon corners")
    for p in ((15, 12), (60, 10), (65, 45), (30, 50)):
        click(iv, *p)
    assert len(t.points) == 4 and iv.handle_count() == 4
    move(iv, 60, 10)
    assert t.hot_corner == 1 and iv.shown_cursor is QtCore.Qt.CursorShape.OpenHandCursor
    press(iv, 60, 10)
    move(iv, 70, 20, left=True)                         # a corner dragged
    release(iv, 70, 20)
    assert np.allclose(t.points[1], (70, 20), atol=1e-6)
    press(iv, 47.5, 47.5)                               # a corner dragged out of an edge
    move(iv, 47.5, 56, left=True)
    release(iv, 47.5, 56)
    assert len(t.points) == 5 and iv.handle_count() == 5
    print("corners:", [tuple(round(c, 2) for c in p) for p in t.points])
    if picture:
        try:
            from PIL import Image
            Image.fromarray(np.ascontiguousarray(iv.canvas.render()[..., :3])).save(picture)
            print("picture:", picture)
        except ImportError:
            print("(no Pillow: no picture)")
    click(iv, 15, 12)                                   # the first corner: closed
    assert t.closed and w.status.messages[-1].startswith("Add: Outline closed")
    points = list(t.points)
    w._tool_key("enter")
    assert w._tool is None and w.drawn == [("polygon", 1, {"points": points})]
    assert not iv.tool_active and iv.handle_count() == 0
    print("accepted: draw_roi got the polygon with", len(points), "corners")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
