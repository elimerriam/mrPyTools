"""The stage: mrPyTools' own main-window code and image view, run without a display.

A bare ``MainWindow`` (no ``__init__``: the fake PySide6 of tools/sandbox_gl/fakeqt.py has no
widgets worth building) whose view is a real session's and whose ``imageView`` is the real
vispy ImageView drawing offscreen on Mesa (tools/sandbox_gl/fakegl.py). The window's own
methods do the work -- ``refresh`` / ``_draw`` (the display), ``_start_tool``, ``_tool_pointer``,
``_tool_key``, ``_tool_fill`` (the ROI tools), ``draw_roi`` at the end --, fed with the Qt
events the image view's event filter reads. What comes out is the canvas' pixels and what the
window would show beside them: the status bar's hint, the pixel count, the cursor's shape.

The canvas is drawn as on a display of ``scale`` device pixels a point (2: a Retina display),
by telling vispy the physical size, as its Qt backend does there.

Only for the sandbox (Linux, Xvfb, Mesa):  xvfb-run -a python3 -I -B <script>
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tools", "sandbox_gl"))
import fakeqt  # noqa: E402
fakeqt.install()
from PySide6 import QtCore  # noqa: E402  (the fake)

MW = fakeqt.load("mainwindow")
IV = fakeqt.load("imageview")
from mrpytools.core.view import view_get, view_set  # noqa: E402

E = QtCore.QEvent.Type
B = QtCore.Qt.MouseButton
LEFT, RIGHT, MIDDLE = B.LeftButton, B.RightButton, B.MiddleButton
CTRL = QtCore.Qt.KeyboardModifier.ControlModifier


class Flags:
    """Qt flags (buttons, modifiers): ``flags & one`` is true when that one is set."""

    def __init__(self, *held):
        self.held = set(held)

    def __and__(self, other):
        return other in self.held

    def __bool__(self):
        return bool(self.held)


class Point:
    def __init__(self, x, y):
        self._x, self._y = x, y

    def x(self):
        return self._x

    def y(self):
        return self._y

    def isNull(self):
        return self._x == 0 and self._y == 0

    def toPoint(self):
        return self


class QtEvent:
    """A Qt event as ImageView's event filter reads it."""

    def __init__(self, kind, pos=(0, 0), button=None, held=(), mods=(), **more):
        self._kind, self._pos, self._button, self._held, self._mods, self._more = kind, pos, button, held, mods, more
        self.accepted = False

    def type(self):
        return getattr(E, self._kind)

    def position(self):
        return Point(*self._pos)

    def globalPosition(self):
        return Point(*self._pos)

    def button(self):
        return self._button

    def buttons(self):
        return Flags(*self._held)

    def modifiers(self):
        return Flags(*self._mods)

    def accept(self):
        self.accepted = True

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda: self._more[name]


class VispyEvent:
    """vispy's mouse event: its position rounded to whole pixels, Qt's event behind it."""

    def __init__(self, pos, button, native):
        self.pos = (float(round(pos[0])), float(round(pos[1])))
        self.button = button
        self.native = native


class Status:
    """The status bar: its message (the tool's hint) and tooltip."""

    def __init__(self):
        self.message, self.tip = "", ""

    def showMessage(self, text, ms=0):
        self.message = text

    def clearMessage(self):
        self.message = ""

    def currentMessage(self):
        return self.message

    def setToolTip(self, text):
        self.tip = text


class Label:
    """The pixel count's label at the status bar's right end."""

    def __init__(self):
        self.text_, self.shown = "", False

    def setText(self, t):
        self.text_ = t

    def text(self):
        return self.text_

    def show(self):
        self.shown = True

    def hide(self):
        self.shown = False


class Shortcut:
    def __init__(self):
        self.on = False

    def isEnabled(self):
        return self.on

    def setEnabled(self, on):
        self.on = bool(on)


class _Anything:
    """A widget of the window that the display code only tells things."""

    def __getattr__(self, name):
        return lambda *a, **k: False


class _Readout:
    """One of the window's coordinate readouts: keeps the text it is given."""

    def __init__(self, store, key):
        self.store, self.key = store, key

    def setText(self, text):
        self.store[self.key] = str(text)


class _Readouts:
    """The window's readout row (scan, base, third, overlay: a label and a value each)."""

    def __init__(self):
        self.text = {}

    def __getitem__(self, name):
        return _Readout(self.text, name + "Label"), _Readout(self.text, name)


CURSORS = {"CrossCursor": "cross", "OpenHandCursor": "open", "ClosedHandCursor": "closed",
           "SizeAllCursor": "move", "ArrowCursor": "arrow"}


class Stage:
    def __init__(self, v, size=(1120, 840), scale=2):
        self.v, self.size, self.scale = v, (int(size[0]), int(size[1])), int(scale)
        app = MW.QtWidgets.QApplication
        self.buttons = set()                      # the buttons held (the application's say)
        app.mouseButtons = staticmethod(lambda: Flags(*self.buttons))
        for name in ("focusWidget", "activeModalWidget", "activePopupWidget"):
            setattr(app, name, staticmethod(lambda: None))
        IV.QtWidgets.QApplication.mouseButtons = app.mouseButtons
        w = self.w = MW.MainWindow.__new__(MW.MainWindow)
        w.v, w._ui, w._tool, w._picking = v, None, None, None
        w._tool_shortcuts, w._nudge_shortcuts = [Shortcut()], [Shortcut()]
        self.status = Status()
        w.statusBar = lambda: self.status
        self.said = []                            # the window's timed messages
        w.show_message = lambda m, ms=8000: self.said.append(m)
        w.schedule_sync = w.sync = lambda: None
        w.schedule_refresh = self.refresh
        w.isActiveWindow = lambda: True
        w._commands_running, w._clip_sel, w._interrogate = 0, 1, False
        w.clipAcross, w.colorbar = _Anything(), _Anything()
        w._scene_out, w._surface_marks, w._surface_preview = None, (), ()
        w._scene_turned = lambda *a: None
        w._count_label = self.count = Label()
        w._readouts = self.readouts = _Readouts()  # (the coordinates under the pointer: readouts.text)
        self.mods = [False, False]                # Alt / Command, Shift held
        w._tool_modifiers = lambda: tuple(self.mods)
        iv = self.iv = IV.ImageView()
        self._scaled = set()                      # (the canvases told their size)
        self._hidpi(iv.canvas, self.size)
        self.cursor_name = "arrow"                # the window's cursor over the image, and the canvas' own
        self.native_cursor = None                 # (the hand of a pan)
        iv.setCursor = self._set_cursor
        iv.canvas.native.setCursor = lambda c: setattr(self, "native_cursor", CURSORS.get(repr(c).split(".")[-1], "arrow"))
        iv.canvas.native.unsetCursor = lambda: setattr(self, "native_cursor", None)
        iv.canvas.native.mapFromGlobal = lambda p: p
        w.imageView = iv
        for sig in (IV.ImageView.pointer, IV.ImageView.view_changed, IV.ImageView.mouse_pixel,
                    IV.ImageView.clicked, IV.ImageView.scroll_unused, IV.ImageView.surface_pointer):
            sig._slots.clear()
        iv.pointer.connect(w._tool_pointer)
        iv.view_changed.connect(w._view_changed)
        iv.surface_pointer.connect(w._surface_pointer)
        iv.scroll_unused.connect(lambda: self.said.append(
            "Zoom: a pinch, a scroll with Command held, or View > Zoom In (a scroll moves the zoomed image)"))
        self.pixel = (0, 0)                       # the image pixel under the pointer (row, column)
        iv.mouse_pixel.connect(lambda r, c: setattr(self, "pixel", (r, c)))
        self.drawn = []                           # what draw_roi was given
        real = MW.draw_roi
        MW.draw_roi = lambda v, d, sgn, **r: (self.drawn.append((d, sgn, r)), real(v, d, sgn, **r))[1]
        MW.RC.cmd_new_roi = self._new_roi
        self.new_roi = {"name": None, "color": "black"}
        self.pos = (self.size[0] * 0.5, self.size[1] * 0.5)
        self.memo = {}                            # what one scene leaves for a later one
        self.refresh()

    # -- the canvas ---------------------------------------------------------------------------------
    def _hidpi(self, canvas, size):
        """``size`` points drawn on ``scale`` times as many device pixels (pixel_scale: scale)."""
        canvas.size = size
        scale = self.scale
        backend = canvas._backend
        backend._vispy_get_physical_size = lambda: (size[0] * scale, size[1] * scale)

    def _set_cursor(self, c):
        self.cursor_name = CURSORS.get(repr(c).split(".")[-1], "arrow")

    @property
    def cursor(self):
        """The cursor's shape over the image: 'arrow', 'cross', 'open', 'closed' or 'move'."""
        return self.native_cursor or self.cursor_name

    def refresh(self):
        MW.MainWindow.refresh(self.w)

    def frame(self):
        """The image area's pixels: (height * scale, width * scale, 3) uint8."""
        iv = self.iv
        surface = iv.surface is not None and iv.stack.currentWidget() is iv.surface
        canvas = iv.surface.canvas if surface else iv.canvas
        if surface and id(canvas) not in self._scaled:
            self._hidpi(canvas, self.size)
            self._scaled.add(id(canvas))
        return np.ascontiguousarray(canvas.render()[..., :3])

    # -- what the window says -----------------------------------------------------------------------
    @property
    def hint(self):
        return self.status.message

    @property
    def count_text(self):
        return self.count.text_ if self.count.shown else ""

    def _new_roi(self, v):
        from mrpytools.roi import ops
        return ops.new_roi(v, name=self.new_roi["name"], color=self.new_roi["color"])

    # -- the pointer --------------------------------------------------------------------------------
    def xy(self, x, y):
        """Image coordinates (x = column, y = row; pixel centres at whole numbers) -> the canvas' point."""
        return self.iv.canvas_xy(x, y)

    def _qt(self, kind, button=None, **more):
        iv, pos = self.iv, self.pos
        held = tuple(self.buttons)
        mods = tuple(more.pop("mods", ()))
        ev = QtEvent(kind, pos, button, held, mods, **more)
        used = iv.eventFilter(None, ev)
        if not used:
            vb = {LEFT: 1, RIGHT: 2, MIDDLE: 3}.get(button, 1)
            if kind == "MouseButtonPress":
                iv._on_press(VispyEvent(pos, vb, ev))
            elif kind == "MouseButtonRelease":
                iv._pointer("release", iv._event_pos(VispyEvent(pos, vb, ev)), vb)
            elif kind == "MouseButtonDblClick":
                iv._pointer("double", iv._event_pos(VispyEvent(pos, vb, ev)), vb)
            elif kind == "MouseMove":
                iv._on_move(VispyEvent(pos, None, ev))
        return used

    def on_surface(self):
        """The surface display is on screen (its own page: the pointer picks vertices there)."""
        iv = self.iv
        return iv.surface is not None and iv.stack.currentWidget() is iv.surface

    def move(self, pos):
        """The pointer goes to the canvas' point ``pos`` (with the buttons held as they are)."""
        self.pos = (float(pos[0]), float(pos[1]))
        if self.on_surface():
            self.vertex = self.iv.pick_surface_vertex(self.pos)
            self.w._surface_pointer("move", self.vertex, 1)
            return True
        return self._qt("MouseMove")

    def press(self, button=LEFT, double=False):
        if self.on_surface():                     # (a click: the scene's handler gives the vertex)
            self.vertex = self.iv.pick_surface_vertex(self.pos)
            self.w._surface_pointer("press", self.vertex, 2 if button == RIGHT else 1)
            return True
        self.buttons.add(button)
        return self._qt("MouseButtonDblClick" if double else "MouseButtonPress", button)

    def release(self, button=LEFT):
        if self.on_surface():
            return True
        self.buttons.discard(button)
        return self._qt("MouseButtonRelease", button)

    # -- the menus' items ---------------------------------------------------------------------------
    def start(self, descriptor, sgn=1, create=False, name=None, color="black"):
        """ROI > Create / Add / Subtract > <tool> (a new ROI gets ``name`` and ``color``, which the
        program asks for in a dialog)."""
        self.new_roi = {"name": name, "color": color}
        self.w._start_tool(descriptor, sgn, create=create)

    def base(self, name):
        """The base popup: the base ``name``."""
        view_set(self.v, "curBase", view_get(self.v, "baseNum", name))
        self.refresh()
        if self.on_surface():
            self.frame()                          # (the surface's canvas gets its size: picking needs it)

    # -- the surface display --------------------------------------------------------------------------
    def _mesh(self):
        """The surface's mesh as drawn: (the drawn item, its points rows x columns x 3)."""
        d = self.iv.surface.drawer._drawn[0]
        rows, cols = self.world.mesh_shape
        return d, np.asarray(d.points, float).reshape(rows, cols, 3)

    def vertex_xy(self, r, c):
        """The canvas' point of the mesh's vertex at row ``r``, column ``c`` (0-based) of the
        grid it was made from (world.py: every second pixel of the flat map)."""
        d, pts = self._mesh()
        q = np.asarray(d.visual.get_transform("visual", "canvas").map(pts[int(r), int(c)]), float)
        return float(q[0] / q[3]), float(q[1] / q[3])

    def face_surface(self, fill=0.66):
        """Turn the surface to face the viewer -- the Rotate and Tilt sliders: the angles at which
        the flat map's left-to-right and bottom-to-top run the same way on the screen -- and come
        closer (the scroll wheel on a surface): returns (rotate, tilt)."""
        from mrpytools.gui.mainscene import rotate_tilt_from_camera
        dr = self.iv.surface.drawer
        cam = dr.cam
        d, pts = self._mesh()
        rows, cols = pts.shape[:2]
        c = pts[rows // 2, cols // 2]
        eu = pts[rows // 2, cols // 2 + 6] - pts[rows // 2, cols // 2 - 6]
        es = pts[rows // 2 - 6, cols // 2] - pts[rows // 2 + 6, cols // 2]

        def score(az, el):
            cam.azimuth, cam.elevation = az, el
            q = np.asarray(d.visual.get_transform("visual", "canvas").map(np.array([c, c + eu, c + es])), float)
            q = q[:, :2] / q[:, 3:4]
            return (q[1] - q[0])[0] / np.linalg.norm(eu) - (q[2] - q[0])[1] / np.linalg.norm(es)
        _, az, el = max((score(a, e), a, e) for a in range(-180, 180, 10) for e in range(-80, 81, 10))
        _, az, el = max((score(a, e), a, e) for a in range(az - 10, az + 11, 2)
                        for e in range(max(-88, el - 10), min(88, el + 10) + 1, 2))
        rot, tilt = rotate_tilt_from_camera(az, el)
        view_set(self.v, "rotate", rot)
        view_set(self.v, "tilt", tilt)
        self.refresh()
        cam.scale_factor = cam.scale_factor * fill
        return rot, tilt

    def turn(self, azimuth=0.0, elevation=0.0):
        """The surface turned by these angles (degrees), as a drag turns it."""
        cam = self.iv.surface.drawer.cam
        cam.azimuth = cam.azimuth + azimuth
        cam.elevation = cam.elevation + elevation

    def select_roi(self, name):
        view_set(self.v, "currentROI", view_get(self.v, "roiNum", name))
        self.refresh()

    def show_rois(self, mode):
        """ROI > Show > ..."""
        view_set(self.v, "showROIs", mode)
        self.refresh()

    def alpha(self, value):
        """The Alpha slider: the overlay's opacity (0: the anatomy alone)."""
        view_set(self.v, "alpha", float(value))
        self.refresh()

    def depth(self, lo, hi):
        """The cortical depth sliders of a flat map or surface: the depths shown."""
        view_set(self.v, "corticalMinDepth", float(lo))
        view_set(self.v, "corticalMaxDepth", float(hi))
        self.refresh()

    def slice(self, k):
        """The slice slider."""
        view_set(self.v, "curSlice", int(k))
        self.refresh()

    def zoom(self, factor=None):
        """View > Zoom In / Out (``factor``) / Zoom to Fit (None)."""
        self.w._zoom_image(factor)

    def wheel(self, notches=0.0, pixels=(0, 0), phase="NoScrollPhase", command=False):
        return self._qt("Wheel", pixelDelta=Point(*pixels), angleDelta=Point(0, int(round(notches * 120))),
                        phase=getattr(QtCore.Qt.ScrollPhase, phase), inverted=False,
                        mods=(CTRL,) if command else ())

    def pinch(self, value):
        return self._qt("NativeGesture", gestureType=QtCore.Qt.NativeGestureType.ZoomNativeGesture, value=value)

    def key(self, name):
        """A key of the ROI tools: 'enter', 'escape', 'backspace', 'left' ..., 'shift+left' ...,
        '[', ']', 'm', 'f'."""
        if name == "f":
            self.w._toggle_fill()
        else:
            self.w._tool_key(name)

    def space(self, down):
        """Space pressed or released over the image (the window's key filter)."""
        ev = QtEvent("KeyPress" if down else "KeyRelease", key=QtCore.Qt.Key.Key_Space, isAutoRepeat=False)
        return self.w._pan_key_event(ev)
