"""The image area: what refresh_display() computed, on one of three pages.

* 2-D bases (volumes, flats; page 0, a vispy canvas): the blended RGB image as a texture with
  nearest sampling, image rows going down (MATLAB ``image``), the data aspect ratio of
  refreshMLRDisplay (voxel sizes, rotated), the surface contours of a volume slice
  (displaySurfaceOnVolume) and the ROI outline segments as line visuals over it, optional labels,
  an interrogator's marks and the ROI tools' feedback. The image can be zoomed and moved (the
  port's: mrLoadRet's window has neither) -- "zoom and pan" below.
* Surfaces (a page of its own, made when first shown): the surface display as a plot/scene3d.py
  Scene -- gui/mainscene.py ``surface_scene``: the current surface, the other bases drawn with it,
  its ROIs, and the marks and ROI-tool feedback the window adds (gui/surfpick.py) -- drawn by the
  program's 3-D renderer (gui/sceneview.py SceneView), which also maps the pointer on it to the
  scene's handlers (:meth:`ImageView.surface_handlers`: the picked vertex, as ``surface_pointer``).
* The multi-axis display of a volume (gui/multiview.py; a page of its own).

Zoom and pan of the 2-D image (:meth:`ImageView.zoom_at`, :meth:`ImageView.pan_by`): the view
shows the image ``zoom`` times larger than fitted, around a centre kept inside the image -- a
gui/viewport.py Viewport, which has the arithmetic (and its tests, without a window); both stay
while the same base is shown in the same orientation and size (a slice step, an overlay, a
redraw keep them; another base or orientation shows the whole image again). The mouse wheel
zooms about the pointer, a trackpad's (or Magic Mouse's) scroll moves the image and zooms it
with Command held, a pinch zooms; a drag with the middle button, or with the left one while
Space is held (the window tells: :meth:`ImageView.set_pan_key`), moves it. Everything that maps
the pointer to the image -- the readout, clicks, the ROI tools -- goes through the canvas'
transform, so it follows; after a zoom or a move the readout and an ROI tool are told what is
under the pointer now, as by a move of the mouse, and ``view_changed`` tells the window. The
camera is ImageView's alone to set (gui/cameras.py ImageCamera: no mouse, no key changes it).
"""

from __future__ import annotations

import numpy as np
import vispy

vispy.use(app="pyside6")
from vispy import scene  # noqa: E402
from vispy.visuals.transforms import STTransform  # noqa: E402

from PySide6 import QtCore, QtWidgets  # noqa: E402

from .cameras import ImageCamera  # noqa: E402
from .viewport import ZOOM_PER_SCROLL_PIXEL, ZOOM_STEP, Viewport  # noqa: E402

__all__ = ["ImageView", "image_aspect"]

#: the ROI tools' feedback on the 2-D image (ImageView.set_preview): drawn after everything else
#: on it (vispy draws a scene's visuals by their ``order``, 0 for the others, then as added) --
#: the lines' dark surround, the lines, and over them the corner handles: squares, their sizes in
#: screen pixels, RGBA
PREVIEW_ORDER = 10
SURROUND_COLOR = (0.0, 0.0, 0.0, 0.6)
#: how strongly the pixels an ROI tool would take are tinted (ImageView.set_fill)
FILL_ALPHA = 0.35
HANDLE_PX = 8.0
HANDLE_HOT_PX = 11.0                       # the corner held or under the pointer
HANDLE_FACE = (1.0, 1.0, 1.0, 1.0)
HANDLE_HOT_FACE = (1.0, 0.8, 0.0, 1.0)
HANDLE_INSERT_FACE = (1.0, 0.8, 0.0, 0.55)  # on the edge under the pointer: where it would give a corner
HANDLE_EDGE = (0.0, 0.0, 0.0, 1.0)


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


def _hit_vertex(hit) -> int:
    """The vertex of the current surface under the pointer: a Hit on item 0 of a surface scene
    (gui/mainscene.py: the current surface, the only pickable item), else -1."""
    if hit is None or hit.item != 0 or hit.vertex is None:
        return -1
    return int(hit.vertex)


class ImageView(QtWidgets.QWidget):
    """The 2-D canvas, the surface display and the multi-axis display (module docstring).
    ``mouse_pixel(row, col)`` (1-based, or (0, 0) when off the image) and ``clicked(row, col)``
    signals feed the status line / interrogator."""

    mouse_pixel = QtCore.Signal(int, int)
    clicked = QtCore.Signal(int, int)
    pointer = QtCore.Signal(str, float, float, int)  # ROI tools: kind ('press'|'move'|'drag'|'release'|'double'|
    #                                                 'leave': 'drag' is a move with the left button held,
    #                                                 'leave' the pointer leaving the canvas), x = column,
    #                                                 y = row (MATLAB axes units), button (1 left, 2 right)
    surface_pointer = QtCore.Signal(str, int, int)   # surfaces: kind ('move'|'press'), picked vertex (0-based, -1 =
    #                                                  none), button -- from the surface scene's handlers
    #                                                  (surface_handlers): a move, or a click ('press')
    multi_pixel = QtCore.Signal(int, int, int)      # multi-axis display: (slice_index, row, col)
    multi_clicked = QtCore.Signal(int, int, int)
    view_changed = QtCore.Signal(float)             # the 2-D image was zoomed or moved by the user, or the
    #                                                 canvas resized: its zoom (1 = fitted). Not sent when
    #                                                 show_image shows another image, fitted
    scroll_unused = QtCore.Signal()                 # a trackpad's scroll came while the whole image is shown:
    #                                                 nothing to move (once a scroll; the window says how to zoom)

    def __init__(self, bgcolor=(0.702, 0.702, 0.702), parent=None):
        super().__init__(parent)
        self.canvas = scene.SceneCanvas(keys=None, show=False, bgcolor=bgcolor)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self._bgcolor = tuple(float(c) for c in bgcolor[:3])
        self.multi = None                       # MultiView, created on first use
        self.surface = None                     # SceneView of the surface display, created on first use
        self.stack = QtWidgets.QStackedLayout()
        lay.addLayout(self.stack)
        self.stack.addWidget(self.canvas.native)
        self.view = self.canvas.central_widget.add_view()
        self.cam2d = ImageCamera()              # (no mouse or key handling of its own: the zoom and
        self.view.camera = self.cam2d           #  pan here set its rectangle -- _apply_view)
        self.viewport = Viewport()              # the 2-D image's zoom and place (gui/viewport.py)
        self._pan = None                        # a drag that moves the image: (last position, button)
        self._used = set()                      # the buttons whose press was used up for it: their releases are too
        self._pan_key = False                   # Space is held: a left drag moves the image
        self._inside = False                    # the pointer is over the canvas,
        self._last_pos = None                   # ... its last position there
        self._scroll_said = False               # scroll_unused was sent for the scroll under way
        self.image = scene.visuals.Image(np.zeros((2, 2, 3), np.float32), interpolation="nearest",
                                         clim=(0, 1), parent=self.view.scene)
        self.image.transform = STTransform(scale=(1, 1, 1))
        # vispy's 'translucent' preset enables depth testing: lines at the image's z would be
        # hidden behind it, so 2-D visuals are drawn in order without depth test
        self.image.set_gl_state("translucent", depth_test=False, cull_face=False)
        # the pixels an ROI tool would take, tinted (set_fill): made right after the image, so
        # over it and under everything a redraw adds (the ROI lines, the labels)
        self.fill = scene.visuals.Image(np.zeros((2, 2, 4), np.float32), interpolation="nearest",
                                        clim=(0, 1), parent=self.view.scene)
        self.fill.transform = STTransform(scale=(1, 1, 1))
        self.fill.set_gl_state("translucent", depth_test=False, cull_face=False)
        self.fill.visible = False
        self._fill_mask = None                  # ... the mask shown (None: none)
        self._lines, self._labels, self._contours = [], [], []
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
        self._preview_style = None              # the preview lines' (colour, width)
        self._preview_under = None              # ... and their dark surround (a Line visual, made when first shown)
        self._surround = ([], 1.5)              # ... the lines it lies beside and their width (_set_surround)
        self._handle_marks = None               # the ROI tools' corner handles (a Markers visual, made when first shown)
        self._handles_shown = 0                 # ... and how many are on screen
        self._marks = []                        # interrogator marks (searchForVoxel's dots)
        self.canvas.events.mouse_release.connect(lambda e: self._pointer("release", self._event_pos(e), e.button))
        self.canvas.events.mouse_double_click.connect(lambda e: self._pointer("double", self._event_pos(e), e.button))
        # the zoomed view keeps its zoom and centre when the canvas is resized (after vispy's own
        # handling of the new size)
        self.canvas.events.resize.connect(self._on_resize, position="last")

    @property
    def bgcolor(self) -> tuple:
        """The canvases' background (RGB): the window's colour."""
        return self._bgcolor

    # -- zoom and pan of the 2-D image (module docstring) -------------------------------------------
    def can_zoom(self) -> bool:
        """A 2-D image is on screen (the surface and the multi-axis displays have views of their
        own)."""
        return self._shape != (0, 0) and bool(self.image.visible)

    @property
    def zoom(self) -> float:
        """How many times larger than fitted the 2-D image is shown (1: the whole image)."""
        return self.viewport.zoom

    def zoom_max(self) -> float:
        return self.viewport.zoom_max()

    def _apply_view(self):
        """Give the camera the viewport's rectangle (fitted: the image in the middle, as
        ``set_range(x=(0, w), y=(0, h), margin=0)`` showed it before it could be zoomed), and lay
        out again what is measured in screen pixels: the dark surround of an ROI tool's lines."""
        if not self.can_zoom():
            return
        self.viewport.resize(self.canvas.size)
        rect = self.viewport.rect()
        if rect is None:                                 # (the canvas has no size yet: _on_resize will)
            w, h = self.viewport.extent
            self.cam2d.set_range(x=(0, w), y=(0, h), margin=0)
        else:
            self.cam2d.rect = rect
        if self._surround[0]:                            # (a screen pixel is another piece of the scene now)
            self._set_surround(*self._surround)
        self.canvas.update()

    def _on_resize(self, event=None):
        if self.can_zoom():
            self._apply_view()
            self.view_changed.emit(self.zoom)            # (a screen pixel is another piece of the image now)

    def _view_done(self, changed, buttons=None) -> bool:
        """After a zoom or a move that changed the view: the camera, the listeners, and what is
        under the pointer now (_refresh_pointer; ``buttons``: the event's)."""
        if changed:
            self._scroll_said = False
            self._apply_view()
            self.view_changed.emit(self.zoom)
            self._refresh_pointer(buttons)
        return bool(changed)

    def _refresh_pointer(self, buttons=None):
        """Another piece of the image is under a pointer that did not move: the readout and an
        ROI tool are told, as by a move of the mouse (``buttons``: the buttons held, by the event
        that changed the view; None: by the application)."""
        pos = self._last_pos
        if pos is None or not self._inside:
            return
        self._emit_pixel(pos)
        if buttons is None:
            buttons = QtWidgets.QApplication.mouseButtons()
        self._pointer(self._move_kind(buttons), pos)

    def zoom_at(self, factor, pos=None, buttons=None) -> bool:
        """Zoom the 2-D image by ``factor`` (> 1: in) -- between the fitted image and
        :meth:`zoom_max` -- keeping the image's point under canvas position ``pos`` where it is
        (None: the middle of the view). True if the view changed."""
        return self.can_zoom() and self._view_done(self.viewport.zoom_by(factor, pos), buttons)

    def zoom_fit(self) -> bool:
        """Show the whole image again. True if the view changed. (The camera is given the fitted
        rectangle in any case: the menu's way back, whatever the camera shows.)"""
        if not self.can_zoom():
            return False
        if self._view_done(self.viewport.fit()):
            return True
        self._apply_view()
        return False

    def pan_by(self, dx, dy, buttons=None) -> bool:
        """Move the zoomed image by (dx, dy) screen pixels (to the right, down), as far as it
        goes. True if the view changed."""
        return self.can_zoom() and self._view_done(self.viewport.pan(dx, dy), buttons)

    @property
    def pan_key(self) -> bool:
        return self._pan_key

    def set_pan_key(self, on: bool):
        """Space is held (the window's key filter says so): the pointer shows a hand over the 2-D
        image and a drag with the left button moves it."""
        self._pan_key = bool(on) and self.can_zoom()
        self._pan_cursor()

    def pointer_inside(self) -> bool:
        """The pointer is over the 2-D canvas (its last event there was no Leave)."""
        return self._inside

    def _pan_cursor(self):
        cs = QtCore.Qt.CursorShape
        if self._pan is not None:
            self.canvas.native.setCursor(cs.ClosedHandCursor)
        elif self._pan_key:
            self.canvas.native.setCursor(cs.OpenHandCursor)
        else:
            self.canvas.native.unsetCursor()             # (the window's cursor again: ImageView's own)

    def _pans(self, button) -> bool:
        """A press of ``button`` starts moving the image: the middle button, or the left one while
        Space is held."""
        mb = QtCore.Qt.MouseButton
        return self.can_zoom() and (button == mb.MiddleButton or (button == mb.LeftButton and self._pan_key))

    def _wheel(self, event) -> bool:
        """Qt's wheel event on the 2-D image. A trackpad's or Magic Mouse's scroll -- a gesture:
        its events come with a phase (begin, update, momentum, end) and a distance in pixels --
        moves the image, and zooms it about the pointer with Command held. A wheel's turn -- no
        phase -- zooms about the pointer by ZOOM_STEP a notch (away from the hand: in, with the
        system's scroll direction as it comes), a smooth wheel's part of a notch by its part.
        (Not told apart by the pixels: on macOS Qt gives a wheel's notch a distance in pixels
        too -- its Cocoa plugin's scrollWheel.) True: the event is used up."""
        p = event.position()
        pos = (float(p.x()), float(p.y()))
        self._inside, self._last_pos = True, pos
        pixels, angle, phases = event.pixelDelta(), event.angleDelta(), QtCore.Qt.ScrollPhase
        phase = event.phase()
        if phase == phases.NoScrollPhase:
            notches = min(max(angle.y() / 120.0, -40.0), 40.0)
            self.zoom_at(ZOOM_STEP ** notches, pos, event.buttons())
            return True
        if pixels.isNull():                              # (no pixels given: Qt's 8ths of a degree,
            dx, dy = angle.x() / 2.0, angle.y() / 2.0    #  two a pixel where it derives one from the other)
        else:
            dx, dy = float(pixels.x()), float(pixels.y())
        if event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier:
            self.zoom_at(float(np.exp(ZOOM_PER_SCROLL_PIXEL * min(max(dy, -2000.0), 2000.0))), pos, event.buttons())
        elif not self.pan_by(dx, dy, event.buttons()) and self.zoom == 1.0 and (dx or dy) \
                and not self._scroll_said:
            self._scroll_said = True                     # nothing to move: the window says how to zoom,
            self.scroll_unused.emit()                    # once a scroll
        if phase == phases.ScrollEnd:
            self._scroll_said = False
        return True

    def _gesture(self, event) -> bool:
        """Qt's native gesture on the 2-D image: a pinch zooms about the pointer. (The event's own
        position is the window's -- QTBUG-59595, as vispy's backend notes: the global one is
        mapped. It has no buttons: the application's are asked, for a tool that holds a corner.)"""
        if event.gestureType() != QtCore.Qt.NativeGestureType.ZoomNativeGesture:
            return False
        p = self.canvas.native.mapFromGlobal(event.globalPosition())
        self._inside, self._last_pos = True, (float(p.x()), float(p.y()))
        self.zoom_at(1.0 + float(event.value()), self._last_pos)
        event.accept()                                   # (not accepted, Qt offers a gesture to every parent in turn)
        return True

    # -- ROI tools ---------------------------------------------------------------------------
    def _axes_xy(self, pos):
        """Canvas position -> MATLAB axes units of the image (pixel centres at integers)."""
        x, y = self.canvas.scene.node_transform(self.image).map(pos)[:2]
        return float(x) + 0.5, float(y) + 0.5

    def canvas_xy(self, x, y):
        """MATLAB axes units of the image (x = column, y = row) -> canvas position (logical
        pixels): where the pointer is for a tool's point (x, y)."""
        px, py = self.canvas.scene.node_transform(self.image).imap((float(x) - 0.5, float(y) - 0.5))[:2]
        return float(px), float(py)

    def pixels_per_unit(self):
        """The screen's (logical) pixels per axes unit of the 2-D image, across and down: what
        the ROI tools measure the distance to a corner with (roi/tools.py ``RoiTool.scale``).
        (1, 1) when no 2-D image is on screen."""
        if self._shape == (0, 0) or not self.image.visible:
            return 1.0, 1.0
        (x0, y0), (x1, y1) = self.canvas_xy(1, 1), self.canvas_xy(2, 2)
        sx, sy = abs(x1 - x0), abs(y1 - y0)
        return (sx if np.isfinite(sx) and sx > 0 else 1.0, sy if np.isfinite(sy) and sy > 0 else 1.0)

    def _pointer(self, kind, pos, button=1):
        """A pointer event for the ROI tool (the ``pointer`` signal): the tools' presses, releases
        and double clicks come from vispy's canvas events, their moves from Qt's own MouseMove on
        the canvas widget (eventFilter) -- every move, with or without a button, at Qt's unrounded
        position and with Qt's state of the buttons."""
        if not self.tool_active or self._shape == (0, 0) or not self.image.visible:
            return
        x, y = self._axes_xy(pos)
        self.pointer.emit(kind, x, y, int(button or 1))

    @staticmethod
    def _event_pos(event):
        """The canvas position of a vispy mouse event: Qt's own, which vispy rounds to whole
        pixels (the moves the tools get are Qt's: a corner taken hold of would shift by the
        rounding), else vispy's."""
        try:
            p = event.native.position()
            return float(p.x()), float(p.y())
        except AttributeError:               # (no Qt event behind it: a vispy event made by hand)
            return event.pos

    def _move_kind(self, buttons) -> str:
        """'drag' for a move with the left button among the ``buttons`` held -- unless it is held
        to move the image --, else 'move'. (Qt's state of the buttons: the ``button`` vispy gives
        its move events is that of the press it saw, and it sees none for the second press of a
        double click.)"""
        left = QtCore.Qt.MouseButton.LeftButton
        return "drag" if (buttons & left) and left not in self._used else "move"

    def set_tool_active(self, on: bool):
        self.tool_active = bool(on)
        if not on:
            self.set_preview([])

    def _scene_pixel(self):
        """The size of a screen pixel in the 2-D scene's units, across and down."""
        tr = self.canvas.scene.node_transform(self.view.scene)
        (x0, y0), (x1, y1) = tr.map((0, 0))[:2], tr.map((1, 1))[:2]
        ux, uy = abs(float(x1) - float(x0)), abs(float(y1) - float(y0))
        return (ux if np.isfinite(ux) else 0.0, uy if np.isfinite(uy) else 0.0)

    def set_preview(self, shapes, color=(1.0, 1.0, 1.0), width=1.5, handles=None):
        """Draw ROI-tool feedback: ``shapes`` = [(points Nx2 as (x = column, y = row), closed)];
        ``width`` in pixels (Calculate Distance draws its line 3 wide, as calcDist). The lines
        have a dark surround, a pixel on each side, so that they show on a bright image too.
        ``handles`` (roi/tools.py ``RoiTool.handles``; None for none): the corners a polygon or
        line can be taken hold of, as squares over the lines -- white, the one held or under the
        pointer larger and yellow, and a fainter one on the edge under the pointer, where a drag
        (a click, once the outline is closed) would give a corner. All of it is drawn over
        everything else on the image, also over what a redraw adds while the tool is active."""
        sx, sy = self.image.transform.scale[:2]
        lines = []
        for pts, closed in shapes:
            pts = np.asarray(pts, float)
            if len(pts) < 2:
                continue
            if closed:
                pts = np.vstack([pts, pts[:1]])
            lines.append(np.column_stack([(pts[:, 0] - 0.5) * sx, (pts[:, 1] - 0.5) * sy]).astype(np.float32))
        style = (tuple(color) + (1.0,), float(width))
        if len(lines) == len(self._preview) and style == self._preview_style:
            for ln, pos in zip(self._preview, lines):     # (a tool's every move: the same visuals)
                ln.set_data(pos=pos)
        else:
            for ln in self._preview:
                ln.parent = None
            self._preview = []
            for pos in lines:
                ln = scene.visuals.Line(pos=pos, connect="strip", color=style[0], width=width,
                                        parent=self.view.scene)
                ln.set_gl_state("translucent", depth_test=False)
                ln.order = PREVIEW_ORDER + 1
                self._preview.append(ln)
            self._preview_style = style
        self._set_surround(lines, width)
        self._set_handles(handles, sx, sy)
        self.canvas.update()

    def set_fill(self, mask=None, color=(1.0, 1.0, 1.0), alpha=FILL_ALPHA) -> int:
        """Tint the pixels of ``mask`` (rows x columns bool, the 2-D image's shape) with
        ``color``: the pixels an ROI tool's outline would take (the window computes them:
        roi/draw.py ``pixel_mask``), over the image and under the ROI lines and the tool's
        outline. None, an empty mask or one of another shape: no tint. Returns the number of
        pixels tinted."""
        if (mask is None or not self.image.visible or tuple(np.shape(mask)) != tuple(self._shape)
                or not np.any(mask)):
            self._fill_mask = None
            if self.fill.visible:
                self.fill.visible = False
                self.canvas.update()
            return 0
        mask = np.array(mask, dtype=bool)
        rgba = np.zeros(mask.shape + (4,), np.float32)
        rgba[mask, :3] = np.asarray(color, np.float32).ravel()[:3]
        rgba[mask, 3] = float(alpha)
        self.fill.set_data(rgba)
        self.fill.transform.scale = self.image.transform.scale
        self.fill.visible = True
        self._fill_mask = mask
        self.canvas.update()
        return int(mask.sum())

    @property
    def fill_mask(self):
        """The mask :meth:`set_fill` shows (rows x columns bool), or None."""
        return self._fill_mask

    def _set_surround(self, lines, width):
        """The dark surround of set_preview's lines: their segments once more a screen pixel to
        the left, to the right, above and below, under them -- one visual, kept (hidden when
        there are no lines). Not one wider line: OpenGL need not draw a line wider than a pixel."""
        under = self._preview_under
        self._surround = (lines, width)                  # (laid out again when the view changes: _apply_view)
        if not lines:
            if under is not None:
                under.visible = False
            return
        ux, uy = self._scene_pixel()
        segments = []
        for pos in lines:
            ab = np.empty((2 * (len(pos) - 1), 2), np.float32)
            ab[0::2], ab[1::2] = pos[:-1], pos[1:]
            segments.extend(ab + np.asarray(off, np.float32)
                            for off in ((ux, 0.0), (-ux, 0.0), (0.0, uy), (0.0, -uy)))
        pos = np.vstack(segments)
        if under is None:
            under = self._preview_under = scene.visuals.Line(
                pos=pos, connect="segments", color=SURROUND_COLOR, width=width, parent=self.view.scene)
            under.set_gl_state("translucent", depth_test=False)
            under.order = PREVIEW_ORDER
        else:
            under.set_data(pos=pos, width=width)
        under.visible = True

    def _set_handles(self, handles, sx, sy):
        """The corner handles of set_preview (one Markers visual, kept; hidden when there are none)."""
        mk = self._handle_marks
        pts = None if not handles else handles.get("points")
        if pts is None or not len(pts):
            self._handles_shown = 0
            if mk is not None:
                mk.visible = False
            return
        pts = np.asarray(pts, float).reshape(-1, 2)
        n = len(pts)
        size = np.full(n, HANDLE_PX, np.float32)
        face = np.tile(np.asarray(HANDLE_FACE, np.float32), (n, 1))
        hot = handles.get("hot")
        if hot is not None and 0 <= int(hot) < n:
            size[int(hot)] = HANDLE_HOT_PX
            face[int(hot)] = HANDLE_HOT_FACE
        insert = handles.get("insert")
        if insert is not None:
            pts = np.vstack([pts, np.asarray(insert, float).reshape(1, 2)])
            size = np.append(size, np.float32(HANDLE_PX))
            face = np.vstack([face, np.asarray(HANDLE_INSERT_FACE, np.float32)])
        pos = np.column_stack([(pts[:, 0] - 0.5) * sx, (pts[:, 1] - 0.5) * sy]).astype(np.float32)
        if mk is None:
            mk = self._handle_marks = scene.visuals.Markers(parent=self.view.scene)
            mk.set_gl_state("translucent", depth_test=False)
            mk.order = PREVIEW_ORDER + 2
        mk.set_data(pos, size=size, face_color=face, edge_color=HANDLE_EDGE, edge_width=1.0, symbol="square")
        mk.visible = True
        self._handles_shown = len(pos)

    def handle_count(self) -> int:
        """The number of corner handles on screen (the fainter one on an edge counted)."""
        return self._handles_shown

    # -- interrogator marks (plot/mainimage.py ImageMarks: MATLAB's plot(x,y,'.') on the main
    #    axes after a redraw) ---------------------------------------------------------------------
    def set_marks(self, marks):
        """Draw ``marks`` (an ImageMarks, or None to remove the marks): its ``points`` (n x 2,
        x = column, y = row in the axes units of the 2-D image, pixel centres at integers) as
        dots on the image, always on top, in ``color`` and ``size`` (pixels). Only on a 2-D
        image: marks on a surface are items of its scene (gui/surfpick.py surface_mark_items),
        and nothing is drawn here then. Returns the number of dots drawn."""
        for vis in self._marks:
            vis.parent = None
        self._marks = []
        if marks is None or marks.points is None or not len(marks.points) \
                or not self.image.visible or self._shape == (0, 0):
            self.canvas.update()
            return 0
        sx, sy = self.image.transform.scale[:2]
        pts = np.asarray(marks.points, float).reshape(-1, 2)
        pos = np.column_stack([(pts[:, 0] - 0.5) * sx, (pts[:, 1] - 0.5) * sy]).astype(np.float32)
        rgba = tuple(float(c) for c in marks.color[:3]) + (1.0,)
        mk = scene.visuals.Markers(parent=self.view.scene)
        mk.set_data(pos, face_color=rgba, edge_color=rgba, size=float(marks.size))
        mk.set_gl_state("translucent", depth_test=False)
        self._marks.append(mk)
        self.canvas.update()
        return len(pos)

    # -- pages -----------------------------------------------------------------------------
    def _single(self):
        self.stack.setCurrentIndex(0)
        self.image.visible = True

    def _away(self, page):
        """Show ``page`` (the surface or multi-axis display): the 2-D image is not on screen. (Its
        zoom and place are kept: the same base shown as a single image again is as it was left.)"""
        self.stack.setCurrentWidget(page)
        self.image.visible = False
        self.fill.visible = False
        self._fill_mask = None
        self._shape = (0, 0)

    # -- multi-axis display ----------------------------------------------------------------------
    def show_multi(self, mode, panels, scene3d, line_width=1.0):
        """Multi-axis volume display (gui/multiview.py): ``panels`` the 2-D panels of mode 1,
        ``scene3d`` the 3-D panel's Scene (gui/mainscene.py multi_axis_scene)."""
        if self.multi is None:
            from .multiview import MultiView
            self.multi = MultiView(self._bgcolor)
            self.multi.mouse_pixel.connect(self.multi_pixel)
            self.multi.clicked.connect(self.multi_clicked)
            self.stack.addWidget(self.multi)
        self._away(self.multi)
        self.multi.show_multi(mode, panels, scene3d, line_width)

    def show_multi_scene(self, scene3d):
        """Only the multi-axis display's 3-D panel shows ``scene3d`` (its camera turned, ...)."""
        if self.multi is not None and self.stack.currentWidget() is self.multi:
            self.multi.show_scene(scene3d)

    def multi_scene(self):
        """The Scene of the multi-axis display's 3-D panel, or None when it is not on screen."""
        if self.multi is None or self.stack.currentWidget() is not self.multi:
            return None
        return self.multi.scene

    # -- surfaces --------------------------------------------------------------------------
    def show_surface_scene(self, scene3d):
        """Show the surface display: ``scene3d`` (gui/mainscene.py surface_scene, or the same
        scene seen from another camera: scene_with_view) drawn by the 3-D renderer -- only what
        changed (a recolour uploads the colours alone, a turn of the camera nothing)."""
        if self.surface is None:
            from .sceneview import SceneView
            self.surface = SceneView(bgcolor=self._bgcolor,
                                     error_title=lambda: self.window().windowTitle())
            self.stack.addWidget(self.surface)
        self._away(self.surface)
        self.surface.show_scene(scene3d)

    def surface_scene(self):
        """The surface display's Scene (the newest: drawn, or waiting for the end of a handler),
        or None when the surface display is not on screen."""
        if self.surface is None or self.stack.currentWidget() is not self.surface:
            return None
        return self.surface.scene

    def surface_handlers(self):
        """``(on_click, on_move)`` for a surface scene (gui/mainscene.py surface_scene's
        handlers): the vertex of the current surface under the pointer (item 0; -1 off it) is
        emitted as ``surface_pointer`` -- ``'move'`` for a move (and ``-1`` when the pointer leaves
        the display), ``'press'`` for a click (button 2 for the right button; a double click's
        second click is left out: its first counted) -- and the handlers return None (the window
        redraws through its own calls)."""
        def on_click(hit, modifiers):
            if "double" in modifiers:
                return None
            self.surface_pointer.emit("press", _hit_vertex(hit), 2 if "right" in modifiers else 1)
            return None

        def on_move(hit):
            self.surface_pointer.emit("move", _hit_vertex(hit), 1)
            return None
        return on_click, on_move

    def pick_surface_vertex(self, pos) -> int:
        """The vertex of the current surface under position ``pos`` of the surface display's
        canvas (logical pixels: the closest vertex of the front-most face), or -1."""
        if self.surface is None or self.stack.currentWidget() is not self.surface:
            return -1
        return _hit_vertex(self.surface.drawer.hit_at(pos))

    # -- 2-D -------------------------------------------------------------------------------
    def show_image(self, rgb, rois=None, aspect=(1.0, 1.0), labels=False, roi_names=None, line_width=1.0,
                   contours=None, view_key=None):
        """The 2-D image ``rgb`` with ``aspect`` (sx, sy); ``contours`` [(polyline k x 2 as (x =
        column, y = row), rgb)] -- the surface contours of a volume slice (refresh_display's
        ``surfaceContours``), drawn first, with line's default width -- then the ROI lines of
        ``rois`` (render/rois.py) ``line_width`` wide, and their names if ``labels``. The zoom
        and the place of the view stay while ``view_key`` (the window gives the base's number
        and name and the slice orientation), the image's size and its aspect are the same;
        otherwise the whole image is shown (without ``view_changed``: the caller knows)."""
        from ..render.surfcontours import CONTOUR_LINE_WIDTH
        from .surfpick import polyline_batches
        self._single()
        rgb = np.ascontiguousarray(np.clip(np.nan_to_num(np.real(rgb)), 0, 1), dtype=np.float32)
        self.image.set_data(rgb)
        sx, sy = aspect
        self.image.transform.scale = (sx, sy, 1)
        self._shape = rgb.shape[:2]
        if self._fill_mask is not None:
            if self._fill_mask.shape != self._shape:    # (another image: the tint was the last one's)
                self.set_fill(None)
            else:
                self.fill.transform.scale = (sx, sy, 1)
        for ln in self._lines + self._labels + self._contours:
            ln.parent = None
        self._lines, self._labels, self._contours = [], [], []
        # displaySurfaceOnVolume draws inside dispBase, before displayROIs: under the ROI lines
        for pos, connect, rgb3 in polyline_batches(contours or [], sx, sy):
            ln = scene.visuals.Line(pos=pos, connect=connect, color=tuple(rgb3) + (1.0,),
                                    width=CONTOUR_LINE_WIDTH, parent=self.view.scene)
            ln.set_gl_state("translucent", depth_test=False)
            self._contours.append(ln)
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
        self.viewport.show(self._shape, (sx, sy), view_key)
        self._apply_view()
        self.canvas.update()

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
        # (the readout only: the ROI tools' moves are Qt's, below -- every move vispy reports has
        #  passed the event filter first, rounded here to whole pixels)
        self._emit_pixel(event.pos)

    def eventFilter(self, obj, event):  # noqa: N802
        """Qt's events on the 2-D canvas, before vispy gets them: the moves (the readout, the ROI
        tools), and what zooms and moves the image -- the wheel, a pinch, a drag with the middle
        button or with Space held --, which is used up here (True): neither vispy nor an ROI tool
        gets a press, move or release that moves the image. Everything else is passed on."""
        t, kinds = event.type(), QtCore.QEvent.Type
        if t == kinds.MouseMove:
            p = event.position()
            pos = (float(p.x()), float(p.y()))
            self._inside, self._last_pos = True, pos
            buttons = event.buttons()
            self._used = {b for b in self._used if buttons & b}      # (a release may not have been seen)
            if self._pan is not None:
                last, button = self._pan
                if button in self._used:
                    self._pan = (pos, button)
                    self.pan_by(pos[0] - last[0], pos[1] - last[1], buttons)
                    return True
                self._pan = None
                self._pan_cursor()
            self._emit_pixel(pos)
            self._pointer(self._move_kind(buttons), pos)
        elif t == kinds.Leave:
            self._inside = False
            self._last_pixel = (0, 0)
            self.mouse_pixel.emit(0, 0)
            if self.tool_active:             # nothing is under the pointer any more
                self.pointer.emit("leave", 0.0, 0.0, 0)
        elif t == kinds.Enter:
            self._inside = True
        elif t in (kinds.MouseButtonPress, kinds.MouseButtonDblClick):
            p = event.position()
            self._inside, self._last_pos = True, (float(p.x()), float(p.y()))
            if self._pans(event.button()):   # (a second such button while the image is moved: used up too)
                self._used.add(event.button())
                if self._pan is None:
                    self._pan = (self._last_pos, event.button())
                    self._pan_cursor()
                return True
        elif t == kinds.MouseButtonRelease:
            if event.button() in self._used:
                self._used.discard(event.button())
                if self._pan is not None and event.button() == self._pan[1]:
                    self._pan = None
                    self._pan_cursor()
                return True
        elif t == kinds.Wheel:
            if self.can_zoom():
                return self._wheel(event)
        elif t == kinds.NativeGesture:
            if self.can_zoom():
                return self._gesture(event)
        return False

    def _on_press(self, event):
        if self.tool_active:
            self._pointer("press", self._event_pos(event), event.button)
            return
        r, c = self._pixel(event.pos)
        if r:
            self.clicked.emit(r, c)
