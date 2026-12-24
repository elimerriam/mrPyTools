"""The mrAlign window: a replica of mrAlignGUI.fig in Qt (notes/06: MATLAB's controls and rows
in Qt layouts, the native macOS look).

What the window shows and does is align/'s, Qt-free: the state (align/state.py AlignState --
MATLAB's ``global ALIGN`` and what the figure's controls hold), the controls' callbacks
(align/manual.py), the menus' commands (align/fileops.py, manual.py, session_export.py,
talairach.py, checkfig.py, dispatched by align/runner.py menu_dispatch), the image
(align/display.py refresh_align_display) and the alignment computed in the background
(align/runner.py AlignmentRunner). This module only builds widgets, forwards the user's actions
to those functions and shows the state again afterwards.

Layout (mrAlignGUI.fig, figure 99.8 x 53.9 characters; align/runner.py CONTROLS):

* the image axes on top -- normalized [-0.002 0.147 1.009 0.858] of the figure: everything
  above the controls -- where refreshAlignDisplay's ``image(img); axis off; axis image`` draws:
  the image as large as fits, centred, square pixels, nearest-neighbour, no ticks
  (:class:`AlignImageView`). Before a destination is loaded, the .fig's empty axes: a white
  square with its two axis lines.
* under it, the controls in four columns, left to right as in the .fig, at their sizes in
  characters (the controls' Units: they keep their size and stay at the bottom left when the
  figure is resized, as MATLAB's do; the image takes the rest): the sagittal / coronal / axial
  radio buttons; 'Slice' and the slice slider, 'Alpha' and the transparency slider; the
  Transpose, Flip and Overlay toggle buttons; 'Translation' and its three fields, each between
  a '<' and a '>' button, 'Rotation' and the same.
* the menu bar from align/state.py MENU_BAR / MENU_TAGS: labels (MATLAB's, 'Set Talairach
  Tranform' included), separators, the Import and Export submenus -- and the port's own
  submenu Compute Alignment > Compute Alignment with (ANTs, AFNI, FSL FLIRT, FreeSurfer
  bbregister: align/external.py) --; each item's Enable from
  ``state.gui.menu_enabled`` (read whenever a menu opens -- the Talairach tool enables Export
  Talairach later, when its OK is pressed -- and after every command) with the items
  align/runner.py RUN_DISABLED off while an alignment computes.
* a status bar (not MATLAB's: the port's mrWarnDlg goes there, as in the main window).

The controls behave as MATLAB's uicontrols: a field's callback runs on Return and when the field
loses the focus after a change (Esc does nothing); a '<' / '>' button reads the keyboard
modifiers of its click -- Shift steps 10, the Command key 0.1 (MATLAB's CurrentModifier
'command'; on macOS Qt's Control modifier is the Command key) --; the sliders keep MATLAB's
semantics (gui/panellayout.py SliderScale, gui/paneldock.py PanelSliderStyle): an arrow key steps
SliderStep(1), a click in the trough or Page Up / Down SliderStep(2), the callback runs when the
thumb is released (not while it is dragged). After every callback and command the controls show
the state again (:meth:`AlignWindow.sync`) and the image is redrawn -- ``state.refresh_hook``
(MATLAB's refreshAlignDisplay at the end of a callback) schedules the redraw in the window's
thread, also when the alignment's worker thread calls it. An error in a command opens the
port's error dialog (core/ui.py report_error), titled with the menu item.

The alignment in the background (Compute Coarse Alignment, Compute Alignment, the Advanced
Alignment Menu's buttons, and Compute Alignment with > a program, after its dialog):
align/runner.py AlignmentRunner steps align/compute.py's run -- or align/external.py's, which
runs the external program -- in a
worker thread; its events reach the window's thread through a queued Qt signal (as gui/jobs.py
does): the wait bar 'Computing alignment...' (its Cancel is Stop Computing), the displayed steps
(a redraw), the messages (mlr.warn; mlr.disp also in the status bar), MATLAB's questions
(questdlg, with their titles), the end. A question, the end or an error that arrives while a
modal dialog runs its event loop (the 'Stop it?' question, Preferences, a file dialog) or a
command waits half-way is handled once that is over (tried again every 250 ms, as gui/jobs.py's
job ends): MATLAB's question never opens on top of another dialog. The window stays usable
meanwhile; the fields, their arrows, the menu items of RUN_DISABLED (also when called as
:meth:`AlignWindow.load_destination` / :meth:`~AlignWindow.load_source`), the Advanced Alignment
Menu's buttons that change the alignment and an open Check Alignment window's three recompute
buttons wait for the run's end (MATLAB leaves them on: their change would be overwritten, or
computed on a half-computed alignment). The Advanced Alignment Menu's Rigid-body, Robust and
Display Alignment Steps checkboxes act on the running alignment at its next iteration, as
MATLAB's (Reverse Contrast and Ignore Zero Voxels at the next run: align/compute.py).

A command that replaces the destination (File > Load Destination, Reload Source as Destination)
cancels an open Talairach tool, which belongs to the previous one (align/talairach.py
cancel_current_tool: nothing stored or saved) -- after the command, so that a cancelled file
dialog leaves it open.

Closing (docs/differences_mralign_gui.md): File > Quit is quitMenuItem_Callback --
align/fileops.py quit_align (the state cleared, the window's position saved in
~/.mrDefaults.mat's figloc in MATLAB's units, characters: align/runner.py MATLAB_CHAR_SIZE,
saved_figloc), then the window closes; the application's Quit (the Dock's, Cmd-Q in a graph
window) is File > Quit. The window's close button is MATLAB's closereq: the window closes,
nothing is saved (MATLAB's figure deletion does no mrSetFigLoc / saveMrDefaults). Either way a
running alignment is stopped first -- after a question when it was the user's own click -- and
its worker waited for, the window painting meanwhile ('Stopping the alignment computation...');
the state goes back to what it was before the run, unless the run had ended its iterations with
the alignment kept (align/compute.py AlignmentRun.close): that alignment stays. Neither closes
the window while a dialog waits for its answer (a command's, MATLAB's question, any modal
dialog), nor a second time while it closes. The Talairach tool, the Check Alignment windows, the
Advanced Alignment Menu and the graph windows close with the window; whatever fails on the way,
the window gives back ``mlr.ui`` and removes its event filter.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import threading
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..align import checkfig, display, fileops, manual, talairach
from ..align.runner import (FIGURE_POSITION, MENU_LABELS, RETRY_SECONDS, RUN_DISABLED,
                            AlignmentRunner, advanced_button_labels, figloc_geometry,
                            fit_geometry, geometry_figloc, matlab_char_size, menu_dispatch,
                            menu_enabled, saved_figloc, valid_figloc)
from ..align.state import MENU_BAR, MENU_TAGS, new_state
from ..core.mlr import mlr
from ..core.ui import report_error
from .dialogs import QtUI
from .paneldock import PanelSliderStyle
from .panellayout import SliderScale, edit_commits
from .widgets import WheelFocusSlider, blocked

__all__ = ["AlignWindow", "AlignImageView", "AlignUI", "char_size", "modifier_names",
           "RUN_SHUTDOWN_SECONDS", "JOIN_SLICE_SECONDS", "TAL_CANCELLED"]

log = logging.getLogger("mrpytools.gui")

#: closing the window waits this long for the alignment's worker to end its step (a fine step of
#: a 0.7 mm source onto a 1 mm volume takes 8-14 s)
RUN_SHUTDOWN_SECONDS = 60
#: ... in slices this long, painting in between (no user input)
JOIN_SLICE_SECONDS = 0.1
#: an external program's last word (how far the alignment moved; that it was stopped) stays in
#: the status bar this many milliseconds after its run
RUN_SUMMARY_MS = 20000
#: pixels left above the window for its title bar when it is placed on the screen
TITLE_BAR_MARGIN = 28
#: menu items that compute in the window's thread without a dialog first: the wait cursor
WAIT_CURSOR_TAGS = frozenset({"showMosaicMenuItem", "jointHistogramMenuItem"})
#: the transparency slider: MATLAB's default uicontrol slider (Min 0, Max 1, SliderStep)
ALPHA_RANGE = (0.0, 1.0)
ALPHA_STEP = (0.01, 0.1)
#: what an open Talairach tool's cancelling says when a command replaced the destination
TAL_CANCELLED = "(mrAlignGUI) A new destination was loaded: the Talairach tool is cancelled"
#: an open Check Alignment window's recompute buttons (align/checkfig.py BUTTONS), which wait for
#: a run's end
CHECK_BUTTON_LABELS = frozenset(label for _name, label, _correction in checkfig.BUTTONS)

_ORPHANS: list = []          # runners whose worker outlived the window's wait (see _stop_run)

#: (which field row, axis 1..3) -> the field's Tag (align/manual.py FIELD_TAGS)
_FIELD_OF = {(which, i + 1): tag for tag, (which, i) in manual.FIELD_TAGS.items()}
#: (which, axis, step) -> the arrow's Tag (align/manual.py ARROW_BUTTONS)
_ARROW_OF = {spec: tag for tag, spec in manual.ARROW_BUTTONS.items()}


def char_size() -> tuple:
    """The layout's character in pixels: the width of an 'x' and the distance between two lines'
    baselines in the application's font (MATLAB's definition of its character unit, with Qt's
    font) -- the controls' sizes in characters, so that their text fits. Figure positions in
    MATLAB's characters (the .fig's, figloc.mrAlignGUI) use MATLAB's own character instead
    (align/runner.py MATLAB_CHAR_SIZE)."""
    app = QtWidgets.QApplication.instance()
    font = app.font() if app is not None else QtGui.QFont()
    fm = QtGui.QFontMetricsF(font)
    cw = fm.horizontalAdvance("x") or 7.0
    ch = fm.lineSpacing() or 16.0
    return float(cw), float(ch)


def modifier_names(modifiers) -> tuple:
    """Qt keyboard modifiers as MATLAB's CurrentModifier names: 'shift', 'command' (on macOS
    Qt's Control modifier is the Command key, its Meta modifier the Control key), 'control',
    'alt'."""
    m = QtCore.Qt.KeyboardModifier
    out = []
    if modifiers & m.ShiftModifier:
        out.append("shift")
    if sys.platform == "darwin":
        if modifiers & m.ControlModifier:
            out.append("command")
        if modifiers & m.MetaModifier:
            out.append("control")
    elif modifiers & m.ControlModifier:
        out.append("control")
    if modifiers & m.AltModifier:
        out.append("alt")
    return tuple(out)


def _focus_widget():
    """The widget with the keyboard focus (QApplication.focusWidget; tests replace this)."""
    return QtWidgets.QApplication.focusWidget()


def _live(w):
    """``w`` if it is a Qt object whose C++ object still exists, else None."""
    if w is None:
        return None
    try:
        from shiboken6 import isValid
        return w if isValid(w) else None
    except ImportError:                 # (shiboken6 comes with PySide6)
        try:
            w.objectName()
            return w
        except RuntimeError:
            return None


class _Poster(QtCore.QObject):
    """Runs callables in the window's thread; :meth:`post` may be called from any thread (a
    signal with a queued connection to a slot of an object living in the window's thread, as
    gui/jobs.py's). No parent: only Python references keep it alive."""

    _posted = QtCore.Signal(object)

    def __init__(self):
        super().__init__()
        self._posted.connect(self._run, QtCore.Qt.ConnectionType.QueuedConnection)

    def post(self, fn):
        self._posted.emit(fn)

    @QtCore.Slot(object)
    def _run(self, fn):
        fn()


class AlignUI(QtUI):
    """core/ui.py's user interface for the mrAlign window: gui/dialogs.py QtUI with the window as
    its only window (it has no view: core/windows.py routes nothing of a view to it), questdlg's
    title for MATLAB's questions (``ask_question(..., title=)``; macOS shows no title on a message
    box) and 'mrAlign' as the error dialog's default title."""

    def ask_question(self, question, choices, default=None, *, title=None):
        """questdlg: a message box with one button per choice (``default`` preselected); the
        box closed answers ``default``."""
        box = QtWidgets.QMessageBox(self.window)
        if title:
            box.setWindowTitle(str(title))
        box.setText(str(question))
        buttons = {box.addButton(str(c), QtWidgets.QMessageBox.ButtonRole.AcceptRole): c
                   for c in choices}
        for b, c in buttons.items():
            if c == default:
                box.setDefaultButton(b)
        box.exec()
        return buttons.get(box.clickedButton(), default)

    def _error_box(self, title, text, details):
        return super()._error_box(title or "mrAlign", text, details)


# ==============================================================================================
# the image
# ==============================================================================================
class AlignImageView(QtWidgets.QWidget):
    """The axes: refreshAlignDisplay's ``image(img); axis off; axis image`` -- the image (rows x
    cols x 3 bytes, row 1 at the top) as large as fits, centred, square pixels, drawn
    nearest-neighbour as MATLAB's image; around it the window's background. Without an image,
    the .fig's empty axes: a white square (PlotBoxAspectRatio 1) with its left and bottom axis
    lines and no ticks."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rgb = None
        self._qimage = None
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                           QtWidgets.QSizePolicy.Policy.Expanding)
        self.setMinimumSize(120, 120)

    def set_image(self, rgb):
        """Show ``rgb`` (rows x cols x 3 uint8), or the empty axes for None."""
        if rgb is None:
            self._rgb = self._qimage = None
        else:
            a = np.ascontiguousarray(rgb, dtype=np.uint8)
            h, w = a.shape[:2]
            self._rgb = a
            self._qimage = QtGui.QImage(a.data, w, h, 3 * w,
                                        QtGui.QImage.Format.Format_RGB888).copy()
        self.update()

    def image(self):
        """The image shown (rows x cols x 3 uint8), or None."""
        return self._rgb

    def image_rect(self) -> QtCore.QRectF:
        """Where the image (or the empty axes' square) is drawn, in the widget's pixels."""
        width, height = float(self.width()), float(self.height())
        if self._rgb is None:
            ih = iw = 1
        else:
            ih, iw = self._rgb.shape[:2]
        if width <= 0 or height <= 0 or iw <= 0 or ih <= 0:
            return QtCore.QRectF()
        s = min(width / iw, height / ih)
        w, h = iw * s, ih * s
        return QtCore.QRectF((width - w) / 2, (height - h) / 2, w, h)

    def paintEvent(self, event):  # noqa: N802
        p = QtGui.QPainter(self)
        try:
            r = self.image_rect()
            if r.isEmpty():
                return
            if self._qimage is None:
                p.fillRect(r, QtGui.QColor(255, 255, 255))
                p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0), 1))
                p.drawLine(r.bottomLeft(), r.topLeft())
                p.drawLine(r.bottomLeft(), r.bottomRight())
            else:
                p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, False)
                p.drawImage(r, self._qimage)
        finally:
            p.end()


# ==============================================================================================
# the controls
# ==============================================================================================
class _MatlabSlider:
    """A uicontrol slider: a QSlider on gui/panellayout.py SliderScale's positions with
    gui/paneldock.py PanelSliderStyle's mouse rules (as the plugin panels' sliders, gui/paneldock.py
    SliderWidget). ``on_edit(value)`` runs when the user steps it -- an arrow key: SliderStep(1)
    from the Value; Page Up / Down or a click in the trough: SliderStep(2) --, releases the thumb
    after dragging it, or turns the wheel (with the focus); the window then shows the state's
    value again (:meth:`show`)."""

    _KINDS = {
        QtWidgets.QAbstractSlider.SliderAction.SliderSingleStepAdd.value: "minor+",
        QtWidgets.QAbstractSlider.SliderAction.SliderSingleStepSub.value: "minor-",
        QtWidgets.QAbstractSlider.SliderAction.SliderPageStepAdd.value: "major+",
        QtWidgets.QAbstractSlider.SliderAction.SliderPageStepSub.value: "major-",
        QtWidgets.QAbstractSlider.SliderAction.SliderToMinimum.value: "min",
        QtWidgets.QAbstractSlider.SliderAction.SliderToMaximum.value: "max",
    }
    _MOVE = QtWidgets.QAbstractSlider.SliderAction.SliderMove.value

    def __init__(self, tag, style, on_edit):
        self.tag = tag
        self.on_edit = on_edit
        self.scale = None
        self.value = 0.0
        self._pressed_at = None
        w = self.widget = WheelFocusSlider(QtCore.Qt.Orientation.Horizontal)
        w.setObjectName(tag)
        if style is not None:
            w.setStyle(style)
        w.actionTriggered.connect(self._action)
        w.sliderPressed.connect(self._pressed)
        w.sliderReleased.connect(self._released)

    def show(self, lo, hi, step, value):
        """Min, Max, SliderStep and Value (signals blocked)."""
        scale = SliderScale(lo, hi, step)
        w = self.widget
        with blocked(w):
            if self.scale is None or (scale.lo, scale.hi, scale.step) != (
                    self.scale.lo, self.scale.hi, self.scale.step):
                self.scale = scale
                # (no range: a thumb that cannot move)
                w.setRange(0, scale.positions if scale.span > 0 else 0)
                w.setSingleStep(scale.single_step())
                w.setPageStep(scale.page_step())
            try:
                self.value = float(value)
            except (TypeError, ValueError):
                self.value = float(self.scale.lo)
            w.setValue(self.scale.position(self.value))

    def _reshow(self):
        with blocked(self.widget):
            self.widget.setValue(self.scale.position(self.value))

    def _action(self, action):
        # (emitted with the thumb moved and the value not yet set; QAbstractSlider then sets the
        # value to the thumb's position, which the window's show() has put where the state is)
        action = int(getattr(action, "value", action))
        kind = self._KINDS.get(action)
        if kind is not None:
            self.on_edit(self.scale.stepped(self.value, kind))
        elif action == self._MOVE and not self.widget.isSliderDown():
            value = self.scale.moved(self.widget.sliderPosition(), self.value)
            if value is not None:
                self.on_edit(value)

    def _pressed(self):
        self._pressed_at = self.widget.sliderPosition()

    def _released(self):
        position = self.widget.sliderPosition()
        moved = self._pressed_at is None or position != self._pressed_at
        self._pressed_at = None
        if moved:
            self.on_edit(self.scale.value(position))
        else:
            self._reshow()              # (not moved: the thumb back where the Value is)


class _ArrowButton(QtWidgets.QToolButton):
    """A '<' / '>' button beside a field: it keeps the keyboard modifiers of the click (or key)
    that pressed it -- MATLAB's callback reads the figure's CurrentModifier."""

    def __init__(self, tag, text, parent=None):
        super().__init__(parent)
        self.setObjectName(tag)
        self.setText(text)
        self.tag = tag
        self._modifiers = None

    def mousePressEvent(self, event):  # noqa: N802
        self._modifiers = event.modifiers()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):  # noqa: N802
        self._modifiers = event.modifiers()     # (before the release emits clicked)
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):  # noqa: N802
        self._modifiers = event.modifiers()
        super().keyPressEvent(event)

    def click_modifiers(self) -> tuple:
        """MATLAB's CurrentModifier of the click that pressed the button (modifier_names)."""
        mods = self._modifiers
        if mods is None:
            mods = QtWidgets.QApplication.keyboardModifiers()
        self._modifiers = None
        return modifier_names(mods)


class _Field:
    """An edit uicontrol: a QLineEdit whose ``on_commit(tag, text)`` runs on Return (always) and
    when the field loses the focus after its text changed (gui/panellayout.py edit_commits);
    ``current()`` is the state's string, what the field shows."""

    def __init__(self, tag, on_commit, current):
        self.tag = tag
        self.on_commit = on_commit
        self.current = current
        self._returned = False
        w = self.widget = QtWidgets.QLineEdit()
        w.setObjectName(tag)
        w.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
        w.returnPressed.connect(self._return)
        w.editingFinished.connect(self._finished)

    def _return(self):
        # (Qt emits editingFinished right after returnPressed: that one commits, once)
        self._returned = True

    def _finished(self):
        returned, self._returned = self._returned, False
        self.finish(returned)

    def finish(self, returned=False):
        text = self.widget.text()
        if edit_commits(text, self.current(), returned):
            self.on_commit(self.tag, text)


# ==============================================================================================
# the window
# ==============================================================================================
class AlignWindow(QtWidgets.QMainWindow):
    """mrAlignGUI's figure (module docstring) on ``state`` (a new one -- mrAlign.m and
    mrAlignGUI_OpeningFcn's -- by default; ``read_only``: every command that writes refuses).
    The window installs its :class:`AlignUI` as ``mlr.ui`` and puts back the one it replaced
    when it closes. ``runner`` is its :class:`~mrpytools.align.runner.AlignmentRunner`."""

    def __init__(self, state=None, *, read_only: bool = False):
        super().__init__()
        self.state = state if state is not None else new_state(read_only=read_only)
        if read_only:
            self.state.read_only = True
        # (what core/windows.py asks of a window: no view, no widget values of one)
        self.v = None
        self.gui_state = {}
        self._commands_running = 0
        self._closed = False
        self._closing = False
        self._gui_thread = threading.get_ident()
        self._char = char_size()                # the layout's character (Qt's font)
        self._fig_char = matlab_char_size()     # MATLAB's: figure positions, figloc
        self._placed = list(FIGURE_POSITION)    # the figure Position the window was placed at
        self._poster = _Poster()
        self._advanced_dialog = None
        self._run_status = False            # the status bar shows a run's message
        self._run_last = ""                 # the run's last message (mlr.disp)
        self._sync_timer = QtCore.QTimer(self)
        self._sync_timer.setSingleShot(True)
        self._sync_timer.setInterval(0)
        self._sync_timer.timeout.connect(self.sync)
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self.refresh)
        self.runner = AlignmentRunner(self.state, self._poster.post, ask=self._ask_run_question,
                                      progress=self._run_progress, on_display=self._run_display,
                                      on_message=self._run_message, on_state=self._run_state,
                                      can_handle=self._can_handle_run_event,
                                      defer=self._defer_run_event, join=self._join_worker)
        self._dispatch = menu_dispatch(self.state, self.runner, on_tal_done=self._tal_done,
                                       overrides={"advancedAlignmentMenuItem":
                                                  self._advanced_menu})
        self._advanced_labels = set(advanced_button_labels(self.state).values())
        self._slider_style = PanelSliderStyle(self)
        self._build()
        self._build_menus()
        bar = self.statusBar()
        if self.state.read_only:
            label = QtWidgets.QLabel("read-only")
            label.setToolTip("Started with --read-only: the commands that write a file refuse")
            bar.addPermanentWidget(label)
        cw, ch = self._fig_char                 # (the .fig's size; Qt keeps the controls' least)
        self.resize(int(round(FIGURE_POSITION[2] * cw)), int(round(FIGURE_POSITION[3] * ch)))
        self.state.refresh_hook = self._refresh_hook
        self._ui = AlignUI(self)
        self._ui.previous_ui = mlr.install_ui(self._ui)
        app = QtWidgets.QApplication.instance()
        app.installEventFilter(self)
        app.aboutToQuit.connect(self._about_to_quit)
        self.sync()
        self.refresh()

    # -- building ---------------------------------------------------------------------------
    @property
    def ui(self) -> AlignUI:
        """The window's user interface (``mlr.ui`` while the window is open)."""
        return self._ui

    @property
    def fig_char(self) -> tuple:
        """MATLAB's character in pixels (align/runner.py MATLAB_CHAR_SIZE), the unit of
        :meth:`fig_position`, :meth:`place` and the figloc File > Quit saves."""
        return self._fig_char

    def _chars(self, n) -> int:
        return int(round(float(n) * self._char[0]))

    def _build(self):
        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.imageView = AlignImageView()
        lay.addWidget(self.imageView, 1)
        lay.addWidget(self._build_controls(), 0)
        self.setCentralWidget(central)

    def _build_controls(self):
        """The .fig's uicontrols in four columns (module docstring), each at its width in
        characters (at least), left-aligned as MATLAB's character-unit controls stay."""
        ch = self._char[1]
        strip = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(strip)
        row.setContentsMargins(self._chars(1.6), int(round(0.4 * ch)), self._chars(1.0),
                               int(round(0.6 * ch)))
        row.setSpacing(self._chars(1.2))

        # the slice orientation (radio buttons, exclusive as their callbacks make them)
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(0)
        self._orientation_group = QtWidgets.QButtonGroup(self)
        self._orientation_group.setExclusive(True)
        self.radioButtons = {}
        for tag, name, fn in (("sagittalRadioButton", "sagittal", manual.sagittal_radio_button),
                              ("coronalRadioButton", "coronal", manual.coronal_radio_button),
                              ("axialRadioButton", "axial", manual.axial_radio_button)):
            b = QtWidgets.QRadioButton(name)
            b.setObjectName(tag)
            b.setMinimumWidth(self._chars(10))
            b.clicked.connect(lambda checked=False, fn=fn, name=name: self._control(name, fn))
            self._orientation_group.addButton(b)
            col.addWidget(b)
            self.radioButtons[name] = b
        row.addLayout(col)

        # Slice and Alpha
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(1)
        self.sliceText = QtWidgets.QLabel("Slice")
        self.sliceSlider = _MatlabSlider("sliceSlider", self._slider_style, self._slice_edited)
        self.transparencyText = QtWidgets.QLabel("Alpha")
        self.alphaSlider = _MatlabSlider("transparencySlider", self._slider_style,
                                         self._alpha_edited)
        for w in (self.sliceText, self.sliceSlider.widget, self.transparencyText,
                  self.alphaSlider.widget):
            col.addWidget(w)
        for s in (self.sliceSlider, self.alphaSlider):
            s.widget.setFixedWidth(self._chars(28.8))
        row.addLayout(col)

        # the toggle buttons
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(1)
        self.toggleButtons = {}
        for tag, text, width, fn, attr in (
                ("transposeButton", "Transpose", 15, manual.transpose_button, "transpose"),
                ("flipButton", "Flip", 10, manual.flip_button, "flip"),
                ("overlayButton", "Overlay", 12, manual.overlay_button, "overlay")):
            b = QtWidgets.QPushButton(text)
            b.setObjectName(tag)
            b.setCheckable(True)
            b.setMinimumWidth(self._chars(width))
            b.clicked.connect(lambda checked=False, fn=fn, text=text:
                              self._control(text, fn, bool(checked)))
            col.addWidget(b, 0, QtCore.Qt.AlignmentFlag.AlignHCenter)
            self.toggleButtons[attr] = b
        self.transposeButton = self.toggleButtons["transpose"]
        self.flipButton = self.toggleButtons["flip"]
        self.overlayButton = self.toggleButtons["overlay"]
        row.addLayout(col)

        # Translation and Rotation: each field between its '<' and '>'
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(2)
        grid.setVerticalSpacing(1)
        self.fields = {}
        self.arrows = {}
        self.transText = QtWidgets.QLabel("Translation")
        self.rotText = QtWidgets.QLabel("Rotation")
        grid.addWidget(self.transText, 0, 0, 1, 9)
        grid.addWidget(self.rotText, 2, 0, 1, 9)
        fm = QtGui.QFontMetricsF(QtWidgets.QApplication.font())
        field_width = max(self._chars(7), int(fm.horizontalAdvance("-000.000") + 14))
        for grid_row, which in ((1, "trans"), (3, "rot")):
            for axis in (1, 2, 3):
                ftag = _FIELD_OF[(which, axis)]
                field = _Field(ftag, self._field_edited,
                               lambda which=which, axis=axis: str(
                                   getattr(self.state.gui, which)[axis - 1]))
                field.widget.setMinimumWidth(field_width)
                self.fields[ftag] = field
                for step, column, text in ((-1, 0, "<"), (1, 2, ">")):
                    atag = _ARROW_OF[(which, axis, step)]
                    a = _ArrowButton(atag, text)
                    a.clicked.connect(lambda checked=False, a=a: self._arrow(a))
                    self.arrows[atag] = a
                    grid.addWidget(a, grid_row, 3 * (axis - 1) + column)
                grid.addWidget(field.widget, grid_row, 3 * (axis - 1) + 1)
        row.addLayout(grid)
        row.addStretch(1)
        self.controlStrip = strip
        return strip

    def _build_menus(self):
        """mrAlignGUI.fig's menus (align/state.py MENU_BAR, MENU_TAGS): labels as MATLAB's, no
        shortcuts but Quit's (Cmd-Q; on macOS in the application menu, as the main window's).
        Every item's Enable is applied whenever a menu opens (:meth:`update_menus`)."""
        mb = self.menuBar()
        self.top_menus = {}           # Tag -> the menu bar's QMenu
        self.menu_actions = {}        # Tag -> the item's QAction (QWidget.actions() is Qt's)
        self.sub_menus = {}           # Tag -> a submenu's QMenu (Import, Export, ...with)

        def fill(menu, items):
            for tag, label, sep, _enabled in items:
                if sep:
                    menu.addSeparator()
                if tag in MENU_TAGS:                       # a submenu: Import, Export, ...
                    sub = menu.addMenu(label)
                    sub.setObjectName(tag)
                    self.sub_menus[tag] = sub
                    fill(sub, MENU_TAGS[tag][1])
                    continue
                a = QtGui.QAction(label.replace("&", "&&"), self)
                a.setObjectName(tag)
                a.setMenuRole(QtGui.QAction.MenuRole.NoRole)
                if tag == "quitMenuItem":
                    a.setShortcut(QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Quit))
                    a.setMenuRole(QtGui.QAction.MenuRole.QuitRole)
                    a.triggered.connect(lambda checked=False: self._quit())
                else:
                    a.triggered.connect(lambda checked=False, t=tag: self._command(t))
                menu.addAction(a)
                self.menu_actions[tag] = a

        for top in MENU_BAR:
            title, items = MENU_TAGS[top]
            m = mb.addMenu(title)
            m.setObjectName(top)
            m.aboutToShow.connect(self.update_menus)
            self.top_menus[top] = m
            fill(m, items)
        self.update_menus()

    # -- core/windows.py's window -----------------------------------------------------------
    def show_message(self, msg, ms=8000):
        """A line in the status bar (``ms`` 0: until the next one)."""
        self.statusBar().showMessage(str(msg), int(ms))

    def schedule_sync(self):
        """Show the state in the controls soon (in the window's thread); nothing once the window
        closes."""
        if not self._closed and not self._closing:
            self._sync_timer.start()

    def schedule_refresh(self):
        """Redraw the image soon (in the window's thread); nothing once the window closes."""
        if not self._closed and not self._closing:
            self._refresh_timer.start()

    def in_command(self) -> bool:
        """A command of the window waits half-way (a dialog of it, a floating dialog)."""
        return bool(self._commands_running)

    def _update_interrogator(self, view_num, name):       # (no view: nothing to follow)
        return None

    def pick_points(self, prompt=""):                       # (no view: nothing to pick on)
        return None

    def _acting(self):
        """``with self._acting():`` -- dialogs, warnings and errors of the block belong to this
        window (core/windows.py WindowSet.acting)."""
        ui = self._ui
        return ui.windows.acting(self) if ui is not None else contextlib.nullcontext()

    # -- the state in the controls, the image ----------------------------------------------
    def sync(self):
        """Show the state: the six fields' strings, the radio buttons, the sliders' Min / Max /
        SliderStep / Value (the slice slider's value is ``coords(sliceOrientation)``), the
        toggles, the title, the menus' Enable; while an alignment computes the fields and arrows
        are disabled (and the Advanced Alignment Menu's buttons that change the alignment, and
        an open Check Alignment window's recompute buttons)."""
        if self._closed or self._closing:
            return
        st, g = self.state, self.state.gui
        busy = self.runner.busy
        widgets = [f.widget for f in self.fields.values()] + list(self.radioButtons.values()) \
            + list(self.toggleButtons.values())
        with blocked(*widgets):
            for tag, (which, i) in manual.FIELD_TAGS.items():
                text = str(getattr(g, which)[i])
                w = self.fields[tag].widget
                if w.text() != text:
                    w.setText(text)
                w.setEnabled(not busy)
            b = self.radioButtons.get(str(g.orientation))
            if b is not None and not b.isChecked():
                b.setChecked(True)
            for attr, b in self.toggleButtons.items():
                on = bool(getattr(g, attr))
                if b.isChecked() != on:
                    b.setChecked(on)
        for a in self.arrows.values():
            a.setEnabled(not busy)
        so = int(st.slice_orientation)
        coords = list(st.coords)
        value = coords[so - 1] if 1 <= so <= len(coords) else g.slice_min
        self.sliceSlider.show(g.slice_min, g.slice_max, g.slice_step, value)
        self.alphaSlider.show(ALPHA_RANGE[0], ALPHA_RANGE[1], ALPHA_STEP, g.alpha)
        title = str(g.title)
        if self.windowTitle() != title:
            self.setWindowTitle(title)
        self.update_menus()
        self._update_advanced_buttons()

    def update_menus(self):
        """Every menu item's Enable (align/runner.py menu_enabled: the state's, RUN_DISABLED off
        while an alignment computes)."""
        if self._closed or self._closing:
            return
        enabled = menu_enabled(self.state, self.runner.busy)
        for tag, a in self.menu_actions.items():
            on = enabled.get(tag, True)
            if a.isEnabled() != on:
                a.setEnabled(on)
        for tag, sub in self.sub_menus.items():
            sub.menuAction().setEnabled(enabled.get(tag, True))

    def refresh(self):
        """refreshAlignDisplay: the image of the state (align/display.py), or the empty axes."""
        if self._closed or self._closing:
            return
        try:
            img = display.refresh_align_display(self.state)
        except Exception as e:  # noqa: BLE001  (mrErrorDlg; the image stays as it was)
            with self._acting():
                report_error(e, "(refreshAlignDisplay)")
            return
        self.imageView.set_image(None if img is None else display.to_rgb8(img))

    def _refresh_hook(self, state):
        """``state.refresh_hook`` (MATLAB's refreshAlignDisplay at a callback's end): the
        controls show the state and the image is redrawn, soon, in the window's thread -- also
        after a command that did not come through the window's menus (the Advanced Alignment
        Menu's buttons, the run's end: handed over when the alignment's worker calls it)."""
        if self._closed:
            return
        if threading.get_ident() == self._gui_thread:
            self.schedule_sync()
            self.schedule_refresh()
        else:
            try:
                self._poster.post(self._refresh_from_worker)
            except RuntimeError:            # (the window is gone)
                pass

    def _refresh_from_worker(self):
        if not self._closed:
            self.schedule_sync()
            self.schedule_refresh()

    # -- the user's actions ------------------------------------------------------------------
    def _run(self, label, fn, *, wait_cursor=False):
        """Run ``fn()`` as the window's code: an exception opens the error dialog titled
        ``label``; afterwards the controls show the state and the image is redrawn. Returns
        what ``fn`` returned (None after an error)."""
        if self._closed:
            return None
        out = None
        self._commands_running += 1
        try:
            with self._acting():
                if wait_cursor:
                    QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
                try:
                    out = fn()
                finally:
                    if wait_cursor:
                        QtWidgets.QApplication.restoreOverrideCursor()
        except Exception as e:  # noqa: BLE001  (mrErrorDlg)
            with self._acting():
                report_error(e, title=label)
        finally:
            self._commands_running -= 1
        if not self._closed:
            self.sync()
            self.schedule_refresh()
        return out

    def _control(self, label, fn, *args, **kwargs):
        """A control's callback (align/manual.py) on the state -- after a field's pending edit
        (MATLAB's edit box commits when a click elsewhere takes the focus; Qt's buttons do not
        take it on macOS)."""
        self._commit_pending_edit()
        return self._run(label, lambda: fn(self.state, *args, **kwargs))

    def _command(self, tag):
        """A menu item (align/runner.py menu_dispatch). A pending edit of a field is taken first
        (as MATLAB's edit box commits when the focus leaves it). The items of RUN_DISABLED wait
        for a running alignment; a command that replaced the destination cancels an open
        Talairach tool (:meth:`_destination_replaced`)."""
        if self._closed or self._closing:
            return None
        label = MENU_LABELS.get(tag, tag)
        if self._refused_during_run(tag, label):
            return None
        fn = self._dispatch.get(tag)
        if fn is None:
            return None
        self._commit_pending_edit()
        before = self.state.volume_path
        out = self._run(label, fn, wait_cursor=tag in WAIT_CURSOR_TAGS)
        self._destination_replaced(before)
        return out

    def _refused_during_run(self, tag, label=None) -> bool:
        """While an alignment computes, the items of RUN_DISABLED (the menus disable them; this
        refuses them when called otherwise: scripts, the program's arguments) say so in the
        status bar and do nothing."""
        if not (self.runner.busy and tag in RUN_DISABLED):
            return False
        label = label or MENU_LABELS.get(tag, tag)
        self.show_message(f"{label}: wait until the alignment is computed, or stop it "
                          "(Compute Alignment > Stop Computing)")
        return True

    def _destination_replaced(self, before):
        """After a command: if it replaced the destination (``state.volume_path`` is no longer
        ``before``: File > Load Destination, Reload Source as Destination), an open Talairach
        tool -- started on the previous destination, whose OK would be refused anyway -- is
        cancelled (align/talairach.py cancel_current_tool: nothing stored or saved). Compared
        after the command, so that a cancelled file dialog leaves the tool open."""
        if self._closed:
            return
        after = self.state.volume_path
        if (None if before is None else str(before)) == (None if after is None else str(after)):
            return
        with self._acting():
            try:
                talairach.cancel_current_tool(TAL_CANCELLED)
            except Exception as e:  # noqa: BLE001  (the load itself went through)
                report_error(e, "(cancelling the Talairach tool)")

    def run_menu_item(self, tag):
        """Run the menu item ``tag`` (mrAlignGUI.fig's Tag) as if chosen: scripts and tests."""
        if tag == "quitMenuItem":
            return self._quit()
        return self._command(tag)

    def load_destination(self, path):
        """File > Load Destination (volume) with ``path`` (align/fileops.py load_vol): the
        program's first argument. Returns True when loaded (False, with the menu's message,
        while an alignment computes)."""
        if self._closed or self._closing or self._refused_during_run("loadVolMenuItem"):
            return False
        before = self.state.volume_path
        out = bool(self._run(MENU_LABELS["loadVolMenuItem"],
                             lambda: fileops.load_vol(self.state, path)))
        self._destination_replaced(before)
        return out

    def load_source(self, path):
        """File > Load Source (inplane) with ``path`` (align/fileops.py load_inplane): the
        program's second argument. Returns True when loaded (False, with the menu's message,
        while an alignment computes)."""
        if self._closed or self._closing or self._refused_during_run("loadInplaneMenuItem"):
            return False
        return bool(self._run(MENU_LABELS["loadInplaneMenuItem"],
                              lambda: fileops.load_inplane(self.state, path)))

    def _commit_pending_edit(self):
        """The field with the keyboard focus commits a changed text first (as when it loses the
        focus): a menu item or a button does not take the focus from it in Qt."""
        focus = _focus_widget()
        for f in self.fields.values():
            if f.widget is focus:
                f.finish(False)

    def _field_edited(self, tag, text):
        """transX_Callback ... rotZ_Callback (align/manual.py field_edited). Not while an
        alignment computes (the fields are disabled then: the run resets them at its end)."""
        if self.runner.busy:
            self.sync()
            return
        self._run(tag, lambda: manual.field_edited(self.state, tag, text))

    def _arrow(self, button):
        """Rot1L_Callback ... Trans3R_Callback (align/manual.py arrow_button) with the click's
        modifiers (not while an alignment computes)."""
        mods = button.click_modifiers()
        if self.runner.busy:
            return
        self._commit_pending_edit()
        self._run(button.tag, lambda: manual.arrow_button(self.state, button.tag,
                                                          modifiers=mods))

    def _slice_edited(self, value):
        """sliceSlider_Callback."""
        self._commit_pending_edit()
        self._run("Slice", lambda: manual.slice_slider(self.state, value))

    def _alpha_edited(self, value):
        """transparencySlider_Callback."""
        self._commit_pending_edit()
        self._run("Alpha", lambda: manual.transparency_slider(self.state, value))

    def _tal_done(self, talinfo):
        """The Talairach tool ended (its OK saved the base and enabled Export Talairach)."""
        if not self._closed:
            self.schedule_sync()

    def _advanced_menu(self):
        """Compute Alignment > Advanced Alignment Menu: the modeless dialog (align/manual.py
        advanced_alignment_menu, its Compute and Stop buttons the runner's); the open one is
        brought to the front instead of a second."""
        d = _live(self._advanced_dialog)
        if d is not None and d.isVisible():
            d.raise_()
            d.activateWindow()
            return d
        d = manual.advanced_alignment_menu(self.state, compute=self.runner.start,
                                           stop=self.runner.stop)
        self._advanced_dialog = d
        self._update_advanced_buttons()
        return d

    def _update_advanced_buttons(self):
        """While an alignment computes, the buttons that would change the alignment or compute
        on it are disabled: the Advanced Alignment Menu's identity / qform / sform / undo, and
        an open Check Alignment window's three recompute buttons (checkAlignment computes in the
        window's thread, on the half-computed alignment, and keeps corrected volumes of it).
        gui/paramsdialog.py has no call to enable a row: the buttons are found by their
        labels."""
        on = not self.runner.busy
        for d, labels in ((self._advanced_widget(), self._advanced_labels),
                          (self._check_dialog(), CHECK_BUTTON_LABELS)):
            if d is None:
                continue
            for b in d.findChildren(QtWidgets.QPushButton):
                if b.text() in labels and b.isEnabled() != on:
                    b.setEnabled(on)

    def _advanced_widget(self):
        d = self._advanced_dialog
        return _live(d) if isinstance(d, QtWidgets.QWidget) else None

    @staticmethod
    def _check_dialog():
        """The open Check Alignment window's dialog (align/checkfig.py), or None."""
        g = checkfig.open_check_alignment()
        d = getattr(g, "dialog", None) if g is not None else None
        return _live(d) if isinstance(d, QtWidgets.QWidget) else None

    # -- the alignment's events (align/runner.py; the window's thread) ------------------------
    def _can_handle_run_event(self) -> bool:
        """The runner's ``can_handle``: a question, the end or an error of the run waits while a
        modal dialog runs its event loop (the 'Stop it?' question, Preferences, a file dialog:
        MATLAB's question would open on top of it, the end would change the window under it) or
        a command of the window waits half-way -- as gui/jobs.py's job ends wait."""
        return (QtWidgets.QApplication.activeModalWidget() is None
                and not self._commands_running)

    def _defer_run_event(self, fn):
        """The runner's ``defer``: ``fn`` again in RETRY_SECONDS (through the poster: dropped
        with it)."""
        QtCore.QTimer.singleShot(int(round(RETRY_SECONDS * 1000)), self._poster, fn)

    def _join_worker(self, thread, timeout):
        """The runner's ``join`` (the window closes while an alignment computes): wait for its
        worker -- at most ``timeout`` seconds -- in JOIN_SLICE_SECONDS slices, letting Qt paint
        in between ('Stopping the alignment computation...', the wait cursor) but take no user
        input. The run's events delivered meanwhile are stale (AlignmentRunner.abandon) and do
        nothing; a close request or the application's Quit meanwhile is refused (the window is
        closing)."""
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        flags = QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
        while thread.is_alive():
            QtWidgets.QApplication.processEvents(flags)
            if deadline is None:
                thread.join(JOIN_SLICE_SECONDS)
                continue
            left = deadline - time.monotonic()
            if left <= 0:
                break
            thread.join(min(JOIN_SLICE_SECONDS, left))

    def _ask_run_question(self, key, title, text, choices, default):
        with self._acting():
            return self._ui.ask_question(text, list(choices), default, title=title)

    def _run_progress(self, text):
        return self._ui.progress(text, cancellable=True, background=True)

    def _run_display(self, xform):
        self.schedule_refresh()

    def _run_message(self, kind, text):
        with self._acting():
            if kind == "warn":
                mlr.warn(text)
            else:
                mlr.disp(text)
                self.show_message(text, 0)
                self._run_status = True
                self._run_last = str(text)

    def _run_state(self, event, result):
        """A run started or ended: the controls, menus and buttons that wait for it follow at
        once; the image is redrawn -- also after 'abandoned' with the alignment the run left in
        the state (``result``), while the window is still open. The status bar loses the run's
        message at its end -- but an external program's last word (how far the alignment moved,
        or that the program was stopped: align/external.py) stays for RUN_SUMMARY_MS, since the
        run's end is all the user sees of it."""
        if event == "started":
            self._run_last = ""
        elif self._run_status:
            self._run_status = False
            if event == "finished" and self._run_last.startswith("(externalAlignment)"):
                self.show_message(self._run_last, RUN_SUMMARY_MS)
            else:
                self.statusBar().clearMessage()
        if not self._closed and not self._closing:
            self.sync()
            self.schedule_refresh()

    # -- the window's place (MATLAB's figure Position, in characters) ------------------------
    @staticmethod
    def _screen_rects(point=None):
        """The primary screen's (x, y, width, height) -- MATLAB's origin is its bottom left --
        and the available part (without the menu bar and the Dock) of the screen showing
        ``point`` (x, y), else of the primary one; a 1440 x 900 screen when Qt has none (an
        offscreen platform)."""
        primary = QtGui.QGuiApplication.primaryScreen()
        if primary is None:
            return (0, 0, 1440, 900), (0, 0, 1440, 900)
        screen = None
        if point is not None:
            screen = QtGui.QGuiApplication.screenAt(QtCore.QPoint(int(point[0]), int(point[1])))
        screen = screen or primary
        s, a = primary.geometry(), screen.availableGeometry()
        return (s.x(), s.y(), s.width(), s.height()), (a.x(), a.y(), a.width(), a.height())

    def fig_position(self) -> list:
        """``get(handles.figure1,'Position')``: [left bottom width height] in MATLAB's
        characters (the .fig's Units: :attr:`fig_char`) from the bottom left of the primary
        screen."""
        g = self.geometry()
        whole, _avail = self._screen_rects()
        return geometry_figloc((g.x(), g.y(), g.width(), g.height()), self._fig_char, whole)

    def saved_position(self) -> list:
        """What File > Quit saves as figloc.mrAlignGUI (align/runner.py saved_figloc):
        :meth:`fig_position`, except that a width or height the window has only because it
        cannot be smaller (its controls' least size, more than the .fig's 99.8 characters of
        MATLAB's) is saved as the one it was placed with -- MATLAB's mrAlign keeps its own size
        unless the user made this window larger."""
        g = self.geometry()
        whole, _avail = self._screen_rects()
        hint = self.minimumSizeHint()
        minimum = (max(self.minimumWidth(), hint.width()),
                   max(self.minimumHeight(), hint.height()))
        return saved_figloc((g.x(), g.y(), g.width(), g.height()), minimum, self._placed,
                            self._fig_char, whole)

    def place(self, position=None):
        """Put the window where ``position`` (a figure Position in MATLAB's characters) says --
        by default the figloc preference 'mrAlignGUI' (mrGetFigLoc, align/fileops.py
        get_fig_loc), else the .fig's own Position --, kept on the screen (and at least as large
        as its controls need)."""
        if position is None:
            try:
                position = fileops.get_fig_loc("mrAlignGUI")
            except Exception as e:  # noqa: BLE001  (an unreadable preferences file: the .fig's)
                report_error(e, "(mrGetFigLoc)", quiet=True)
                position = None
        if not valid_figloc(position):
            position = FIGURE_POSITION
        whole, _avail = self._screen_rects()
        x, y, w, h = figloc_geometry(position, self._fig_char, whole)
        if w > 4 * whole[2] or h > 4 * whole[3]:              # (not characters after all)
            position = FIGURE_POSITION
            x, y, w, h = figloc_geometry(position, self._fig_char, whole)
        # (as large as the controls need -- Qt enforces that when the window shows, also when it
        #  is placed before it shows -- before it is kept on the screen)
        hint = self.minimumSizeHint()
        w, h = max(w, float(hint.width())), max(h, float(hint.height()))
        _whole, avail = self._screen_rects((x + w / 2, y + h / 2))   # (its screen, or the primary)
        x, y, w, h = fit_geometry((x, y, w, h), avail, top_margin=TITLE_BAR_MARGIN)
        self.setGeometry(int(round(x)), int(round(y)), int(round(w)), int(round(h)))
        self._placed = [float(v) for v in np.ravel(np.asarray(position, dtype=float))[:4]]

    # -- closing ------------------------------------------------------------------------------
    def _waiting_dialog(self) -> bool:
        """A dialog waits for its answer -- a command of the window half-way, MATLAB's question,
        the 'Stop it?' question, any modal dialog (another window's too): quitting or closing
        now would pull the window out from under it."""
        return bool(self._commands_running or self.runner.asking
                    or QtWidgets.QApplication.activeModalWidget() is not None)

    def _confirm_stop(self, what, button) -> bool:
        """'An alignment is being computed. Stop it and <what>?' -- counted as a command of the
        window while it is up (no second Quit or close under it; the run's question waits)."""
        self._commands_running += 1
        try:
            with self._acting():
                answer = self._ui.ask_question(
                    f"An alignment is being computed. Stop it and {what}?", [button, "Cancel"],
                    "Cancel")
        finally:
            self._commands_running -= 1
        return answer == button

    def _quit(self) -> bool:
        """File > Quit (quitMenuItem_Callback): ``clear global ALIGN``, mrSetFigLoc of the
        window's position (characters: :meth:`saved_position`) and saveMrDefaults --
        align/fileops.py quit_align --, then the window closes. A running alignment is stopped
        first (asked). Refused while a dialog waits for its answer (:meth:`_waiting_dialog`, a
        message in the status bar) and while the window is already closing. Returns True when
        the window closed."""
        if self._closed:
            return True
        if self._closing:
            return False                # (a close under way ends with the window closed)
        if self._waiting_dialog():
            self.show_message("Quit stopped: answer the dialog first")
            return False
        if self.runner.busy and not self._confirm_stop("quit", "Stop and quit"):
            return False
        position = self.saved_position()
        self._closing = True
        try:
            self._stop_run()
            with self._acting():
                try:
                    fileops.quit_align(self.state, position)
                except Exception as e:  # noqa: BLE001  (the window closes anyway)
                    report_error(e, title="Quit")
        finally:
            self._shutdown()
        self.close()
        return self._closed

    def closeEvent(self, event):  # noqa: N802
        """The window's close button (MATLAB's closereq: the figure deleted -- axes_DeleteFcn's
        ``clear global ALIGN`` --, no mrSetFigLoc, no saveMrDefaults), or File > Quit's close. A
        running alignment is stopped and its worker waited for -- after asking, when the user
        clicked the close button. Refused while a dialog waits for its answer
        (:meth:`_waiting_dialog`); a close request while the window is closing (one waiting for
        the worker) is refused quietly: that close ends with the window closed."""
        if self._closed:
            event.accept()
            return
        if self._closing:
            event.ignore()
            return
        if self._waiting_dialog():
            self.show_message("Close stopped: answer the dialog first")
            event.ignore()
            return
        if self.runner.busy and event.spontaneous() and not self._confirm_stop(
                "close mrAlign", "Stop and close"):
            event.ignore()
            return
        self._shutdown()
        event.accept()

    def _stop_run(self):
        """Abandon a running alignment and wait for its worker (the wait cursor meanwhile; the
        runner's join hook, :meth:`_join_worker`, lets the window paint while it waits -- the
        run's events are stale by then: AlignmentRunner.abandon makes them so before it
        waits)."""
        runner = self.runner
        if not runner.busy:
            runner.closed = True
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            self.show_message("Stopping the alignment computation...", 0)
            done = runner.shutdown(RUN_SHUTDOWN_SECONDS)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if not done:
            # the worker finishes its step on its own; its runner keeps the poster it posts to,
            # which must not be destroyed by the worker's thread
            log.warning("(mrAlign) the alignment did not stop within %s s; its result is "
                        "discarded", RUN_SHUTDOWN_SECONDS)
            _ORPHANS.append(runner)

    def _close_tools(self):
        """The windows the menus opened close with the window: the Talairach tool (as its
        Cancel), Check Alignment's, the Advanced Alignment Menu, the graph windows (the crop
        region's, the joint histograms). One that fails to close does not keep the others
        open."""
        try:
            tool = talairach.current_tool()
            if tool is not None:
                tool.cancel()
        except Exception as e:  # noqa: BLE001  (the window closes anyway)
            report_error(e, "(closing the Talairach tool)", quiet=True)
        try:
            g = checkfig.open_check_alignment()
            if g is not None:
                g.close()
        except Exception as e:  # noqa: BLE001
            report_error(e, "(closing Check Alignment)", quiet=True)
        d = self._advanced_widget()
        self._advanced_dialog = None
        if d is not None:
            try:
                d.close()
            except Exception as e:  # noqa: BLE001
                report_error(e, "(closing the Advanced Alignment Menu)", quiet=True)
        if self._ui is not None:
            try:
                self._ui.close_figures()
            except Exception as e:  # noqa: BLE001
                report_error(e, "(closing mrAlign's figures)", quiet=True)

    def _shutdown(self):
        """The window's end (its close button, File > Quit, the application quitting): the
        alignment stopped, the tools closed -- and then, whatever failed on the way, the
        application's event filter removed, the state's refresh hook dropped and ``mlr.ui``
        given back: never a filter or an interface left pointing at a closed window."""
        if self._closed:
            return
        self._closing = True
        try:
            self._sync_timer.stop()
            self._refresh_timer.stop()
            try:
                self._stop_run()
            except Exception:  # noqa: BLE001  (the window closes anyway)
                log.warning("(mrAlign) stopping the alignment failed while closing",
                            exc_info=True)
            self._close_tools()
        finally:
            app = QtWidgets.QApplication.instance()
            if app is not None:
                try:
                    app.removeEventFilter(self)
                except RuntimeError:
                    pass
                try:
                    app.aboutToQuit.disconnect(self._about_to_quit)
                except (RuntimeError, TypeError):
                    pass
            if self.state.refresh_hook == self._refresh_hook:
                self.state.refresh_hook = None
            try:
                self._leave_ui()
            finally:
                self._closed = True
                self._closing = False

    def _leave_ui(self):
        """The window's interface goes; the one it replaced as ``mlr.ui`` comes back (unless
        something installed another one since)."""
        ui, self._ui = self._ui, None
        if ui is None:
            return
        try:
            ui.remove_window(self)
        except Exception:  # noqa: BLE001  (mlr.ui is given back all the same)
            log.warning("(mrAlign) could not take the window out of its interface",
                        exc_info=True)
        previous, ui.previous_ui = ui.previous_ui, None
        if mlr.ui is ui and previous is not None:
            mlr.install_ui(previous)

    def _about_to_quit(self):
        """The application quits without the window having closed: the window ends (the
        alignment stopped, the tools closed, ``mlr.ui`` given back; nothing saved)."""
        if not self._closed:
            self._shutdown()

    def eventFilter(self, obj, event):  # noqa: N802
        """The application's Quit event (the Dock's Quit, logging out, a graph window's File >
        Quit: gui/dialogs.py request_quit) is File > Quit; ignored when the quit was refused
        (a dialog waits for its answer, the window is closing) or cancelled."""
        if (event.type() == QtCore.QEvent.Type.Quit and isinstance(obj, QtCore.QCoreApplication)
                and not self._closed):
            if self._quit():
                event.accept()
            else:
                event.ignore()
            return True
        return super().eventFilter(obj, event)
