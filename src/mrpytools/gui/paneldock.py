"""The plugins' panels (core/panels.py) drawn in the main window: MATLAB's uipanels on the right of
mrLoadRet's figure, with their uicontrols.

* :class:`PanelColumn` -- the column right of the image that holds a window's panels (MATLAB: x
  0.75, width 0.25 of the figure). The window shows it while one of its panels is visible, which
  narrows the image area, as mlrGuiSet 'dispPanel' narrows the image axes and the colour bar;
  hiding the last panel widens them again. Its preferred width follows the window's
  (:meth:`fit_width`, gui/panellayout.py column_width: 0.25 of it); it is not fixed: in a window
  too narrow for it and the image pane's least width the column gives way first, down to 200
  pixels, before the window gets wider (a fixed share would widen the window, then itself, and
  so on). The panels are stacked from the top where MATLAB puts them (panellayout.PanelStack: a
  panel keeps its place while others are hidden or shown, MATLAB's 'FIX' comments). Not a
  QDockWidget: MATLAB's panels have no title bar and cannot be floated, moved or resized by the
  user, and neither can these. Its :attr:`~PanelColumn.before_edit` hook runs before any control
  acts on the user's edit (the window ends an ROI tool or getpts there, as every other command
  does).
* :class:`PanelFrame` -- one panel: a frame with MATLAB's default uipanel look (an etched-in
  border, no title: mlrAdjustGUI's addPanel gives none), holding a widget per control at the
  control's normalized Position (panellayout.control_rect), placed again whenever the frame is
  resized.
* :class:`ControlWidget` and its subclasses -- a control and its Qt widget, both ways. The model's
  properties (Visible, Enable, String, Value, Min, Max, SliderStep, TooltipString,
  HorizontalAlignment, Position) are applied to the widget with its signals blocked; the user's
  action goes to core/panels.py ``user_edit``, and afterwards the widget shows the model again
  (so an edit the model refused, or a value the callback put back, is what the widget shows).
  Each user action runs the control's Callback once (none for a press of a slider's thumb
  without a move, or for leaving an edit box unchanged):

  ============  ==================  ==========================================================
  Style         widget              the user's action -> ``user_edit(control, value)``
  ============  ==================  ==========================================================
  popupmenu     QComboBox           an item chosen (also the same one): its 1-based number
  checkbox      QCheckBox           a click: None (the model toggles Value between Max and Min)
  radiobutton   QRadioButton        a click: None. Not auto-exclusive: MATLAB's radio buttons
                                    outside a uibuttongroup are independent toggles (the
                                    plugin's callback makes them exclusive)
  togglebutton  QPushButton         a click: None (checkable)
  pushbutton    QPushButton         a click: None
  edit          QLineEdit           Return (always), or leaving the box after changing its text:
                                    the text -- MATLAB runs an edit box's Callback then. One line,
                                    also for a box MATLAB makes multi-line (Max - Min > 1)
  slider        QSlider             an arrow key, Page Up / Down, or a left click in the trough
                                    (anywhere in the box beside the thumb): MATLAB's step from
                                    the Value (SliderStep(1) or (2) times Max - Min, clipped);
                                    holding the button in the trough repeats the step until the
                                    thumb reaches the pointer (Qt's auto-repeat; the last step
                                    puts it under the pointer); the thumb released after a drag:
                                    its value; the mouse wheel (with the focus) the value it
                                    moved to. Not while dragging -- a MATLAB slider's Callback
                                    runs on the release. The same on every platform: the
                                    panel's sliders have their own mouse rules
                                    (:class:`PanelSliderStyle`; macOS's style would move the
                                    thumb to a click in the trough)
  listbox       QListWidget         a selection: the 1-based item(s); several when Max - Min > 1
  text          QLabel              none (HorizontalAlignment; vertically centred, wrapped)
  frame         QFrame              none
  ============  ==================  ==========================================================

  Enable 'off' disables the widget; 'inactive' (MATLAB: looks enabled, takes no input) makes an
  edit box read-only and the other widgets ignore the mouse and the keyboard focus (the model
  takes no edit for either). A popup's String and Value come as two events, String first: a
  Value beyond the new list in between shows no item. The controls use macOS's small control
  size (Qt.WA_MacSmallSize; nothing elsewhere): MATLAB's panel packs 13 rows into half the
  window's height, and its two-word labels ('Overlay Alpha', 'Rotate around') wrap into their
  0.2-wide boxes, as MATLAB's do. What a widget shows of its control's properties, and when an
  edit box edits, is gui/panellayout.py's (Qt-free, tested anywhere).

The main window (gui/mainwindow.py) listens to core/panels.py's events and calls these; nothing
here listens to the model itself.
"""

from __future__ import annotations

import logging

from PySide6 import QtCore, QtWidgets

from ..core.panels import user_edit, view_panels
from ..core.ui import report_error
from . import panellayout as PL
from .widgets import WheelFocusSlider, blocked

__all__ = ["PanelColumn", "PanelFrame", "ControlWidget", "PopupWidget", "ButtonWidget",
           "TextWidget", "EditWidget", "SliderWidget", "ListWidget", "FrameWidget",
           "PanelSliderStyle", "STYLE_WIDGETS", "control_widget"]

log = logging.getLogger("mrpytools.gui")

_ALIGN = {"left": QtCore.Qt.AlignmentFlag.AlignLeft,
          "center": QtCore.Qt.AlignmentFlag.AlignHCenter,
          "right": QtCore.Qt.AlignmentFlag.AlignRight}


def _alignment(name) -> QtCore.Qt.AlignmentFlag:
    return _ALIGN.get(str(name), QtCore.Qt.AlignmentFlag.AlignHCenter) | \
        QtCore.Qt.AlignmentFlag.AlignVCenter


# ----------------------------------------------------------------------------------------------
# the sliders' mouse rules
# ----------------------------------------------------------------------------------------------
class PanelSliderStyle(QtWidgets.QProxyStyle):
    """The style of the panels' sliders: the application's own (its look), with MATLAB's mouse
    rules on every platform. QSlider asks its style which mouse buttons set the value where they
    click (SH_Slider_AbsoluteSetButtons) and which step by a page (SH_Slider_PageSetButtons):
    macOS's style answers the left (and middle) button and none -- a click in the trough would
    put the thumb under the click, and grabbing the thumb a pixel off its centre would move it
    --, Qt's common style the middle button and the left one. Here no button sets the value
    where it clicks and the left one steps by a page (SliderStep(2): MATLAB's trough click; a
    press on the thumb starts a drag and changes nothing until the thumb moves); holding it in
    the trough repeats the step until the thumb reaches the pointer
    (SH_Slider_StopMouseOverSlider: Qt then puts the thumb under the pointer). And the whole box
    beside the thumb is the trough (macOS's style takes a click in its thin bar only): a press in
    the thumb's column takes the thumb, anywhere else the trough.

    A widget's ``setStyle`` does not take the style over: its owner keeps it (a
    :class:`PanelFrame` makes one for its sliders, its child)."""

    def __init__(self, parent=None):
        app = QtWidgets.QApplication.instance()
        key = app.style().name() if app is not None else ""
        if key:
            super().__init__(key)           # (a new instance of the application's style)
        else:
            super().__init__()
        if parent is not None:
            self.setParent(parent)

    def styleHint(self, hint, option=None, widget=None, returnData=None):  # noqa: N802
        S = QtWidgets.QStyle.StyleHint
        if hint == S.SH_Slider_AbsoluteSetButtons:
            return 0
        if hint == S.SH_Slider_PageSetButtons:
            return QtCore.Qt.MouseButton.LeftButton.value
        if hint == S.SH_Slider_StopMouseOverSlider:
            return 1
        return super().styleHint(hint, option, widget, returnData)

    def hitTestComplexControl(self, control, option, pos, widget=None):  # noqa: N802
        S = QtWidgets.QStyle
        sc = super().hitTestComplexControl(control, option, pos, widget)
        if control == S.ComplexControl.CC_Slider and sc == S.SubControl.SC_None \
                and option.rect.contains(pos):
            handle = self.baseStyle().subControlRect(control, option,
                                                     S.SubControl.SC_SliderHandle, widget)
            orientation = widget.orientation() if isinstance(widget, QtWidgets.QAbstractSlider) \
                else getattr(option, "orientation", QtCore.Qt.Orientation.Horizontal)
            if orientation == QtCore.Qt.Orientation.Vertical:
                on_thumb = handle.top() <= pos.y() <= handle.bottom()
            else:
                on_thumb = handle.left() <= pos.x() <= handle.right()
            sc = S.SubControl.SC_SliderHandle if on_thumb else S.SubControl.SC_SliderGroove
        return sc


# ----------------------------------------------------------------------------------------------
# a control
# ----------------------------------------------------------------------------------------------
class ControlWidget:
    """A control of a panel (core/panels.py Control) and the Qt widget that shows it (module
    docstring). ``widget`` is the Qt widget, a child of the panel's frame; ``dead`` is set when
    the frame drops it (the model may still report a change before the widget is deleted);
    ``before_edit`` (or None) is called before the control acts on the user's edit."""

    #: the properties shown, in the order :meth:`apply_all` applies them (String before Value: a
    #: popup's items before its selection; Min, Max and SliderStep before a slider's Value)
    PROPERTIES = ("String", "Min", "Max", "SliderStep", "Value", "HorizontalAlignment",
                  "TooltipString", "Enable", "Visible")

    def __init__(self, control, parent, before_edit=None):
        self.control = control
        self.dead = False
        self.before_edit = before_edit
        self.widget = self.make(parent)
        self.widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_MacSmallSize, True)
        self._focus_policy = self.widget.focusPolicy()
        self.apply_all()

    def make(self, parent) -> QtWidgets.QWidget:
        """The Qt widget, its signals connected to the user's actions."""
        raise NotImplementedError

    # -- the model -> the widget ----------------------------------------------------------------
    def apply_all(self):
        """Show every property of the control (signals blocked)."""
        if self.dead:
            return
        with blocked(self.widget):
            for prop in self.PROPERTIES:
                self._apply(prop)

    def apply(self, prop):
        """Show the property ``prop`` (MATLAB's name), which changed (signals blocked)."""
        if self.dead or prop not in self.PROPERTIES:
            return
        with blocked(self.widget):
            self._apply(prop)

    def _apply(self, prop):
        c, w = self.control, self.widget
        if prop == "Visible":
            w.setVisible(c.get("Visible") == "on")
        elif prop == "Enable":
            self.set_enable(c.get("Enable"))
        elif prop == "TooltipString":
            w.setToolTip(c.get("TooltipString") or "")
        else:
            self.show_property(prop)

    def show_property(self, prop):
        """Show String, Min, Max, SliderStep, Value or HorizontalAlignment (what the style
        has)."""

    def set_enable(self, enable):
        """'on', 'off' (disabled) or 'inactive' (looks enabled, takes no input)."""
        w = self.widget
        w.setEnabled(enable != "off")
        inactive = enable == "inactive"
        w.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, inactive)
        w.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus if inactive else self._focus_policy)

    def place(self, x, y, w, h):
        """Put the widget at (x, y, w, h) pixels of the frame."""
        self.widget.setGeometry(int(x), int(y), int(w), int(h))

    # -- the user -> the model ------------------------------------------------------------------
    def edit(self, value=None) -> bool:
        """The user operated the widget: first ``before_edit`` (the window ends an ROI tool or
        getpts in progress, as any command does), then ``user_edit(control, value)`` -- the
        model changes as MATLAB's uicontrol does, then the Callback runs (an error in it is
        reported by core/panels.py) -- and the widget shows the model again. Returns whether the
        callback ran."""
        if self.dead:
            return False
        if self.before_edit is not None:
            try:
                self.before_edit()
            except Exception as e:  # noqa: BLE001  (reported; the edit goes on)
                report_error(e, f"(uicontrol {self.control.tag})")
        try:
            ran = user_edit(self.control, value)
        except Exception as e:  # noqa: BLE001  (user_edit reports a callback's error itself)
            report_error(e, f"(uicontrol {self.control.tag})")
            ran = False
        self.apply_all()
        return ran


class PopupWidget(ControlWidget):
    """Style 'popupmenu': a QComboBox; choosing an item (also the one shown) edits its 1-based
    number."""

    def make(self, parent):
        w = QtWidgets.QComboBox(parent)
        # (long base names must not set a minimum width: the Position does)
        w.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        w.setMinimumContentsLength(1)
        w.activated.connect(lambda index: self.edit(int(index) + 1))
        return w

    def show_property(self, prop):
        w = self.widget
        if prop == "String":
            items = PL.control_items(self.control.get("String"))
            if [w.itemText(i) for i in range(w.count())] != items:
                w.clear()
                w.addItems(items)
            prop = "Value"                  # (the same Value may now name another item)
        if prop == "Value":
            w.setCurrentIndex(PL.popup_index(self.control.get("Value"), w.count()))


class ButtonWidget(ControlWidget):
    """Styles 'checkbox' (QCheckBox), 'radiobutton' (QRadioButton, not auto-exclusive),
    'togglebutton' (a checkable QPushButton) and 'pushbutton' (QPushButton): a click edits with
    None (the model toggles Value between Max and Min, or only runs a push button's
    callback)."""

    def make(self, parent):
        style = self.control.get("Style")
        if style == "checkbox":
            w = QtWidgets.QCheckBox(parent)
        elif style == "radiobutton":
            w = QtWidgets.QRadioButton(parent)
            w.setAutoExclusive(False)       # independent toggles, as MATLAB's
        else:
            w = QtWidgets.QPushButton(parent)
            w.setCheckable(style == "togglebutton")
        w.clicked.connect(lambda checked=False: self.edit(None))
        return w

    def show_property(self, prop):
        w = self.widget
        if prop == "String":
            text = PL.control_text(self.control.get("String"))
            w.setText(text.replace("&", "&&"))                         # (no mnemonic)
        elif prop in ("Value", "Min", "Max") and w.isCheckable():
            w.setChecked(PL.is_checked(self.control.get("Value"), self.control.get("Max")))


class TextWidget(ControlWidget):
    """Style 'text': a QLabel, aligned by HorizontalAlignment, vertically centred, wrapped."""

    def make(self, parent):
        w = QtWidgets.QLabel(parent)
        w.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        w.setWordWrap(True)
        return w

    def show_property(self, prop):
        if prop == "String":
            self.widget.setText(PL.control_text(self.control.get("String"), multiline=True))
        elif prop == "HorizontalAlignment":
            self.widget.setAlignment(_alignment(self.control.get("HorizontalAlignment")))


class EditWidget(ControlWidget):
    """Style 'edit': a QLineEdit (one line, also when MATLAB's Max - Min > 1 makes the box
    multi-line). Return edits with the text (always, as MATLAB runs the Callback on Return);
    leaving the box edits only if its text differs from the control's String (MATLAB: after a
    change) -- gui/panellayout.py edit_commits."""

    def make(self, parent):
        w = QtWidgets.QLineEdit(parent)
        self._return_pending = False
        w.returnPressed.connect(self._returned)
        w.editingFinished.connect(self._finished)
        return w

    def _returned(self):
        # Qt emits editingFinished right after returnPressed: that one edits, once
        self._return_pending = True

    def _finished(self):
        returned, self._return_pending = self._return_pending, False
        text = self.widget.text()
        if PL.edit_commits(text, self.control.get("String"), returned):
            self.edit(text)

    def show_property(self, prop):
        w = self.widget
        if prop == "String":
            text = PL.control_text(self.control.get("String"))
            if w.text() != text:
                w.setText(text)
        elif prop == "HorizontalAlignment":
            w.setAlignment(_alignment(self.control.get("HorizontalAlignment")))

    def set_enable(self, enable):
        self.widget.setEnabled(enable != "off")
        self.widget.setReadOnly(enable == "inactive")


class SliderWidget(ControlWidget):
    """Style 'slider': a QSlider on gui/panellayout.py SliderScale's positions (horizontal when
    the Position is wider than high), with the frame's :class:`PanelSliderStyle` (MATLAB's mouse
    rules). An arrow key, Page Up / Down or a click in the trough edits with MATLAB's step from
    the control's Value; releasing the thumb after dragging it edits with its value (a press and
    release without a move edits nothing); the mouse wheel (with the focus, gui/widgets.py
    WheelFocusSlider) edits with the value it moved to -- a move that leaves the thumb where the
    Value is (the wheel at either end; Qt's second report of a style's absolute-set click)
    edits nothing (SliderScale.moved)."""

    _KINDS = {
        QtWidgets.QAbstractSlider.SliderAction.SliderSingleStepAdd.value: "minor+",
        QtWidgets.QAbstractSlider.SliderAction.SliderSingleStepSub.value: "minor-",
        QtWidgets.QAbstractSlider.SliderAction.SliderPageStepAdd.value: "major+",
        QtWidgets.QAbstractSlider.SliderAction.SliderPageStepSub.value: "major-",
        QtWidgets.QAbstractSlider.SliderAction.SliderToMinimum.value: "min",
        QtWidgets.QAbstractSlider.SliderAction.SliderToMaximum.value: "max",
    }
    _MOVE = QtWidgets.QAbstractSlider.SliderAction.SliderMove.value

    def make(self, parent):
        self.scale = PL.SliderScale()
        self._pressed_at = None
        w = WheelFocusSlider(QtCore.Qt.Orientation.Horizontal, parent)
        slider_style = getattr(parent, "slider_style", None)
        if callable(slider_style):
            w.setStyle(slider_style())
        w.actionTriggered.connect(self._action)
        w.sliderPressed.connect(self._pressed)
        w.sliderReleased.connect(self._released)
        return w

    def show_property(self, prop):
        c, w = self.control, self.widget
        if prop in ("Min", "Max", "SliderStep"):
            self.scale = PL.SliderScale(c.get("Min"), c.get("Max"), c.get("SliderStep"))
            # (no range: a thumb that cannot move -- MATLAB does not draw such a slider)
            w.setRange(0, self.scale.positions if self.scale.span > 0 else 0)
            w.setSingleStep(self.scale.single_step())
            w.setPageStep(self.scale.page_step())
            prop = "Value"
        if prop == "Value":
            w.setValue(self.scale.position(c.get("Value")))

    def place(self, x, y, w, h):
        self.widget.setOrientation(QtCore.Qt.Orientation.Horizontal if w >= h
                                   else QtCore.Qt.Orientation.Vertical)
        super().place(x, y, w, h)

    def _action(self, action):
        # (emitted with the thumb moved and the value not yet set; QAbstractSlider then sets the
        # value to the thumb's position, which apply_all has put where the model's Value is)
        action = int(getattr(action, "value", action))
        kind = self._KINDS.get(action)
        if kind is not None:
            self.edit(self.scale.stepped(self.control.get("Value"), kind))
        elif action == self._MOVE and not self.widget.isSliderDown():
            # the wheel (or a style's absolute-set click: PanelSliderStyle has none); a move to
            # where the Value is already -- the wheel at an end, Qt's second report of a click
            # -- is no edit (the drag that may follow a click ends with the release)
            value = self.scale.moved(self.widget.sliderPosition(), self.control.get("Value"))
            if value is not None:
                self.edit(value)

    def _pressed(self):
        self._pressed_at = self.widget.sliderPosition()

    def _released(self):
        position = self.widget.sliderPosition()
        moved = self._pressed_at is None or position != self._pressed_at
        self._pressed_at = None
        if moved:
            self.edit(self.scale.value(position))
        else:
            self.apply_all()                # (not moved: the thumb back where the Value is)


class ListWidget(ControlWidget):
    """Style 'listbox': a QListWidget, several items selectable when Max - Min > 1; a selection
    edits with its 1-based item(s)."""

    def make(self, parent):
        w = QtWidgets.QListWidget(parent)
        w.itemSelectionChanged.connect(self._selected)
        return w

    def show_property(self, prop):
        c, w = self.control, self.widget
        if prop == "String":
            items = PL.control_items(c.get("String"))
            if [w.item(i).text() for i in range(w.count())] != items:
                w.clear()
                w.addItems(items)
            prop = "Value"
        if prop in ("Min", "Max"):
            w.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection
                               if PL.listbox_multiple(c.get("Min"), c.get("Max")) else
                               QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
            prop = "Value"
        if prop == "Value":
            chosen = PL.listbox_rows(c.get("Value"))
            for i in range(w.count()):
                w.item(i).setSelected(i in chosen)

    def _selected(self):
        self.edit(PL.listbox_value(self.widget.row(it) + 1 for it in self.widget.selectedItems()))


class FrameWidget(ControlWidget):
    """Style 'frame': a box, no input."""

    def make(self, parent):
        w = QtWidgets.QFrame(parent)
        w.setFrameShape(QtWidgets.QFrame.Shape.Box)
        w.setFrameShadow(QtWidgets.QFrame.Shadow.Sunken)
        return w


#: the widget class of each uicontrol style
STYLE_WIDGETS = {"popupmenu": PopupWidget, "checkbox": ButtonWidget,
                 "radiobutton": ButtonWidget, "togglebutton": ButtonWidget,
                 "pushbutton": ButtonWidget, "text": TextWidget, "edit": EditWidget,
                 "slider": SliderWidget, "listbox": ListWidget, "frame": FrameWidget}


def control_widget(control, parent, before_edit=None) -> ControlWidget:
    """The :class:`ControlWidget` of ``control``'s Style, its widget a child of ``parent`` (a
    :class:`PanelFrame` gives its sliders its :class:`PanelSliderStyle`), ``before_edit`` called
    before each of the user's edits."""
    return STYLE_WIDGETS.get(control.get("Style"), TextWidget)(control, parent, before_edit)


# ----------------------------------------------------------------------------------------------
# a panel
# ----------------------------------------------------------------------------------------------
class PanelFrame(QtWidgets.QFrame):
    """A panel (core/panels.py Panel) as MATLAB's uipanel: an etched-in border without a title,
    a widget per control at its Position in the area inside the border. ``before_edit`` (or
    None) is called before any of its controls acts on the user's edit."""

    def __init__(self, panel, parent=None, before_edit=None):
        super().__init__(parent)
        self.panel = panel
        self.before_edit = before_edit
        self._slider_style = None           # (made with the first slider: slider_style)
        self.setFrameShape(QtWidgets.QFrame.Shape.Box)
        self.setFrameShadow(QtWidgets.QFrame.Shadow.Sunken)
        self.setLineWidth(1)
        self.setMidLineWidth(0)
        self._controls: dict = {}           # Control -> ControlWidget, in the order added
        for control in list(panel.controls.values()):
            self.add_control(control)

    def slider_style(self) -> PanelSliderStyle:
        """The style of the panel's sliders (:class:`PanelSliderStyle`), the frame's child: it
        lives as long as the sliders do."""
        if self._slider_style is None:
            self._slider_style = PanelSliderStyle(self)
        return self._slider_style

    def add_control(self, control) -> ControlWidget:
        """Draw a control added to the panel (its properties all set already)."""
        cw = self._controls.get(control)
        if cw is None:
            cw = control_widget(control, self, self._before_edit)
            self._controls[control] = cw
            self._place(control)
        return cw

    def _before_edit(self):
        if self.before_edit is not None:
            self.before_edit()

    def control_changed(self, control, prop):
        """The model's 'property' event: show the change (a control not seen yet is added)."""
        if control not in self._controls:
            self.add_control(control)
        elif prop == "Style":
            self._remove(control)
            self.add_control(control)
        elif prop in ("Position", "Units"):
            self._place(control)
        else:
            self._controls[control].apply(prop)

    def control_widget(self, tag) -> "ControlWidget | None":
        """The :class:`ControlWidget` of the control added as ``tag``."""
        return next((cw for c, cw in self._controls.items() if c.tag == tag), None)

    def widget(self, tag) -> "QtWidgets.QWidget | None":
        """The Qt widget of the control added as ``tag``."""
        cw = self.control_widget(tag)
        return None if cw is None else cw.widget

    def dispose(self):
        """The panel is gone: its widgets take no more events (they go with the frame)."""
        for cw in self._controls.values():
            cw.dead = True
        self._controls.clear()

    def _remove(self, control):
        cw = self._controls.pop(control, None)
        if cw is not None:
            cw.dead = True
            cw.widget.hide()
            cw.widget.deleteLater()

    def _place(self, control):
        cw = self._controls.get(control)
        if cw is None:
            return
        r = self.contentsRect()
        x, y, w, h = PL.control_rect(control.get("Position"), r.width(), r.height(),
                                     control.get("Units"))
        cw.place(r.x() + x, r.y() + y, w, h)

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        for control in list(self._controls):
            self._place(control)


# ----------------------------------------------------------------------------------------------
# the column
# ----------------------------------------------------------------------------------------------
class PanelColumn(QtWidgets.QWidget):
    """The column right of the main window's image that holds its view's panels (module
    docstring). The window adds a :class:`PanelFrame` per panel (:meth:`add_panel`), tells it
    when a panel was shown or hidden (:meth:`panel_visibility`) or removed
    (:meth:`remove_panel`), and gives it the window's width (:meth:`fit_width`): the column's
    preferred and largest width is 0.25 of it, its least width 200 pixels (a size hint and the
    Maximum size policy: the window's layout narrows the column before it widens the window).
    The column shows itself while one of its panels is visible. ``before_edit`` (or None: the
    window sets its _cancel_tool) is called before any panel's control acts on the user's
    edit."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._frames: dict = {}             # Panel -> PanelFrame, in the order added
        self._stack = PL.PanelStack()
        self._margin_px = 0
        self._preferred_width = PL.COLUMN_MIN_WIDTH
        #: called before a panel's control acts on the user's edit (the window: _cancel_tool)
        self.before_edit = None
        self.setMinimumWidth(PL.COLUMN_MIN_WIDTH)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Maximum,
                           QtWidgets.QSizePolicy.Policy.Preferred)
        self.hide()

    def sizeHint(self):  # noqa: N802
        """The preferred width (:meth:`fit_width`; with the Maximum policy also the largest the
        layout gives)."""
        return QtCore.QSize(self._preferred_width, 0)

    def frame(self, panel) -> "PanelFrame | None":
        return self._frames.get(panel)

    def frames(self) -> list:
        return list(self._frames.values())

    def panels(self) -> list:
        return list(self._frames)

    def add_panel(self, panel) -> PanelFrame:
        """A frame for ``panel`` with its controls; shown at its place if the panel is
        visible."""
        frame = self._frames.get(panel)
        if frame is None:
            frame = PanelFrame(panel, self, before_edit=self._before_edit)
            frame.hide()
            self._frames[panel] = frame
            self.panel_visibility(panel)
        return frame

    def _before_edit(self):
        if self.before_edit is not None:
            self.before_edit()

    def remove_panel(self, panel):
        """The panel is gone (its view was deleted, or the session closed)."""
        frame = self._frames.pop(panel, None)
        self._stack.forget(panel)
        if frame is not None:
            frame.dispose()
            frame.hide()
            frame.deleteLater()
        self._update()

    def clear(self):
        for panel in list(self._frames):
            self.remove_panel(panel)

    def panel_visibility(self, panel):
        """``panel.visible`` changed: a panel shown goes under the visible panels added before
        it (MATLAB's dispPanel), one hidden leaves its place empty."""
        frame = self._frames.get(panel)
        if frame is None:
            return
        if panel.visible:
            self._stack.show(panel, self._rows(panel))
            frame.show()
            frame.raise_()                  # (MATLAB's panel shown last is on top)
        else:
            frame.hide()
        self._update()

    def fit_width(self, window_width):
        """The window is ``window_width`` pixels wide: the column would take 0.25 of it (its
        size hint: the layout gives it less in a window too narrow for everything, down to 200
        pixels), and the panels end MATLAB's margin (0.01 of it) before its right edge."""
        self._margin_px = PL.right_margin(window_width)
        width = PL.column_width(window_width)
        if width != self._preferred_width:
            self._preferred_width = width
            self.updateGeometry()           # (the layout asks for the new size hint)
        self._place()

    def _rows(self, panel=None) -> list:
        """(panel, size, visible) of the view's panels in the order added (MATLAB's MLR.panels
        of the view): the model's list, or this column's when the view is gone."""
        rows = []
        if panel is not None and panel.view is not None:
            rows = [(p, p.size, p.visible) for p in view_panels(panel.view_num)]
        if not rows or (panel is not None and all(p is not panel for p, _, _ in rows)):
            rows = [(p, p.size, p.visible) for p in self._frames]
        return rows

    def _place(self):
        if not self._frames:
            return
        rects = self._stack.rects([(p, p.size, p.visible) for p in self._frames], self.width(),
                                  self.height(), self._margin_px)
        for panel, frame in self._frames.items():
            r = rects.get(panel)
            if r is not None:
                frame.setGeometry(*r)

    def _update(self):
        self.setVisible(any(p.visible for p in self._frames))
        self._place()

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._place()
