"""mlrAdjustGUI's panels and controls without Qt: the model a plugin's panel is made of, which the
GUI draws as a docked panel and follows.

MATLAB plugins add a panel to the right side of mrLoadRet's window and uicontrols to it
(``mlrAdjustGUI(v,'add','panel',name,size)``, ``mlrAdjustGUI(v,'add','control',tag,'panel',name,
property,value,...)``), then find a control by its tag (``mlrAdjustGUI(v,'get',tag)``: the
uicontrol's handle), read and change it (``get(h,prop)``, ``set(h,prop,value)``,
``mlrAdjustGUI(v,'set',tag,prop,value)``), and the control's ``Callback`` runs when the user
operates it. Here the same calls build a Qt-free model -- :class:`Panel` and :class:`Control` --
which a plugin's code reads and writes as MATLAB's does, and which the GUI draws::

    from mrpytools.core.panels import adjust_gui
    adjust_gui(v, 'add', 'panel', 'Multiple base display', .5)
    adjust_gui(v, 'add', 'control', 'multiBaseCheckbox', 'panel', 'Multiple base display',
               'style', 'checkbox', 'position', [0.01, 0.84, 0.48, 0.07],
               'String', 'MultiDisplay', 'Callback', (multi_base_checkbox, 'base'))
    h = adjust_gui(v, 'get', 'multiBaseCheckbox')      # the Control (MATLAB: its handle)
    h.get('Value'); h.set('Value', 1)                   # get(h,'Value'); set(h,'Value',1)
    adjust_gui(v, 'set', 'multiBaseCheckbox', 'Visible', 'off')

A control's properties are read and written by MATLAB's property names, case-insensitively and
abbreviated as MATLAB allows ('style', 'pos', 'unit'), with MATLAB's values: 'on'/'off' for
Visible and Enable (True/False are taken), Style 'popupmenu' for 'popup', a number given as
String stored as the text MATLAB's uicontrol shows ('%g': :func:`uicontrol_number_text`), a
cell of strings as a list. The properties: Style,
Position (normalized [x y w h] in the panel), String (a str, or a list of str for popupmenus and
listboxes), Value (a float; a tuple for a listbox with several items chosen; None for MATLAB's
[]), Min, Max, SliderStep ([minor major], fractions of Max - Min), Visible, Enable ('on', 'off',
'inactive'), HorizontalAlignment, Callback, TooltipString, Tag, Units, UserData -- with MATLAB's
defaults (Value 0, Min 0, Max 1, SliderStep [0.01 0.1], HorizontalAlignment 'center'; a popup
menu or listbox created without a Value starts on its first item, as MATLAB's do). The Callback
is a function or MATLAB's cell ``{fn, extra, ...}`` (a tuple or list): it is called as
``fn(view, control, extra, ...)`` -- MATLAB's ``fn(hObject, eventdata, extra, ...)``, whose
callbacks get the view with ``viewGet(getfield(guidata(hObject),'viewNum'),'view')``.

For the GUI
-----------
* **Where the panels are.** ``view_panels(v)`` -- the view's :class:`Panel` s in the order they
  were added (``mlr.panels`` holds every view's, as MATLAB's MLR.panels; None before the first).
  A panel has ``name``, ``size`` (MATLAB's percent size: the fraction of the window's height it
  takes, stacked from the top on the right side of the window: x 0.75, width 0.25), ``visible``,
  ``view_num`` and ``controls`` ({tag: :class:`Control`} in creation order). A control has
  ``tag``, ``panel`` and its properties: ``control.get('Value')``, ``control.properties()`` (a
  dict of all of them, MATLAB's names). A plugin installs its panel when the view's window opens
  (core/lastview.py mr_open_window runs the plugins' installs before mrLastView.mat is restored).
* **What to listen to.** ``add_listener(fn)``: ``fn(event)`` for every change of every panel, a
  :class:`PanelEvent` ``(kind, panel, control, prop, value)`` with ``kind`` 'panel' (a panel was
  added: build its dock; its controls follow as 'control' events), 'control' (a control was
  added, its properties all set already), 'property' (a control's property changed: ``prop`` is
  its MATLAB name, ``value`` the new value), 'visible' (the panel was shown or hidden:
  ``panel.visible``) or 'removed' (the panel is gone: remove its dock -- see below).
  ``panel.add_listener(fn)`` / ``control.add_listener(fn)`` get the events of that panel /
  control only. Events come only for actual changes, after the change. The properties a plugin
  changes while it runs: Visible (mlrAnatomy shows its plane controls only for a plane base),
  String (the base list, the edit boxes, a colour added to the popup), Value (sliders, radio
  buttons, checkboxes, popup selections), Min / Max / SliderStep (MATLAB's mlrAnatomy changes
  them for its fascicle sliders), Enable.
* **A popup's list and selection are two events.** A plugin sets a popup menu's String and then
  its Value with two calls, as MATLAB's code does (mlrAnatomy's base list:
  ``mlr_anatomy_base_change`` sets String, then Value), so a listener gets the new list first,
  while Value is still the old one -- which may be beyond the new list for a moment (MATLAB
  draws nothing for such a popup until its Value is valid). Show no item then, or clamp, and
  take the Value event that follows; never write a clamped Value back into the model.
* **Radio buttons are independent toggles.** MATLAB's plugins create their radio buttons as
  plain uicontrols, not in a uibuttongroup, so MATLAB does not make them exclusive: the
  plugin's callback does (mlrAnatomy's X / Y / Z set all three Values to 0 and the clicked one
  to 1). The GUI must not group them -- Qt's ``autoExclusive`` off, no QButtonGroup -- and must
  call ``user_edit`` on every click, also on a button already checked (a click toggles it, as
  MATLAB's; the callback then sets the Values it wants, which come back as 'property' events).
* **When panels go away.** A view's panels go when the view is deleted (core/view.py
  delete_view), every panel when the session closes (core/mlr.py close_session, which
  open_session also runs before it reads another session): each panel is taken out of
  ``mlr.panels`` and then ``PanelEvent(kind='removed', panel=<the Panel>, control=None,
  prop=None, value=None)`` goes to the panel's own listeners and the global ones (an exception
  in one of these listeners is logged and the others still get the event: the view or session
  goes all the same). During the event the view still exists (``panel.view``); after it no
  event comes for that panel any more, its and its controls' own listeners are dropped, and
  the Panel object stays readable (its ``view`` is None once the view is gone).
* **What to call when the user operates a control.** ``user_edit(control, value)``: it changes
  the control as MATLAB's widget would -- a popup menu or listbox: ``value`` is the 1-based item
  chosen; a slider: the new position (clipped to [Min, Max]); an edit box: the text (the callback
  runs when the edit is finished, as MATLAB's); a checkbox, radio button or toggle button: a click
  toggles Value between Max and Min (``value`` None), or ``value`` True/False sets it -- and then
  runs the Callback. The change itself comes back as a 'property' event, and so may whatever the
  callback changes (block the widget's own signals while applying an event). An error in a
  callback is reported through ``mlr.ui`` (MATLAB prints 'Error while evaluating UIControl
  Callback' and goes on); ``user_edit`` returns whether the callback ran. A control that is
  hidden or not enabled ('off' or 'inactive') takes no edit. After a callback the GUI redraws if
  the callback asked for it (``mlr.refresh_display``, as for any command).
* **Shown and hidden.** ``panel.visible``: True after ``add_panel`` (MATLAB's addPanel displays
  it at once, if there is room: the visible panels' sizes cannot add up to more than 1), changed
  by ``disp_panel(v, name)`` / ``hide_panel(v, name)`` (mlrGuiSet 'dispPanel' / 'hidePanel').
  These also call the ``mlr.gui_set`` hook as MATLAB calls mlrGuiSet ('addPanel', 'dispPanel',
  'hidePanel' with the panel's name), which QtUI answers with a resync like any mlrGuiSet: the
  panel's own state comes with the model's events.
  MATLAB's addPanel also puts a checked item named after the panel into the View menu, after
  'Remove All Overlays' (a separator above the first one): the window's own item, checked while
  the panel is visible; choosing it calls ``hide_panel`` / ``disp_panel`` (mlrAdjustGUIPanel).
  mrLastView.mat keeps which panels were hidden (viewSettings.panels, :func:`panels_cells`); the
  restore hides them again (core/lastview.py) -- after the plugins installed them.

Deviations (docs/differences.md, "mlrAnatomy plugin and FreeSurfer label import"): the model
needs no figure -- MATLAB's mlrAdjustGUI does nothing for a view without one, but scripts and
tests install a plugin on a view without a window here --; a control can only be added to a
panel (MATLAB adds one without a 'panel' to the main window, whose own controls are the GUI's
here); adding a panel a view already has returns it (MATLAB adds a second entry to MLR.panels);
mlrGuiSet's dispPanel / hidePanel do not redraw (MATLAB resizes its image axes and redraws: the
window's layout does that here); menus, interrogators and colormaps are registrations
(plugins/registry.py), not mlrAdjustGUI calls.
"""

from __future__ import annotations

import logging
from typing import Any, NamedTuple, Optional

import numpy as np

from ..mlab import num2str as matlab_num2str
from ..mlab import sprintf_g as _g                     # noqa: F401  (the old private name)
from ..mlab import sprintf_i
from .mlr import mlr

__all__ = ["Panel", "Control", "PanelEvent", "adjust_gui", "add_panel", "add_control",
           "disp_panel", "hide_panel", "view_panels", "find_panel", "find_control", "user_edit",
           "run_callback", "add_listener", "remove_listener", "panels_cells", "remove_panels",
           "STYLES", "PROPERTIES", "matlab_num2str", "sprintf_i", "uicontrol_number_text"]

log = logging.getLogger("mrpytools.panels")

#: uicontrol styles (MATLAB accepts a unique abbreviation: 'popup', 'radio', ...)
STYLES = ("pushbutton", "togglebutton", "radiobutton", "checkbox", "edit", "text", "slider",
          "frame", "listbox", "popupmenu")
#: the uicontrol properties of the model, by MATLAB name, with MATLAB's defaults
PROPERTIES = {
    "Style": "pushbutton",
    "Units": "normalized",              # (mlrAdjustGUI's addControl sets 'unit','normalized')
    "Position": (0.0, 0.0, 0.0, 0.0),
    "String": "",
    "Value": 0.0,
    "Min": 0.0,
    "Max": 1.0,
    "SliderStep": (0.01, 0.1),
    "Visible": "on",
    "Enable": "on",
    "HorizontalAlignment": "center",
    "Callback": None,
    "TooltipString": "",
    "Tag": "",
    "UserData": None,
}
_BY_LOWER = {name.lower(): name for name in PROPERTIES}
_ALIASES = {"tooltip": "TooltipString"}          # (MATLAB's newer name of TooltipString)
_ENUMS = {
    "Visible": ("on", "off"),
    "Enable": ("on", "off", "inactive"),
    "HorizontalAlignment": ("left", "center", "right"),
    "Units": ("pixels", "normalized", "inches", "centimeters", "points", "characters"),
}

# global listeners: fn(event) for every event of every panel
_LISTENERS: list = []


class PanelEvent(NamedTuple):
    """A change of the panel model (see the module docstring, "For the GUI"). ``kind``: 'panel'
    (a panel was added), 'visible' (``panel.visible`` changed), 'control' (``control`` was added
    to ``panel``), 'property' (``control``'s property ``prop`` -- its MATLAB name -- is now
    ``value``) or 'removed' (``panel`` was taken out of ``mlr.panels``: its view was deleted or
    the session closed; ``control``, ``prop`` and ``value`` are None)."""
    kind: str
    panel: "Panel"
    control: Optional["Control"] = None
    prop: Optional[str] = None
    value: Any = None


def add_listener(fn):
    """Call ``fn(event)`` (a :class:`PanelEvent`) after every change of any panel -- also the
    panels added from now on. Returns ``fn``."""
    if fn not in _LISTENERS:
        _LISTENERS.append(fn)
    return fn


def remove_listener(fn):
    """Stop calling ``fn`` (no error if it was not listening)."""
    if fn in _LISTENERS:
        _LISTENERS.remove(fn)


def _notify(event: PanelEvent):
    if event.panel._removed:
        return                      # (out of mlr.panels: its 'removed' event was the last)
    targets = []
    if event.control is not None:
        targets += event.control._listeners
    targets += event.panel._listeners
    targets += _LISTENERS
    for fn in list(targets):
        fn(event)


# ==============================================================================================
# MATLAB's text conversions: matlab_num2str (num2str) and sprintf_i are mlab's -- MATLAB-behaviour
# helpers live there --, imported above so that they stay importable from here; what a
# uicontrol's String becomes when it is set to a number is uicontrol_number_text (below)
# ==============================================================================================


# ==============================================================================================
# property values
# ==============================================================================================
def _is_empty(x) -> bool:
    if x is None:
        return True
    if isinstance(x, (str, list, tuple)):
        return len(x) == 0
    return isinstance(x, np.ndarray) and x.size == 0


def _floats(x, n=None, what="") -> tuple:
    a = np.ravel(np.asarray(x, dtype=float))
    if n is not None and a.size != n:
        raise ValueError(f"{what} must have {n} elements, got {a.size}")
    return tuple(float(t) for t in a)


def _scalar(x, what) -> float:
    a = np.ravel(np.asarray(x, dtype=float))
    if a.size != 1:
        raise ValueError(f"{what} must be a number")
    return float(a[0])


def _enum(value, choices, what) -> str:
    """MATLAB's enumerated values: case-insensitive, a unique abbreviation accepted."""
    if isinstance(value, (bool, np.bool_)) and choices[:2] == ("on", "off"):
        return "on" if value else "off"
    if not isinstance(value, str):
        if choices[:2] == ("on", "off") and np.size(value) == 1:   # 1/0 (MATLAB's OnOffSwitchState)
            return "on" if float(np.ravel(value)[0]) else "off"
        raise ValueError(f"bad value for {what}: {value!r}")
    v = value.strip().lower()
    if v in choices:
        return v
    hits = [c for c in choices if c.startswith(v)] if v else []
    if len(hits) == 1:
        return hits[0]
    raise ValueError(f"bad value {value!r} for {what}: one of {', '.join(choices)}")


def uicontrol_number_text(value) -> str:
    """The text a uicontrol shows when its String is set to a number: MATLAB writes a scalar with
    '%g' -- six significant digits: 0.37 '0.37', 1 '1', 1/3 '0.333333', 1e-05 '1e-05',
    123456.789 '123457' (measured in R2025b by validation/anatomy_check.m section E; not
    num2str, which writes 1/3 as '0.33333'). A vector is written as num2str writes it: never
    measured (no plugin sets one)."""
    a = np.ravel(np.asarray(value, dtype=float))
    if a.size == 1:
        return _g(float(a[0]), 6)
    return matlab_num2str(value)


def _string(value):
    """A uicontrol's String: a str, or a list of str (a cell of strings, one item per line); a
    number becomes its text as MATLAB's uicontrol writes it (:func:`uicontrol_number_text`)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray) and value.dtype == object:
        return [str(x) for x in value.ravel(order="F")]
    if isinstance(value, (list, tuple)):
        if all(isinstance(x, str) for x in value):
            return [str(x) for x in value]
        raise ValueError(f"String must be text or a list of text, got {value!r}")
    if isinstance(value, np.ndarray) and value.dtype.kind in "US":
        return [str(x) for x in value.ravel()]
    return uicontrol_number_text(value)


def _value(value):
    """A uicontrol's Value: a float; a tuple of floats (several items of a listbox); None for
    MATLAB's []."""
    if _is_empty(value):
        return None
    a = np.ravel(np.asarray(value, dtype=float))
    if a.size == 1:
        return float(a[0])
    return tuple(float(t) for t in a)


def _callback(value):
    if value is None or (isinstance(value, str) and value == ""):
        return None
    if callable(value):
        return value
    if isinstance(value, (tuple, list)) and value and callable(value[0]):
        return tuple(value)
    raise ValueError(f"Callback must be a function or (function, extra, ...), got {value!r}")


def _normalize(name, value):
    if name == "Style":
        return _enum(value, STYLES, "Style")
    if name in _ENUMS:
        return _enum(value, _ENUMS[name], name)
    if name == "Position":
        return _floats(value, 4, "Position")
    if name == "SliderStep":
        return _floats(value, 2, "SliderStep")
    if name in ("Min", "Max"):
        return _scalar(value, name)
    if name == "Value":
        return _value(value)
    if name == "String":
        return _string(value)
    if name == "Callback":
        return _callback(value)
    if name in ("TooltipString", "Tag"):
        if not isinstance(value, str):
            raise ValueError(f"{name} must be text")
        return value
    return value                                    # UserData


def _same(a, b) -> bool:
    if a is b:
        return True
    try:
        return type(a) is type(b) and bool(a == b)
    except Exception:  # noqa: BLE001
        return False


def _copy(value):
    return list(value) if isinstance(value, list) else value


# ==============================================================================================
# the model
# ==============================================================================================
class Control:
    """A uicontrol of a panel (mlrAdjustGUI 'add','control'). ``tag`` is the name it was added
    under (MATLAB's guidata field, by which mlrAdjustGUI 'get' finds it), ``panel`` its
    :class:`Panel`. Properties: ``get(name)`` / ``set(name, value)`` with MATLAB's names (module
    docstring); ``properties()`` gives them all."""

    def __init__(self, panel: "Panel", tag: str):
        self.panel = panel
        self.tag = tag
        self._props = dict(PROPERTIES)
        self._listeners: list = []

    def __repr__(self):
        return (f"<Control {self.tag!r} ({self._props['Style']}) in panel "
                f"{self.panel.name!r} of view {self.panel.view_num}>")

    @property
    def view(self):
        """The view the control's panel belongs to (None once that view was deleted)."""
        return self.panel.view

    @staticmethod
    def property_name(name) -> str:
        """The MATLAB name of a property given case-insensitively or abbreviated ('pos' ->
        'Position'); ValueError for no property or an ambiguous abbreviation."""
        if not isinstance(name, str) or not name:
            raise ValueError(f"not a property name: {name!r}")
        key = name.lower()
        if key in _BY_LOWER:
            return _BY_LOWER[key]
        if key in _ALIASES:
            return _ALIASES[key]
        hits = [full for low, full in _BY_LOWER.items() if low.startswith(key)]
        if len(hits) == 1:
            return hits[0]
        raise ValueError(f"There is no {name} property on the UIControl class" if not hits else
                         f"Ambiguous property name {name}: {', '.join(hits)}")

    def get(self, name):
        """``get(h, name)``: the property's value (a list is a copy)."""
        return _copy(self._props[self.property_name(name)])

    def set(self, name, value) -> None:
        """``set(h, name, value)``: MATLAB's checks and conversions (module docstring); listeners
        get a 'property' event when the value changed. ValueError for a bad property or value."""
        prop = self.property_name(name)
        new = _normalize(prop, value)
        if _same(self._props[prop], new):
            return
        self._props[prop] = new
        _notify(PanelEvent("property", self.panel, self, prop, _copy(new)))

    def properties(self) -> dict:
        """Every property by MATLAB name (lists copied)."""
        return {k: _copy(v) for k, v in self._props.items()}

    def add_listener(self, fn):
        """``fn(event)`` after each change of this control's properties."""
        if fn not in self._listeners:
            self._listeners.append(fn)
        return fn

    def remove_listener(self, fn):
        if fn in self._listeners:
            self._listeners.remove(fn)


class Panel:
    """A panel of a view's window (mlrGuiSet 'addPanel'): ``name``, ``size`` (the fraction of
    the window's height it takes), ``visible``, ``view_num`` and ``controls`` ({tag: Control},
    in creation order).

    It also reads as MATLAB's entry of MLR.panels, ``{name, handle, percentSize, visible}``:
    ``panel[0]`` is the name, ``panel[1]`` the panel itself (its 'handle': what viewGet
    'panelHandle' returns), ``panel[2]`` the size, ``panel[3]`` the visible flag."""

    def __init__(self, view_num: int, name: str, size: float):
        self.view_num = int(view_num)
        self.name = name
        self.size = float(size)
        self.visible = False
        self.controls: dict = {}
        self._listeners: list = []
        self._removed = False               # (taken out of mlr.panels: remove_panels)

    def __repr__(self):
        return (f"<Panel {self.name!r} of view {self.view_num}: size {self.size:g}, "
                f"{'visible' if self.visible else 'hidden'}, {len(self.controls)} controls>")

    def __getitem__(self, i):
        return (self.name, self, self.size, self.visible)[i]

    def __len__(self):
        return 4

    @property
    def view(self):
        """The view the panel belongs to (None once that view was deleted)."""
        n = self.view_num
        return mlr.views[n - 1] if 1 <= n <= len(mlr.views) else None

    def control(self, tag) -> Optional[Control]:
        return self.controls.get(tag)

    def to_cell(self) -> list:
        """MATLAB's ``{name, [], percentSize, visible}`` (the handle cannot be saved)."""
        return [self.name, None, self.size, bool(self.visible)]

    def add_listener(self, fn):
        """``fn(event)`` after each change of this panel or one of its controls."""
        if fn not in self._listeners:
            self._listeners.append(fn)
        return fn

    def remove_listener(self, fn):
        if fn in self._listeners:
            self._listeners.remove(fn)


def _view_num(v) -> int:
    return int(v) if isinstance(v, (int, np.integer)) else int(v.view_num)


def view_panels(v) -> list:
    """The panels of view ``v`` (a View or a view number), in the order they were added."""
    n = _view_num(v)
    return [p for p in (mlr.panels or []) if isinstance(p, Panel) and p.view_num == n]


def find_panel(v, name) -> Optional[Panel]:
    """The panel of view ``v`` called ``name``, or None."""
    return next((p for p in view_panels(v) if p.name == name), None)


def find_control(v, tag) -> Optional[Control]:
    """The control of view ``v`` added as ``tag`` (mlrAdjustGUI 'get'), or None."""
    for p in view_panels(v):
        c = p.controls.get(tag)
        if c is not None:
            return c
    return None


def _valid_size(size) -> bool:
    """mlrGuiSet's check: a numeric scalar between 0 and 1."""
    if isinstance(size, (bool, np.bool_, str)) or size is None:
        return False
    a = np.ravel(np.asarray(size))
    return a.size == 1 and a.dtype.kind in "biuf" and 0 <= float(a[0]) <= 1


def add_panel(v, name, percent_size=0.25) -> Optional[Panel]:
    """mlrAdjustGUI's addPanel / mlrGuiSet(v,'addPanel',name,percentSize): a new panel for view
    ``v``, appended to ``mlr.panels`` and displayed at once (:func:`disp_panel`). Returns the
    panel; None (with MATLAB's message) for a size that is not a number between 0 and 1. A panel
    of that name the view already has is returned as it is (MATLAB would add a second entry)."""
    if not _valid_size(percent_size):
        mlr.disp("(mlrGuiSet) Panel must specify a percent size between 0 and 1")
        return None
    old = find_panel(v, name)
    if old is not None:
        return old
    panel = Panel(_view_num(v), name, float(np.ravel(np.asarray(percent_size, float))[0]))
    if mlr.panels is None:
        mlr.panels = []
    mlr.panels.append(panel)
    _notify(PanelEvent("panel", panel))
    mlr.gui_set(v, "addPanel", name, panel.size)
    disp_panel(v, name)
    return panel


def _set_visible(panel: Panel, flag: bool):
    if panel.visible != flag:
        panel.visible = flag
        _notify(PanelEvent("visible", panel))


def disp_panel(v, name):
    """mlrGuiSet(v,'dispPanel',name): show the panel if the panels shown before it (in the order
    they were added) leave room for it -- their sizes and its own add up to at most 1 --, else
    MATLAB's message. (MATLAB does not move the panels below it: 'FIX, FIX, FIX'.) The
    ``mlr.gui_set`` hook gets the call too, as every mlrGuiSet."""
    mlr.gui_set(v, "dispPanel", name)
    panel_y = 1.0
    for p in view_panels(v):
        if p.name != name and p.visible:
            panel_y = panel_y - p.size
        elif p.name == name:
            if panel_y - p.size >= 0:
                _set_visible(p, True)
            else:
                mlr.disp(f"(mlrGuiSet) Could not display panel {name}, because there is not "
                         "enough space")


def hide_panel(v, name):
    """mlrGuiSet(v,'hidePanel',name): hide the view's panel(s) of that name (the ``mlr.gui_set``
    hook gets the call too, also when there is no such panel, as MATLAB's mlrGuiSet runs)."""
    mlr.gui_set(v, "hidePanel", name)
    for p in view_panels(v):
        if p.name == name:
            _set_visible(p, False)


def add_control(panel: Panel, tag, *properties) -> Control:
    """A new control of ``panel`` with the ``properties`` (name, value pairs, applied in order as
    MATLAB's addControl sets them); listeners get a 'control' event once all are set. A popup
    menu or listbox given no Value starts on its first item."""
    if len(properties) % 2:
        raise ValueError("(add_control) properties must come in name, value pairs")
    c = Control(panel, tag)
    given = set()
    for name, value in zip(properties[::2], properties[1::2]):
        prop = Control.property_name(name)
        c._props[prop] = _normalize(prop, value)
        given.add(prop)
    if "Value" not in given and c._props["Style"] in ("popupmenu", "listbox"):
        c._props["Value"] = 1.0
    panel.controls[tag] = c
    _notify(PanelEvent("control", panel, c))
    return c


def panels_cells(v=None):
    """viewSettings.panels as mrSaveView writes it: a cell (list) of MATLAB's ``{name, [],
    percentSize, visible}`` for the panels of view ``v`` (every view's if None), which MATLAB's
    mrOpenWindow reads (it hides the panels whose 4th element is false); None (MATLAB's []) when
    there are none."""
    panels = view_panels(v) if v is not None else list(mlr.panels or [])
    if not panels:
        return None
    from ..mlab import cell_row
    return cell_row([cell_row(p.to_cell()) for p in panels])


def remove_panels(v=None) -> list:
    """Take the panels of view ``v`` (a View or a view number; every panel if None) out of
    ``mlr.panels`` and tell the listeners: for each panel, in the order added,
    ``PanelEvent('removed', panel)`` goes to the panel's own listeners and the global ones (module
    docstring, "When panels go away"); an exception in a listener is logged and the others still
    get the event. The panel's and its controls' own listeners are dropped afterwards. core/view.py
    delete_view calls this for the deleted view, core/mlr.py close_session for every panel, before
    MLR is reset. Returns the panels removed."""
    if not mlr.panels:
        return []
    n = None if v is None else _view_num(v)
    # (only Panel entries: a script may have put MATLAB's {name, handle, ...} entries there)
    gone = [p for p in mlr.panels if isinstance(p, Panel) and (n is None or p.view_num == n)]
    if not gone:
        return []
    mlr.panels = [p for p in mlr.panels if not any(p is q for q in gone)]
    for panel in gone:
        panel._removed = True
        event = PanelEvent("removed", panel)
        for fn in list(panel._listeners) + list(_LISTENERS):
            try:
                fn(event)
            except Exception:  # noqa: BLE001  (the view or session goes all the same)
                log.exception("(panels) a listener failed on the removal of panel %r of view %d",
                              panel.name, panel.view_num)
        panel._listeners.clear()
        for control in panel.controls.values():
            control._listeners.clear()
    return gone


# ==============================================================================================
# the user's edits and the callbacks
# ==============================================================================================
def run_callback(control: Control, *, report: bool = True) -> bool:
    """Run the control's Callback as ``fn(view, control, *extra)`` (MATLAB's ``fn(hObject,
    eventdata, extra...)``). Returns whether it ran (no callback, or the view is gone: False). An
    error is reported through ``mlr.ui`` and False returned (MATLAB: 'Error while evaluating
    UIControl Callback'), or raised with ``report=False``."""
    cb = control.get("Callback")
    if cb is None:
        return False
    fn, extra = (cb[0], tuple(cb[1:])) if isinstance(cb, tuple) else (cb, ())
    view = control.view
    if view is None:
        return False
    try:
        fn(view, control, *extra)
    except Exception as e:  # noqa: BLE001  (MATLAB reports a callback's error and goes on)
        if not report:
            raise
        from .ui import report_error
        report_error(e, f"(Error while evaluating UIControl Callback of {control.tag})",
                     title=control.panel.name)
        return False
    return True


def user_edit(control: Control, value=None) -> bool:
    """What the window calls when the user operates ``control`` (module docstring): set Value or
    String as MATLAB's widget does, then run the Callback (:func:`run_callback`). ``value``: a
    popup menu's or listbox's 1-based item(s), a slider's position, an edit box's text; for a
    checkbox, radio button or toggle button None toggles (a click), True/False sets it. Returns
    whether the callback ran; a hidden control, one not enabled, a text or a frame takes no
    edit (False)."""
    if control.get("Visible") != "on" or control.get("Enable") != "on":
        return False
    style = control.get("Style")
    if style in ("text", "frame"):
        return False
    if style in ("checkbox", "radiobutton", "togglebutton"):
        lo, hi = control.get("Min"), control.get("Max")
        if value is None:
            cur = control.get("Value")
            new = lo if (cur is not None and cur == hi) else hi
        else:
            new = hi if bool(value) else lo
        control.set("Value", new)
    elif style == "slider":
        x = _scalar(value, "a slider's value")
        control.set("Value", min(max(x, control.get("Min")), control.get("Max")))
    elif style in ("popupmenu", "listbox"):
        control.set("Value", value)
    elif style == "edit":
        control.set("String", "" if value is None else str(value))
    return run_callback(control)


# ==============================================================================================
# mlrAdjustGUI
# ==============================================================================================
def adjust_gui(v, command, *args):
    """``mlrAdjustGUI(v, command, ...)`` for panels and controls, MATLAB's argument order:

    * ``adjust_gui(v, 'add', 'panel', name, percentSize)`` -> the :class:`Panel` (MATLAB quirk:
      with the name alone the panel is called 'Default panel'; without a size it takes 0.25);
    * ``adjust_gui(v, 'add', 'control', tag, 'panel', panelName, prop, value, ...)`` -> the
      :class:`Control` (None, with MATLAB's message, for an existing tag or an unknown panel);
    * ``adjust_gui(v, 'get', tag)`` -> the Control (MATLAB: the handle), or None;
    * ``adjust_gui(v, 'set', tag, prop, value)`` -- MATLAB's messages for an unknown control,
      property or value (where MATLAB stops in the debugger for an unknown property);
    * ``adjust_gui(v, 'list')`` -> {tag: Control} of the view.

    Menus, interrogators and colormaps ('add','menu' / 'interrogator' / 'colormap', 'remove')
    are registrations in plugins/registry.py, made when the plugin is imported: NotImplementedError
    names them. Works without a figure (a deviation: MATLAB's needs one)."""
    if v is None:
        mlr.disp("(mlrAdjustGUI) Empty view. Is MLR closed?")
        return None
    if command == "set":
        return _set_item_property(v, args)
    if command == "list":
        return {tag: c for p in view_panels(v) for tag, c in p.controls.items()}
    if command == "add":
        what = args[0] if args else None
        if what == "panel":
            return _add_panel_args(v, args[1:])
        if what == "control":
            return _add_control_args(v, args[1:])
        if what in ("menu", "interrogator", "interrogators", "colormap", "colormaps", "axes"):
            raise NotImplementedError(
                f"(mlrAdjustGUI) 'add','{what}': menu items, interrogators and colormaps are "
                "registrations (plugins/registry.py register_command / register_interrogator), "
                "made when the plugin module is imported")
        mlr.warn(f"(mlrAdjustGUI) Unknow object type {what}")      # (MATLAB's text)
        return None
    if command == "remove":
        raise NotImplementedError("(mlrAdjustGUI) 'remove': menus are the registry's "
                                  "(plugins/registry.py)")
    if command == "get":
        return find_control(v, args[0]) if args else None
    mlr.disp(f"(mlrAdjustGUI) Unknown command: {command}")
    return None


def _add_panel_args(v, args):
    # MATLAB quirk (mlrAdjustGUI.m:285-290): the name is taken only when a size follows it
    name = args[0] if len(args) > 1 else "Default panel"
    if len(args) >= 2:
        size = args[1]
        if not _valid_size(size):
            mlr.disp("(mlrAdjustGUI) Panel must specify a percent size between 0 and 1")
            return None
    else:
        size = 0.25
    # (mlrAdjustGUI also adds the panel's View menu item: the window's, see the module docstring)
    return add_panel(v, name, size)


def _add_control_args(v, args):
    if len(args) < 1:
        mlr.disp("(mlrAdjustGUI:addControl) Requires at least arguments: controlTag")
        return None
    tag, props = args[0], list(args[1:])
    if len(props) % 2:
        mlr.disp("(mlrAdjustGUI:addControl) Properties must all have a matching property value")
        return None
    panel = None
    found_panel_arg = False
    for i in range(0, len(props), 2):
        if isinstance(props[i], str) and props[i].lower() == "panel":
            found_panel_arg = True
            panel_name = props[i + 1]
            panel = find_panel(v, panel_name)
            if panel is None:
                mlr.disp(f"(mlrAdjustGUI) Could not find panel: {panel_name}")
            del props[i:i + 2]
            break
    if find_control(v, tag) is not None:
        mlr.disp(f"(mlrAdjustGUI:addControl) Already added menu item: {tag}")   # (MATLAB's text)
        return None
    if panel is None:
        # Deviation: MATLAB adds a control without a (known) panel to the main window, whose own
        # controls are the GUI's here
        if not found_panel_arg:
            mlr.disp(f"(mlrAdjustGUI:addControl) {tag}: a control is added to a panel here "
                     "('panel', panelName)")
        return None
    return add_control(panel, tag, *props)


def _set_item_property(v, args):
    if len(args) != 3:
        mlr.disp("(mlrAdjustGUI:setItemProperty) Requires 3 arguments: controlName, propertyName, "
                 "propertyValue")
        return None
    name, prop, value = args
    h = find_control(v, name)
    if h is None:
        if find_panel(v, name) is not None and isinstance(prop, str) and prop.lower() == "checked":
            # the panel's View menu item (mrOpenWindow.m:200 unchecks it after hidePanel): the
            # window keeps its check with the panel's visibility
            return None
        mlr.disp(f"(mlrAdjustGUI:setItemProperty) Could not find control: {name}")
        return None
    try:
        prop = Control.property_name(prop)
    except ValueError:
        # (MATLAB prints this and stops in the debugger: keyboard)
        mlr.disp(f"(mlrAdjustGUI) *** Could not find property {prop} of uicontrol {name} ***")
        return None
    try:
        h.set(prop, value)
    except ValueError as e:
        mlr.disp(f"(mlrAdjustGUI) Property value {value!r} is invalid for uicontrol {name} "
                 f"property {prop.lower()} ({e})")
    return None
