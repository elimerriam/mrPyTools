"""paramsInfo parsing for the parameter dialogs (the Qt-free half of ``mrParamsDialog`` /
``mrParamsParse``), and MATLAB's own semantics of the params structs those dialogs return
(``mrParamsDefault``, ``mrParamsGet``, ``mrParamsCopyFields``, ``mrParamsRemoveField``).

``paramsInfo`` is a list of entries ``[name, default, *options]`` as in mrTools. Options:

* ``'type=popupmenu'`` (also ``checkbox``, ``string``, ``numeric``, ``array``, ``stringarray``,
  ``pushbutton``, ``statictext``); without ``type=`` the kind follows the default: bool ->
  checkbox, number -> numeric, list/array of numbers -> array (any shape: a matrix is a grid of
  fields, as MATLAB draws it), an *empty* numeric array -> string (MATLAB's mrParamsParse makes
  ``[]`` the string ``''``), str -> string, list of str or a cell (object ndarray, whatever it
  holds) -> popupmenu (the default is the list; the first entry is selected). A popupmenu of
  numbers (MATLAB's ``num2cell(1:n)``, an object ndarray here) shows them as num2str's text and,
  like MATLAB's popup, the dialog answers with the entry's text; :func:`mr_params_get` turns it
  into the number (mrParamsGet's popuptype 'numeric'; ``popup_numeric`` records that the entries
  are numbers). A popupmenu whose default is a cell of cells and that is ``contingent`` on
  another parameter switches between those lists by that parameter's value (``all_values``:
  mrParamsParse's allValues, phaseNum by taskNum): it starts on the list of the controlling
  field's first value with that list's first entry selected (mrParamsDialog calls buttonHandler
  for every control at start-up), and a list left keeps its selection on top for when its value
  comes back (:class:`ContingentPopup`). A text or number field (``type=string`` /
  ``type=numeric``) whose default is a cell and that is ``contingent`` on another field shows the
  cell's element of that field's value -- the first at first, a number as num2str writes it -- and
  switches when the field changes, keeping what it showed for each value (mrParamsParse's
  allValues for the other types: dicomInfo's header values, one per dicom file;
  :class:`ContingentValue`; a ``group=`` field is left as it was). ``'type=stringarray'``: a cell
  of strings, one text field
  each (GLM_v2's EVnames). An array wider than the maxArrayWidthForParamsDialog preference (25)
  or taller than maxArrayHeightForParamsDialog (50) is shown as the text 'Array too large to
  display', not editable, and answers with the array given (mrParamsParse.m:232-262:
  ``too_big_value``).
* ``'incdec=[-1 1]'`` (arrow buttons; on every field of an array), ``'incdecType=plusMinus'``
  (MATLAB's '+'/'-' buttons right of the field instead of its '<'/'>' arrows), ``'minmax=[0 10]'``,
  ``'round=1'``, ``'contingent=name'`` (enabled only while that parameter is not 0;
  ``'contingentNot=name'`` the reverse; ``'group=name'`` is contingent too, as in mrParamsParse),
  ``'visible=0'``, ``'editable=0'`` (shown as text, never editable -- also when the field it is
  contingent on turns it on), ``'enable=0'`` (shown greyed; mrParamsGet answers ``[]`` for it),
  ``'buttonString=Text'``, ``'passParams=1'``, ``'passCallbackOutput=0'``
* key/value pairs written as two items ``'callback', fn``, ``'callbackArg', obj`` (or as tuples
  ``('callback', fn)``)
* any other string is the description (tooltip)

Two layers:

* the widget layer -- :func:`parse_params_info`, :func:`defaults_of`, :func:`format_value`,
  :func:`parse_value`, :func:`parse_field`, :func:`step_field`, :func:`step_text`,
  :func:`arrows_enabled`, :func:`enabled_fields`, :func:`popup_options`,
  :func:`start_contingent_popups` / :func:`switch_contingent_popups` (:class:`ContingentPopup`),
  :func:`start_contingent_values` / :func:`switch_contingent_values` (:class:`ContingentValue`) --
  what gui/paramsdialog.py draws and how its fields read and write numbers (the dialog answers
  with a dict of the fields' values);
* MATLAB's params structs -- :func:`mr_params_parse` (mrParamsParse), :func:`mr_params_default`
  (mrParamsDefault: what a script gets with ``defaultParams=1``), :func:`mr_params_get` (what
  MATLAB's dialog returns, from the dialog's dict: disabled fields ``[]``, numbers read back from
  the text MATLAB shows, empty strings of a string array dropped), :func:`mr_params_copy_fields`
  and :func:`mr_params_remove_field`. These return :class:`~mrpytools.io.matfile.MatStruct`s with
  MATLAB's ``paramInfo`` field -- the paramsInfo as given, with callbacks stored as function
  handles (:class:`~mrpytools.io.matfile.MatOpaque`, written as ``[]``) so that the struct can be
  saved.

How the last modal dialog ended -- OK, Cancel, or the window's close button, which MATLAB's
mrParamsDialog tells apart (``[]`` against ``zeros(0,1)``: GLM_v2's dialogs go back one step on
Cancel and give up on a close) -- is noted by the dialog (:func:`note_dialog_end`) and read with
:func:`last_dialog_end`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from ..io.matfile import MatOpaque, MatStruct, is_empty
from ..mlab import cell_items, iscell, mround, num2str
from .mlrutil import fix_bad_chars, mr_str2num, str2num

__all__ = ["Param", "parse_params_info", "defaults_of", "format_value", "parse_value",
           "parse_numbers", "number_text", "this_num2str", "parse_field", "step_field", "step_text",
           "arrows_enabled", "enabled_fields", "popup_options", "ContingentPopup",
           "start_contingent_popups", "switch_contingent_popups", "ContingentValue",
           "start_contingent_values", "switch_contingent_values", "array_value", "string_grid",
           "string_value", "TOO_BIG_TEXT", "mr_params_parse", "mr_params_default", "mr_params_get",
           "mr_params_copy_fields", "mr_params_remove_field", "stored_params_info", "DIALOG_OK",
           "DIALOG_CANCEL", "DIALOG_CLOSED", "note_dialog_end", "last_dialog_end",
           "reset_dialog_end"]

#: What mrParamsDialog shows for an array too large to display (mrParamsParse.m:255)
TOO_BIG_TEXT = "Array too large to display"

_KEY_VALUE = {"callback", "callbackarg", "cancelcallback", "okcallback"}


@dataclass
class Param:
    name: str
    default: object
    kind: str = "string"
    options: list = field(default_factory=list)       # popupmenu entries
    incdec: tuple | None = None
    minmax: tuple | None = None
    round: float = 0.0
    contingent: str | None = None
    visible: bool = True
    editable: bool = True
    callback: object = None
    callback_arg: object = None
    button_string: str = ""
    pass_params: bool = False
    description: str = ""
    enable: bool = True                               # 'enable=0': greyed, answers []
    incdec_type: str = "arrows"                       # or 'plusMinus'
    popup_numeric: bool = False                       # a popupmenu of numbers (informational)
    all_values: list | None = None                    # contingent popupmenu: a list per value
    contingent_not: bool = False                      # 'contingentNot=name'
    too_big_value: object = None                      # an array too large to display: the array
    value_lists: list | None = None                   # contingent text/number: a value per value
    grouped: bool = False                             # 'group=name' (not 'contingent=name')


def parse_numbers(text) -> list:
    """Numbers in ``'[1 2, 3]'`` / ``'1 2 3'`` / ``'1,2'`` / ``'pi'`` is not evaluated (numbers only)."""
    toks = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:inf|nan)", str(text), flags=re.I)
    return [float(t) for t in toks]


def _is_number(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _is_empty_container(x) -> bool:
    """An empty default (MATLAB ``[]``, ``zeros(0,n)``, ``{}``): mrParamsParse makes it the
    string ``''``."""
    return (isinstance(x, np.ndarray) and x.size == 0) or (isinstance(x, (list, tuple)) and not x)


def _kind_of(default) -> str:
    if isinstance(default, (bool, np.bool_)):
        return "checkbox"
    if _is_number(default):
        return "numeric"
    if isinstance(default, str):
        return "string"
    if _is_empty_container(default):
        return "string"
    if isinstance(default, (list, tuple)) and all(isinstance(x, str) for x in default):
        return "popupmenu"
    if isinstance(default, np.ndarray) and default.dtype == object:
        return "popupmenu"                            # a cell (MATLAB: iscell -> popupmenu)
    if isinstance(default, (list, tuple)) and not all(_is_number(x) or isinstance(x, (bool, np.bool_))
                                                       for x in default):
        return "popupmenu"                            # a list of numbers and words: a cell
    if isinstance(default, (list, tuple, np.ndarray)):
        return "array"
    return "string"


def _cell_list(x) -> list:
    """The items of a list / tuple / cell (object ndarray), in MATLAB's linear order."""
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    return list(x)


def _popup_setup(p: Param):
    """A popupmenu's entries: ``options`` (strings), ``popup_numeric`` and, for a cell of cells,
    ``all_values`` (mrParamsParse: popuptype and allValues)."""
    items = _cell_list(p.default) if isinstance(p.default, (list, tuple, np.ndarray)) else []
    if items and iscell(items[0]):
        lists = [_cell_list(x) for x in items]
        p.all_values = [[_popup_text(x) for x in lst] for lst in lists]
        p.options = list(p.all_values[0])
        first = lists[0][0] if lists[0] else ""
    else:
        p.options = [_popup_text(x) for x in items]
        first = items[0] if items else ""
    p.popup_numeric = bool(items) and not isinstance(first, str)


def _popup_text(x) -> str:
    """The text MATLAB's popup shows for an entry (a number as num2str writes it)."""
    if isinstance(x, str):
        return x
    if _is_number(x) or (isinstance(x, np.ndarray) and x.dtype.kind in "biuf"):
        return num2str(x)
    return str(x)


def parse_params_info(info) -> list:
    out = []
    for entry in info:
        entry = list(entry) if not isinstance(entry, str) else [entry]
        name = str(entry[0])
        default = entry[1] if len(entry) > 1 else ""
        kind = _kind_of(default)
        p = Param(name, default, kind)
        if p.kind == "popupmenu":
            _popup_setup(p)
        i = 2
        desc = []
        while i < len(entry):
            o = entry[i]
            i += 1
            if isinstance(o, dict):
                items = list(o.items())
            elif isinstance(o, tuple) and len(o) == 2 and isinstance(o[0], str):
                items = [o]
            elif isinstance(o, str) and o.lower() in _KEY_VALUE and i < len(entry):
                items = [(o, entry[i])]
                i += 1
            elif isinstance(o, str) and "=" in o and re.match(r"^\w+=", o):
                k, v = o.split("=", 1)
                items = [(k, v)]
            elif isinstance(o, str):
                desc.append(o)
                continue
            else:
                continue
            for k, v in items:
                k = k.lower()
                if k == "type":
                    p.kind = str(v).lower()
                    if p.kind == "popup":
                        p.kind = "popupmenu"
                    if p.kind == "popupmenu" and not p.options and isinstance(default, (list, tuple, np.ndarray)):
                        _popup_setup(p)
                elif k == "incdec":
                    nums = parse_numbers(v) if isinstance(v, str) else list(np.ravel(v))
                    p.incdec = (float(nums[0]), float(nums[1])) if len(nums) >= 2 else None
                elif k == "incdectype":
                    p.incdec_type = "plusMinus" if str(v).lower() == "plusminus" else "arrows"
                elif k == "minmax":
                    nums = parse_numbers(v) if isinstance(v, str) else list(np.ravel(v))
                    p.minmax = (float(nums[0]), float(nums[1])) if len(nums) >= 2 else None
                elif k == "round":
                    # mrParamsDialog: round=1 rounds to an integer, an integer round=N > 1 to N-1
                    # decimal digits (stored as the number; still truthy when set)
                    p.round = float(v) if isinstance(v, str) else float(np.ravel(v)[0])
                elif k in ("contingent", "group"):
                    p.contingent = str(v)
                    p.grouped = k == "group"
                elif k == "contingentnot":
                    p.contingent, p.contingent_not = str(v), True
                elif k in ("visible", "editable", "enable"):
                    setattr(p, k, _flag(v))
                elif k == "callback":
                    p.callback = v
                elif k == "callbackarg":
                    p.callback_arg = v
                elif k == "buttonstring":
                    p.button_string = str(v)
                elif k == "passparams":
                    p.pass_params = _flag(v)
        if (p.contingent and not p.grouped and p.kind in ("string", "numeric")
                and _ml_iscell(p.default) and not isinstance(p.default, str)):
            # mrParamsParse.m:313-316: a field other than a popupmenu whose default is a cell,
            # contingent on another, shows the cell's element of that field's value (allValues)
            p.value_lists = [_value_text(x) for x in _cell_list(p.default)]
            p.default = p.value_lists[0] if p.value_lists else ""
        if p.kind == "stringarray" and isinstance(p.default, str):
            p.default = [p.default] if p.default else []
        elif p.kind == "stringarray" and _is_empty_container(p.default):
            p.default = []
        elif p.kind in ("string", "statictext") and _is_empty_container(p.default):
            p.default = ""                            # mrParamsParse: [] -> ''
        elif p.kind == "array" and _is_empty_container(p.default):
            p.default = np.zeros((1, 0))
        p.description = " ".join(desc)
        if p.kind == "array" and _ml_isnumeric(p.default):
            warning = _too_big_warning(fix_bad_chars(name), _ml_numeric_value(p.default))
            if warning is not None:
                # mrParamsParse.m:252-262: shown as uneditable text, answers with the array
                p.too_big_value = p.default
                p.default = TOO_BIG_TEXT
                p.kind, p.editable = "string", False
                p.incdec, p.incdec_type, p.minmax = None, "arrows", None
                p.description = "%s: %s" % (p.description, warning)
        out.append(p)
    return out


def _too_big_warning(name, value):
    """mrParamsParse.m:232-250: the message for an array wider than the
    maxArrayWidthForParamsDialog preference or taller than maxArrayHeightForParamsDialog (the
    height's when both), or None when the dialog can show it."""
    from .prefs import get_pref
    shape = np.shape(value)
    if len(shape) != 2:
        return None
    rows, cols = shape
    warning = None
    for size, what, pref in ((cols, "width", "maxArrayWidthForParamsDialog"),
                             (rows, "height", "maxArrayHeightForParamsDialog")):
        limit = get_pref(pref)
        if limit is None or is_empty(limit) or not size > float(np.ravel(limit)[0]):
            continue
        limit = float(np.ravel(limit)[0])
        warning = ("(mrParamsParse) The array for variable '%s' is of size [%i %i] which is too "
                   "big to be displayed by mrParamsDialog (the maximum displayable %s is set to "
                   "%i). You will not be able to set or view this variable. If you would like to "
                   "try to display anyway, you should set mrSetPref('%s',%i) - or greater. Or you "
                   "can set the variable by hand after calling mrParamsDialog"
                   % (name, rows, cols, what, limit, pref, size))
    return warning


def _flag(v) -> bool:
    if isinstance(v, str):
        num = parse_numbers(v)
        return bool(num[0]) if num else False
    return bool(np.ravel(v)[0]) if np.size(v) else False


def defaults_of(params) -> dict:
    """The values a dialog returns when nothing is edited -- as the dialog shows them once it has
    started: a popupmenu's first entry; a contingent popupmenu switched by its control's first
    value (:func:`start_contingent_popups`); an array too large to display the array itself."""
    out = {}
    for p in params:
        if p.kind in ("pushbutton", "statictext"):
            if p.kind == "pushbutton":
                out[p.name] = 0
            continue
        if p.too_big_value is not None:
            out[p.name] = p.too_big_value
        elif p.kind == "popupmenu":
            out[p.name] = p.options[0] if p.options else ""
        elif p.kind == "checkbox":
            out[p.name] = 1 if p.default else 0
        elif p.kind == "stringarray":
            out[p.name] = string_value(string_grid(p.default))
        else:
            out[p.name] = p.default
    start_contingent_popups(params, out)
    start_contingent_values(params, out)
    return out


def _value_text(x) -> str:
    """The text a field shows for one value of a contingent field's cell: text as it is, a number
    as num2str writes it (mrParamsParse.m:318-320's rule for these values), anything else as
    Python prints it."""
    if isinstance(x, str):
        return x
    if x is None:
        return ""
    if isinstance(x, (bool, np.bool_)):
        return num2str(float(x))
    if _is_number(x) or (isinstance(x, np.ndarray) and x.dtype.kind in "biuf"):
        return num2str(x)
    return str(x)


class ContingentValue:
    """mrParamsDialog's state of a text or number field whose default is a cell and that is
    contingent on another field (mrParamsParse's allValues for a type other than popupmenu --
    dicomInfo's header values, one per dicom file): the text kept for each value of the control
    (``values``) and the control value shown (``shown_for``, MATLAB's oldControlVal; 0 before the
    first switch)."""

    def __init__(self, p: Param):
        self.name = p.name
        self.control = p.contingent
        self.values = list(p.value_lists)
        self.shown_for = 0

    def switch(self, control_value, current):
        """buttonHandler's switch when the control is set to ``control_value`` (mrParamsDialog.m:
        627-684): the text the field shows (``current``) is kept for the value it was shown for,
        then a value from 1 to the number of values shows that one. Returns the text now shown,
        or None when it does not change (0, or a value without an entry)."""
        if self.shown_for and current is not None:
            self.values[self.shown_for - 1] = current
        v = control_value
        if v is None or not np.isfinite(v) or v != int(v) or not 1 <= v <= len(self.values):
            return None
        self.shown_for = int(v)
        return self.values[self.shown_for - 1]


def start_contingent_values(params, values) -> dict:
    """mrParamsDialog's start-up for the text and number fields with a value per value of the
    field they are contingent on (:attr:`Param.value_lists`): each shows the entry of its
    control's value in ``values`` (updated in place). Returns ``{name: ContingentValue}``."""
    states = {p.name: ContingentValue(p) for p in params
              if p.value_lists is not None and p.contingent}
    if not states:
        return states
    for ctrl in params:
        for state in states.values():
            if state.control != ctrl.name:
                continue
            shown = state.switch(_control_value(values.get(ctrl.name)), values.get(state.name))
            if shown is not None:
                values[state.name] = shown
    return states


def switch_contingent_values(states, control, values) -> dict:
    """buttonHandler after the user set the field ``control``: each field of ``states``
    (:func:`start_contingent_values`) contingent on it keeps the text it showed for the old value
    and shows the entry of the new one -- ``values`` updated in place. A control that holds no
    number switches nothing. Returns ``{name: text now shown}`` for the fields that changed."""
    out = {}
    targets = [state for state in states.values() if state.control == control]
    if not targets:
        return out
    v = _control_value(values.get(control))
    if v is None:
        return out
    for state in targets:
        shown = state.switch(v, values.get(state.name))
        if shown is not None:
            values[state.name] = shown
            out[state.name] = shown
    return out


class ContingentPopup:
    """mrParamsDialog's state of a popupmenu whose default is a cell of cells and that is
    contingent on another field (mrParamsParse's allValues): the list kept for each value of the
    control (``lists``), the list the popup shows (``shown``) and the control value it was shown
    for (``shown_for``, MATLAB's oldControlVal; 0 before the first switch)."""

    def __init__(self, p: Param):
        self.name = p.name
        self.control = p.contingent
        self.lists = [list(x) for x in p.all_values]
        self.shown = list(p.options)                  # allValues{1}, until a switch
        self.shown_for = 0

    def switch(self, control_value, selected):
        """buttonHandler's switch when the control is set to ``control_value`` (a number, None
        when it is none; mrParamsDialog.m:653-698): first the list shown is kept for the value it
        was shown for, with the entry ``selected`` put on top (putOnTopOfList) -- so it is
        selected again when that value comes back --, then a value from 1 to the number of lists
        shows that list with its first entry selected. Returns the list now shown, or None when
        it does not change (0, or a value without a list)."""
        if self.shown_for:
            sel = str(selected) if selected is not None else None
            kept = list(self.shown)
            if sel in kept:
                kept = [sel] + [x for x in kept if x != sel]
            self.lists[self.shown_for - 1] = kept
        v = control_value
        if v is None or not np.isfinite(v) or v != int(v) or not 1 <= v <= len(self.lists):
            return None
        self.shown_for = int(v)
        self.shown = list(self.lists[self.shown_for - 1])
        return list(self.shown)


def start_contingent_popups(params, values, keep=()) -> dict:
    """mrParamsDialog's start-up (mrParamsDialog.m:345-350: buttonHandler for every field that
    controls others, in their order): each contingent popupmenu with a list per value
    (``all_values``) switches to the list of its control's value in ``values`` and selects its
    first entry -- ``values`` is updated in place, except for the popups named in ``keep`` whose
    value is in their new list (a value a caller set). Returns ``{name: ContingentPopup}``."""
    popups = {}
    for p in params:
        if p.kind == "popupmenu" and p.all_values and p.contingent:
            popups[p.name] = ContingentPopup(p)
    if not popups:
        return popups
    for ctrl in params:
        for state in popups.values():
            if state.control != ctrl.name:
                continue
            shown = state.switch(_control_value(values.get(ctrl.name)), values.get(state.name))
            if shown is None:
                continue
            if state.name in keep and str(values.get(state.name)) in shown:
                continue
            values[state.name] = shown[0] if shown else ""
    return popups


def switch_contingent_popups(popups, control, values) -> dict:
    """buttonHandler after the user set the field ``control`` (mrParamsDialog.m:640-698): each
    popup of ``popups`` (:func:`start_contingent_popups`' states) contingent on it keeps its list,
    the selection on top, for the value it was shown for, and shows the list of the control's new
    value with its first entry selected -- ``values`` updated in place. A control that holds no
    number switches nothing (MATLAB leaves the branch: a popup of words, an empty field). Returns
    ``{name: list now shown}`` for the popups whose list changed."""
    out = {}
    targets = [state for state in popups.values() if state.control == control]
    if not targets:
        return out
    v = _control_value(values.get(control))
    if v is None:
        return out
    for state in targets:
        shown = state.switch(v, values.get(state.name))
        if shown is not None:
            values[state.name] = shown[0] if shown else ""
            out[state.name] = shown
    return out


def number_text(x) -> str:
    """One number as a numeric field of the dialog shows it: an integer as '%d', any other value
    with '%.6g' (gui/paramsdialog.py's numeric fields and the fields of an array)."""
    if x is None:
        return ""
    v = float(np.ravel(np.asarray(x, dtype=float))[0]) if np.size(x) else None
    if v is None:
        return ""
    if np.isnan(v):                                  # MATLAB writes NaN, Inf, -Inf
        return "NaN"
    if np.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return ("%d" % v) if v == int(v) and abs(v) < 1e15 else ("%.6g" % v)


def format_value(p: Param, value) -> str:
    """Text shown in an edit field (MATLAB ``num2str``/``mat2str`` style)."""
    if value is None:
        return ""
    if p.kind == "string":
        return str(value)
    if p.kind == "numeric":
        if isinstance(value, str):
            return value
        if not np.size(value):
            return ""
        return number_text(value)
    if p.kind == "array":
        a = np.asarray(value, dtype=float)
        f = number_text
        if a.ndim == 2 and a.shape[0] > 1:                       # mat2str: rows separated by ';'
            return "[" + "; ".join(" ".join(f(x) for x in row) for row in a) + "]"
        return "[" + " ".join(f(x) for x in np.ravel(a)) + "]"
    return str(value)


def parse_value(p: Param, text, previous):
    """Edit-field text -> value of the parameter's kind; invalid text keeps ``previous``, and
    so does a number outside ``minmax`` by more than MATLAB's 1e-11 slack: mrParamsDialog's
    buttonHandler (mrParamsDialog.m:575-597) prints 'Value ... lower than minimum ...' and puts
    the field's old value back -- it does not clamp (upSampleFactor's default 0, outside its
    minmax [1 inf], stays 0 when Return is pressed in it). In range, a number is rounded as
    ``round=`` says. An array typed whole keeps the old value of each element out of range."""
    if p.kind == "string":
        return text
    nums = parse_numbers(text)
    if p.kind == "numeric":
        if len(nums) != 1:
            return previous
        return _checked(p, nums[0], previous)
    if p.kind == "array":
        if not nums:
            return previous
        n_prev = np.size(previous)
        if n_prev and len(nums) != n_prev:
            return previous
        if p.minmax is not None:
            old = np.ravel(np.asarray(previous, dtype=float)) if n_prev else None
            kept = []
            for i, x in enumerate(nums):
                if _out_of_range(p, x):
                    if old is None:
                        return previous
                    x = float(old[i])
                kept.append(x)
            nums = kept
        if n_prev and np.ndim(previous) == 2 and np.shape(previous)[0] > 1:
            nums = [x for x in nums]          # a row-major list from 'a b; c d' -> reshape like previous
        shape = np.shape(previous) if n_prev else (1, -1)
        return np.array(nums, dtype=float).reshape(shape)      # row-major, as typed
    return text


def _rounded(p: Param, x: float) -> float:
    # mrParamsDialog.m:565-573, with MATLAB's round (halves away from zero: -2.5 -> -3; the port
    # used floor(x+0.5), which gave -2)
    r = float(p.round)
    if r == int(r) and r > 1:
        return float(mround(x * 10 ** (r - 1)) / 10 ** (r - 1))
    return float(mround(x))


# ----------------------------------------------------------------------------------------------
# one field of a numeric or array parameter, as mrParamsDialog's buttonHandler treats it
# ----------------------------------------------------------------------------------------------
def this_num2str(x) -> str:
    """mrParamsDialog's thisNum2str: what a numeric field shows -- an integer as num2str writes
    it, any other value with '%.6f' (0.05 '0.050000'; NaN, Inf as MATLAB prints them)."""
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, np.ndarray) and x.size == 0):
        return ""
    v = float(np.ravel(np.asarray(x, dtype=float))[0])
    if np.isfinite(v) and v == np.trunc(v):
        return num2str(v)
    if np.isnan(v):
        return "NaN"
    if np.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return "%.6f" % v


def parse_field(p: Param, text, previous):
    """One field of a numeric parameter or of an array (mrParamsDialog's buttonHandler): the
    text read as a number (mrStr2num), rounded as ``round=`` says; text that is not one number,
    or a number outside ``minmax`` (beyond MATLAB's 1e-11 slack), gives ``previous`` back --
    MATLAB puts the old value back into the field rather than clamping the new one."""
    val = mr_str2num(str(text))
    if val is None or np.size(val) != 1:
        return previous
    return _checked(p, float(np.ravel(val)[0]), previous)


def step_field(p: Param, text, step, previous):
    """A field's increment / decrement button (buttonHandler with incdec): the number the field
    shows plus ``step``, rounded and checked against ``minmax`` as :func:`parse_field` does
    (``previous`` back when it is outside, or when the field holds no number)."""
    val = mr_str2num(str(text))
    if val is None or np.size(val) != 1:
        return previous
    return _checked(p, float(np.ravel(val)[0]) + float(step), previous)


def step_text(p: Param, text, step):
    """A number field's increment / decrement button: the text the field gets -- the number it
    shows plus ``step`` (the dialog then reads it back as an edit: rounded, the old value kept
    when it leaves minmax) --
    or None when the field holds no number (an empty stimDuration: MATLAB's ``mrStr2num('')`` is
    ``[]`` and ``[] + incdec`` leaves the field as it is, mrParamsDialog.m:556-560, 590-597)."""
    val = mr_str2num(str(text))
    if val is None or isinstance(val, str) or np.size(val) != 1:
        return None
    try:
        x = float(np.ravel(np.asarray(val, dtype=float))[0])
    except (TypeError, ValueError):
        return None
    return format_value(p, x + float(step))


def _out_of_range(p: Param, val: float) -> bool:
    """mrParamsDialog.m:576-587: below minmax(1) by more than 1e-11, or above minmax(2) with
    ``val - minmax(1) > 1e-11`` -- MATLAB's maximum check measures from the minimum."""
    if p.minmax is None:
        return False
    lo, hi = p.minmax
    return (val < lo and lo - val > 10e-12) or (val > hi and val - lo > 10e-12)


def _checked(p: Param, val: float, previous):
    if p.round:
        val = _rounded(p, val)
    if _out_of_range(p, val):
        return previous
    return val


def arrows_enabled(p: Param, value) -> tuple:
    """mrParamsDialog's enableArrows: whether the decrement and the increment buttons of a field
    holding ``value`` are enabled -- off when one step would leave ``minmax``."""
    if p.incdec is None or p.minmax is None or value is None or isinstance(value, str) \
            or not np.size(value):
        return True, True
    v = float(np.ravel(np.asarray(value, dtype=float))[0])
    return (not (v + p.incdec[0] < p.minmax[0]), not (v + p.incdec[1] > p.minmax[1]))


def _control_value(value):
    """The number a controlling field stands for (buttonHandler's val): a checkbox's 0/1, a
    number, a popup entry read with mrStr2num; None when it is no number."""
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, str):
        value = mr_str2num(value)
    if value is None or isinstance(value, str) or not np.size(value):
        return None
    try:
        return float(np.ravel(np.asarray(value, dtype=float))[0])
    except (TypeError, ValueError):
        return None


def enabled_fields(params, values) -> dict:
    """Which fields a dialog with ``values`` has enabled: a field ``contingent`` on another is
    disabled while that one is 0 (enabled while it is 0 for ``contingentNot``) -- buttonHandler's
    rule, which only a 0 turns off (a popup of words never does) -- and a field with ``enable=0``
    always is. ``params`` from :func:`parse_params_info`."""
    by_name = {p.name: p for p in params}
    out = {}
    for p in params:
        on = p.enable
        if on and p.contingent and p.contingent in by_name:
            ctrl = by_name[p.contingent]
            v = _control_value(values.get(ctrl.name, defaults_of([ctrl]).get(ctrl.name)))
            off = v is not None and v == 0
            on = (not off) if not p.contingent_not else off
        out[p.name] = on
    return out


def popup_options(p: Param, values) -> list:
    """The entries a contingent popupmenu shows for the controlling field's value in ``values``
    (``all_values[v-1]`` for a value v from 1 to their number, buttonHandler's switch), else its
    ``options``."""
    if not p.all_values or not p.contingent:
        return list(p.options)
    v = _control_value(values.get(p.contingent))
    if v is not None and 1 <= v <= len(p.all_values) and v == int(v):
        return list(p.all_values[int(v) - 1])
    return list(p.options)


def array_value(value) -> np.ndarray:
    """An array parameter's value as the grid of fields a dialog shows: a 2-D float array (a
    vector is one row, a number 1 x 1; MATLAB's arrays are 2-D)."""
    if value is None or isinstance(value, str):
        return np.zeros((1, 0))
    a = np.asarray(value, dtype=float)
    if a.ndim == 0:
        return a.reshape(1, 1)
    if a.ndim == 1:
        return a.reshape(1, -1)
    return a


def string_grid(value) -> list:
    """A string array's value as rows of strings (a list is one row)."""
    grid = _cell_as_grid(value if value is not None else [])
    return [["" if grid[r, c] is None else str(grid[r, c]) for c in range(grid.shape[1])]
            for r in range(grid.shape[0])]


def string_value(rows) -> object:
    """Rows of strings back into a string array's value: a list for one row, else a 2-D cell
    (object ndarray)."""
    if len(rows) <= 1:
        return list(rows[0]) if rows else []
    out = np.empty((len(rows), len(rows[0]) if rows else 0), dtype=object)
    for r, row in enumerate(rows):
        for c, t in enumerate(row):
            out[r, c] = t
    return out


# ----------------------------------------------------------------------------------------------
# how the last modal dialog ended (MATLAB: gParams.ok = 1 / 0 / -1)
# ----------------------------------------------------------------------------------------------
DIALOG_OK, DIALOG_CANCEL, DIALOG_CLOSED = "ok", "cancel", "window"
_dialog_end = [None]


def note_dialog_end(how):
    """A dialog ended: ``DIALOG_OK``, ``DIALOG_CANCEL`` (its Cancel button or Esc: MATLAB returns
    ``[]``) or ``DIALOG_CLOSED`` (the window's close button: MATLAB's altCloseHandler, which
    returns ``zeros(0,1)``). gui/paramsdialog.py calls this; a modal dialog's caller reads it
    with :func:`last_dialog_end` after the dialog answered None."""
    _dialog_end[0] = how


def last_dialog_end():
    """How the last dialog ended (None if none noted since :func:`reset_dialog_end`)."""
    return _dialog_end[0]


def reset_dialog_end():
    """Forget how the last dialog ended (call before opening one)."""
    _dialog_end[0] = None


# ----------------------------------------------------------------------------------------------
# MATLAB's params structs: mrParamsParse, mrParamsDefault, mrParamsGet, mrParamsCopyFields
# ----------------------------------------------------------------------------------------------
def _ml_iscell(x) -> bool:
    """A MATLAB cell in a paramsInfo entry: a cell (object ndarray), or a list/tuple that is not
    all numbers (a Python list of numbers is a numeric array, as parse_params_info reads it)."""
    if isinstance(x, np.ndarray):
        return x.dtype == object
    if isinstance(x, (list, tuple)):
        return not (x and all(_is_number(e) or isinstance(e, (bool, np.bool_)) for e in x))
    return False


def _ml_isnumeric(x) -> bool:
    if _is_number(x):
        return True
    if isinstance(x, np.ndarray):
        return x.dtype.kind in "biuf"
    if isinstance(x, (list, tuple)):
        return bool(x) and all(_is_number(e) or isinstance(e, (bool, np.bool_)) for e in x)
    return False


def _ml_numeric_value(x):
    """A numeric default as MATLAB holds it: a float for a scalar, else a float ndarray (a
    Python list becomes a row)."""
    if _is_number(x):
        return float(x)
    a = np.asarray(x, dtype=float)
    if a.ndim < 2:
        a = a.reshape(1, -1)
    return float(a.ravel()[0]) if a.size == 1 else a


def _ml_isscalar(x) -> bool:
    return _is_number(x) or (isinstance(x, (np.ndarray, list, tuple)) and np.size(x) == 1)


def mr_params_parse(params_info):
    """``[vars varinfo] = mrParamsParse(vars)``: the entries as MATLAB keeps them (``vars``: the
    name fixed by fixBadChars, a default for an entry without one, ``''`` for an empty default,
    logical defaults as numbers, a numeric default put inside ``minmax``) and each one's info
    (a dict with MATLAB's varinfo fields: name, value, type, description, editable, visible,
    passValue, passCallbackOutput, popuptype, the options given as ``key=value`` or as
    ``'key', value`` pairs, and for contingent entries contingentOn, allValues, oldControlVal;
    their controls get controls / controlsNot)."""
    entries = cell_items(params_info) if not isinstance(params_info, list) else list(params_info)
    vars_, varinfo = [], []
    for entry in entries:
        info = {}
        if not _ml_iscell(entry) and not isinstance(entry, (list, tuple)):
            row = [entry, "0"]
            info["type"] = "numeric"
        else:
            row = list(_cell_list(entry))
            if len(row) == 1:
                row.append("0")
                info["type"] = "numeric"
            elif is_empty(row[1]):
                row[1] = ""
                info["type"] = "string"
            else:
                if isinstance(row[1], (bool, np.bool_)):
                    row[1] = float(row[1])
                elif isinstance(row[1], np.ndarray) and row[1].dtype == bool:
                    row[1] = row[1].astype(float)
                if _ml_isnumeric(row[1]):
                    info["type"] = "numeric" if _ml_isscalar(row[1]) else "array"
                elif _ml_iscell(row[1]):
                    info["type"] = "popupmenu"
                else:
                    info["type"] = "string"
        fixed = fix_bad_chars(str(row[0]))
        row[0] = fixed
        info["name"] = fixed
        info["value"] = row[1]
        info["description"] = ""
        info["editable"] = 1.0
        info["visible"] = 1.0
        info["passValue"] = 0.0
        skip = False
        for j in range(2, len(row)):
            if skip:
                skip = False
                continue
            opt = row[j]
            if is_empty(opt):
                continue
            if isinstance(opt, tuple) and len(opt) == 2 and isinstance(opt[0], str):
                info[opt[0]] = opt[1]
                continue
            if not isinstance(opt, str):
                continue
            eq, sp = opt.find("="), opt.find(" ")
            if eq < 0:
                if sp < 0 and j < len(row) - 1:          # a single word: the name of a pair
                    info[opt] = row[j + 1]
                    skip = True
                else:
                    info["description"] = opt
            elif sp < 0 or sp > eq:                       # 'key=value'
                value = opt[eq + 1:]
                num = mr_str2num(value)
                info[opt[:eq]] = num if num is not None else value
            else:
                info["description"] = opt
        if "passCallbackOutput" not in info:
            info["passCallbackOutput"] = 1.0 if info["type"] == "pushbutton" else 0.0
        if info["passCallbackOutput"] and "callback" not in info:
            info["passCallbackOutput"] = 0.0
        info["type"] = str(info["type"]).lower()
        if info["type"] == "popupmenu":
            info["popuptype"] = "string"
            vals = _cell_list(row[1]) if _ml_iscell(row[1]) else []
            if vals:
                first = vals[0]
                if _ml_iscell(first):
                    inner = _cell_list(first)
                    info["popuptype"] = "string" if inner and isinstance(inner[0], str) else "numeric"
                elif not isinstance(first, str):
                    info["popuptype"] = "numeric"
        if info["type"] == "numeric" and "minmax" in info and not isinstance(row[1], str):
            mm = np.ravel(np.asarray(info["minmax"], dtype=float))
            x = float(np.ravel(np.asarray(row[1], dtype=float))[0])
            if x < mm[0]:
                row[1] = float(mm[0])          # (vars only: varinfo.value keeps the default)
            elif x > mm[1]:
                row[1] = float(mm[1])
        if info["type"] == "array" and _ml_isnumeric(row[1]):
            warning = _too_big_warning(fixed, _ml_numeric_value(row[1]))
            if warning is not None:
                info["tooBigArrayValue"] = info["value"]
                info["value"] = TOO_BIG_TEXT
                info["editable"] = 0.0
                info["type"] = "string"
                info["description"] = "%s: %s" % (info["description"], warning)
                for k in ("incdec", "incdecType", "minmax", "passCallbackOutput"):
                    info.pop(k, None)
        vars_.append(row)
        varinfo.append(info)
    # contingencies
    for i, info in enumerate(varinfo):
        if "group" in info:
            info["contingent"] = info["group"]
        if "contingent" in info or "contingentNot" in info:
            if "contingent" in info:
                cont, cont_not = info["contingent"], False
            else:
                cont, cont_not = info["contingentNot"], True
            if is_empty(cont):
                break                            # (MATLAB: break, not continue)
            found = False
            for j, other in enumerate(varinfo):
                if cont == other["name"]:
                    found = True
                    info["contingentOn"] = j
                    other.setdefault("controls", []).append(i)
                    other.setdefault("controlsNot", []).append(cont_not)
            if found:
                value = info["value"]
                if info["type"] == "popupmenu":
                    vals = _cell_list(value) if _ml_iscell(value) else [value]
                    if vals and _ml_iscell(vals[0]):
                        info["allValues"] = vals
                        info["value"] = vals[0]
                    else:
                        info["allValues"] = [value]
                elif _ml_iscell(value):
                    vals = _cell_list(value)
                    info["allValues"] = vals
                    info["value"] = vals[0] if vals else None
                else:
                    info["allValues"] = [value]
                if _ml_isnumeric(info["value"]) and info["type"] not in ("checkbox", "array"):
                    info["value"] = num2str(info["value"])
                info["oldControlVal"] = 0.0
    return vars_, varinfo


def _ml_value(info):
    """A varinfo value as mrParamsDefault returns it (a number for numeric types)."""
    value = info["value"]
    if info["type"] == "popupmenu":
        vals = _cell_list(value) if _ml_iscell(value) else [value]
        value = vals[0] if vals else None
    elif _ml_isnumeric(value):
        value = _ml_numeric_value(value)
    if info["type"] in ("numeric", "checkbox") and isinstance(value, str):
        value = str2num(value)
    if isinstance(value, list) and info["type"] == "stringarray":
        value = list(value)
    return value


def mr_params_default(params_info, *, fix_contingent_popups=True) -> MatStruct:
    """``params = mrParamsDefault(paramsInfo)``: each entry's default -- a popupmenu's first
    entry, numbers for numeric types -- in a MatStruct in the entries' order, with ``[]`` (None)
    for an entry contingent on one whose default is 0, and ``paramInfo`` = the paramsInfo
    (callbacks stored as function handles: :func:`stored_params_info`).

    FIX (``fix_contingent_popups``): a popupmenu with a list per value of its control (a cell of
    cells contingent on another field: GLM_v2's phaseNum by taskNum) gets the first entry of the
    list of its control's default -- what MATLAB's dialog shows and returns on OK. MATLAB's
    mrParamsDefault takes the first entry of the *first* list (``varinfo.value{1}``,
    mrParamsDefault.m:55-58), so a script recomputing a GLM_v2 analysis of task 2, phase 2
    (getGlmScanParamsGUI puts the stored phase on top of task 2's list) analyses phase 1;
    ``fix_contingent_popups=False`` reproduces that."""
    _vars, varinfo = mr_params_parse(params_info)
    params = MatStruct()
    for info in varinfo:
        name = info["name"]
        if "group" in info:
            all_values = info.get("allValues", [info["value"]])
            if info["type"] in ("numeric", "checkbox"):
                params[name] = np.array([[float(str2num(x)) if isinstance(x, str) else float(x)
                                          for x in all_values]])
            elif info["type"] == "popupmenu":
                params[name] = [(_cell_list(x)[0] if _ml_iscell(x) else x) for x in all_values]
            else:
                params[name] = list(all_values)
            continue
        if "contingent" in info and "contingentOn" in info:
            cv = varinfo[info["contingentOn"]]["value"]
            if isinstance(cv, str):
                cv = str2num(cv)
            if cv is not None and not isinstance(cv, str) and not _ml_iscell(cv) \
                    and np.size(cv) == 1 and float(np.ravel(np.asarray(cv, dtype=float))[0]) == 0:
                params[name] = None                  # shut off by its control: []
                continue
        params[name] = _ml_value(info)
        if fix_contingent_popups and info["type"] == "popupmenu" and "contingentOn" in info \
                and len(info.get("allValues", [])) > 1:
            lst = _switched_default_list(info, varinfo[info["contingentOn"]])
            if lst:
                params[name] = lst[0]
        if "tooBigArrayValue" in info:
            params[name] = info["tooBigArrayValue"]
    params.paramInfo = stored_params_info(params_info)
    return params


def _switched_default_list(info, ctrl_info):
    """The list (of allValues) a contingent popupmenu shows once its control has its default --
    the dialog's start-up buttonHandler: the control's value from 1 to the number of lists picks
    one; None otherwise (the popup keeps its first list)."""
    v = _control_value(_ml_value(ctrl_info))
    lists = info["allValues"]
    if v is None or not np.isfinite(v) or v != int(v) or not 1 <= v <= len(lists):
        return None
    lst = lists[int(v) - 1]
    return _cell_list(lst) if _ml_iscell(lst) else [lst]


def _cell_as_grid(value):
    """A string array's default as a 2-D grid of its strings (a list is one row)."""
    if isinstance(value, np.ndarray) and value.dtype == object:
        return value if value.ndim == 2 else value.reshape(1, -1)
    items = list(value) if isinstance(value, (list, tuple)) else ([value] if value else [])
    grid = np.empty((1, len(items)) if items else (0, 0), dtype=object)
    for k, x in enumerate(items):
        grid[0, k] = x
    return grid


def _stringarray_get(texts, default):
    """mrParamsGet of a string array: ``params.x{r,c} = text`` for every field that is not empty,
    so trailing empty fields shorten the cell and an empty field before a filled one leaves []
    there; no field filled: no value (None here; MATLAB does not create the field at all)."""
    grid = _cell_as_grid(texts if texts is not None else default)
    rows, cols = grid.shape
    last_r = last_c = -1
    filled = {}
    for r in range(rows):
        for c in range(cols):
            t = grid[r, c]
            t = "" if t is None else str(t)
            if t != "":
                filled[(r, c)] = t
                last_r, last_c = max(last_r, r), max(last_c, c)
    if not filled:
        return None
    if last_r == 0:
        return [filled.get((0, c)) for c in range(last_c + 1)]
    out = np.empty((last_r + 1, last_c + 1), dtype=object)
    for (r, c), t in filled.items():
        out[r, c] = t
    return out


def _read_back(x, scalar: bool):
    """A number (``scalar``) or an array as MATLAB's dialog returns it: read back (mrStr2num)
    from the text each field shows (thisNum2str), so a value with more than 6 decimals comes
    back rounded to 6. A field holding text is read with mrStr2num; an empty one gives None."""
    if x is None:
        return None
    if isinstance(x, str):
        return mr_str2num(x)
    a = np.asarray(x, dtype=float)
    if a.size == 0:
        return None
    if scalar and a.size == 1:
        v = mr_str2num(this_num2str(float(a.ravel()[0])))
        return float(v) if v is not None else None
    if a.ndim < 2:
        a = a.reshape(1, -1)
    out = np.empty(a.shape, dtype=float)
    for idx, v in np.ndenumerate(a):
        r = mr_str2num(this_num2str(float(v)))
        out[idx] = float(r) if r is not None else np.nan
    return out


def mr_params_get(params_info, values, *, get_unenabled=False, parsed_info=False) -> MatStruct:
    """What MATLAB's modal mrParamsDialog returns (``mrParamsGet``) when OK is pressed with the
    fields showing ``values`` (the dict a dialog of gui/paramsdialog.py -- or a test -- answers):
    checkboxes 0/1; numbers read back from the text MATLAB shows (:func:`this_num2str`), a
    numeric field left empty ``[]``; arrays element by element (an array too large to display:
    the array given); a string array's strings with its empty fields dropped; a popupmenu's entry
    (a number for a popupmenu of numbers); pushbuttons their value (0); static text its text;
    ``[]`` (None) for every field the dialog has disabled (:func:`enabled_fields`) unless
    ``get_unenabled``. ``paramInfo`` is the paramsInfo as given (mrParamsDialog.m:482 calls
    ``mrParamsGet(vars)`` with its own argument), callbacks stored as function handles
    (:func:`stored_params_info`); ``parsed_info`` gives mrParamsParse's entries instead -- what a
    field's callback gets while the dialog is open (``mrParamsGet(gParams.vars)``: names fixed by
    fixBadChars, ``''`` for ``[]``, logicals as numbers, numeric defaults put inside minmax)."""
    vars_, varinfo = mr_params_parse(params_info)
    widgets = parse_params_info(params_info)
    vals = defaults_of(widgets)
    vals.update(values or {})
    enabled = enabled_fields(widgets, vals)
    params = MatStruct()
    for info, wp in zip(varinfo, widgets):
        name, typ = info["name"], info["type"]
        raw = vals.get(wp.name, vals.get(name))
        if typ == "checkbox":
            value = float(bool(_control_value(raw))) if raw is not None else 0.0
        elif typ == "array":
            value = _read_back(raw, scalar=False)
        elif typ == "stringarray":
            value = _stringarray_get(raw, info["value"])
        elif typ == "pushbutton":
            value = raw if raw is not None else info["value"]
        elif typ == "popupmenu":
            value = raw if raw is not None else (wp.options[0] if wp.options else "")
            if info.get("popuptype") == "numeric":
                value = mr_str2num(value) if isinstance(value, str) else value
        elif typ == "statictext":
            value = info["value"]
        elif typ == "string":
            value = "" if raw is None else raw
            if "tooBigArrayValue" in info:
                value = info["tooBigArrayValue"]
        else:                                        # numeric (and anything else)
            value = _read_back(raw, scalar=True)
        if not get_unenabled and not enabled.get(wp.name, True):
            value = None
        params[name] = value
    params.paramInfo = stored_params_info(vars_ if parsed_info else params_info)
    return params


def _stored(x):
    if callable(x) and not isinstance(x, (MatStruct, np.ndarray, type)):
        return MatOpaque("function_handle")
    if isinstance(x, tuple):
        return [_stored(e) for e in x]
    if isinstance(x, list):
        return [_stored(e) for e in x]
    return x


def stored_params_info(params_info) -> list:
    """The paramsInfo as a params struct keeps it (``paramInfo``): a list of entries (lists),
    with callbacks -- Python functions here, function handles in MATLAB -- replaced by function
    handle placeholders (:class:`~mrpytools.io.matfile.MatOpaque`, which a MAT file holds as
    ``[]``), so that the struct can be saved; the entries' other values are kept as they are."""
    out = []
    for entry in (params_info if isinstance(params_info, list) else cell_items(params_info)):
        if isinstance(entry, (list, tuple)):
            out.append([_stored(e) for e in entry])
        else:
            out.append(entry)
    return out


def _info_name(entry) -> str:
    items = _cell_list(entry) if isinstance(entry, (list, tuple, np.ndarray)) else [entry]
    return str(items[0]) if items else ""


def mr_params_copy_fields(params1, params2=None, field_names=None) -> MatStruct:
    """``params2 = mrParamsCopyFields(params1, params2, <fieldNames>)``: copies the fields of
    ``params1`` that have an entry in its ``paramInfo`` -- or only ``field_names`` -- into a copy
    of ``params2``, with their paramInfo entries (an entry of the same name replaced, a new one
    added at the end). ``params1`` without paramInfo: a warning, ``params2`` unchanged.

    MATLAB quirk kept: with ``field_names``, the positions of those names among
    ``fieldnames(params1)`` index ``params1.paramInfo`` -- right as long as the struct's fields
    and its paramInfo entries come in the same order, as they do for the structs mrParamsDefault,
    mrParamsDialog and mrParamsRemoveField make."""
    from .mlr import mlr
    if params2 is None:
        params2 = MatStruct()
    if "paramInfo" not in params1:
        mlr.warn("(mrParamsCopyFields) Structure to copy is not a parameter structure. Use "
                 "copyFields instead")
        return params2
    info1 = _cell_list(params1.paramInfo) if not is_empty(params1.paramInfo) else []
    if field_names is not None:
        names1 = list(params1.keys())
        positions = [names1.index(f) + 1 if f in names1 else 0 for f in field_names]
        if not all(positions):
            missing = [f for f, k in zip(field_names, positions) if not k]
            mlr.warn("(mrParamsCopyFields) Fields %s do not exist" % "".join(missing))
            positions = [k for k in positions if k]
        to_copy = positions
    else:
        to_copy = list(range(1, len(info1) + 1))
    out = params2.copy(deep=False)
    found = None
    if "paramInfo" not in out:
        out.paramInfo = []
        found = False
    info2 = _cell_list(out.paramInfo) if not is_empty(out.paramInfo) else []
    for k in to_copy:
        entry = info1[k - 1]
        name = _info_name(entry)
        out[name] = params1[name]
        for j in range(len(info2)):
            found = False
            if _info_name(info2[j]) == name:
                info2[j] = entry
                found = True
                break
        if found is None:                   # MATLAB: foundParam never assigned
            raise NameError("Undefined function or variable 'foundParam'.")
        if not found:
            info2.append(entry)
    out.paramInfo = info2
    return out


def mr_params_remove_field(params, field_name) -> MatStruct:
    """``params = mrParamsRemoveField(params, field)``: a copy of ``params`` without the field
    and without its paramInfo entry (the first of that name). MATLAB's rmfield errors for a
    field that does not exist: KeyError here."""
    if field_name not in params:
        raise KeyError(f"A field named '{field_name}' doesn't exist.")
    out = params.copy(deep=False)
    out.rmfield(field_name)
    info = _cell_list(out.paramInfo) if "paramInfo" in out and not is_empty(out.paramInfo) else []
    for j, entry in enumerate(info):
        if _info_name(entry) == field_name:
            info = info[:j] + info[j + 1:]
            break
    if "paramInfo" in out:
        out.paramInfo = info
    return out
