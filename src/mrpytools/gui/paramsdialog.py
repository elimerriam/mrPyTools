"""The parameter dialog (``mrParamsDialog``): one row per parameter of a paramsInfo list
(core/paramsinfo.py), values returned as a dict.

Modal (``exec``) it returns the values on OK. Modeless with a ``callback`` it applies edits
immediately -- ``callback(values)`` / ``callback(values, arg)`` after every committed edit, like
mrParamsDialog -- and calls ``cancel_callback()`` on Cancel/close, ``ok_callback(values)`` on OK.

The kinds of rows, as MATLAB draws them: a checkbox, a popup (a contingent one switches its
entries with the parameter it depends on), a push button, static text, a text or number field --
with arrow buttons ('incdec': '▼'/'▲'; '−'/'+' stacked at its right for 'incdecType=plusMinus',
each disabled when a step would leave 'minmax'; a field holding no number is not stepped) --, an
array -- a grid of number fields of the array's shape, each with its own buttons (the contrasts
matrix, a restriction matrix); one wider or taller than the maxArrayWidth/HeightForParamsDialog
preferences is the text 'Array too large to display', as MATLAB's -- and a string array -- a row
of text fields (EVnames). 'editable=0' shows text instead of a field (a number or text field: a
greyed one, which stays greyed when the row it is contingent on turns on); 'enable=0' greys the
row out; 'visible=0' leaves it out; a row 'contingent' on another is enabled only while that one
is not 0. A popup with a list per value of the parameter it depends on (phaseNum by taskNum)
starts on the list of that parameter's value with its first entry selected and, when the user
changes the parameter, keeps its selection for when that value comes back (MATLAB's
buttonHandler: the selection is put on top of the list kept); a text field with a value per value
of the parameter it depends on (Dicom Info's header values by dicomFileNum) shows that value's.
The logic is core/paramsinfo.py's
(Qt-free, tested there): enabled_fields, start_contingent_popups / switch_contingent_popups,
start_contingent_values / switch_contingent_values, parse_field, step_field, step_text,
arrows_enabled.

How the dialog ended is noted (core/paramsinfo.py note_dialog_end): OK, Cancel / Esc, or the
window's close button -- MATLAB's mrParamsDialog returns ``[]`` for Cancel and ``zeros(0,1)`` for
the close button, and GLM_v2's dialogs go back one step for the one and give up for the other.
In a modal dialog Return is OK (Qt's default button; MATLAB's figure KeyPressFcn) and Esc is
Cancel, except that Return in a text field with a callback of its own commits the text, runs the
callback and leaves the dialog open, as MATLAB's edit box does (:class:`_LiveLineEdit`). A
modeless dialog (``modal=False``: one driving a figure, MATLAB's mrParamsDialog with a callback)
has no key handler at all, as MATLAB's (mrParamsDialog.m:434-435 returns before the KeyPressFcn
is set, :466-469): Return in any of its text fields -- a lone field, a cell of an array or of a
string array -- commits the text and runs the callback, and neither Return elsewhere nor Esc
closes the dialog (:meth:`ParamsDialog.keyPressEvent`).
A dialog taller than the screen scrolls.

While one of its callbacks runs -- a push button's, a field's (core/ui.py FieldCallbacks) or the
dialog's own -- the dialog is the :func:`active_dialog`: MATLAB's mrParamsSet sets the open
dialog (gParams), so ``mlr.ui.params_set(values)`` from such a callback sets this one (QtUI;
ROI > Show > Set Group's 'all' / 'none' / 'begins' / 'contains' buttons and fields).
"""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.paramsinfo import (DIALOG_CANCEL, DIALOG_CLOSED, DIALOG_OK, array_value,
                               arrows_enabled, defaults_of, enabled_fields, format_value,
                               note_dialog_end, number_text, parse_field, parse_params_info,
                               parse_value, popup_options, start_contingent_popups,
                               start_contingent_values, step_field, step_text, string_grid,
                               string_value, switch_contingent_popups, switch_contingent_values)

__all__ = ["ParamsDialog", "active_dialog"]

#: the share of the screen's height a dialog may take before it scrolls
MAX_HEIGHT_SHARE = 0.85

#: the dialogs whose callback is running, innermost last (active_dialog)
_RUNNING: list = []


def active_dialog():
    """The parameter dialog whose callback is running (the innermost, if a callback opened
    another dialog whose callback runs), or None: the dialog MATLAB's mrParamsSet would set."""
    return _RUNNING[-1] if _RUNNING else None


def _same(old, new) -> bool:
    """Whether an edit left a field's value as it was (ParamsDialog._set calls back only if
    not), NaN the same as NaN -- a field holding NaN re-committed is no edit; core/ui.py
    FieldCallbacks compares the same way. Text and other values without NaN (isnan raises
    TypeError) are compared as before; values that cannot be compared count as changed."""
    try:
        return bool(np.array_equal(old, new, equal_nan=True))
    except TypeError:
        pass
    except Exception:  # noqa: BLE001
        return False
    try:
        return bool(np.array_equal(old, new))
    except Exception:  # noqa: BLE001
        return False


class _LiveLineEdit(QtWidgets.QLineEdit):
    """A text field where Return commits the text -- editingFinished, so the callback runs --
    and the dialog stays open, as MATLAB's edit box does (the figure's KeyPressFcn, Return = OK,
    does not see a key typed into an edit box): every text field of a modeless dialog (a lone
    field, an array's or a string array's cell), and in a modal one the field of a row with a
    callback of its own (core/ui.py FieldCallbacks: ROI > Show > Set Group's 'begins' and
    'contains'). A plain QLineEdit emits returnPressed and editingFinished on Return and then
    ignores the key event, which goes on to its parent widgets: QDialog's keyPressEvent clicks
    the default button, OK, and the dialog would be accepted -- a modeless one closed, with what
    its OK callback does (mlrVol's coordinate dialog closed the viewer). Here the event is
    accepted once the line edit has handled it. The other fields of a modal dialog keep
    Return = OK."""

    def keyPressEvent(self, event):  # noqa: N802
        super().keyPressEvent(event)
        if event.key() in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
            event.accept()


class ParamsDialog(QtWidgets.QDialog):
    """mrParamsDialog (module docstring). A text typed into a field and not committed yet -- no
    Return, the focus still in the field -- is committed before an arrow button, a push button,
    OK, a checkbox or a popup acts (:meth:`_commit_pending`): MATLAB's edit box commits when the
    user clicks another control, but the arrows (QToolButtons) take no focus when clicked, on
    every platform, and push buttons, OK, checkboxes and popups take none on macOS, so the
    field's editingFinished would not come first (a description typed for one scan, then a click
    on the scan stepper: the text would be lost; a push button would read the old text; a
    modeless dialog's OK callback would read the values before the field commits as the dialog
    hides). The commit runs the field's callbacks, which may end the dialog (a modeless dialog's
    callback can close or replace it): the control then does nothing more -- no OK callback after
    the cancel callback, no button callback on a closed dialog. An edit that leaves a field's
    value as it was calls no callback, NaN counting as the same as NaN (:func:`_same`). Esc typed
    into a text field of a modal dialog cancels the whole dialog (QDialog's Esc: _LiveLineEdit
    swallows only Return), as it always did here; MATLAB's figure never sees a key typed into an
    edit box (docs/differences.md)."""

    def __init__(self, title, params_info, defaults=None, parent=None, *, callback=None, callback_arg=None,
                 ok_callback=None, cancel_callback=None, modal=True, buttons=True):
        super().__init__(parent)
        self.setWindowTitle(str(title) or "Set parameters")
        self.setModal(bool(modal))
        # (as asked, not Qt's modality: a modal dialog with field callbacks is shown non-modal
        #  beside its preview, gui/dialogs.py _exec_floating, and keeps Return = OK)
        self._modeless = not modal
        self._params = parse_params_info(params_info)
        self._vals = defaults_of(self._params)
        given = {k: v for k, v in (defaults or {}).items() if k in self._vals}
        self._vals.update(given)
        # the popups with a list per value of another field, switched as MATLAB's start-up
        # buttonHandler switches them (to the list of that field's value, its first entry)
        self._popup_state = start_contingent_popups(self._params, self._vals, keep=given)
        # the text fields with a value per value of another field (dicomInfo's header values by
        # dicomFileNum), switched as MATLAB's start-up buttonHandler switches them
        self._value_state = start_contingent_values(self._params, self._vals)
        self._callback, self._callback_arg = callback, callback_arg
        self._ok_callback, self._cancel_callback = ok_callback, cancel_callback
        self._setters, self._rows, self._silent = {}, {}, False
        self._arrows = {}                 # name -> [(index, dec button, inc button)]
        self._popups = {}                 # name -> its QComboBox (contingent popups)
        self._fixed_off = set()           # rows that are a field greyed for 'editable=0'
        self._finished = False
        self._closing = False             # closed with the window's close button
        #: (name, step) while an arrow button's edit runs its callbacks, else None (_step)
        self.stepping = None
        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for p in self._params:
            if not p.visible:
                continue
            w = self._make_widget(p)
            if p.kind == "pushbutton":
                form.addRow(w)
            else:
                form.addRow(QtWidgets.QLabel(p.name), w)
            if p.description:
                w.setToolTip(p.description)
            self._rows[p.name] = w
        lay = QtWidgets.QVBoxLayout(self)
        self._add_form(lay, form)
        if buttons:
            bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                            | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
            bb.accepted.connect(self.accept)
            bb.rejected.connect(self.reject)
            lay.addWidget(bb)
        self._update_enabled()
        for name in self._arrows:
            self._update_arrows(name)

    def _add_form(self, lay, form):
        """The rows -- in a scroll area when they are taller than most of the screen (a big
        contrasts matrix; MATLAB spreads such a dialog over several columns)."""
        body = QtWidgets.QWidget()
        form.setContentsMargins(0, 0, 0, 0)
        body.setLayout(form)
        screen = QtGui.QGuiApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        hint = body.sizeHint()
        if avail is not None and hint.height() > MAX_HEIGHT_SHARE * avail.height():
            area = QtWidgets.QScrollArea()
            area.setWidgetResizable(True)
            area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
            area.setWidget(body)
            area.setMinimumHeight(int(0.75 * avail.height()))
            area.setMinimumWidth(min(hint.width() + 30, int(0.9 * avail.width())))
            lay.addWidget(area)
        else:
            lay.addWidget(body)

    # -- widgets ----------------------------------------------------------------------------
    def _make_widget(self, p):
        name = p.name
        if p.kind == "pushbutton":
            b = QtWidgets.QPushButton(p.button_string or name)
            b.clicked.connect(lambda checked=False, p=p: self._push(p))
            return b
        if p.kind == "statictext":
            return QtWidgets.QLabel(str(p.default))
        if p.kind == "checkbox":
            w = QtWidgets.QCheckBox()
            w.setChecked(bool(self._vals[name]))
            w.toggled.connect(lambda on, n=name, w=w: self._toggled(n, w))
            self._setters[name] = lambda v, w=w: w.setChecked(bool(v))
            return w
        if p.kind == "popupmenu":
            w = QtWidgets.QComboBox()
            state = self._popup_state.get(name)
            options = list(state.shown) if state is not None else popup_options(p, self._vals)
            w.addItems(options)
            cur = str(self._vals[name])
            if cur in options:
                w.setCurrentIndex(options.index(cur))
            elif options:
                self._vals[name] = options[0]
            w.activated.connect(lambda i, n=name, w=w: self._chosen(n, w, i))
            self._setters[name] = lambda v, w=w: w.setCurrentIndex(max(0, w.findText(str(v))))
            if state is not None:
                self._popups[name] = w
            return w
        if p.kind == "array":
            return self._make_array(p)
        if p.kind == "stringarray":
            return self._make_string_array(p)
        if p.too_big_value is not None:
            # an array too large to display (mrParamsParse): its text, never editable; the
            # dialog answers with the array itself
            edit = QtWidgets.QLineEdit(str(p.default))
            edit.setEnabled(False)
            self._fixed_off.add(name)
            self._setters[name] = lambda v: None
            return edit
        # (Return keeps the dialog: every field of a modeless dialog, a field with its own
        #  callback in a modal one)
        live = self._modeless or callable(p.callback)
        edit = (_LiveLineEdit if live else QtWidgets.QLineEdit)(format_value(p, self._vals[name]))
        edit.setEnabled(p.editable)
        edit.editingFinished.connect(lambda n=name, e=edit, p=p: self._edited(p, e))
        self._setters[name] = lambda v, e=edit, p=p: e.setText(format_value(p, v))
        if p.incdec and p.kind == "numeric" and p.enable:
            box = QtWidgets.QWidget()
            h = QtWidgets.QHBoxLayout(box)
            h.setContentsMargins(0, 0, 0, 0)
            h.addWidget(edit, 1)
            dec, inc = self._incdec_buttons(p, h, lambda s, p=p, e=edit: self._step(p, e, s))
            self._arrows[name] = [((), dec, inc)]
            box.setToolTip(p.description)
            return box                    # (the field stays explicitly disabled in its box)
        if not p.editable:
            self._fixed_off.add(name)     # (the row is the field: a contingent row stays greyed)
        return edit

    def _line_edit(self, text):
        """A text field of an array or string array: Return keeps a modeless dialog open."""
        return (_LiveLineEdit if self._modeless else QtWidgets.QLineEdit)(text)

    def _incdec_buttons(self, p, layout, step):
        """The increment / decrement buttons of a field, added to ``layout``: '▼' '▲' to its
        right, or for 'incdecType=plusMinus' '+' above '−' (MATLAB's buttons on the Mac).
        ``step(s)`` runs on a click. Returns (dec, inc)."""
        def button(text, s):
            b = QtWidgets.QToolButton()
            b.setText(text)
            b.clicked.connect(lambda checked=False, s=s: step(s))
            return b
        if p.incdec_type == "plusMinus":
            col = QtWidgets.QVBoxLayout()
            col.setContentsMargins(0, 0, 0, 0)
            col.setSpacing(0)
            inc, dec = button("+", p.incdec[1]), button("−", p.incdec[0])
            for b in (inc, dec):
                b.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred,
                                QtWidgets.QSizePolicy.Policy.Ignored)
                col.addWidget(b)
            layout.addLayout(col)
            return dec, inc
        dec, inc = button("▼", p.incdec[0]), button("▲", p.incdec[1])
        layout.addWidget(dec)
        layout.addWidget(inc)
        return dec, inc

    def _make_array(self, p):
        """An array: a grid of number fields of its shape (text for 'editable=0'), each with its
        own buttons when the row has 'incdec'."""
        name = p.name
        grid_w = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(grid_w)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(2)
        a = array_value(self._vals[name])
        self._vals[name] = a.copy()
        cells = {}
        self._arrows[name] = []
        for (r, c), x in np.ndenumerate(a):
            if p.editable:
                field = self._line_edit(number_text(x))
                field.editingFinished.connect(
                    lambda p=p, idx=(r, c), f=field: self._cell_edited(p, idx, f))
            else:
                field = QtWidgets.QLabel(number_text(x))
                field.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            if p.incdec and p.enable:
                box = QtWidgets.QWidget()
                h = QtWidgets.QHBoxLayout(box)
                h.setContentsMargins(0, 0, 0, 0)
                h.setSpacing(1)
                h.addWidget(field, 1)
                dec, inc = self._incdec_buttons(
                    p, h, lambda s, p=p, idx=(r, c), f=field: self._cell_step(p, idx, f, s))
                self._arrows[name].append(((r, c), dec, inc))
                grid.addWidget(box, r, c)
            else:
                grid.addWidget(field, r, c)
            cells[(r, c)] = field
        if not self._arrows[name]:
            del self._arrows[name]

        def set_cells(v, cells=cells, name=name):
            arr = array_value(v)
            for idx, f in cells.items():
                if idx[0] < arr.shape[0] and idx[1] < arr.shape[1]:
                    f.setText(number_text(arr[idx]))
            if name in self._arrows:
                self._update_arrows(name)
        self._setters[name] = set_cells
        return grid_w

    def _make_string_array(self, p):
        """A string array: a text field per string (text for 'editable=0'), in the cell's
        shape."""
        name = p.name
        grid_w = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(grid_w)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        rows = string_grid(self._vals[name])
        self._vals[name] = string_value(rows)
        cells = {}
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                if p.editable:
                    field = self._line_edit(text)
                    field.editingFinished.connect(
                        lambda p=p, idx=(r, c), f=field: self._string_edited(p, idx, f))
                else:
                    field = QtWidgets.QLabel(text)
                    field.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                grid.addWidget(field, r, c)
                cells[(r, c)] = field

        def set_cells(v, cells=cells):
            new_rows = string_grid(v)
            for (r, c), f in cells.items():
                if r < len(new_rows) and c < len(new_rows[r]):
                    f.setText(new_rows[r][c])
        self._setters[name] = set_cells
        return grid_w

    # -- edits ------------------------------------------------------------------------------
    def _commit_pending(self, skip=None) -> bool:
        """Commit the text the user typed into the dialog's focused text field and did not
        commit yet (QLineEdit.isModified: typing sets it, the handlers' and set_values' setText
        clear it), through the path editingFinished takes -- the field's handler, its callbacks
        -- as MATLAB's edit box commits when another control is clicked (class docstring).
        ``skip``: the field whose own arrow was clicked (_step / _cell_step read its text). Does
        nothing when no typed text is pending. True when a text was committed: its callbacks
        ran, and may have ended the dialog (a modeless dialog's callback can close or replace
        it) -- the caller then does nothing more once :attr:`_finished` is set."""
        w = self.focusWidget()
        if (not isinstance(w, QtWidgets.QLineEdit) or w is skip or not w.isModified()
                or not w.isEnabled() or w.isReadOnly()):
            return False
        w.editingFinished.emit()
        w.setModified(False)
        return True

    def _toggled(self, name, box):
        """A checkbox changed: the user's click -- a text typed and not committed is committed
        first (a checkbox on macOS takes no focus when clicked) --, or set_values (``_silent``:
        no commit, no callback). The value is what the box shows then (a callback of the commit
        may have set it, as mrParamsSet would before MATLAB's buttonHandler reads the box)."""
        if not self._silent:
            self._commit_pending()
            if self._finished:
                return
        self._set(name, 1 if box.isChecked() else 0)

    def _chosen(self, name, combo, index):
        """The user chose entry ``index`` of a popup ('activated': the user only). A text typed
        and not committed is committed first (a popup on macOS takes no focus when clicked); if
        that commit switched the popup's list (the field it is contingent on) and the entry
        chosen is not in the new list, the choice is dropped -- MATLAB's user would have chosen
        from the new list, which the commit shows before the popup opens."""
        text = combo.itemText(index)
        if self._commit_pending():
            if self._finished:
                return
            at = combo.findText(text)
            if at < 0:
                return
            if combo.currentIndex() != at:
                combo.setCurrentIndex(at)
        self._set(name, text)

    def _step(self, p, edit, step):
        """A number field's '▲' / '▼' (or '+' / '−'): the number it shows plus the step, read
        back as an edit; nothing when it holds no number (MATLAB: [] + incdec is []). While its
        callbacks run, :attr:`stepping` is ``(name, step)``: a callback that handles the arrows
        as MATLAB's own buttons do can tell them from typing (mlrVol's incdecHandler)."""
        self._commit_pending(skip=edit)
        if self._finished:
            return
        text = step_text(p, edit.text(), step)
        if text is None:
            return
        edit.setText(text)
        self.stepping = (p.name, float(step))
        try:
            self._edited(p, edit)
        finally:
            self.stepping = None

    def _edited(self, p, edit):
        new = parse_value(p, edit.text(), self._vals[p.name])
        edit.setText(format_value(p, new))             # invalid text goes back; numbers are normalised
        self._set(p.name, new)

    def _cell_edited(self, p, idx, field):
        """A field of an array was edited: the number it holds (the old one back if it is no
        number or leaves 'minmax', as MATLAB's buttonHandler does)."""
        arr = array_value(self._vals[p.name])
        new = parse_field(p, field.text(), float(arr[idx]))
        field.setText(number_text(new))
        self._set_cell(p, idx, new)

    def _cell_step(self, p, idx, field, step):
        self._commit_pending(skip=field)
        if self._finished:
            return
        arr = array_value(self._vals[p.name])
        new = step_field(p, field.text(), step, float(arr[idx]))
        field.setText(number_text(new))
        self.stepping = (p.name, float(step))
        try:
            self._set_cell(p, idx, new)
        finally:
            self.stepping = None

    def _set_cell(self, p, idx, value):
        arr = array_value(self._vals[p.name]).copy()       # (never change a value in place)
        arr[idx] = value
        self._set(p.name, arr)
        if p.name in self._arrows:
            self._update_arrows(p.name)

    def _string_edited(self, p, idx, field):
        rows = string_grid(self._vals[p.name])
        r, c = idx
        if r < len(rows) and c < len(rows[r]):
            rows[r][c] = field.text()
        self._set(p.name, string_value(rows))

    def _update_arrows(self, name):
        """Each field's buttons enabled unless a step would leave 'minmax' (enableArrows)."""
        p = next(q for q in self._params if q.name == name)
        value = self._vals.get(name)
        for idx, dec, inc in self._arrows.get(name, []):
            x = array_value(value)[idx] if idx else value
            dec_on, inc_on = arrows_enabled(p, x)
            dec.setEnabled(dec_on)
            inc.setEnabled(inc_on)

    def _set(self, name, value):
        """A field the user edited now holds ``value``: the popups contingent on it switch their
        lists (buttonHandler, at every edit of their control), the rows follow, the callback
        runs if the value changed (NaN is the same as NaN: :func:`_same`)."""
        if not self._silent:
            same = _same(self._vals[name], value)
            self._vals[name] = value
            self._switch_popups(name)
            self._switch_values(name)
            self._update_enabled()
            if name in self._arrows and not isinstance(value, np.ndarray):
                self._update_arrows(name)
            if not same:
                self._call_back()

    def _call_back(self):
        if self._callback is not None:
            _RUNNING.append(self)
            try:
                if self._callback_arg is not None:
                    self._callback(self.values(), self._callback_arg)
                else:
                    self._callback(self.values())
            finally:
                _RUNNING.pop()

    def _switch_popups(self, control):
        """The popups with a list per value of ``control`` show the list of its new value, the
        first entry selected; the list left keeps the selection (core/paramsinfo.py
        switch_contingent_popups, MATLAB's buttonHandler)."""
        for name, options in switch_contingent_popups(self._popup_state, control,
                                                      self._vals).items():
            w = self._popups.get(name)
            if w is None:                 # (an invisible row: its value follows all the same)
                continue
            w.blockSignals(True)
            w.clear()
            w.addItems(options)
            w.setCurrentIndex(0)
            w.blockSignals(False)

    def _switch_values(self, control):
        """The text fields with a value per value of ``control`` show the entry of its new value;
        what each showed is kept for the old one (core/paramsinfo.py switch_contingent_values,
        MATLAB's buttonHandler)."""
        for name, text in switch_contingent_values(self._value_state, control,
                                                   self._vals).items():
            setter = self._setters.get(name)
            if setter is not None:        # (an invisible row: its value follows all the same)
                setter(text)

    def _update_enabled(self):
        """Rows enabled as core/paramsinfo.py enabled_fields says (contingent, 'enable=0'); a
        field greyed for 'editable=0' stays so (MATLAB's text cannot be edited, whatever the
        field it depends on)."""
        enabled = enabled_fields(self._params, self._vals)
        for p in self._params:
            if p.name in self._rows and (p.contingent or not p.enable):
                self._rows[p.name].setEnabled(enabled.get(p.name, True)
                                              and p.name not in self._fixed_off)

    def _push(self, p):
        fn = p.callback
        if fn is None:
            return
        self._commit_pending()
        if self._finished:                # (the commit's callback ended the dialog)
            return
        _RUNNING.append(self)
        try:
            if p.pass_params:
                out = fn(p.callback_arg, self.values()) if p.callback_arg is not None else fn(self.values())
            else:
                out = fn(p.callback_arg) if p.callback_arg is not None else fn()
        finally:
            _RUNNING.pop()
        return out

    # -- public -----------------------------------------------------------------------------
    def values(self) -> dict:
        return dict(self._vals)

    def set_values(self, values: dict):
        """mrParamsSet: change fields (without calling the callback; as mrParamsSet, without
        switching the lists of the popups contingent on them)."""
        self._silent = True
        try:
            for k, v in values.items():
                if k in self._vals:
                    self._vals[k] = v
                    if k in self._setters:
                        self._setters[k](v)
        finally:
            self._silent = False
        self._update_enabled()
        for name in self._arrows:
            self._update_arrows(name)

    def accept(self):
        if not self._finished:
            self._commit_pending()
            if self._finished:
                # the commit's callback ended the dialog (closed or replaced it: its
                # cancel_callback ran) or accepted it itself: nothing more -- no OK callback
                # after a cancel callback, no OK noted over a Cancel
                return
            self._finished = True
            note_dialog_end(DIALOG_OK)
            if self._ok_callback is not None:
                self._ok_callback(self.values())
        super().accept()

    def reject(self):
        if not self._finished:
            self._finished = True
            note_dialog_end(DIALOG_CLOSED if self._closing else DIALOG_CANCEL)
            if self._cancel_callback is not None:
                self._cancel_callback()
        super().reject()

    def keyPressEvent(self, event):  # noqa: N802
        """A modeless dialog has no key handler, as MATLAB's (mrParamsDialog.m:434-435 returns
        before :466-469 set mrParamsKeyPressFcn): Return / Enter that reaches the dialog (the
        focus on a checkbox, a popup, the dialog itself) does not click OK, and Esc (Cmd-. on
        macOS) does not close it -- a modeless dialog's OK and Cancel end what it drives (mlrVol's
        coordinate dialog closes the viewer). A push button with the focus still takes Return
        itself. A modal dialog: QDialog's Return = OK, Esc = Cancel."""
        if self._modeless and (
                event.key() in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter,
                                QtCore.Qt.Key.Key_Escape)
                or event.matches(QtGui.QKeySequence.StandardKey.Cancel)):
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event):  # noqa: N802
        if not self._finished:
            self._closing = True          # the window's close button (MATLAB's altCloseHandler)
            self.reject()
        event.accept()
