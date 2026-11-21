"""The parameter dialog (``mrParamsDialog``): one row per parameter of a paramsInfo list
(core/paramsinfo.py), values returned as a dict.

Modal (``exec``) it returns the values on OK. Modeless with a ``callback`` it applies edits
immediately -- ``callback(values)`` / ``callback(values, arg)`` after every committed edit, like
mrParamsDialog -- and calls ``cancel_callback()`` on Cancel/close, ``ok_callback(values)`` on OK.
"""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..core.paramsinfo import defaults_of, format_value, parse_params_info, parse_value

__all__ = ["ParamsDialog"]


class ParamsDialog(QtWidgets.QDialog):
    def __init__(self, title, params_info, defaults=None, parent=None, *, callback=None, callback_arg=None,
                 ok_callback=None, cancel_callback=None, modal=True, buttons=True):
        super().__init__(parent)
        self.setWindowTitle(str(title) or "Set parameters")
        self.setModal(bool(modal))
        self._params = parse_params_info(params_info)
        self._vals = defaults_of(self._params)
        for k, v in (defaults or {}).items():
            if k in self._vals:
                self._vals[k] = v
        self._callback, self._callback_arg = callback, callback_arg
        self._ok_callback, self._cancel_callback = ok_callback, cancel_callback
        self._setters, self._rows, self._silent = {}, {}, False
        self._finished = False
        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for p in self._params:
            if not p.visible:
                continue
            w = self._make_widget(p)
            if p.kind == "pushbutton":
                form.addRow(w)
            elif p.kind == "statictext":
                form.addRow(QtWidgets.QLabel(p.name), w)
            else:
                form.addRow(QtWidgets.QLabel(p.name), w)
            if p.description:
                w.setToolTip(p.description)
            self._rows[p.name] = w
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        if buttons:
            bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                            | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
            bb.accepted.connect(self.accept)
            bb.rejected.connect(self.reject)
            lay.addWidget(bb)
        self._update_contingents()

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
            w.toggled.connect(lambda on, n=name: self._set(n, 1 if on else 0))
            self._setters[name] = lambda v, w=w: w.setChecked(bool(v))
            return w
        if p.kind == "popupmenu":
            w = QtWidgets.QComboBox()
            w.addItems(p.options)
            cur = str(self._vals[name])
            if cur in p.options:
                w.setCurrentIndex(p.options.index(cur))
            w.activated.connect(lambda i, n=name, w=w: self._set(n, w.itemText(i)))
            self._setters[name] = lambda v, w=w: w.setCurrentIndex(max(0, w.findText(str(v))))
            return w
        edit = QtWidgets.QLineEdit(format_value(p, self._vals[name]))
        edit.setEnabled(p.editable)
        edit.editingFinished.connect(lambda n=name, e=edit, p=p: self._edited(p, e))
        self._setters[name] = lambda v, e=edit, p=p: e.setText(format_value(p, v))
        if p.incdec and p.kind == "numeric":
            box = QtWidgets.QWidget()
            h = QtWidgets.QHBoxLayout(box)
            h.setContentsMargins(0, 0, 0, 0)
            h.addWidget(edit, 1)
            for text, step in (("▼", p.incdec[0]), ("▲", p.incdec[1])):
                b = QtWidgets.QToolButton()
                b.setText(text)
                b.clicked.connect(lambda checked=False, p=p, e=edit, s=step: self._step(p, e, s))
                h.addWidget(b)
            box.setToolTip(p.description)
            return box
        return edit

    def _step(self, p, edit, step):
        cur = parse_value(p, edit.text(), self._vals[p.name])
        edit.setText(format_value(p, float(np.ravel(cur)[0]) + step))
        self._edited(p, edit)

    def _edited(self, p, edit):
        new = parse_value(p, edit.text(), self._vals[p.name])
        edit.setText(format_value(p, new))             # invalid text goes back; numbers are normalised
        self._set(p.name, new)

    def _set(self, name, value):
        if not self._silent:
            same = False
            try:
                same = bool(np.array_equal(self._vals[name], value))
            except Exception:  # noqa: BLE001
                pass
            self._vals[name] = value
            self._update_contingents()
            if not same:
                self._call_back()

    def _call_back(self):
        if self._callback is not None:
            if self._callback_arg is not None:
                self._callback(self.values(), self._callback_arg)
            else:
                self._callback(self.values())

    def _update_contingents(self):
        for p in self._params:
            if p.contingent and p.name in self._rows:
                self._rows[p.name].setEnabled(bool(self._vals.get(p.contingent)))

    def _push(self, p):
        fn = p.callback
        if fn is None:
            return
        if p.pass_params:
            out = fn(p.callback_arg, self.values()) if p.callback_arg is not None else fn(self.values())
        else:
            out = fn(p.callback_arg) if p.callback_arg is not None else fn()
        return out

    # -- public -----------------------------------------------------------------------------
    def values(self) -> dict:
        return dict(self._vals)

    def set_values(self, values: dict):
        """mrParamsSet: change fields (without calling the callback)."""
        self._silent = True
        try:
            for k, v in values.items():
                if k in self._vals:
                    self._vals[k] = v
                    if k in self._setters:
                        self._setters[k](v)
        finally:
            self._silent = False
        self._update_contingents()

    def accept(self):
        if not self._finished:
            self._finished = True
            if self._ok_callback is not None:
                self._ok_callback(self.values())
        super().accept()

    def reject(self):
        if not self._finished:
            self._finished = True
            if self._cancel_callback is not None:
                self._cancel_callback()
        super().reject()

    def closeEvent(self, event):  # noqa: N802
        if not self._finished:
            self.reject()
        event.accept()
