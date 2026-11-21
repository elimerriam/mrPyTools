"""Qt implementations of the ``mlr.ask`` / ``mlr.warn`` hooks (questdlg, mrParamsDialog,
file choosers, mrWarnDlg). Milestone 3.1 has a small generic ParamsDialog covering the forms the
ported code uses (string, number, popup list, checkbox); the full mrParamsDialog port is 3.4."""

from __future__ import annotations

import sys

from PySide6 import QtWidgets

__all__ = ["install_hooks", "ParamsDialog"]


class ParamsDialog(QtWidgets.QDialog):
    """paramsInfo = [[name, default, options/description...], ...] -> dict or None (cancel)."""

    def __init__(self, title, params_info, defaults, parent=None):
        super().__init__(parent)
        self.setWindowTitle(str(title))
        form = QtWidgets.QFormLayout(self)
        self._getters = {}
        for entry in params_info:
            entry = list(entry)
            name, default = entry[0], entry[1] if len(entry) > 1 else ""
            opts = [str(x) for x in entry[2:] if isinstance(x, str)]
            desc = next((o for o in reversed(opts) if " " in o and "=" not in o.split(" ")[0]), "")
            kind = next((o.split("=", 1)[1] for o in opts if o.startswith("type=")), None)
            value = defaults.get(name, default) if isinstance(defaults, dict) else default
            if kind == "checkbox":
                w = QtWidgets.QCheckBox()
                w.setChecked(bool(value))
                get = (lambda w=w: 1 if w.isChecked() else 0)
            elif isinstance(default, (list, tuple)):
                w = QtWidgets.QComboBox()
                w.addItems([str(x) for x in default])
                if value in default:
                    w.setCurrentIndex(list(default).index(value))
                get = (lambda w=w: w.currentText())
            elif isinstance(default, (int, float)) and not isinstance(default, bool):
                w = QtWidgets.QLineEdit(str(value))
                def get(w=w, d=default):
                    try:
                        return float(w.text())
                    except ValueError:
                        return d
            else:
                w = QtWidgets.QLineEdit("" if value is None else str(value))
                get = (lambda w=w: w.text())
            if desc:
                w.setToolTip(desc)
            form.addRow(str(name), w)
            self._getters[name] = get
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                             | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def values(self):
        return {k: g() for k, g in self._getters.items()}


def install_hooks(window):
    """Route mlr.ask / mlr.warn through Qt dialogs parented to ``window``."""
    from ..core.mlr import mlr

    def ask(question, choices=None, default=None):
        # yes/no (askuser, questdlg)
        if isinstance(choices, (list, tuple)) and choices and all(isinstance(c, str) for c in choices):
            box = QtWidgets.QMessageBox(window)
            box.setText(str(question))
            buttons = {box.addButton(c, QtWidgets.QMessageBox.ButtonRole.AcceptRole): c for c in choices}
            for b, c in buttons.items():
                if c == default:
                    box.setDefaultButton(b)
            box.exec()
            return buttons.get(box.clickedButton(), default)
        # selectInList ({'dialog': 'selectInList', 'items': [...], 'preselected': [1-based]}) -> [1-based] or None
        if isinstance(choices, dict) and choices.get("dialog") == "selectInList":
            dlg = QtWidgets.QDialog(window)
            dlg.setWindowTitle(str(question))
            lay = QtWidgets.QVBoxLayout(dlg)
            lst = QtWidgets.QListWidget()
            lst.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
            lst.addItems([str(x) for x in choices.get("items", [])])
            for i in choices.get("preselected") or []:
                if 1 <= i <= lst.count():
                    lst.item(i - 1).setSelected(True)
            lay.addWidget(lst)
            bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                            | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
            bb.accepted.connect(dlg.accept)
            bb.rejected.connect(dlg.reject)
            lay.addWidget(bb)
            if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                return None
            return sorted(lst.row(it) + 1 for it in lst.selectedItems()) or None
        # file chooser ({'dialog': 'getfile', 'startPath', 'filterspec', 'multiSelect'})
        if isinstance(choices, dict) and choices.get("dialog") == "getfile":
            start = str(choices.get("startPath") or "")
            if choices.get("multiSelect"):
                paths, _ = QtWidgets.QFileDialog.getOpenFileNames(window, str(question), start)
                return paths or None
            path, _ = QtWidgets.QFileDialog.getOpenFileName(window, str(question), start)
            return path or None
        # mrParamsDialog (paramsInfo list)
        if isinstance(choices, (list, tuple)) and choices and isinstance(choices[0], (list, tuple)):
            dlg = ParamsDialog(question, choices, default if isinstance(default, dict) else {}, window)
            if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
                out = dict(default) if isinstance(default, dict) else {}
                out.update(dlg.values())
                return out
            return None
        return default

    def warn(msg):
        print(f"Warning: {msg}", file=sys.stderr)      # mrWarnDlg prints to the command window
        if hasattr(window, "show_message"):
            window.show_message(str(msg))

    mlr.ask = ask
    mlr.warn = warn
    mlr.disp = lambda msg: print(msg)
