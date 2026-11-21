"""Qt implementations of the ``mlr.ask`` / ``mlr.warn`` hooks (questdlg, mrParamsDialog,
file choosers, mrWarnDlg). Milestone 3.1 has a small generic ParamsDialog covering the forms the
ported code uses (string, number, popup list, checkbox); the full mrParamsDialog port is 3.4."""

from __future__ import annotations

import sys

from PySide6 import QtWidgets

from .paramsdialog import ParamsDialog

__all__ = ["install_hooks", "ParamsDialog"]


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
        # uiputfile ({'dialog': 'putfile', 'startPath', 'filterspec'}) -> path or None
        if isinstance(choices, dict) and choices.get("dialog") == "putfile":
            path, _ = QtWidgets.QFileDialog.getSaveFileName(window, str(question), str(choices.get("startPath") or ""),
                                                            str(choices.get("filterspec") or ""))
            return path or None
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

    def params_dialog(title, params_info, defaults=None, *, callback=None, callback_arg=None, ok_callback=None,
                      cancel_callback=None, modal=None):
        """mrParamsDialog: modal (returns the values or None) unless a callback is given (then modeless:
        returns the dialog; edits are applied through the callbacks)."""
        if modal is None:
            modal = callback is None
        dlg = ParamsDialog(title, params_info, defaults or {}, window, callback=callback,
                           callback_arg=callback_arg, ok_callback=ok_callback, cancel_callback=cancel_callback,
                           modal=modal)
        if modal:
            return dlg.values() if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted else None
        dlg.setAttribute(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dlg.show()
        return dlg

    def coranal_dialog(group_name, params):
        """corAnalGUI: the per-scan table; returns the reconciled params or None."""
        from ..core.view import view_get
        from .coranaldialog import CorAnalDialog
        v = getattr(window, "v", None)
        n = int(__import__("numpy").size(params.recompute))
        try:
            g = view_get(v, "groupNum", group_name)
            descs = [str(view_get(v, "description", i, g)) for i in range(1, n + 1)]
        except Exception:  # noqa: BLE001
            descs = []
        dlg = CorAnalDialog(group_name, params, descs, window)
        return dlg.params() if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted else None

    _bar = {"dlg": None}

    def progress(text, fraction=None):
        """mrWaitBar: a progress dialog that is closed when the fraction reaches 1."""
        from PySide6 import QtCore
        d = _bar["dlg"]
        if d is None:
            d = QtWidgets.QProgressDialog(str(text), None, 0, 100, window)
            d.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
            d.setMinimumDuration(0)
            d.setAutoClose(False)
            d.setAutoReset(False)
            _bar["dlg"] = d
        d.setLabelText(str(text))
        if fraction is not None:
            d.setValue(int(round(100 * float(fraction))))
        QtWidgets.QApplication.processEvents()
        if fraction is not None and fraction >= 1:
            d.close()
            _bar["dlg"] = None

    mlr.coranal_dialog = coranal_dialog
    mlr.progress = progress
    mlr.ask = ask
    mlr.params_dialog = params_dialog
    mlr.warn = warn
    mlr.disp = lambda msg: print(msg)
