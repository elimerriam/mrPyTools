"""The main window's user interface: core/ui.py's :class:`UserInterface` for Qt.

questdlg, selectInList, uigetfile/uiputfile, mrParamsDialog (gui/paramsdialog.py), corAnalGUI
(gui/coranaldialog.py) and mrWaitBar are Qt dialogs parented to the window; mlrGuiSet and
refreshMLRDisplay schedule the window's (debounced) resync and redraw; warnings go to the status
bar; errors open a dialog with the full traceback under Details, and their one-line text goes to
the status bar. ``MainWindow.open_view`` installs a :class:`QtUI` as ``mlr.ui`` and
``MainWindow.closeEvent`` puts back the interface that was there before.
"""

from __future__ import annotations

import logging

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..core.ui import ProgressHandle, UserInterface, _echo, log_file_path, report_error
from .paramsdialog import ParamsDialog

__all__ = ["QtUI", "QtProgress", "ParamsDialog"]

_log = logging.getLogger("mrpytools.gui")
_MAX_TEXT = 1000          # characters of the one-line text shown in an error dialog (all in Details)


class QtProgress(ProgressHandle):
    """mrWaitBar: a window-modal progress dialog (no Cancel button yet: restructuring step 4)."""

    def __init__(self, ui, text):
        super().__init__(ui, text)
        d = QtWidgets.QProgressDialog(self.text, None, 0, 100, ui.window)
        d.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        d.setMinimumDuration(0)
        d.setAutoClose(False)
        d.setAutoReset(False)
        self._dlg = d

    def _show(self):
        self._dlg.setLabelText(self.text)
        if self.fraction is not None:
            self._dlg.setValue(int(round(100 * self.fraction)))
        QtWidgets.QApplication.processEvents()

    def _close(self):
        self._dlg.close()


class QtUI(UserInterface):
    """The user interface of a :class:`~mrpytools.gui.mainwindow.MainWindow` (``window``)."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.gui_state = {}                 # the window's widget values (logic.update_gui_state)
        self._error_dialog_open = False

    # -- messages: UserInterface logs them (to stderr and the log file once configured) --------
    def _show_info(self, msg):
        _echo(str(msg))                     # disp: the command window (stderr; was stdout)

    def _show_warning(self, msg):
        _echo(f"Warning: {msg}")            # mrWarnDlg prints to the command window ...
        show = getattr(self.window, "show_message", None)
        if show is not None:                # ... and the status bar shows it for 8 s
            show(str(msg))

    def _show_error(self, title, text, details):
        """The status-bar line (as before), and a dialog whose Details hold the traceback. One
        dialog at a time: an error while one is open (e.g. a redraw failing behind it) goes to the
        status bar and the log only."""
        _echo(f"Error: {text}\n{details}".rstrip())
        try:
            show = getattr(self.window, "show_message", None)
            if show is not None:
                show(text)
            if self._error_dialog_open:
                return
            self._error_dialog_open = True
            try:
                self._exec_error_dialog(self._error_box(title, text, details))
            finally:
                self._error_dialog_open = False
        except Exception:  # noqa: BLE001  (e.g. the window is being destroyed; the log has it)
            _log.debug("could not show the error report", exc_info=True)

    def _error_box(self, title, text, details):
        box = QtWidgets.QMessageBox(self.window)
        box.setIcon(QtWidgets.QMessageBox.Icon.Critical)
        box.setWindowTitle(str(title or "mrLoadRet"))
        box.setText(text if len(text) <= _MAX_TEXT else text[:_MAX_TEXT] + " ...")
        box.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        path = log_file_path()
        box.setInformativeText("Show Details... has the full traceback"
                               + (f"; it is also in {path}." if path else "."))
        if details:
            box.setDetailedText(details)
        box.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Ok)
        return box

    def _exec_error_dialog(self, box):
        """Show the error dialog modally (tests replace this so that it does not block)."""
        try:
            return box.exec()
        finally:
            box.deleteLater()

    # -- questions -----------------------------------------------------------------------------
    def ask_question(self, question, choices, default=None):
        """questdlg: a message box with one button per choice (``default`` preselected)."""
        box = QtWidgets.QMessageBox(self.window)
        box.setText(str(question))
        buttons = {box.addButton(str(c), QtWidgets.QMessageBox.ButtonRole.AcceptRole): c
                   for c in choices}
        for b, c in buttons.items():
            if c == default:
                box.setDefaultButton(b)
        box.exec()
        return buttons.get(box.clickedButton(), default)

    def select_from_list(self, title, items, preselected=None, *, default=None):
        """selectInList: a multi-selection list; the 1-based numbers chosen, or None."""
        dlg = QtWidgets.QDialog(self.window)
        dlg.setWindowTitle(str(title))
        lay = QtWidgets.QVBoxLayout(dlg)
        lst = QtWidgets.QListWidget()
        lst.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        lst.addItems([str(x) for x in items])
        for i in preselected or []:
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

    def get_file(self, title, start_path=None, filterspec=None, *, multi_select=False,
                 default=None):
        """uigetfile (MATLAB's filterspec is not translated into a Qt filter)."""
        start = str(start_path or "")
        if multi_select:
            paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self.window, str(title), start)
            return paths or None
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self.window, str(title), start)
        return path or None

    def put_file(self, title, start_path=None, filterspec=None, *, default=None):
        """uiputfile."""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self.window, str(title), str(start_path or ""),
                                                        str(filterspec or ""))
        return path or None

    def params_dialog(self, title, params_info, defaults=None, *, callback=None, callback_arg=None,
                      ok_callback=None, cancel_callback=None, modal=None):
        """mrParamsDialog: modal (the values, or None) unless a callback is given; then modeless,
        returning the dialog, with the edits applied through the callbacks."""
        if modal is None:
            modal = callback is None
        dlg = ParamsDialog(title, params_info, defaults or {}, self.window, callback=callback,
                           callback_arg=callback_arg, ok_callback=ok_callback,
                           cancel_callback=cancel_callback, modal=modal)
        if modal:
            return dlg.values() if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted else None
        dlg.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dlg.show()
        return dlg

    def ask_params(self, title, params_info, default=None):
        """The old ``mlr.ask(title, paramsInfo, default)``: ``default`` updated with the values."""
        seed = default if isinstance(default, dict) else {}
        dlg = ParamsDialog(title, params_info, seed, self.window)
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return None
        out = dict(seed)
        out.update(dlg.values())
        return out

    def coranal_dialog(self, group_name, params):
        """corAnalGUI: the per-scan table; returns the reconciled params or None."""
        from ..core.view import view_get
        from .coranaldialog import CorAnalDialog
        v = getattr(self.window, "v", None)
        n = int(np.size(params.recompute))
        try:
            g = view_get(v, "groupNum", group_name)
            descs = [str(view_get(v, "description", i, g)) for i in range(1, n + 1)]
        except Exception as e:  # noqa: BLE001  (the table works without the descriptions)
            report_error(e, "(corAnalGUI scan descriptions)", quiet=True)
            descs = []
        dlg = CorAnalDialog(group_name, params, descs, self.window)
        return dlg.params() if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted else None

    # -- progress and the window ---------------------------------------------------------------
    def progress(self, text):
        return QtProgress(self, text)

    def gui_set(self, view, param=None, value=None, *args):
        """mlrGuiSet: the window re-reads the whole view (debounced)."""
        self.window.schedule_sync()

    def refresh_display(self, view_num=None):
        self.window.schedule_refresh()

    def update_interrogator(self, view_num, name):
        self.window._update_interrogator(view_num, name)
