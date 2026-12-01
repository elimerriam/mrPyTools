"""The Qt views of the dedicated dialogs of Analysis > Average Time Series (and anything later that is
a figure of uicontrols in MATLAB): thin widgets over a Qt-free model (analysis/averagegui.py),
which holds every number and every callback. A view builds the controls, shows what the model says,
and passes the user's edits on; it never decides anything.

:class:`AverageTSeriesDialog` is averageTSeriesGUI.fig (38.6 x 26.3 characters in GUIDE): 'ave
group' popup, 'interpolation method' popup, 'base scan' popup, 'Scan' [number] with '<' '>' and
'Copy', the scan's description, 'include in average', 'shift' [number], 'reverse', OK and Cancel,
in that order top to bottom. It is modal (uiwait). As in MATLAB's figure there is no key handler:
Return in a number box only commits it and Esc does nothing; the window's close button is Cancel.
A number typed and not yet committed is committed by OK and by the buttons that read it (MATLAB's
edit box commits when another uicontrol is clicked; macOS buttons do not take the focus, so the
loss of focus is not enough)."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

__all__ = ["AverageTSeriesDialog"]


class _NumberEdit(QtWidgets.QLineEdit):
    """A box where Return commits the text (editingFinished) and goes no further: the dialog's
    buttons are not default buttons, as the figure has no key handler."""

    def keyPressEvent(self, event):  # noqa: N802
        super().keyPressEvent(event)
        if event.key() in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
            event.accept()


class AverageTSeriesDialog(QtWidgets.QDialog):
    """averageTSeriesGUI over an :class:`~mrpytools.analysis.averagegui.AverageGuiModel`.
    ``ask_name()`` (default: Qt's input dialog 'New group') answers the name of a new group or None.
    ``exec()`` is Accepted for OK; for Cancel and the close button it makes the model's params None
    (``model.cancel()``)."""

    def __init__(self, model, parent=None, *, ask_name=None):
        super().__init__(parent)
        self.model = model
        self._ask_name = ask_name or self._input_dialog
        self.setWindowTitle("averageTSeries")
        self.setModal(True)
        grid = QtWidgets.QGridLayout(self)
        grid.setColumnStretch(1, 1)
        r = 0
        # ave group
        self.ave_group_popup = QtWidgets.QComboBox()
        grid.addWidget(QtWidgets.QLabel("ave group"), r, 0)
        grid.addWidget(self.ave_group_popup, r, 1, 1, 2)
        r += 1
        # interpolation method (the label above its popup, as in the figure)
        self.interp_popup = QtWidgets.QComboBox()
        grid.addWidget(QtWidgets.QLabel("interpolation method"), r, 0, 1, 3)
        r += 1
        grid.addWidget(self.interp_popup, r, 0, 1, 3)
        r += 1
        # base scan
        self.base_scan_popup = QtWidgets.QComboBox()
        grid.addWidget(QtWidgets.QLabel("base scan"), r, 0)
        grid.addWidget(self.base_scan_popup, r, 1, 1, 2)
        r += 1
        # Scan [n]  Copy ; < >
        self.scan_edit = _NumberEdit()
        self.scan_edit.setFixedWidth(60)
        self.copy_button = QtWidgets.QPushButton("Copy")
        grid.addWidget(QtWidgets.QLabel("Scan"), r, 0)
        grid.addWidget(self.scan_edit, r, 1)
        grid.addWidget(self.copy_button, r, 2)
        r += 1
        self.back_button = QtWidgets.QPushButton("<")
        self.forward_button = QtWidgets.QPushButton(">")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.back_button)
        row.addWidget(self.forward_button)
        grid.addLayout(row, r, 1, 1, 2)
        r += 1
        # the scan's description, include, shift, reverse
        self.description_label = QtWidgets.QLabel()
        self.description_label.setWordWrap(True)
        self.description_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.NoTextInteraction)
        grid.addWidget(self.description_label, r, 0, 1, 3)
        r += 1
        self.include_box = QtWidgets.QCheckBox("include in average")
        grid.addWidget(self.include_box, r, 0, 1, 3)
        r += 1
        self.shift_edit = _NumberEdit()
        self.shift_edit.setFixedWidth(60)
        grid.addWidget(QtWidgets.QLabel("shift"), r, 0)
        grid.addWidget(self.shift_edit, r, 1)
        r += 1
        self.reverse_box = QtWidgets.QCheckBox("reverse")
        grid.addWidget(self.reverse_box, r, 0, 1, 3)
        r += 1
        # OK / Cancel (no default button: Return does nothing, as in the figure)
        self.ok_button = QtWidgets.QPushButton("OK")
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        for b in (self.ok_button, self.cancel_button):
            b.setAutoDefault(False)
            b.setDefault(False)
        for b in (self.copy_button, self.back_button, self.forward_button):
            b.setAutoDefault(False)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.ok_button)
        row.addWidget(self.cancel_button)
        row.addStretch(1)
        grid.addLayout(row, r, 0, 1, 3)
        self._fill_popups()
        self._show_scan()
        # averageTSeriesGUI.fig is not resizable: the dialog keeps the size its layout asks for
        grid.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetFixedSize)
        # callbacks
        self.ave_group_popup.activated.connect(self._ave_group_chosen)
        self.interp_popup.activated.connect(lambda i: self.model.select_interp_method(self.interp_popup.itemText(i)))
        self.base_scan_popup.activated.connect(lambda i: self.model.select_base_scan(i + 1))
        self.scan_edit.editingFinished.connect(self._scan_edited)
        self.forward_button.clicked.connect(self._forward)
        self.back_button.clicked.connect(self._backward)
        self.copy_button.clicked.connect(self._copy)
        self.include_box.toggled.connect(lambda on: self.model.include_toggled(on))
        self.shift_edit.editingFinished.connect(self._shift_edited)
        self.reverse_box.toggled.connect(lambda on: self.model.reverse_toggled(on))
        self.ok_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)

    # -- what the model says ----------------------------------------------------------------------
    def _fill_popups(self):
        m = self.model
        self._fill(self.ave_group_popup, m.ave_groups, m.ave_group_index)
        self._fill(self.interp_popup, m.interp_methods, m.interp_methods.index(m.interp_method))
        self._fill(self.base_scan_popup, m.base_scans, m.base_scan - 1)

    @staticmethod
    def _fill(combo, items, index):
        combo.blockSignals(True)
        combo.clear()
        combo.addItems([str(x) for x in items])
        combo.setCurrentIndex(index)
        combo.blockSignals(False)

    def _show_scan(self):
        """setScan: the controls show the model's current scan."""
        m = self.model
        for w in (self.scan_edit, self.shift_edit, self.include_box, self.reverse_box):
            w.blockSignals(True)
        self.scan_edit.setText(m.scan_text)
        self.description_label.setText(str(m.description_text))
        self.include_box.setChecked(m.include_checked)
        self.shift_edit.setText(m.shift_text)
        self.reverse_box.setChecked(m.reverse_checked)
        for w in (self.scan_edit, self.shift_edit, self.include_box, self.reverse_box):
            w.blockSignals(False)

    # -- callbacks --------------------------------------------------------------------------------
    def _commit(self):
        """Edits typed and not committed yet: a box that shows other text than the model holds
        (the shift of the scan shown first, then the scan)."""
        if self.shift_edit.text() != self.model.shift_text:
            self._shift_edited()
        if self.scan_edit.text() != self.model.scan_text:
            self._scan_edited()

    def _scan_edited(self):
        self.model.scan_text_edited(self.scan_edit.text())
        self._show_scan()

    def _shift_edited(self):
        self.shift_edit.setText(self.model.shift_text_edited(self.shift_edit.text()))

    def _forward(self):
        self._commit()
        self.model.forward()
        self._show_scan()

    def _backward(self):
        self._commit()
        self.model.backward()
        self._show_scan()

    def _copy(self):
        self._commit()
        self.model.copy()
        self._show_scan()

    def _ave_group_chosen(self, index):
        self.model.select_ave_group(index, self._ask_name)
        self._fill(self.ave_group_popup, self.model.ave_groups, self.model.ave_group_index)

    def _input_dialog(self):
        """inputdlg('Enter name for new group: ', 'New group', 1, {''}): the text, None for Cancel."""
        text, ok = QtWidgets.QInputDialog.getText(self, "New group", "Enter name for new group: ")
        return text if ok else None

    # -- ending -----------------------------------------------------------------------------------
    def accept(self):
        self._commit()
        super().accept()

    def reject(self):
        self.model.cancel()
        super().reject()

    def keyPressEvent(self, event):  # noqa: N802
        """No key handler, as the figure: Return and Esc do nothing at the dialog (a number box still
        commits on Return)."""
        if event.key() in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter, QtCore.Qt.Key.Key_Escape) \
                or event.matches(QtGui.QKeySequence.StandardKey.Cancel):
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event):  # noqa: N802
        self.reject()                            # (the close button is Cancel)
        event.accept()
