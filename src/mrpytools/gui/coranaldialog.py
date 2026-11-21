"""The corAnal parameter dialog (``corAnalGUI``): one table row per scan.

Columns: (Re-)compute, # cycles, detrend, spatial normalization, trigonometric function (the
fields of ``corAnalReconcileParams``). "Copy" copies the selected row's settings to all scans.
"""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..analysis.coranal import PARAM_CHOICES
from ..analysis.reconcile import coranal_reconcile_params
from ..io.matfile import MatStruct

__all__ = ["CorAnalDialog"]

HEADERS = ["Scan", "(Re-)compute", "# cycles", "detrend", "spatialnorm", "trigonometricFunction"]


def _cell(x, i):
    if isinstance(x, (list, tuple)):
        return x[i]
    if isinstance(x, np.ndarray):
        return x.ravel(order="F")[i]
    return x


class CorAnalDialog(QtWidgets.QDialog):
    def __init__(self, group_name, params, descriptions, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"corAnal: {group_name}")
        self._group = group_name
        self._src = params
        n = int(np.size(params.recompute))
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel("Tick (Re-)compute and give the number of stimulus cycles per scan for the "
                                       "scans to analyse. Scans that are not recomputed keep their current results."))
        self.table = QtWidgets.QTableWidget(n, len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.verticalHeader().setVisible(False)
        self._widgets = []
        for i in range(n):
            label = QtWidgets.QTableWidgetItem(f"{i + 1}: {descriptions[i] if i < len(descriptions) else ''}")
            label.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable)
            self.table.setItem(i, 0, label)
            rc = QtWidgets.QCheckBox()
            rc.setChecked(bool(np.ravel(params.recompute)[i]))
            nc = QtWidgets.QSpinBox()
            nc.setRange(0, 10000)
            nc.setValue(int(round(float(np.ravel(params.ncycles)[i]))))
            combos = []
            for key in ("detrend", "spatialnorm", "trigonometricFunction"):
                cb = QtWidgets.QComboBox()
                cb.addItems(PARAM_CHOICES[key])
                cur = str(_cell(params[key], i))
                if cur in PARAM_CHOICES[key]:
                    cb.setCurrentText(cur)
                combos.append(cb)
            for col, w in enumerate([rc, nc] + combos, start=1):
                self.table.setCellWidget(i, col, w)
            self._widgets.append((rc, nc, combos))
        self.table.resizeColumnsToContents()
        lay.addWidget(self.table)
        row = QtWidgets.QHBoxLayout()
        copy = QtWidgets.QPushButton("Copy selected row to all scans")
        copy.clicked.connect(self._copy)
        row.addWidget(copy)
        row.addStretch(1)
        lay.addLayout(row)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(760, min(120 + 34 * max(n, 3), 600))

    def _copy(self):
        rows = {i.row() for i in self.table.selectedItems()} or {0}
        src = self._widgets[min(rows)]
        for rc, nc, combos in self._widgets:
            rc.setChecked(src[0].isChecked())
            nc.setValue(src[1].value())
            for cb, s in zip(combos, src[2]):
                cb.setCurrentIndex(s.currentIndex())

    def params(self) -> MatStruct:
        """The table as corAnal params (reconciled with the group's scans, as corAnalGUI's OK does)."""
        p = MatStruct()
        p.groupName = self._group
        p.recompute = np.array([[1.0 if w[0].isChecked() else 0.0 for w in self._widgets]])
        p.ncycles = np.array([[float(w[1].value()) for w in self._widgets]])
        for k, key in enumerate(("detrend", "spatialnorm", "trigonometricFunction")):
            c = np.empty((1, len(self._widgets)), dtype=object)
            for i, w in enumerate(self._widgets):
                c[0, i] = w[2][k].currentText()
            p[key] = c
        p.tseriesfile = self._src.tseriesfile
        return coranal_reconcile_params(self._group, p)[0]
