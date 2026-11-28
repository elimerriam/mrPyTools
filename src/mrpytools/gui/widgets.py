"""Reusable Qt widgets for the main window (thin: behaviour lives in gui/logic.py)."""

from __future__ import annotations

import contextlib

from PySide6 import QtCore, QtWidgets

__all__ = ["blocked", "WheelFocusSlider", "SliderEdit", "MultiSelectList", "row"]


@contextlib.contextmanager
def blocked(*widgets):
    """Update widgets without emitting their signals (no feedback loops)."""
    old = [w.blockSignals(True) for w in widgets]
    try:
        yield
    finally:
        for w, o in zip(widgets, old):
            w.blockSignals(o)


class WheelFocusSlider(QtWidgets.QSlider):
    """A slider that ignores the scroll wheel unless it has focus (scrolling the left column
    must not change scan/slice/clip values, nor scrolling over a plugin's panel its sliders);
    it takes the focus by a click or Tab (StrongFocus)."""

    def __init__(self, *a):
        super().__init__(*a)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):  # noqa: N802
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class SliderEdit(QtWidgets.QWidget):
    """A slider and an edit box, as mrLoadRet's slider/text pairs.

    ``committed(value, from_text)`` is emitted when the user releases the slider, clicks/keys it,
    or finishes typing a number (MATLAB callbacks fire on release, not while dragging). An empty
    or invalid entry restores the previous text. ``integer=True`` for scan/slice sliders.
    """

    committed = QtCore.Signal(float, bool)
    moved = QtCore.Signal(float)              # live value while the thumb is dragged
    STEPS = 10000

    def __init__(self, lo=0.0, hi=1.0, integer=False, edit_width=64, wrap=False, parent=None):
        super().__init__(parent)
        self._lo, self._hi, self._integer, self._wrap = float(lo), float(hi), integer, wrap
        self._value = float(lo)
        self.slider = WheelFocusSlider(QtCore.Qt.Orientation.Horizontal)
        self.edit = QtWidgets.QLineEdit()
        self.edit.setFixedWidth(edit_width)
        self.edit.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.edit, 0)
        self._configure()
        self.slider.valueChanged.connect(self._slider_changed)
        self.slider.sliderMoved.connect(self._slider_moved)
        self.slider.sliderReleased.connect(self._slider_released)
        self.edit.editingFinished.connect(self._edit_finished)
        self.formatter = None   # callable value -> str (default: MATLAB num2str-like)

    # -- configuration ---------------------------------------------------------------------
    def _configure(self):
        with blocked(self.slider):
            if self._integer:
                self.slider.setRange(int(round(self._lo)), int(round(max(self._hi, self._lo))))
                self.slider.setSingleStep(1)
                self.slider.setPageStep(max(1, int(round((self._hi - self._lo) / 10))))
            else:
                self.slider.setRange(0, self.STEPS)
                self.slider.setSingleStep(max(1, self.STEPS // 100))
                self.slider.setPageStep(max(1, self.STEPS // 10))

    def set_range(self, lo, hi, small_step=None, big_step=None):
        """Slider range; ``small_step``/``big_step`` as fractions of the range (MATLAB SliderStep)."""
        self._lo, self._hi = float(lo), float(hi)
        self._configure()
        if not self._integer and small_step is not None:
            with blocked(self.slider):
                self.slider.setSingleStep(max(1, int(round(small_step * self.STEPS))))
                if big_step is not None:
                    self.slider.setPageStep(max(1, int(round(big_step * self.STEPS))))
        self.set_value(self._value)

    def range(self):
        return self._lo, self._hi

    def _to_pos(self, value):
        if self._integer:
            return int(round(value))
        span = self._hi - self._lo
        return 0 if span <= 0 else int(round((value - self._lo) / span * self.STEPS))

    def _from_pos(self, pos):
        if self._integer:
            return float(pos)
        return self._lo + (self._hi - self._lo) * pos / self.STEPS

    def _fmt(self, value):
        if self.formatter is not None:
            return self.formatter(value)
        from .logic import num2str
        return num2str(value)

    def set_value(self, value, text=None):
        """Show ``value`` (clipped to the slider for the thumb) without emitting signals."""
        self._value = float(value)
        with blocked(self.slider, self.edit):
            self.slider.setValue(self._to_pos(min(max(self._value, self._lo), self._hi)))
            self.edit.setText(text if text is not None else self._fmt(self._value))

    def value(self):
        return self._value

    def setEnabled(self, on):  # noqa: N802 (Qt naming)
        self.slider.setEnabled(on)
        self.edit.setEnabled(on)

    # -- user interaction ------------------------------------------------------------------
    def _slider_moved(self, pos):
        value = self._from_pos(pos)
        with blocked(self.edit):
            self.edit.setText(self._fmt(value))
        self.moved.emit(value)

    def _slider_changed(self, pos):
        if not self.slider.isSliderDown():          # keys / clicks on the track
            self._commit(self._from_pos(pos), False)

    def _slider_released(self):
        self._commit(self._from_pos(self.slider.value()), False)

    def _edit_finished(self):
        txt = self.edit.text().strip()
        if txt == self._fmt(self._value):              # Return in an unchanged box
            return
        try:
            val = float(txt)
        except ValueError:
            self.set_value(self._value)               # empty/invalid: restore
            return
        if self._integer:
            val = float(round(val))
        if self._wrap and self._hi > self._lo:        # clipToSlider with loop (rotate)
            span = self._hi - self._lo
            val = self._lo + ((val - self._lo) % span)
        if val == self._value:
            return
        self._commit(val, True)

    def _commit(self, val, from_text):
        if not from_text and float(val) == self._value:   # e.g. track click + release
            return
        self._value = float(val)
        self.committed.emit(float(val), from_text)


class MultiSelectList(QtWidgets.QListWidget):
    """GLM_v2's multi-select listbox; reports 1-based selected indices."""

    selection = QtCore.Signal(list)

    def __init__(self, multi=True, fit_rows=0, parent=None):
        super().__init__(parent)
        self._fit_rows = fit_rows       # >0: grow to show up to this many rows without scrolling
        mode = (QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection if multi
                else QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.setSelectionMode(mode)
        # show the selection in the active highlight colour even without keyboard focus
        # (macOS greys it out otherwise; mrLoadRet always shows what is selected)
        pal = self.palette()
        for role in (pal.ColorRole.Highlight, pal.ColorRole.HighlightedText):
            pal.setColor(pal.ColorGroup.Inactive, role, pal.color(pal.ColorGroup.Active, role))
        self.setPalette(pal)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding)
        self.itemSelectionChanged.connect(self._changed)

    def sizeHint(self):  # noqa: N802
        # small preferred height: the lists share the column's spare height (stretch factors)
        return QtCore.QSize(super().sizeHint().width(), self.minimumHeight())

    def set_items(self, names, selected1=()):
        """Show ``names`` with ``selected1`` selected; keeps the items (and the selection anchor
        for Shift-click) when the names are unchanged."""
        names = [str(n) for n in names]
        with blocked(self):
            if [self.item(i).text() for i in range(self.count())] != names:
                self.clear()
                self.addItems(names)
            if self._fit_rows and self.count():
                rows = min(self.count(), self._fit_rows)
                h = self.sizeHintForRow(0) * rows + 2 * self.frameWidth() + 2
                self.setMinimumHeight(max(h, 40))
            want = {k - 1 for k in selected1 if 1 <= k <= self.count()}
            for i in range(self.count()):
                if self.item(i).isSelected() != (i in want):
                    self.item(i).setSelected(i in want)

    def selected1(self):
        return sorted(self.row(it) + 1 for it in self.selectedItems())

    def _changed(self):
        # an empty selection is ignored by the callbacks; the resync then restores the list
        self.selection.emit(self.selected1())


def row(*widgets, stretch_last=False):
    """A horizontal row of widgets in a plain QWidget."""
    w = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(6)
    for i, x in enumerate(widgets):
        if x is None:
            lay.addStretch(1)
        else:
            lay.addWidget(x, 1 if (stretch_last and i == len(widgets) - 1) else 0)
    return w
