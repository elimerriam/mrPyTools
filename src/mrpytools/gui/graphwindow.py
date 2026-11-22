"""The graph window interrogators plot into (``selectGraphWin`` / ``newGraphWin``): a pyqtgraph
layout that draws a :class:`mrpytools.plot.interrogators.FigureSpec`.

Only drawing lives here; every number comes from the interrogator (and is tested without Qt).
"""

from __future__ import annotations

import html

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..plot.interrogators import FigureSpec, Panel, Trace

__all__ = ["GraphWindow", "draw_figure"]


def _rgb(c):
    return tuple(int(round(255 * float(x))) for x in c[:3])


# MATLAB marker characters (getsymbol's 'xov^sd<>ph') -> pyqtgraph symbols
_SYMBOLS = {"x": "x", "o": "o", "v": "t", "^": "t1", "s": "s", "d": "d",
            "<": "t3", ">": "t2", "p": "p", "h": "h", ".": "o"}


def _draw_trace(plot: pg.PlotItem, t: Trace):
    x, y = np.asarray(t.x, float), np.asarray(t.y, float)
    col = _rgb(t.color)
    name = t.label or None
    if t.err is not None:
        e = np.asarray(t.err, float)
        plot.addItem(pg.ErrorBarItem(x=x, y=y, top=e, bottom=e, beam=0, pen=pg.mkPen(col, width=t.width)))
    sym = _SYMBOLS.get(t.symbol or "", "o")
    if t.style == "bars":                              # MATLAB bar()
        plot.addItem(pg.BarGraphItem(x=x, height=y, width=t.width, brush=col,
                                     pen=pg.mkPen((0, 0, 0), width=1)))
    elif t.style == "line":
        plot.plot(x, y, pen=pg.mkPen(col, width=t.width), name=name)
    elif t.style == "linepoints":                      # MATLAB 'k.-'
        plot.plot(x, y, pen=pg.mkPen(col, width=t.width), symbol=sym,
                  symbolSize=8 if t.symbol else 4, symbolBrush=col, symbolPen=col, name=name)
    elif t.style == "points":
        plot.plot(x, y, pen=None, symbol=sym, symbolSize=8 if t.symbol else 4,
                  symbolBrush=col, symbolPen=col, name=name)
    elif t.style == "circles":                         # MATLAB 'ro' / 'go': open circles
        plot.plot(x, y, pen=None, symbol="o", symbolSize=9, symbolBrush=None,
                  symbolPen=pg.mkPen(col, width=1.5), name=name)
    else:
        raise ValueError(f"unknown trace style {t.style!r}")


def _draw_panel(layout: pg.GraphicsLayoutWidget, p: Panel, font_pt):
    plot = layout.addPlot(row=p.row, col=p.col, rowspan=p.rowspan, colspan=p.colspan)
    if p.legend:
        plot.addLegend(offset=(-10, 10), labelTextColor="k")
    for t in p.traces:
        _draw_trace(plot, t)
    for line in p.vlines:
        x, col = line[0], line[1]
        plot.addItem(pg.InfiniteLine(pos=x, angle=90, pen=pg.mkPen(_rgb(col), width=1)))
    if p.title:
        txt = "<br>".join(html.escape(line) for line in p.title.split("\n"))
        plot.setTitle(txt, size=f"{font_pt}pt" if font_pt else "11pt", color="k")
    plot.setLabel("bottom", p.xlabel)
    plot.setLabel("left", p.ylabel)
    if p.xgrid:
        plot.showGrid(x=True, y=False, alpha=0.5)
    if p.xticks is not None:
        plot.getAxis("bottom").setTicks([[(v, str(v)) for v in p.xticks]])
    if p.xlim is not None:
        lo, hi = p.xlim
    else:                                              # axis tight
        xs = [np.asarray(t.x, float) for t in p.traces if np.size(t.x)]
        lo, hi = (min(a.min() for a in xs), max(a.max() for a in xs)) if xs else (0.0, 1.0)
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
    plot.setXRange(lo, hi, padding=0)
    if p.xlim is None:
        ys = [np.asarray(t.y, float) for t in p.traces if np.size(t.y)]
        if ys:
            ylo, yhi = min(np.nanmin(a) for a in ys), max(np.nanmax(a) for a in ys)
            if ylo == yhi:
                ylo, yhi = ylo - 0.5, yhi + 0.5
            plot.setYRange(ylo, yhi, padding=0.02)
    return plot


def draw_figure(layout: pg.GraphicsLayoutWidget, spec: FigureSpec):
    layout.clear()
    return [_draw_panel(layout, p, spec.font_size) for p in spec.panels]


class GraphWindow(QtWidgets.QMainWindow):
    """A top-level plot window (MLR.graphFigure)."""

    closed = QtCore.Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(foreground="k", background="w", antialias=True)
        self.layout_widget = pg.GraphicsLayoutWidget()
        self.layout_widget.setBackground("w")
        self.setCentralWidget(self.layout_widget)
        self.resize(900, 650)
        self.setWindowTitle("Graph")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)

    def show_figure(self, spec: FigureSpec):
        self.setWindowTitle(spec.name)
        draw_figure(self.layout_widget, spec)
        self.show()
        self.raise_()

    def clear(self):
        self.layout_widget.clear()

    def closeEvent(self, event):  # noqa: N802
        self.closed.emit(self)
        event.accept()
