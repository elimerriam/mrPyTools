"""The graph windows plots draw into (``selectGraphWin`` / ``newGraphWin`` / ``mlrSmartfig``): a
pyqtgraph layout that draws a :class:`mrpytools.plot.figure.FigureSpec`.

Only drawing and event plumbing live here; every number -- the colours of an image and of a
colorbar included (plot/figure.py ``image_rgb``, ``colorbar_scale``) -- comes from Qt-free code
that is tested without Qt. A window shows the figure of one
:class:`~mrpytools.core.ui.FigureHandle` (``handle``); a click in a panel is mapped to that
panel's data coordinates (MATLAB's CurrentPoint) and handed to ``handle.click``, a key to
``handle.key``, a mouse move to ``handle.move``, which run the spec's handlers and redraw with
the spec they return -- only the panels that changed, when the new spec keeps the grid and reuses
the other Panel objects (plot/figure.py ``same_layout``). Closing the window tells the handle.
"""

from __future__ import annotations

import html
import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.ui import report_error
from ..plot.figure import (FigureSpec, Panel, Text, Trace, colorbar_scale, image_extent,
                           image_rgb, panel_ydir, same_layout)

__all__ = ["GraphWindow", "draw_figure", "key_name", "modifier_names"]

MOVE_INTERVAL = 1 / 30          # seconds between two on_move calls
COLORBAR_SIZE = 50              # pixels: a horizontal colorbar's height, a vertical one's width


def _rgb(c):
    return tuple(int(round(255 * float(x))) for x in c[:3])


# MATLAB marker characters (getsymbol's 'xov^sd<>ph') -> pyqtgraph symbols
_SYMBOLS = {"x": "x", "o": "o", "v": "t", "^": "t1", "s": "s", "d": "d",
            "<": "t3", ">": "t2", "p": "p", "h": "h", ".": "o"}
# MATLAB line styles -> Qt pen styles
_LINESTYLES = {"-": QtCore.Qt.PenStyle.SolidLine, ":": QtCore.Qt.PenStyle.DotLine,
               "--": QtCore.Qt.PenStyle.DashLine, "-.": QtCore.Qt.PenStyle.DashDotLine}
_HALIGN = {"left": 0.0, "center": 0.5, "right": 1.0}
_VALIGN = {"top": 0.0, "middle": 0.5, "bottom": 1.0}


def _draw_trace(plot: pg.PlotItem, t: Trace):
    x, y = np.asarray(t.x, float), np.asarray(t.y, float)
    col = _rgb(t.color)
    name = t.label or None
    # NaN breaks a line, as in MATLAB (several boxes in one trace, separated by NaNs)
    gaps = {} if (np.all(np.isfinite(x)) and np.all(np.isfinite(y))) else {"connect": "finite"}
    if t.err is not None:
        e = np.asarray(t.err, float)
        plot.addItem(pg.ErrorBarItem(x=x, y=y, top=e, bottom=e, beam=0, pen=pg.mkPen(col, width=t.width)))
    sym = _SYMBOLS.get(t.symbol or "", "o")
    if t.style == "bars":                              # MATLAB bar()
        plot.addItem(pg.BarGraphItem(x=x, height=y, width=t.width, brush=col,
                                     pen=pg.mkPen((0, 0, 0), width=1)))
    elif t.style == "line":
        plot.plot(x, y, pen=pg.mkPen(col, width=t.width), name=name, **gaps)
    elif t.style == "linepoints":                      # MATLAB 'k.-'
        plot.plot(x, y, pen=pg.mkPen(col, width=t.width), symbol=sym,
                  symbolSize=8 if t.symbol else 4, symbolBrush=col, symbolPen=col, name=name,
                  **gaps)
    elif t.style == "points":
        plot.plot(x, y, pen=None, symbol=sym, symbolSize=8 if t.symbol else 4,
                  symbolBrush=col, symbolPen=col, name=name)
    elif t.style == "circles":                         # MATLAB 'ro' / 'go': open circles
        plot.plot(x, y, pen=None, symbol="o", symbolSize=9, symbolBrush=None,
                  symbolPen=pg.mkPen(col, width=1.5), name=name)
    else:
        raise ValueError(f"unknown trace style {t.style!r}")


def _ref_line(plot, pos, col, style, angle):
    pen = pg.mkPen(_rgb(col), width=1, style=_LINESTYLES.get(style, QtCore.Qt.PenStyle.SolidLine))
    plot.addItem(pg.InfiniteLine(pos=pos, angle=angle, pen=pen), ignoreBounds=True)


def _draw_image(plot, p: Panel):
    rgb = np.ascontiguousarray(np.round(255 * image_rgb(p.image)).astype(np.uint8))
    item = pg.ImageItem(axisOrder="row-major")
    item.setImage(rgb, autoLevels=False, levels=(0, 255))
    x0, x1, y0, y1 = image_extent(p.image)
    # row-major: row 0 is drawn at y0; with the y axis inverted (ydir 'reverse') that is the top
    item.setRect(QtCore.QRectF(x0, y0, x1 - x0, y1 - y0))
    plot.addItem(item)
    return (x0, x1, y0, y1)


def _draw_text(plot, t: Text):
    anchor = (_HALIGN.get(t.halign, 0.0), _VALIGN.get(t.valign, 0.5))
    if t.parts:                     # one line in several colours
        spans = "".join('<span style="color: rgb(%d, %d, %d)">%s</span>'
                        % (*_rgb(c), html.escape(s).replace(" ", "&nbsp;")) for s, c in t.parts)
        item = pg.TextItem(html=spans, anchor=anchor)
    else:
        item = pg.TextItem(t.text, color=_rgb(t.color), anchor=anchor)
    item.setPos(float(t.x), float(t.y))
    plot.addItem(item, ignoreBounds=True)


def _draw_colorbar(bar: pg.PlotItem, p: Panel):
    """MATLAB's colorbar of the panel's image in the PlotItem ``bar``: the colormap as a strip
    over the value range (plot/figure.py colorbar_scale), ticks on the outer axis, the label."""
    lo, hi, cmap = colorbar_scale(p.image)
    strip = np.round(255 * np.asarray(cmap, float)).astype(np.uint8)
    horizontal = p.colorbar.location in ("southoutside", "northoutside")
    item = pg.ImageItem(axisOrder="row-major")
    if horizontal:
        item.setImage(np.ascontiguousarray(strip[None, :, :]), autoLevels=False, levels=(0, 255))
        item.setRect(QtCore.QRectF(lo, 0.0, hi - lo, 1.0))
    else:                           # row 0 (the lowest value) at the bottom
        item.setImage(np.ascontiguousarray(strip[:, None, :]), autoLevels=False, levels=(0, 255))
        item.setRect(QtCore.QRectF(0.0, lo, 1.0, hi - lo))
    bar.addItem(item)
    bar.setMouseEnabled(x=False, y=False)
    bar.setMenuEnabled(False)
    bar.hideButtons()
    if horizontal:
        bar.hideAxis("left")
        side = "bottom" if p.colorbar.location == "southoutside" else "top"
        if side == "top":
            bar.hideAxis("bottom")
            bar.showAxis("top")
        bar.setXRange(lo, hi, padding=0)
        bar.setYRange(0.0, 1.0, padding=0)
        bar.setLabel(side, p.colorbar.label)
        bar.setMaximumHeight(COLORBAR_SIZE + (18 if p.colorbar.label else 0))
    else:
        bar.hideAxis("bottom")
        side = "right" if p.colorbar.location == "eastoutside" else "left"
        if side == "right":
            bar.hideAxis("left")
            bar.showAxis("right")
        bar.setYRange(lo, hi, padding=0)
        bar.setXRange(0.0, 1.0, padding=0)
        bar.setLabel(side, p.colorbar.label)
        bar.setMaximumWidth(COLORBAR_SIZE + (18 if p.colorbar.label else 0))


def _fill_panel(plot: pg.PlotItem, p: Panel, font_pt):
    """Draw panel ``p`` into the PlotItem ``plot``."""
    if p.legend:
        plot.addLegend(offset=(-10, 10), labelTextColor="k")
    extent = _draw_image(plot, p) if p.image is not None else None
    for t in p.traces:
        _draw_trace(plot, t)
    for line in p.vlines:
        x, col = line[0], line[1]
        style = line[2] if len(line) > 2 and line[2] in _LINESTYLES else "-"
        _ref_line(plot, x, col, style, 90)
    for line in p.hlines:
        y, col = line[0], line[1]
        _ref_line(plot, y, col, line[2] if len(line) > 2 else ":", 0)
    for t in p.texts:
        _draw_text(plot, t)
    if p.title:
        txt = "<br>".join(html.escape(line) for line in p.title.split("\n"))
        plot.setTitle(txt, size=f"{font_pt}pt" if font_pt else "11pt", color="k")
    if p.xlabel:
        plot.setLabel("bottom", "<br>".join(html.escape(x) for x in p.xlabel.split("\n")))
    else:
        plot.setLabel("bottom", p.xlabel)
    if p.ylabel:
        plot.setLabel("left", "<br>".join(html.escape(x) for x in p.ylabel.split("\n")))
    else:
        plot.setLabel("left", p.ylabel)
    if panel_ydir(p) == "reverse":
        plot.invertY(True)
    if p.equal:
        plot.setAspectLocked(True, ratio=1.0)
    if p.axis_off:
        plot.hideAxis("left")
        plot.hideAxis("bottom")
    if p.xgrid:
        plot.showGrid(x=True, y=False, alpha=0.5)
    if p.xticks is not None:
        plot.getAxis("bottom").setTicks([[(v, str(v)) for v in p.xticks]])
    if p.xlim is not None:
        lo, hi = p.xlim
    elif extent is not None:                           # an image: axis tight to its extent
        lo, hi = extent[0], extent[1]
    else:                                              # axis tight
        xs = [np.asarray(t.x, float) for t in p.traces if np.size(t.x)]
        xs = [a[np.isfinite(a)] for a in xs]
        xs = [a for a in xs if a.size]
        lo, hi = (min(a.min() for a in xs), max(a.max() for a in xs)) if xs else (0.0, 1.0)
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
    plot.setXRange(lo, hi, padding=0)
    if p.ylim is not None:
        plot.setYRange(p.ylim[0], p.ylim[1], padding=0)
    elif extent is not None:
        plot.setYRange(extent[2], extent[3], padding=0)
    elif p.xlim is None:
        ys = [np.asarray(t.y, float) for t in p.traces if np.size(t.y)]
        ys = [a[np.isfinite(a)] for a in ys]
        ys = [a for a in ys if a.size]
        if ys:
            ylo, yhi = min(a.min() for a in ys), max(a.max() for a in ys)
            if ylo == yhi:
                ylo, yhi = ylo - 0.5, yhi + 0.5
            plot.setYRange(ylo, yhi, padding=0.02)
    return plot


def _add_panel(layout, p: Panel, font_pt):
    """Add panel ``p`` to ``layout`` at its cell: ``(item, plot)`` -- the layout item that takes
    the cell (the PlotItem, or a sub-layout holding it and its colorbar) and the PlotItem."""
    span = dict(row=p.row, col=p.col, rowspan=p.rowspan, colspan=p.colspan)
    if p.colorbar is None or p.image is None:
        plot = layout.addPlot(**span)
        return _fill_panel(plot, p, font_pt), plot
    cell = layout.addLayout(**span)
    loc = p.colorbar.location
    if loc in ("southoutside", "eastoutside"):
        plot = cell.addPlot(row=0, col=0)
        bar = cell.addPlot(row=1, col=0) if loc == "southoutside" else cell.addPlot(row=0, col=1)
    else:
        bar = cell.addPlot(row=0, col=0)
        plot = cell.addPlot(row=1, col=0) if loc == "northoutside" else cell.addPlot(row=0, col=1)
    _draw_colorbar(bar, p)
    _fill_panel(plot, p, font_pt)
    return cell, plot


def _draw_all(layout: pg.GraphicsLayoutWidget, spec: FigureSpec):
    layout.clear()
    items, plots = [], []
    for p in spec.panels:
        item, plot = _add_panel(layout, p, spec.font_size)
        items.append(item)
        plots.append(plot)
    return items, plots


def draw_figure(layout: pg.GraphicsLayoutWidget, spec: FigureSpec):
    """Draw ``spec`` into ``layout`` (cleared first). Returns the PlotItems, one per panel, in
    the order of ``spec.panels``."""
    return _draw_all(layout, spec)[1]


# -- events -> the names plot/figure.py uses ----------------------------------------------------
_KEYS = {QtCore.Qt.Key.Key_Left: "left", QtCore.Qt.Key.Key_Right: "right",
         QtCore.Qt.Key.Key_Up: "up", QtCore.Qt.Key.Key_Down: "down",
         QtCore.Qt.Key.Key_Escape: "escape", QtCore.Qt.Key.Key_Return: "enter",
         QtCore.Qt.Key.Key_Enter: "enter", QtCore.Qt.Key.Key_Backspace: "backspace",
         QtCore.Qt.Key.Key_Delete: "delete", QtCore.Qt.Key.Key_Tab: "tab",
         QtCore.Qt.Key.Key_Space: "space", QtCore.Qt.Key.Key_Home: "home",
         QtCore.Qt.Key.Key_End: "end", QtCore.Qt.Key.Key_PageUp: "pageup",
         QtCore.Qt.Key.Key_PageDown: "pagedown"}


def key_name(key, text=""):
    """A Qt key code (and the text it typed) as plot/figure.py names it: 'left', 'escape', ...,
    or the character typed; None for a key that types nothing (a modifier alone)."""
    name = _KEYS.get(key)
    if name is not None:
        return name
    return text if text and text.isprintable() else None


def modifier_names(modifiers, button=None, double=False) -> frozenset:
    """Qt keyboard modifiers (and the mouse button, a double click) as plot/figure.py's
    MODIFIERS. On macOS Qt's Control is the Command key and Meta the Control key."""
    m = QtCore.Qt.KeyboardModifier
    out = set()
    for flag, name in ((m.ShiftModifier, "shift"), (m.ControlModifier, "control"),
                       (m.AltModifier, "alt"), (m.MetaModifier, "meta")):
        if modifiers & flag:
            out.add(name)
    if button is not None and button == QtCore.Qt.MouseButton.RightButton:
        out.add("right")
    if double:
        out.add("double")
    return frozenset(out)


class _Layout(pg.GraphicsLayoutWidget):
    """The plot area; key presses go to ``on_key(event) -> handled`` first."""

    def __init__(self):
        super().__init__()
        self.on_key = None
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

    def keyPressEvent(self, ev):  # noqa: N802
        if self.on_key is not None and self.on_key(ev):
            ev.accept()
            return
        super().keyPressEvent(ev)


class GraphWindow(QtWidgets.QMainWindow):
    """A top-level plot window (MLR.graphFigure, or a named mlrSmartfig window). ``handle`` is
    the :class:`~mrpytools.core.ui.FigureHandle` whose figure it shows."""

    closed = QtCore.Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(foreground="k", background="w", antialias=True)
        self.layout_widget = _Layout()
        self.layout_widget.setBackground("w")
        self.layout_widget.on_key = self._key
        self.setCentralWidget(self.layout_widget)
        self.resize(900, 650)
        self.setWindowTitle("Graph")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.handle = None
        self.spec = None
        self.plots = []
        self._items = []                # the layout item of each panel (its PlotItem or cell)
        self._last_move = 0.0
        scene = self.layout_widget.scene()
        scene.sigMouseClicked.connect(self._clicked)
        scene.sigMouseMoved.connect(self._moved)

    def show_figure(self, spec: FigureSpec, raise_window: bool = True):
        """Draw ``spec`` and show the window; ``raise_window``: also bring it to the front (a new
        figure; an update -- a click, a key, an animation frame -- leaves the windows' order
        alone). When ``spec`` keeps the grid of the figure shown (plot/figure.py
        ``same_layout``), only its panels that are not the very Panel objects already drawn are
        redrawn."""
        old, old_items = self.spec, self._items
        self.spec = spec
        self.setWindowTitle(spec.name)
        if old is not None and len(old_items) == len(old.panels) and same_layout(old, spec):
            items, plots = list(old_items), list(self.plots)
            for i, p in enumerate(spec.panels):
                if p is old.panels[i]:
                    continue
                self.layout_widget.removeItem(old_items[i])
                items[i], plots[i] = _add_panel(self.layout_widget, p, spec.font_size)
            self._items, self.plots = items, plots
        else:
            self._items, self.plots = _draw_all(self.layout_widget, spec)
        if raise_window or not self.isVisible():
            self.show()
        if raise_window:
            self.raise_()

    def clear(self):
        self.layout_widget.clear()
        self.plots = []
        self._items = []
        self.spec = None

    # -- events ------------------------------------------------------------------------------
    def panel_at(self, scene_pos):
        """``(panel index, x, y)`` -- the panel under a scene position and the position in its
        data coordinates -- or None."""
        for i, plot in enumerate(self.plots):
            vb = plot.getViewBox()
            if vb.sceneBoundingRect().contains(scene_pos):
                pt = vb.mapSceneToView(scene_pos)
                return i, float(pt.x()), float(pt.y())
        return None

    def _clicked(self, ev):
        if self.handle is None or self.spec is None or self.spec.on_click is None:
            return
        hit = self.panel_at(ev.scenePos())
        if hit is None:
            return
        self.layout_widget.setFocus()
        mods = modifier_names(ev.modifiers(), ev.button(), ev.double())
        try:
            self.handle.click(hit[0], hit[1], hit[2], mods)
        except Exception as e:  # noqa: BLE001   (the figure's click handler failed)
            report_error(e, title=self.windowTitle())

    def _moved(self, scene_pos):
        if self.handle is None or self.spec is None or self.spec.on_move is None:
            return
        now = time.monotonic()
        if now - self._last_move < MOVE_INTERVAL:
            return
        self._last_move = now
        hit = self.panel_at(scene_pos)
        if hit is None:
            return
        try:
            self.handle.move(*hit)
        except Exception as e:  # noqa: BLE001   (every mouse move: logged once, no dialog)
            report_error(e, f"({self.windowTitle()} on_move)", quiet=True)

    def _key(self, ev) -> bool:
        if self.handle is None or self.spec is None or self.spec.on_key is None:
            return False
        name = key_name(ev.key(), ev.text())
        if name is None:
            return False
        try:
            self.handle.key(name)
        except Exception as e:  # noqa: BLE001   (the figure's key handler failed)
            report_error(e, title=self.windowTitle())
        return True

    def keyPressEvent(self, ev):  # noqa: N802
        if not self._key(ev):
            super().keyPressEvent(ev)

    def closeEvent(self, event):  # noqa: N802
        handle, self.handle = self.handle, None
        if handle is not None:
            handle.window_closed()
        self.closed.emit(self)
        event.accept()
