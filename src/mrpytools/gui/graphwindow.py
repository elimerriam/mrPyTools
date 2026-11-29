"""The graph windows plots draw into (``selectGraphWin`` / ``newGraphWin`` / ``mlrSmartfig``): a
pyqtgraph layout that draws a :class:`mrpytools.plot.figure.FigureSpec`.

Only drawing and event plumbing live here; every number -- the colours of an image and of a
colorbar included (plot/figure.py ``image_rgb8``, ``colorbar_scale``) -- comes from Qt-free code
that is tested without Qt. A window shows the figure of one
:class:`~mrpytools.core.ui.FigureHandle` (``handle``); a click in a panel is mapped to that
panel's data coordinates (MATLAB's CurrentPoint) and handed to ``handle.click``, a key to
``handle.key``, a mouse move to ``handle.move``, which run the spec's handlers and redraw with
the spec they return -- only the panels that changed, when the new spec keeps the grid and reuses
the other Panel objects (plot/figure.py ``same_layout``), and of a panel whose only change is its
cursors (``figure.cursors_only``) only those lines. Closing the window tells the handle; so does
bringing it to the front (selectGraphWin's 'Replace' reuses the most recently activated graph
window).

As in MATLAB figures, the panels do not pan or zoom with the mouse and have no context menu, and
the cells of the grid no panel takes stay empty (subplot's blank slots). A redraw asked for while
a click or a key is being handled -- inside pyqtgraph's own event dispatch, whose items it would
remove -- is made just after it (a zero-delay timer); a key held down is ignored until that
redraw is done (MATLAB's BusyAction 'cancel'), and mouse moves reach ``on_move`` at most ~30
times a second, the last position always.
"""

from __future__ import annotations

import html
import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.ui import report_error
from ..plot.figure import (FigureSpec, Panel, Text, Trace, colorbar_scale, cursors_only,
                           image_extent, image_rgb8, panel_ydir, same_layout)

__all__ = ["GraphWindow", "draw_figure", "key_name", "modifier_names", "empty_cells"]

MOVE_INTERVAL = 1 / 30          # seconds between two on_move calls
COLORBAR_SIZE = 50              # pixels: a horizontal colorbar's height, a vertical one's width


def _rgb(c):
    return tuple(int(round(255 * float(x))) for x in c[:3])


# MATLAB marker characters (getsymbol's 'xov^sd<>ph', boxplot's '+') -> pyqtgraph symbols
_SYMBOLS = {"x": "x", "o": "o", "v": "t", "^": "t1", "s": "s", "d": "d",
            "<": "t3", ">": "t2", "p": "p", "h": "h", ".": "o", "+": "+"}
# MATLAB line styles -> Qt pen styles
_LINESTYLES = {"-": QtCore.Qt.PenStyle.SolidLine, ":": QtCore.Qt.PenStyle.DotLine,
               "--": QtCore.Qt.PenStyle.DashLine, "-.": QtCore.Qt.PenStyle.DashDotLine}
_HALIGN = {"left": 0.0, "center": 0.5, "right": 1.0}
_VALIGN = {"top": 0.0, "middle": 0.5, "bottom": 1.0}
_EXPANDING = QtWidgets.QSizePolicy.Policy.Expanding


def _draw_trace(plot: pg.PlotItem, t: Trace, *, ignore_bounds=False) -> list:
    """Draw ``t`` into ``plot``; returns the graphics items added. ``ignore_bounds``: they do not
    widen the automatic range (cursors)."""
    x, y = np.asarray(t.x, float), np.asarray(t.y, float)
    col = _rgb(t.color)
    name = t.label or None
    items = []

    def add(item):
        if ignore_bounds:
            plot.addItem(item, ignoreBounds=True)
        else:
            plot.addItem(item)
        items.append(item)
    # NaN breaks a line, as in MATLAB (several boxes in one trace, separated by NaNs)
    gaps = {} if (np.all(np.isfinite(x)) and np.all(np.isfinite(y))) else {"connect": "finite"}
    if t.err is not None:
        e = np.asarray(t.err, float)
        add(pg.ErrorBarItem(x=x, y=y, top=e, bottom=e, beam=0, pen=pg.mkPen(col, width=t.width)))
    sym = _SYMBOLS.get(t.symbol or "", "o")
    if t.style == "bars":                              # MATLAB bar()
        add(pg.BarGraphItem(x=x, height=y, width=t.width, brush=col,
                            pen=pg.mkPen((0, 0, 0), width=1)))
    elif t.style == "line":
        add(pg.PlotDataItem(x, y, pen=pg.mkPen(col, width=t.width), name=name, **gaps))
    elif t.style == "linepoints":                      # MATLAB 'k.-'
        add(pg.PlotDataItem(x, y, pen=pg.mkPen(col, width=t.width), symbol=sym,
                            symbolSize=8 if t.symbol else 4, symbolBrush=col, symbolPen=col,
                            name=name, **gaps))
    elif t.style == "points":
        add(pg.PlotDataItem(x, y, pen=None, symbol=sym, symbolSize=8 if t.symbol else 4,
                            symbolBrush=col, symbolPen=col, name=name))
    elif t.style == "circles":                         # MATLAB 'ro' / 'go': open circles
        add(pg.PlotDataItem(x, y, pen=None, symbol="o", symbolSize=9, symbolBrush=None,
                            symbolPen=pg.mkPen(col, width=1.5), name=name))
    else:
        raise ValueError(f"unknown trace style {t.style!r}")
    return items


def _ref_line(plot, pos, col, style, angle):
    pen = pg.mkPen(_rgb(col), width=1, style=_LINESTYLES.get(style, QtCore.Qt.PenStyle.SolidLine))
    plot.addItem(pg.InfiniteLine(pos=pos, angle=angle, pen=pen), ignoreBounds=True)


def _draw_image(plot, p: Panel):
    rgb = np.ascontiguousarray(image_rgb8(p.image))   # uint8 through a lookup table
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


def _static(plot: pg.PlotItem):
    """A MATLAB axes: no context menu, no panning or zooming with the mouse or the wheel, no
    autoscale button."""
    plot.setMenuEnabled(False)
    plot.setMouseEnabled(x=False, y=False)
    plot.hideButtons()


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
    _static(bar)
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


def _draw_cursors(plot: pg.PlotItem, p: Panel) -> list:
    """The panel's cursors, on top; returns their graphics items (moved by replacing them)."""
    return [it for t in p.cursors for it in _draw_trace(plot, t, ignore_bounds=True)]


def _fill_panel(plot: pg.PlotItem, p: Panel, font_pt) -> list:
    """Draw panel ``p`` into the PlotItem ``plot``; returns the graphics items of its cursors."""
    _static(plot)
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
        labels = p.xticklabels or [str(t) for t in p.xticks]      # MATLAB's XTickLabel
        plot.getAxis("bottom").setTicks([[(v, str(lab)) for v, lab in zip(p.xticks, labels)]])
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
    return _draw_cursors(plot, p)


def _add_panel(layout, p: Panel, font_pt):
    """Add panel ``p`` to ``layout`` at its cell: ``(item, plot, cursor_items)`` -- the layout
    item that takes the cell (the PlotItem, or a sub-layout holding it and its colorbar), the
    PlotItem and the graphics items of the panel's cursors."""
    span = dict(row=p.row, col=p.col, rowspan=p.rowspan, colspan=p.colspan)
    if p.colorbar is None or p.image is None:
        plot = layout.addPlot(**span)
        return plot, plot, _fill_panel(plot, p, font_pt)
    cell = layout.addLayout(**span)
    loc = p.colorbar.location
    if loc in ("southoutside", "eastoutside"):
        plot = cell.addPlot(row=0, col=0)
        bar = cell.addPlot(row=1, col=0) if loc == "southoutside" else cell.addPlot(row=0, col=1)
    else:
        bar = cell.addPlot(row=0, col=0)
        plot = cell.addPlot(row=1, col=0) if loc == "northoutside" else cell.addPlot(row=0, col=1)
    _draw_colorbar(bar, p)
    return cell, plot, _fill_panel(plot, p, font_pt)


def empty_cells(spec: FigureSpec) -> list:
    """The ``(row, col)`` cells of the spec's grid that no panel takes (MATLAB leaves those
    subplot slots blank), row by row."""
    taken = {(r, c) for p in spec.panels for r in range(p.row, p.row + p.rowspan)
             for c in range(p.col, p.col + p.colspan)}
    return [(r, c) for r in range(int(spec.nrows)) for c in range(int(spec.ncols))
            if (r, c) not in taken]


def _draw_all(layout: pg.GraphicsLayoutWidget, spec: FigureSpec):
    """Draw every panel of ``spec`` into ``layout`` (cleared first); the cells no panel takes
    get an empty placeholder and every row and column of the grid the same stretch, so that the
    panels sit where MATLAB's subplot puts them. Returns ``(items, plots, cursor_items)``."""
    layout.clear()
    items, plots, cursors = [], [], []
    for p in spec.panels:
        item, plot, cur = _add_panel(layout, p, spec.font_size)
        items.append(item)
        plots.append(plot)
        cursors.append(cur)
    for r, c in empty_cells(spec):
        blank = pg.GraphicsWidget()
        blank.setSizePolicy(_EXPANDING, _EXPANDING)
        layout.addItem(blank, row=r, col=c)
    grid = layout.ci.layout
    for r in range(int(spec.nrows)):
        grid.setRowStretchFactor(r, 1)
    for c in range(int(spec.ncols)):
        grid.setColumnStretchFactor(c, 1)
    return items, plots, cursors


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
        self.spec = None                # the figure drawn
        self.plots = []
        self._items = []                # the layout item of each panel (its PlotItem or cell)
        self._cursor_items = []         # the graphics items of each panel's cursors
        self._dispatching = 0           # > 0 while a click or key handler runs (event dispatch)
        self._pending = None            # (spec, raise_window): a redraw made just after it
        self._draw_timer = QtCore.QTimer(self)
        self._draw_timer.setSingleShot(True)
        self._draw_timer.setInterval(0)
        self._draw_timer.timeout.connect(self._draw_pending)
        self._last_move = float("-inf")
        self._pending_move = None       # the last mouse position not yet given to on_move
        self._move_timer = QtCore.QTimer(self)
        self._move_timer.setSingleShot(True)
        self._move_timer.timeout.connect(self._deliver_move)
        scene = self.layout_widget.scene()
        scene.sigMouseClicked.connect(self._clicked)
        scene.sigMouseMoved.connect(self._moved)

    # -- drawing ----------------------------------------------------------------------------
    def show_figure(self, spec: FigureSpec, raise_window: bool = True):
        """Draw ``spec`` and show the window; ``raise_window``: also bring it to the front -- and
        give it the keyboard when the figure has a key handler -- (a new figure; an update -- a
        click, a key, an animation frame -- leaves the windows' order alone). When ``spec`` keeps
        the grid of the figure shown (plot/figure.py ``same_layout``), only its panels that are
        not the very Panel objects already drawn are redrawn, and of a panel whose only change
        is its cursors only the cursors. Asked for while a click or key handler runs, the redraw
        is made just after it."""
        if self._dispatching:
            raise_window = bool(raise_window or (self._pending is not None and self._pending[1]))
            self._pending = (spec, raise_window)
            self._draw_timer.start()
            return
        if self._pending is not None:            # (an older spec waiting: this one replaces it)
            raise_window = bool(raise_window or self._pending[1])
            self._pending = None
            self._draw_timer.stop()
        self._draw_now(spec, raise_window)

    def _draw_pending(self):
        pending, self._pending = self._pending, None
        if pending is None or self.handle is None:
            return
        try:
            self._draw_now(*pending)
        except Exception as e:  # noqa: BLE001   (a figure that cannot be drawn)
            report_error(e, title=self.windowTitle())

    def _draw_now(self, spec, raise_window):
        old = self.spec
        partial = (old is not None and len(self._items) == len(old.panels)
                   and same_layout(old, spec))
        try:
            state = None
            if partial:
                try:
                    state = self._redraw_changed(old, spec)
                except Exception as e:  # noqa: BLE001  (fall back on drawing it all again)
                    report_error(e, f"({spec.name}: partial redraw)", quiet=True)
            if state is None:
                state = _draw_all(self.layout_widget, spec)
        except Exception:
            # nothing consistent is drawn: the next figure is drawn whole
            self.spec, self._items, self.plots, self._cursor_items = None, [], [], []
            raise
        self._items, self.plots, self._cursor_items = state
        self.spec = spec
        self.setWindowTitle(spec.name)
        if raise_window or not self.isVisible():
            self.show()
        if raise_window:
            self.raise_()
            if spec.on_key is not None:          # (show + raise does not activate on macOS)
                self.activateWindow()
                self.layout_widget.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)

    def _redraw_changed(self, old, spec):
        """The panels of ``spec`` that are not those of ``old`` redrawn -- only the cursors of
        those whose only change they are. Returns the new ``(items, plots, cursor_items)``; the
        window's own lists are left alone (committed by the caller on success)."""
        items, plots = list(self._items), list(self.plots)
        cursors = list(self._cursor_items) + [[]] * (len(items) - len(self._cursor_items))
        for i, p in enumerate(spec.panels):
            q = old.panels[i]
            if p is q:
                continue
            if cursors_only(q, p):
                for it in cursors[i]:
                    plots[i].removeItem(it)
                cursors[i] = _draw_cursors(plots[i], p)
                continue
            self.layout_widget.removeItem(items[i])
            items[i], plots[i], cursors[i] = _add_panel(self.layout_widget, p, spec.font_size)
        return items, plots, cursors

    def clear(self):
        self._pending = None
        self._draw_timer.stop()
        self.layout_widget.clear()
        self.plots = []
        self._items = []
        self._cursor_items = []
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

    def _handler(self, name):
        """The current figure's handler ``name`` ('on_click', ...), or None."""
        h = self.handle
        spec = getattr(h, "spec", None) if h is not None else None
        return getattr(spec, name, None) if spec is not None else None

    def _dispatch(self, fn, context=None, quiet=False):
        """Run a handler inside an event's dispatch: a redraw it asks for waits until after."""
        self._dispatching += 1
        try:
            fn()
        except Exception as e:  # noqa: BLE001   (the figure's handler failed)
            if quiet:
                report_error(e, context, quiet=True)
            else:
                report_error(e, title=self.windowTitle())
        finally:
            self._dispatching -= 1

    def _clicked(self, ev):
        if self._handler("on_click") is None:
            return
        hit = self.panel_at(ev.scenePos())
        if hit is None:
            return
        self.layout_widget.setFocus()
        mods = modifier_names(ev.modifiers(), ev.button(), ev.double())
        h = self.handle
        self._dispatch(lambda: h.click(hit[0], hit[1], hit[2], mods))

    def _moved(self, scene_pos):
        """A mouse move: kept as the latest position and handed to on_move by a timer, at most
        every MOVE_INTERVAL -- the last position always (outside pyqtgraph's event dispatch)."""
        if self._handler("on_move") is None:
            return
        self._pending_move = QtCore.QPointF(scene_pos)
        if not self._move_timer.isActive():
            wait = MOVE_INTERVAL - (time.monotonic() - self._last_move)
            self._move_timer.start(int(round(1000 * wait)) if wait > 0 else 0)

    def _deliver_move(self):
        pos, self._pending_move = self._pending_move, None
        if pos is None or self._handler("on_move") is None:
            return
        self._last_move = time.monotonic()
        hit = self.panel_at(pos)
        if hit is None:
            return
        h = self.handle
        try:
            h.move(*hit)
        except Exception as e:  # noqa: BLE001   (every mouse move: logged once, no dialog)
            report_error(e, f"({self.windowTitle()} on_move)", quiet=True)

    def _key(self, ev) -> bool:
        if self._handler("on_key") is None:
            return False
        name = key_name(ev.key(), ev.text())
        if name is None:
            return False
        if ev.isAutoRepeat() and self._pending is not None:
            return True                  # a held key: wait until the last one is drawn
        h = self.handle
        self._dispatch(lambda: h.key(name))
        return True

    def keyPressEvent(self, ev):  # noqa: N802
        if not self._key(ev):
            super().keyPressEvent(ev)

    def changeEvent(self, ev):  # noqa: N802
        """Brought to the front (activated): the handle's figure becomes the current graph
        window (selectGraphWin's figure stack)."""
        super().changeEvent(ev)
        if ev.type() == QtCore.QEvent.Type.ActivationChange and self.isActiveWindow():
            h = self.handle
            if h is not None and hasattr(h, "window_activated"):
                try:
                    h.window_activated()
                except Exception as e:  # noqa: BLE001
                    report_error(e, "(graph window activated)", quiet=True)

    def closeEvent(self, event):  # noqa: N802
        self._pending = self._pending_move = None
        self._draw_timer.stop()
        self._move_timer.stop()
        handle, self.handle = self.handle, None
        if handle is not None:
            handle.window_closed()
        self.closed.emit(self)
        event.accept()
