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

A 'fill' trace (MATLAB's fill / patch) is a :class:`FillItem`: its polygons (plot/figure.py
``fill_polygons``) in one QPainterPath, filled with the non-zero winding rule -- their union --
and outlined when the trace has an ``edgecolor``; its legend entry is a filled box
(:class:`FillSample`), as MATLAB's legend shows a patch. A text is a pyqtgraph TextItem turned by
its ``rotation`` (TextItem's angle: counter-clockwise, about the anchor, which sits in the text's
own frame -- MATLAB's alignment and Rotation); it is drawn as a child of the panel's PlotItem,
not of its ViewBox, which clips its children to the axes: MATLAB does not clip text.

Printing and saving, as a MATLAB figure's File menu does: every graph window has a File menu
(its own menu bar -- on macOS the screen's while the window is in front) with Save As...
(:meth:`GraphWindow.save_figure`: PDF and SVG with lines and text as vectors and images at their
own resolution, page = the window's size in points; PNG, TIFF, JPEG with twice the window's
pixels), Print... (:meth:`GraphWindow.print_dialog`: Qt's print dialog -- macOS's, whose PDF
button also saves a PDF -- then the figure fitted to the page) and Close Window. The figure is
drawn on its colour (``FigureSpec.bgcolor``) by :func:`render_view`, which a file and a printout
share with each other; :func:`save_figure` writes a FigureSpec without a window being shown
(scripts: mrPrint's figure, plot/mrprint.py).
"""

from __future__ import annotations

import html
import os
import time
import weakref

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..core.ui import report_error
from ..plot.figure import (FigureSpec, Panel, Text, Trace, colorbar_colors, cursors_only,
                           fill_polygons, image_extent, image_rgb8, panel_ydir, same_layout)

__all__ = ["GraphWindow", "FillItem", "FillSample", "draw_figure", "key_name", "modifier_names",
           "empty_cells", "render_view", "save_view", "save_figure", "SAVE_FILTERS",
           "RASTER_SCALE"]

MOVE_INTERVAL = 1 / 30          # seconds between two on_move calls
COLORBAR_SIZE = 50              # pixels: a horizontal colorbar's height, a vertical one's width
TEXT_Z = 1.0                    # a text's z among its PlotItem's children (axes: 0.5)
#: the file types Save As... writes (by the name's extension)
SAVE_FILTERS = ("PDF (*.pdf);;SVG (*.svg);;PNG image (*.png);;TIFF image (*.tif *.tiff);;"
                "JPEG image (*.jpg *.jpeg)")
RASTER_SCALE = 2                # a saved PNG/TIFF/JPEG has twice the window's pixels
_RASTER = {".png": "PNG", ".tif": "TIFF", ".tiff": "TIFF", ".jpg": "JPEG", ".jpeg": "JPEG",
           ".bmp": "BMP"}


def _rgb(c):
    return tuple(int(round(255 * float(x))) for x in c[:3])


def _rgba(c, alpha=1.0):
    """``c`` as 0-255 integers, with the opacity ``alpha`` (0-1) as a fourth when below 1."""
    rgb = _rgb(c)
    alpha = float(alpha)
    return rgb if alpha >= 1.0 else rgb + (int(round(255 * alpha)),)


# MATLAB marker characters (getsymbol's 'xov^sd<>ph', boxplot's '+') -> pyqtgraph symbols
_SYMBOLS = {"x": "x", "o": "o", "v": "t", "^": "t1", "s": "s", "d": "d",
            "<": "t3", ">": "t2", "p": "p", "h": "h", ".": "o", "+": "+"}
# MATLAB line styles -> Qt pen styles
_LINESTYLES = {"-": QtCore.Qt.PenStyle.SolidLine, ":": QtCore.Qt.PenStyle.DotLine,
               "--": QtCore.Qt.PenStyle.DashLine, "-.": QtCore.Qt.PenStyle.DashDotLine}
_HALIGN = {"left": 0.0, "center": 0.5, "right": 1.0}
_VALIGN = {"top": 0.0, "middle": 0.5, "bottom": 1.0}
_EXPANDING = QtWidgets.QSizePolicy.Policy.Expanding


class FillItem(pg.GraphicsObject):
    """MATLAB's ``fill`` / ``patch``: the polygons of a 'fill' Trace -- ``polygons`` as
    plot/figure.py ``fill_polygons(trace, counterclockwise=True)`` gives them -- in one
    QPainterPath, each subpath closed, filled with ``brush`` under the non-zero winding rule
    (the union of the polygons: all turn the same way) and, when ``pen`` is not None, outlined
    with it (a cosmetic pen: its width is in pixels). Its data bounds -- the vertices' range --
    are what pyqtgraph's data items report to the ViewBox's automatic range.

    An opaque face is filled twice, antialiased and then not (:meth:`draw_path`). Antialiasing
    alone paints each pixel an edge crosses with the face's coverage of it, over what is already
    there; where two items share an edge -- plotStims' diagonal stripes, its abutting boxes of
    different stimuli: one item per stimulus -- the pixel gets c of the first and 1 - c of the
    second over c(1 - c) of the background, up to a quarter of the white showing through as a
    light seam (MATLAB's multisampled patches have none). The aliased fill paints every pixel
    whose centre the face holds in its colour, so each pixel an edge crosses ends as a blend of
    the two faces, never of the background; the antialiased ramp stays on pixels whose centre is
    outside (a box against the background is drawn 0.25 pixel wider on average, a box narrower
    than a pixel never vanishes -- antialiasing off would lose it and stair-step the stripes, an
    outline in the face colour would widen every box by a pixel). A translucent face (or a
    pattern) is filled once: filled twice it would be darker; its seams stay faint (at alpha .5
    a seam shows 56% of the background where the faces show 50%). An edge (``pen``) is drawn
    over the seam either way."""

    def __init__(self, polygons, brush, pen=None):
        super().__init__()
        self.brush = QtGui.QBrush(brush)
        self.pen = None if pen is None else QtGui.QPen(pen)
        self._antialias = bool(pg.getConfigOption("antialias"))
        path = QtGui.QPainterPath()
        path.setFillRule(QtCore.Qt.FillRule.WindingFill)
        for px, py in polygons:
            path.addPolygon(QtGui.QPolygonF([QtCore.QPointF(float(a), float(b))
                                             for a, b in zip(px, py)]))
            path.closeSubpath()
        self._path = path
        if polygons:
            xs = np.concatenate([np.asarray(px, float) for px, _ in polygons])
            ys = np.concatenate([np.asarray(py, float) for _, py in polygons])
            self._bounds = ((float(xs.min()), float(xs.max())), (float(ys.min()), float(ys.max())))
        else:
            self._bounds = ((None, None), (None, None))
        self._rect = None

    def path(self) -> QtGui.QPainterPath:
        """The polygons, as drawn (one closed subpath each)."""
        return QtGui.QPainterPath(self._path)

    def dataBounds(self, ax, frac=1.0, orthoRange=None):  # noqa: N802  (pyqtgraph's API)
        return self._bounds[ax]

    def pixelPadding(self):  # noqa: N802
        """Half the edge's width (in pixels) around the polygons; nothing without an edge."""
        pen = self.pen
        if pen is None or pen.style() == QtCore.Qt.PenStyle.NoPen:
            return 0.0
        return pen.widthF() * 0.7072

    def boundingRect(self):  # noqa: N802
        if self._rect is None:
            (x0, x1), (y0, y1) = self._bounds
            if x0 is None:
                return QtCore.QRectF()
            px = py = 0.0
            pad = self.pixelPadding()
            if pad > 0:                     # the edge's half width, in data units
                vx, vy = self.pixelVectors()
                try:
                    px = 0.0 if vx is None else vx.length() * pad
                except OverflowError:
                    px = 0.0
                try:
                    py = 0.0 if vy is None else vy.length() * pad
                except OverflowError:
                    py = 0.0
            self._rect = QtCore.QRectF(x0 - px, y0 - py, (x1 - x0) + 2 * px, (y1 - y0) + 2 * py)
        return self._rect

    def viewTransformChanged(self):  # noqa: N802
        self._rect = None
        self.prepareGeometryChange()

    def paint(self, p, *args):
        self.draw_path(p, self._path)

    def draw_path(self, p, path):
        """Draw ``path`` with ``p`` as the item draws its polygons: the face antialiased (as the
        'antialias' configuration option was when the item was made), an opaque face once more
        without antialiasing (the class docstring: no seams between items), then the edge."""
        hint = QtGui.QPainter.RenderHint.Antialiasing
        p.setRenderHint(hint, self._antialias)
        p.fillPath(path, self.brush)
        if self._antialias and self.brush.isOpaque():
            p.setRenderHint(hint, False)
            p.fillPath(path, self.brush)
            p.setRenderHint(hint, True)
        if self.pen is not None:
            p.strokePath(path, self.pen)


class FillSample(pg.ItemSample):
    """The legend entry of a 'fill' trace (a :class:`FillItem`): a box filled and outlined as
    the polygons are (``FillItem.draw_path``) -- MATLAB's legend shows a patch so -- instead of
    pyqtgraph's line sample. A click hides and shows the trace, as pyqtgraph's samples do."""

    def paint(self, p, *args):
        item = self.item
        if not item.isVisible():
            return
        box = QtGui.QPainterPath()
        box.addRect(QtCore.QRectF(2.0, 4.0, 16.0, 12.0))
        item.draw_path(p, box)


def _fill_item(t: Trace) -> FillItem:
    """The :class:`FillItem` of the 'fill' trace ``t``: face ``color`` at ``alpha``, the edge
    (``edgecolor``, ``width`` pixels, ``linestyle``, opaque) or none."""
    pen = None if t.edgecolor is None else pg.mkPen(_rgb(t.edgecolor), width=t.width,
                                                    style=_line_style(t))
    return FillItem(fill_polygons(t, counterclockwise=True), pg.mkBrush(_rgba(t.color, t.alpha)),
                    pen)


def _line_style(t: Trace):
    """The Qt pen style of the trace's MATLAB LineStyle (solid for anything else)."""
    return _LINESTYLES.get(getattr(t, "linestyle", "-"), QtCore.Qt.PenStyle.SolidLine)


def _draw_trace(plot: pg.PlotItem, t: Trace, *, ignore_bounds=False) -> list:
    """Draw ``t`` into ``plot``; returns the graphics items added. ``ignore_bounds``: they do not
    widen the automatic range (cursors)."""
    x, y = np.asarray(t.x, float), np.asarray(t.y, float)
    col = _rgba(t.color, getattr(t, "alpha", 1.0))
    name = t.label or None
    items = []

    def add(item):
        if ignore_bounds:
            plot.addItem(item, ignoreBounds=True)
        else:
            plot.addItem(item)
        items.append(item)
    if t.style == "fill":                              # MATLAB fill / patch
        item = _fill_item(t)
        add(item)
        if name is not None and plot.legend is not None:   # (not a plotData item: by hand)
            plot.legend.addItem(FillSample(item), name)
        return items
    # NaN breaks a line, as in MATLAB (several boxes in one trace, separated by NaNs)
    gaps = {} if (np.all(np.isfinite(x)) and np.all(np.isfinite(y))) else {"connect": "finite"}
    if t.err is not None:
        e = np.asarray(t.err, float)
        add(pg.ErrorBarItem(x=x, y=y, top=e, bottom=e, beam=0, pen=pg.mkPen(col, width=t.width)))
    sym = _SYMBOLS.get(t.symbol or "", "o")
    line_pen = pg.mkPen(col, width=t.width, style=_line_style(t))
    # the markers: filled and outlined in the trace's colour, or in its markerfacecolor /
    # edgecolor when given (MATLAB's MarkerFaceColor / MarkerEdgeColor; the edge as wide as the
    # line, MATLAB's LineWidth); a legend entry (pyqtgraph's ItemSample) draws them so too
    face, edge = getattr(t, "markerfacecolor", None), getattr(t, "edgecolor", None)
    sym_brush = col if face is None else _rgba(face, getattr(t, "alpha", 1.0))
    sym_pen = col if edge is None else pg.mkPen(_rgba(edge, getattr(t, "alpha", 1.0)),
                                                width=t.width)
    if t.style == "bars":                              # MATLAB bar()
        add(pg.BarGraphItem(x=x, height=y, width=t.width, brush=col,
                            pen=pg.mkPen((0, 0, 0), width=1)))
    elif t.style == "line":
        add(pg.PlotDataItem(x, y, pen=line_pen, name=name, **gaps))
    elif t.style == "linepoints":                      # MATLAB 'k.-'
        add(pg.PlotDataItem(x, y, pen=line_pen, symbol=sym,
                            symbolSize=8 if t.symbol else 4, symbolBrush=sym_brush,
                            symbolPen=sym_pen, name=name, **gaps))
    elif t.style == "points":
        add(pg.PlotDataItem(x, y, pen=None, symbol=sym, symbolSize=8 if t.symbol else 4,
                            symbolBrush=sym_brush, symbolPen=sym_pen, name=name))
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
    """A TextItem for ``t``: anchored by its alignment in its own frame, turned by its rotation
    (degrees counter-clockwise on the screen, about the anchor: MATLAB's Rotation), not clipped
    to the axes (:func:`_unclipped`); boxed when it has an ``edgecolor`` / ``backgroundcolor``
    (MATLAB's EdgeColor / BackgroundColor), at its ``fontsize`` in points."""
    anchor = (_HALIGN.get(t.halign, 0.0), _VALIGN.get(t.valign, 0.5))
    angle = float(getattr(t, "rotation", 0.0))
    edge, fill = getattr(t, "edgecolor", None), getattr(t, "backgroundcolor", None)
    box = dict(border=None if edge is None else pg.mkPen(_rgb(edge), width=1),
               fill=None if fill is None else pg.mkBrush(_rgb(fill)))
    if t.parts:                     # one line in several colours
        spans = "".join('<span style="color: rgb(%d, %d, %d)">%s</span>'
                        % (*_rgb(c), html.escape(s).replace(" ", "&nbsp;")) for s, c in t.parts)
        item = pg.TextItem(html=spans, anchor=anchor, angle=angle, **box)
    else:
        item = pg.TextItem(t.text, color=_rgb(t.color), anchor=anchor, angle=angle, **box)
    size = getattr(t, "fontsize", None)
    if size is not None:
        font = QtGui.QFont(item.textItem.font())
        font.setPointSizeF(float(size))
        item.setFont(font)
    plot.addItem(item, ignoreBounds=True)
    _unclipped(plot, item, float(t.x), float(t.y))
    return item


def _unclipped(plot: pg.PlotItem, item, x: float, y: float):
    """Draw ``item`` -- one of ``plot``'s items, added with ``addItem`` -- unclipped at the data
    point (x, y): MATLAB's text has Clipping 'off', but the ViewBox clips everything inside it to
    the axes. The item becomes a child of the PlotItem instead of the ViewBox (it stays in the
    PlotItem's items, so it goes with them), above the axes (z ``TEXT_Z``), and is moved to the
    place (x, y) maps to whenever the view's transform (its range, its size) or the ViewBox's
    place in the PlotItem changes. The connections hold the items weakly: a panel taken away is
    not kept alive by them."""
    vb = plot.getViewBox()
    point = QtCore.QPointF(x, y)
    refs = (weakref.ref(plot), weakref.ref(vb), weakref.ref(item))

    def place(*_):
        p, v, it = (r() for r in refs)
        if p is None or v is None or it is None:
            return
        try:
            it.setPos(p.mapFromItem(v, v.mapFromView(point)))
        except RuntimeError:            # (a deleted C++ object: the panel is going away)
            pass
    item.setParentItem(plot)
    item.setZValue(TEXT_Z)
    vb.sigTransformChanged.connect(place)
    vb.geometryChanged.connect(place)
    place()


def _static(plot: pg.PlotItem):
    """A MATLAB axes: no context menu, no panning or zooming with the mouse or the wheel, no
    autoscale button."""
    plot.setMenuEnabled(False)
    plot.setMouseEnabled(x=False, y=False)
    plot.hideButtons()


def _draw_colorbar(bar: pg.PlotItem, p: Panel):
    """MATLAB's colorbar of the panel's image in the PlotItem ``bar``: the colormap as a strip
    over the value range (plot/figure.py colorbar_colors: the image's colormap, or the bar's
    own ``cmap`` over its ``limits``), ticks on the outer axis -- the bar's ``ticks`` and
    ``ticklabels`` when it has them (one outside the range is not drawn) --, the label, the
    ``title`` above the bar, and the bar's ``color`` for its outline, ticks and texts."""
    cb = p.colorbar
    lo, hi, cmap = colorbar_colors(p)
    strip = np.round(255 * np.clip(np.asarray(cmap, float), 0.0, 1.0)).astype(np.uint8)
    horizontal = cb.location in ("southoutside", "northoutside")
    item = pg.ImageItem(axisOrder="row-major")
    if horizontal:
        item.setImage(np.ascontiguousarray(strip[None, :, :]), autoLevels=False, levels=(0, 255))
        item.setRect(QtCore.QRectF(lo, 0.0, hi - lo, 1.0))
    else:                           # row 0 (the lowest value) at the bottom
        item.setImage(np.ascontiguousarray(strip[:, None, :]), autoLevels=False, levels=(0, 255))
        item.setRect(QtCore.QRectF(0.0, lo, 1.0, hi - lo))
    bar.addItem(item)
    _static(bar)
    color = getattr(cb, "color", None)
    if color is not None:           # MATLAB's colorbar box: an outline in its Color
        x = [lo, hi, hi, lo, lo] if horizontal else [0.0, 1.0, 1.0, 0.0, 0.0]
        y = [0.0, 0.0, 1.0, 1.0, 0.0] if horizontal else [lo, lo, hi, hi, lo]
        bar.addItem(pg.PlotDataItem(x, y, pen=pg.mkPen(_rgb(color), width=1)))
    if horizontal:
        bar.hideAxis("left")
        side = "bottom" if cb.location == "southoutside" else "top"
        if side == "top":
            bar.hideAxis("bottom")
            bar.showAxis("top")
        bar.setXRange(lo, hi, padding=0)
        bar.setYRange(0.0, 1.0, padding=0)
    else:
        bar.hideAxis("bottom")
        side = "right" if cb.location == "eastoutside" else "left"
        if side == "right":
            bar.hideAxis("left")
            bar.showAxis("right")
        bar.setYRange(lo, hi, padding=0)
        bar.setXRange(0.0, 1.0, padding=0)
    axis = bar.getAxis(side)
    ticks = getattr(cb, "ticks", None)
    if ticks is not None:
        labels = cb.ticklabels if cb.ticklabels is not None else [f"{t:g}" for t in ticks]
        axis.setTicks([[(float(t), str(s)) for t, s in zip(ticks, labels) if lo <= t <= hi], []])
    if color is not None:
        axis.setPen(pg.mkPen(_rgb(color)))
        axis.setTextPen(pg.mkPen(_rgb(color)))
    label_args = {} if color is None else {"color": "#%02x%02x%02x" % _rgb(color)}
    bar.setLabel(side, cb.label, **label_args)
    extra = 18 if cb.label else 0
    title = getattr(cb, "title", "")
    if title:
        size = getattr(cb, "title_size", None)
        bar.setTitle(html.escape(title), size=f"{size}pt" if size else "11pt",
                     color=_rgb(color) if color is not None else "k")
        extra += 30                 # (the PlotItem's title row)
    if horizontal:
        bar.setMaximumHeight(COLORBAR_SIZE + extra)
    else:
        bar.setMaximumWidth(COLORBAR_SIZE + (18 if cb.label else 0))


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
        title_color = getattr(p, "title_color", None)
        plot.setTitle(txt, size=f"{font_pt}pt" if font_pt else "11pt",
                      color=_rgb(title_color) if title_color is not None else "k")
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
    if getattr(p, "yticks", None) is not None:
        labels = p.yticklabels or [str(t) for t in p.yticks]      # MATLAB's YTickLabel
        plot.getAxis("left").setTicks([[(v, str(lab)) for v, lab in zip(p.yticks, labels)]])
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


# -- printing and saving (a MATLAB figure's File > Print... / Save As...) ----------------------
def _qcolor(c) -> QtGui.QColor:
    """An RGB triple (0-1) as a QColor; None: white (a figure's default colour)."""
    return QtGui.QColor(255, 255, 255) if c is None else QtGui.QColor(*_rgb(c))


def _export_mode(view, on: bool, opts=None):
    """pyqtgraph's export mode on every item of the view's scene (what its exporters do around
    a render: items drop hover decorations, scatter symbols follow ``resolutionScale``)."""
    for item in view.scene().items():
        if hasattr(item, "setExportMode"):
            try:
                item.setExportMode(on, dict(opts or {}))
            except Exception:  # noqa: BLE001  (an item that cannot: drawn as it is)
                pass


def render_view(view, painter: QtGui.QPainter, target, bgcolor=None, *, scale=1.0):
    """Paint the figure the view ``view`` (a GraphicsLayoutWidget) shows into the rectangle
    ``target`` (QRectF, in the painter's device units): the figure's colour ``bgcolor`` (RGB
    0-1; None: white) over all of it, then the scene, scaled to fit and centred, its
    proportions kept. On a vector device (PDF, SVG, a printer) lines and text stay vectors and
    images keep their own pixels, drawn unsmoothed (as MATLAB prints an image). ``scale``: the
    raster's pixels per window pixel (pyqtgraph's resolutionScale for scatter symbols)."""
    target = QtCore.QRectF(target)
    painter.fillRect(target, _qcolor(bgcolor))
    hint = QtGui.QPainter.RenderHint
    painter.setRenderHint(hint.Antialiasing, True)
    painter.setRenderHint(hint.TextAntialiasing, True)
    painter.setRenderHint(hint.SmoothPixmapTransform, False)
    _export_mode(view, True, {"antialias": True, "painter": painter,
                              "background": _qcolor(bgcolor), "resolutionScale": float(scale)})
    try:
        view.scene().render(painter, target, QtCore.QRectF(view.viewRect()),
                            QtCore.Qt.AspectRatioMode.KeepAspectRatio)
    finally:
        _export_mode(view, False)


def _view_size(view) -> tuple:
    """The view's size in logical pixels (= points on macOS: 72 per inch), at least 1 x 1."""
    s = view.size()
    return max(1, int(s.width())), max(1, int(s.height()))


def save_view(view, path, bgcolor=None, *, title="", scale=RASTER_SCALE) -> str:
    """Write the figure the view ``view`` shows to ``path``, its type by the extension: '.pdf'
    -- a page the size of the window in points (one window pixel a point), lines and text as
    vectors, images at their own resolution --, '.svg' (the same, as SVG), or a raster
    ('.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp') with ``scale`` x the window's pixels.
    ``bgcolor``: the figure's colour; ``title``: the document's title. Returns the path;
    ValueError for another extension, OSError when the file cannot be written. Inside the folder
    of a session open read-only nothing is written (ReadOnlySessionError: io/writeguard.py)."""
    from ..io.writeguard import check_write
    path = os.fspath(path)
    check_write(path)
    ext = os.path.splitext(path)[1].lower()
    w, h = _view_size(view)
    target = QtCore.QRectF(0, 0, w, h)
    painter = QtGui.QPainter()
    if ext == ".pdf":
        writer = QtGui.QPdfWriter(path)
        writer.setResolution(72)
        writer.setPageSize(QtGui.QPageSize(QtCore.QSizeF(w, h), QtGui.QPageSize.Unit.Point,
                                           "", QtGui.QPageSize.SizeMatchPolicy.ExactMatch))
        writer.setPageMargins(QtCore.QMarginsF(0, 0, 0, 0), QtGui.QPageLayout.Unit.Point)
        writer.setTitle(str(title))
        writer.setCreator("mrPyTools")
        if not painter.begin(writer):
            raise OSError(f"cannot write {path}")
        try:
            render_view(view, painter, target, bgcolor)
        finally:
            painter.end()
        return path
    if ext == ".svg":
        from PySide6 import QtSvg
        gen = QtSvg.QSvgGenerator()
        gen.setFileName(path)
        gen.setSize(QtCore.QSize(w, h))
        gen.setViewBox(QtCore.QRect(0, 0, w, h))
        gen.setResolution(72)
        gen.setTitle(str(title))
        if not painter.begin(gen):
            raise OSError(f"cannot write {path}")
        try:
            render_view(view, painter, target, bgcolor)
        finally:
            painter.end()
        return path
    fmt = _RASTER.get(ext)
    if fmt is None:
        raise ValueError(f"cannot save a figure as '{ext or path}': use .pdf, .svg, .png, .tif, "
                         ".jpg or .bmp")
    s = float(scale)
    img = QtGui.QImage(int(round(w * s)), int(round(h * s)), QtGui.QImage.Format.Format_RGB32)
    img.setDevicePixelRatio(s)          # (the painter works in window pixels, lines scale too)
    img.fill(_qcolor(bgcolor))
    if not painter.begin(img):
        raise OSError(f"cannot draw the figure for {path}")
    try:
        render_view(view, painter, target, bgcolor, scale=s)
    finally:
        painter.end()
    if not img.save(path, fmt):
        raise OSError(f"cannot write {path} (no {fmt} writer, or the folder is not writable)")
    return path


def _fit(page: QtCore.QRectF, w: float, h: float) -> QtCore.QRectF:
    """The largest rectangle of proportions w x h centred in ``page``."""
    k = min(page.width() / w, page.height() / h)
    fw, fh = w * k, h * k
    return QtCore.QRectF(page.x() + (page.width() - fw) / 2, page.y() + (page.height() - fh) / 2,
                         fw, fh)


#: the resolution a printout asks for: one window pixel a point, so that pyqtgraph's lines
#: (cosmetic pens, whose widths are device pixels) print as wide as the window shows them
PRINT_DPI = 72


def print_view(view, printer, bgcolor=None):
    """Print the figure the view ``view`` shows on ``printer`` (a QPrinter the print dialog set
    up): fitted to the printable area of the page, centred -- lines and text stay vectors,
    images keep their pixels. It asks for :data:`PRINT_DPI` (72) device pixels per inch, so
    that a line one window pixel wide prints one point wide, but QPrinter.setResolution is a
    request: macOS's print engine takes the printer's supported resolution nearest to it (300
    or 600 dpi on many printers; one reporting none keeps its own) -- so it is asked for only
    when the printer is not at 72 already (the print dialog's printer starts at the screen's
    resolution, 72 on macOS), and the figure is drawn at the resolution the printer has:
    pyqtgraph's symbol sizes scaled by resolution/72 (its resolutionScale). On a printer that
    keeps another resolution lines print one device pixel per window pixel, thinner than on
    the screen (pens are cosmetic)."""
    from PySide6 import QtPrintSupport
    if printer.resolution() != PRINT_DPI:
        printer.setResolution(PRINT_DPI)
    painter = QtGui.QPainter()
    if not painter.begin(printer):
        raise OSError("cannot start printing (the printer refused the job)")
    try:
        scale = max(int(printer.resolution()), 1) / PRINT_DPI
        page = printer.pageRect(QtPrintSupport.QPrinter.Unit.DevicePixel)
        w, h = _view_size(view)
        render_view(view, painter, _fit(QtCore.QRectF(0, 0, page.width(), page.height()), w, h),
                    bgcolor, scale=scale)
    finally:
        painter.end()


def save_figure(figure, path, *, size=(900, 650), scale=RASTER_SCALE) -> str:
    """Write ``figure`` -- a :class:`~mrpytools.plot.figure.FigureSpec`, or the handle of a
    figure shown in a graph window -- to ``path`` as Save As... does (:func:`save_view`; the
    type by the extension: .pdf, .svg, .png, .tif, .jpg). A FigureSpec is drawn in a graph
    window of ``size`` pixels that is never shown, so a script can save mrPrint's figure
    (``save_figure(mr_print(v, use_default=True, show=False), 'flat.pdf')``). Needs a
    QApplication (made here if there is none; without a display set QT_QPA_PLATFORM=offscreen).
    Returns the path."""
    window = getattr(figure, "window", None)
    if isinstance(window, GraphWindow):
        return window.save_figure(path, scale=scale)
    if not isinstance(figure, FigureSpec):
        raise TypeError(f"save_figure takes a FigureSpec or a figure handle, got "
                        f"{type(figure).__name__}")
    if QtWidgets.QApplication.instance() is None:
        save_figure._app = QtWidgets.QApplication([])      # (kept: Qt needs it alive)
    w = GraphWindow()
    try:
        w.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        w.resize(int(size[0]), int(size[1]))
        w.show()
        w.show_figure(figure, raise_window=False)
        QtWidgets.QApplication.processEvents()
        return w.save_figure(path, scale=scale)
    finally:
        w.close()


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
        self._build_menu()

    def _build_menu(self):
        """The window's File menu, a MATLAB figure's: Save As... (Shift-Cmd-S), Print...
        (Cmd-P), Close Window (Cmd-W), and Quit (Cmd-Q; on macOS in the application menu): the
        application's Quit -- File > Quit of the asking main window (gui/dialogs.py
        request_quit). On macOS the window's menu bar is the screen's while the window is in
        front."""
        m = self.menuBar().addMenu("File")

        def add(text, slot, key):
            a = QtGui.QAction(text, self)
            a.setShortcut(QtGui.QKeySequence(key))
            a.setMenuRole(QtGui.QAction.MenuRole.NoRole)
            a.triggered.connect(slot)
            m.addAction(a)
            return a
        self.save_action = add("Save As...", lambda checked=False: self.save_dialog(),
                               QtGui.QKeySequence.StandardKey.SaveAs)
        self.print_action = add("Print...", lambda checked=False: self.print_dialog(),
                                QtGui.QKeySequence.StandardKey.Print)
        m.addSeparator()
        self.close_action = add("Close Window", lambda checked=False: self.close(),
                                QtGui.QKeySequence.StandardKey.Close)

        def quit_application(checked=False):
            from .dialogs import request_quit
            request_quit()
        m.addSeparator()
        self.quit_action = add("Quit", quit_application, QtGui.QKeySequence.StandardKey.Quit)
        self.quit_action.setMenuRole(QtGui.QAction.MenuRole.QuitRole)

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
        bg = getattr(spec, "bgcolor", None)
        self.layout_widget.setBackground(_rgb(bg) if bg is not None else "w")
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

    # -- printing and saving -----------------------------------------------------------------
    #: the folder Save As... offers first: the last one a figure was saved into (shared by the
    #: graph windows of a session), else the home folder -- not the session's own folder
    last_save_dir = None

    def _bgcolor(self):
        return getattr(self.spec, "bgcolor", None) if self.spec is not None else None

    def _flush(self):
        """Draw a redraw still waiting (a click's or key's), so that what is saved or printed
        is the figure the handle shows."""
        if self._pending is not None and not self._dispatching:
            self._draw_timer.stop()
            self._draw_pending()

    def save_figure(self, path, *, scale=RASTER_SCALE) -> str:
        """Save the figure shown to ``path`` -- PDF, SVG, PNG, TIFF or JPEG by the extension
        (:func:`save_view`). Returns the path."""
        self._flush()
        title = self.spec.name if self.spec is not None else self.windowTitle()
        return save_view(self.layout_widget, path, self._bgcolor(), title=title, scale=scale)

    def save_dialog(self):
        """File > Save As...: a file dialog (PDF, SVG, PNG, TIFF, JPEG; a name without an
        extension takes the chosen type's), then :meth:`save_figure`. Returns the path written,
        or None if cancelled; an error goes to an error dialog."""
        start_dir = GraphWindow.last_save_dir or os.path.expanduser("~")
        name = "".join(c if (c.isalnum() or c in " -_.") else "_" for c in self.windowTitle())
        start = os.path.join(start_dir, (name.strip() or "figure") + ".pdf")
        path, chosen = QtWidgets.QFileDialog.getSaveFileName(self, "Save figure as", start,
                                                             SAVE_FILTERS)
        if not path:
            return None
        if not os.path.splitext(path)[1]:
            ext = chosen.split("*")[1].split(")")[0].split()[0] if "*" in chosen else ".pdf"
            path += ext
        try:
            self.save_figure(path)
        except Exception as e:  # noqa: BLE001
            report_error(e, title="Save figure")
            return None
        GraphWindow.last_save_dir = os.path.dirname(path)
        return path

    def print_to(self, printer):
        """Print the figure shown on ``printer`` (a QPrinter, set up): :func:`print_view`."""
        self._flush()
        print_view(self.layout_widget, printer, self._bgcolor())

    def print_dialog(self) -> bool:
        """File > Print...: Qt's print dialog (macOS's own, whose PDF button saves a PDF too;
        a figure wider than tall starts in landscape), then the figure fitted to the page
        (:meth:`print_to`). Returns True when printed, False if cancelled; an error goes to
        an error dialog. The printer starts at the screen's resolution (ScreenResolution: 72
        dpi on macOS, where a HighResolution printer starts at its highest -- 600 -- and does
        not always take :func:`print_view`'s request for 72): the figure is still drawn as
        vectors, the printing system rasterising them at its own resolution."""
        from PySide6 import QtPrintSupport
        printer = QtPrintSupport.QPrinter(QtPrintSupport.QPrinter.PrinterMode.ScreenResolution)
        printer.setDocName(self.windowTitle())
        w, h = _view_size(self.layout_widget)
        if w > h:
            printer.setPageOrientation(QtGui.QPageLayout.Orientation.Landscape)
        dlg = QtPrintSupport.QPrintDialog(printer, self)
        dlg.setWindowTitle("Print figure")
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return False
        try:
            self.print_to(printer)
        except Exception as e:  # noqa: BLE001
            report_error(e, title="Print figure")
            return False
        return True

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
