"""Figures as data: what a MATLAB plot window shows, and what clicks and keys do to it.

MATLAB code draws into figures -- ``figure``/``subplot``/``plot``/``image``/``imagesc``/
``title``/``hline``/``text`` -- and makes them interactive with callbacks
(``WindowButtonDownFcn``, ``KeyPressFcn``). Here a plot function returns a :class:`FigureSpec`
instead: a grid of :class:`Panel` s holding :class:`Trace` s, an :class:`Image`, :class:`Text` s
and reference lines, plus optional handlers that turn a click or a key into a new FigureSpec.
Every number is computed when the spec is built, so plots are tested without Qt; a plotting
back end only draws (gui/graphwindow.py draws with pyqtgraph). A spec is shown with
``mlr.ui.show_figure(spec)`` (core/ui.py), which returns a handle with ``update(spec)``,
``close()`` and ``on_close(fn)``.

Coordinates are MATLAB's: a panel's x and y are its data units. An image puts the centre of
pixel (row r, column c) at x = c, y = r (``xdata``/``ydata`` move it), so it spans 0.5 ... ncols
+ 0.5; ``ydir`` 'reverse' (what ``image``/``imagesc`` give a new axes) draws row 1 at the top,
'normal' at the bottom. A click handler gets the same coordinates as MATLAB's ``CurrentPoint``.

Interaction, as plain functions (they are given the state they need by closure)::

    def on_click(panel_index, x, y, modifiers):  # index into spec.panels; data coordinates
        ...                                      # modifiers: a frozenset of MODIFIERS
        return new_spec                          # or None: nothing changes
    def on_key(key):                             # 'left', 'right', 'up', 'down', 'escape',
        return new_spec                          # 'enter', ... or the character typed
    FigureSpec(..., on_click=on_click, on_key=on_key)

:func:`dispatch_click` / :func:`dispatch_key` call them (the window does, on mouse and key
events; tests call them directly). ``on_move`` (same arguments as ``on_click`` without the
modifiers) is for cursors that follow the mouse; the window calls it at most ~30 times a second.

A handler that changes only some panels may put the unchanged :class:`Panel` objects themselves
into the spec it returns: a window redraws only the panels that are not the very objects it
shows already (a cursor that follows the mouse then redraws one panel, not the figure). A panel
shown is therefore never modified in place -- build a new one (``dataclasses.replace``). A
panel whose only change is its cursors (``Panel.cursors``, a copy made with
:func:`with_cursors`) is not even redrawn: the window moves those lines in place, as MATLAB
code moves a line with ``set(h,'XData',...)``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

__all__ = ["Trace", "Panel", "FigureSpec", "Image", "Text", "Colorbar", "MODIFIERS", "KEYS",
           "BLACK", "RED", "GREEN", "GRAY", "CYAN", "MATLAB_COLORS", "COLORBAR_LOCATIONS",
           "TRACE_STYLES", "LINE_STYLES", "colormap", "image_rgb", "image_rgb8", "image_extent",
           "panel_ydir", "colorbar_scale", "colorbar_colors", "fill_polygons", "same_layout",
           "with_cursors", "cursors_only", "normalize_modifiers", "dispatch_click",
           "dispatch_key", "dispatch_move", "auto_clim"]

#: The modifier names a click handler may get: keys held (Qt's Control is the Command key on
#: macOS, Meta the Control key), the right mouse button, a double click.
MODIFIERS = ("shift", "control", "alt", "meta", "right", "double")
#: The named keys a key handler may get; any other key arrives as the character typed.
KEYS = ("left", "right", "up", "down", "escape", "enter", "backspace", "delete", "tab", "space",
        "home", "end", "pageup", "pagedown")

BLACK, RED, GREEN, GRAY, CYAN = (0, 0, 0), (1, 0, 0), (0, 0.5, 0), (.5, .5, .5), (0, 1, 1)
#: MATLAB's colour letters in line specs ('k.-', 'ro', 'c.-').
MATLAB_COLORS = {"k": (0.0, 0.0, 0.0), "r": (1.0, 0.0, 0.0), "g": (0.0, 1.0, 0.0),
                 "b": (0.0, 0.0, 1.0), "c": (0.0, 1.0, 1.0), "m": (1.0, 0.0, 1.0),
                 "y": (1.0, 1.0, 0.0), "w": (1.0, 1.0, 1.0)}


#: The styles a :class:`Trace` may have.
TRACE_STYLES = ("line", "points", "linepoints", "circles", "bars", "fill")
#: MATLAB's line styles (LineStyle): solid, dashed, dotted, dash-dot.
LINE_STYLES = ("-", "--", ":", "-.")


# ----------------------------------------------------------------------------------------------
# the description
# ----------------------------------------------------------------------------------------------
@dataclass
class Trace:
    """One plotted series. ``style``: 'line' | 'points' | 'linepoints' ('k.-') | 'circles'
    ('ro', 'go') | 'bars' | 'fill'; ``color`` an RGB tuple 0-1; ``err`` optional symmetric
    error-bar half height; ``symbol`` a MATLAB marker character ('o', 'v', '^', 's', ...);
    ``label`` its legend entry. For 'bars', ``width`` is the bar width in x units.

    'fill' is MATLAB's ``fill`` / ``patch``: ``x`` / ``y`` are the vertices of one or more
    polygons, NaN-separated (as several boxes in one 'line' trace, plot/spikes.py
    ``box_trace``), each closed whether or not its first vertex is repeated at its end
    (:func:`fill_polygons` gives them). The polygons are filled in ``color`` -- the polygons of
    one trace as one shape, their union -- and drawn in the trace's order with the other traces
    (MATLAB's 'childorder': a later trace on top). ``edgecolor`` is MATLAB's EdgeColor: None
    (the default) draws no edge -- 'EdgeColor','none', what plotStims' patches have -- an RGB
    tuple outlines each polygon, ``width`` pixels wide (MATLAB's LineWidth) and opaque (its
    EdgeAlpha 1). A port of a plain ``fill(x, y, c)`` gives ``edgecolor=BLACK``, MATLAB's
    default. ``err`` and ``symbol`` do not apply to it.

    ``alpha`` (0-1, default 1) is the opacity of what the trace draws in ``color``: a 'fill'
    trace's face (MATLAB's FaceAlpha) or a 'bars' trace's bars (their black edges stay opaque),
    the lines, markers and error bars of the other styles. ``linestyle`` is MATLAB's LineStyle
    ('-', '--', ':', '-.'; :data:`LINE_STYLES`) of a 'line' or 'linepoints' trace's line and of
    a 'fill' trace's edge ('--r' is ``Trace(x, y, 'line', RED, linestyle='--')``).

    The markers of a 'points' or 'linepoints' trace are filled and outlined in ``color``
    unless ``markerfacecolor`` (MATLAB's MarkerFaceColor) or ``edgecolor`` (its MarkerEdgeColor,
    the outline ``width`` pixels wide: MATLAB's LineWidth draws a line's marker edges too) gives
    an RGB triple: a line with ``'Marker','o','MarkerFaceColor',c,'MarkerEdgeColor','k'`` is
    ``Trace(x, y, 'linepoints', color, symbol='o', markerfacecolor=c, edgecolor=BLACK)``, and
    its legend entry shows the line and the marker so."""
    x: np.ndarray
    y: np.ndarray
    style: str = "line"
    color: tuple = (0.0, 0.0, 0.0)
    width: float = 1.0
    err: np.ndarray | None = None
    symbol: str | None = None
    label: str = ""
    alpha: float = 1.0
    edgecolor: tuple | None = None
    linestyle: str = "-"
    markerfacecolor: tuple | None = None

    def __post_init__(self):
        try:
            alpha = float(self.alpha)
        except (TypeError, ValueError):
            raise ValueError(f"a trace's alpha is a number from 0 to 1, got {self.alpha!r}") \
                from None
        if not 0.0 <= alpha <= 1.0:                # (NaN fails the test too)
            raise ValueError(f"a trace's alpha is a number from 0 to 1, got {self.alpha!r}")
        self.alpha = alpha
        if self.linestyle not in LINE_STYLES:
            raise ValueError(f"a trace's linestyle is one of {LINE_STYLES}, got "
                             f"{self.linestyle!r}")
        for name in ("edgecolor", "markerfacecolor"):
            value = getattr(self, name)
            if value is not None:
                c = tuple(float(v) for v in np.ravel(np.asarray(value, dtype=float)))
                if len(c) != 3:
                    raise ValueError(f"{name} is None or an RGB triple, got {value!r}")
                setattr(self, name, c)
        if self.style == "fill":
            if np.shape(np.ravel(self.x)) != np.shape(np.ravel(self.y)):
                raise ValueError(f"a 'fill' trace has as many x as y values, got "
                                 f"{np.size(self.x)} and {np.size(self.y)}")
            if self.err is not None:
                raise ValueError("a 'fill' trace has no error bars")


@dataclass
class Image:
    """What MATLAB's ``image`` / ``imagesc`` put in an axes.

    * ``data``: rows x cols values, or rows x cols x 3 true colour (0-1 floats, or uint8).
    * ``cmap``: a colormap name ('gray', 'hot', 'jet', an mrTools colormap function, ...;
      :func:`colormap`) or an N x 3 array. Unused for true colour.
    * ``clim``: imagesc's colour limits (``caxis``); None: MATLAB's automatic limits
      (:func:`auto_clim`: the data's finite min and max; for constant data ``c`` the limits
      ``c - 1 ... c + 1``, so a constant image takes the colormap's middle colour, as MATLAB
      draws it -- the user's decision of 2026-12-01; before, the port drew it in the first
      colour).
    * ``direct``: ``image``'s direct mapping -- value v is colormap row ``floor(v)`` (1-based,
      clamped to the colormap) -- instead of scaling between the limits.
    * ``xdata`` / ``ydata``: the centres of the first and last column / row (MATLAB's XData /
      YData); None: 1 and ncols / nrows.
    * ``n_colors``: the length of a named colormap.
    """
    data: np.ndarray
    cmap: Any = "gray"
    clim: tuple | None = None
    direct: bool = False
    xdata: tuple | None = None
    ydata: tuple | None = None
    n_colors: int = 256


@dataclass
class Text:
    """MATLAB ``text(x, y, string)`` in a panel's data coordinates (MATLAB's defaults:
    horizontally left-aligned, vertically centred on y). As MATLAB's text (Clipping 'off'), it
    is not clipped to the axes: a text may reach beyond them (getGlmEVParamsGUI's design-matrix
    labels hang below the axes).

    ``rotation``: degrees counter-clockwise (MATLAB's Rotation), about (x, y); ``halign`` and
    ``valign`` place the text's own box on (x, y) before it turns, as MATLAB's
    HorizontalAlignment / VerticalAlignment do -- ``Text(x, y, s, halign='right', valign='top',
    rotation=45)`` hangs down to the left of (x, y), its top right corner on it.

    ``parts``: ``[(string, color), ...]`` -- one line in several colours, drawn one after the
    other from (x, y) (what a row of MATLAB ``text`` calls placed side by side by their extents
    draws, e.g. mlrSpikeDetector's coloured slice numbers); ``text`` is then their
    concatenation (filled in when left empty) and ``color`` is unused.

    ``edgecolor`` / ``backgroundcolor``: MATLAB's EdgeColor and BackgroundColor -- a box
    around the text, outlined and filled in these colours (None: no outline / no fill, MATLAB's
    'none'); ``fontsize``: MATLAB's FontSize in points (None: the window's default). mrPrint's
    ROI labels are boxed so (plot/mrprint.py)."""
    x: float
    y: float
    text: str = ""
    color: tuple = (0.0, 0.0, 0.0)
    halign: str = "left"            # 'left' | 'center' | 'right'
    valign: str = "middle"          # 'top' | 'middle' | 'bottom'
    parts: list = field(default_factory=list)
    rotation: float = 0.0           # degrees, counter-clockwise (MATLAB's Rotation)
    edgecolor: tuple | None = None
    backgroundcolor: tuple | None = None
    fontsize: float | None = None

    def __post_init__(self):
        if self.parts:
            self.parts = [(str(s), tuple(c)) for s, c in self.parts]
            if not self.text:
                self.text = "".join(s for s, _ in self.parts)
        try:
            rotation = float(self.rotation)
        except (TypeError, ValueError):
            raise ValueError(f"a text's rotation is a number of degrees, got "
                             f"{self.rotation!r}") from None
        if not np.isfinite(rotation):
            raise ValueError(f"a text's rotation is a number of degrees, got {self.rotation!r}")
        self.rotation = rotation
        for name in ("edgecolor", "backgroundcolor"):
            setattr(self, name, _rgb_or_none(getattr(self, name), name))
        if self.fontsize is not None:
            size = float(self.fontsize)
            if not (np.isfinite(size) and size > 0):
                raise ValueError(f"a text's fontsize is a positive number, got "
                                 f"{self.fontsize!r}")
            self.fontsize = size


def _rgb_or_none(value, name):
    """``value`` as an RGB tuple of floats, or None; ValueError for anything else."""
    if value is None:
        return None
    c = tuple(float(v) for v in np.ravel(np.asarray(value, dtype=float)))
    if len(c) != 3:
        raise ValueError(f"{name} is None or an RGB triple, got {value!r}")
    return c


#: Where MATLAB's ``colorbar(..., 'location', loc)`` may put a colorbar (the outside ones).
COLORBAR_LOCATIONS = ("eastoutside", "westoutside", "southoutside", "northoutside")


@dataclass
class Colorbar:
    """MATLAB's ``colorbar`` for a panel's :class:`Image`: its colormap as a strip beside the
    axes, with the values as ticks (:func:`colorbar_scale`).

    * ``location``: 'eastoutside' (MATLAB's default: a vertical bar to the right of the axes),
      'westoutside', 'southoutside' (a horizontal bar under them) or 'northoutside';
    * ``label``: its label (``set(get(h,'XLabel'),'string',...)``, ``h.Label.String``).

    A colorbar may also show a colormap of its own -- MATLAB's ``colormap(cmap); colorbar`` on
    an axes whose image is true colour (mrPrint's): ``cmap`` an N x 3 array (or a colormap name)
    over the value range ``limits`` (default (0, 1): the CLim of such an axes); without
    ``cmap`` the bar shows the panel image's colormap and range. ``ticks`` (positions in the
    bar's values) with ``ticklabels`` (strings; None: the positions) replace the automatic
    ticks -- a tick outside the range is not drawn, as in MATLAB; [] draws none. ``title``:
    MATLAB's colorbar Title (a text above the bar), ``title_size`` its FontSize in points;
    ``color``: MATLAB's Color (XColor/YColor) -- the bar's outline, ticks and tick labels, its
    label and title (None: the window's default, black)."""
    location: str = "eastoutside"
    label: str = ""
    cmap: Any = None
    limits: tuple | None = None
    ticks: list | None = None
    ticklabels: list | None = None
    title: str = ""
    title_size: float | None = None
    color: tuple | None = None

    def __post_init__(self):
        if self.location not in COLORBAR_LOCATIONS:
            raise ValueError(f"colorbar location: one of {COLORBAR_LOCATIONS}, "
                             f"got {self.location!r}")
        self.color = _rgb_or_none(self.color, "a colorbar's color")
        if self.limits is not None:
            lo, hi = (float(v) for v in np.ravel(np.asarray(self.limits, dtype=float)))
            if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
                raise ValueError(f"a colorbar's limits are (lo, hi) with lo < hi, got "
                                 f"{self.limits!r}")
            self.limits = (lo, hi)
        if self.ticks is not None:
            self.ticks = [float(t) for t in np.ravel(np.asarray(self.ticks, dtype=float))]
            if self.ticklabels is not None:
                self.ticklabels = [str(s) for s in self.ticklabels]
                if len(self.ticklabels) != len(self.ticks):
                    raise ValueError(f"a colorbar has a label per tick: {len(self.ticks)} "
                                     f"ticks, {len(self.ticklabels)} labels")
        elif self.ticklabels is not None:
            raise ValueError("a colorbar's ticklabels need its ticks")


@dataclass
class Panel:
    """A subplot at ``(row, col)`` (0-based) spanning ``rowspan`` x ``colspan`` cells of the
    figure grid.

    * ``xlim`` / ``ylim``: the axis limits; None: the x range tight to the traces (axis tight),
      y automatic -- ``xlim`` set and ``ylim`` None leaves y automatic too.
    * ``vlines`` / ``hlines``: reference lines across the panel, ``(position, color)`` or
      ``(position, color, linestyle)`` with a MATLAB line style ('-', ':', '--', '-.'; default
      '-' for vlines, ':' for hlines, as MATLAB's ``hline``); a vline may instead carry a
      legend label as its third element (the eventRelatedPlot convention). Reference lines do not
      widen the automatic range, so MATLAB's ``hline(0)`` shows only when 0 is in the range.
    * ``image``: an :class:`Image` under the traces (traces then draw in its coordinates, as
      ``hold on; plot(...)`` on an image); ``ydir``: 'reverse' (row 1 / small y at the top) or
      'normal'; None: 'reverse' with an image (what ``image`` sets), 'normal' otherwise.
    * ``equal``: one data unit is as long on both axes (``axis equal`` / ``axis image``);
      ``axis_off``: no axes, ticks or labels (``axis off``; the title stays).
    * ``texts``: :class:`Text` s; ``legend``: show the traces' labels.
    * ``tag``: a name for the panel, so that a click handler can tell panels apart.
    * ``colorbar``: a :class:`Colorbar` for the panel's image (MATLAB's ``colorbar``; it takes
      its room from the panel's cell); None: none.
    * ``cursors``: :class:`Trace` s drawn on top of everything else that follow the mouse or
      the keys (MATLAB's lines moved with ``set(h,'XData',...)``: mlrSpikeDetector's time-series
      cursor and magenta box). Give a panel new cursors with :func:`with_cursors`: a window then
      moves them in place instead of redrawing the panel.
    * ``title_color``: the title's colour (MATLAB's ``set(title(...),'Color',c)``; None: black).
    """
    row: int
    col: int
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""
    traces: list = field(default_factory=list)
    xlim: tuple | None = None          # None: tight to the data
    xticks: list | None = None
    xgrid: bool = False
    vlines: list = field(default_factory=list)   # [(x, color)] or [(x, color, label)]
    rowspan: int = 1
    colspan: int = 1
    legend: bool = False
    ylim: tuple | None = None
    hlines: list = field(default_factory=list)   # [(y, color)] or [(y, color, linestyle)]
    image: Optional[Image] = None
    ydir: str | None = None
    equal: bool = False
    axis_off: bool = False
    texts: list = field(default_factory=list)
    tag: str = ""
    colorbar: Optional[Colorbar] = None
    cursors: list = field(default_factory=list)
    xticklabels: list | None = None    # MATLAB's XTickLabel, one per xtick (None: the values)
    title_color: tuple | None = None
    yticks: list | None = None         # MATLAB's YTick ([]: none -- set(a,'YTickLabel',''))
    yticklabels: list | None = None    # MATLAB's YTickLabel, one per ytick (None: the values)
    # the panel this one was made from by with_cursors (everything but the cursors shared)
    _shared: Any = field(default=None, init=False, repr=False, compare=False)


def with_cursors(panel: Panel, cursors) -> Panel:
    """A copy of ``panel`` with other ``cursors`` (a list of :class:`Trace`) and everything else
    the same objects: a window showing ``panel`` -- or another copy of it made here -- moves the
    cursors instead of redrawing the panel (:func:`cursors_only`). Build the rest of the panel
    once and keep it; a panel shown is never modified in place."""
    out = dataclasses.replace(panel, cursors=list(cursors))
    out._shared = panel._shared if panel._shared is not None else panel
    return out


def cursors_only(old: Panel, new: Panel) -> bool:
    """True when ``new`` differs from ``old`` only in its cursors: both made from the same panel
    by :func:`with_cursors` (or ``new`` from ``old`` itself)."""
    if old is None or new is None or new is old:
        return False
    base = old._shared if old._shared is not None else old
    return new._shared is base


@dataclass
class FigureSpec:
    """A figure: ``name`` (the window title, MATLAB's figure 'name'), an ``nrows`` x ``ncols``
    grid of :class:`Panel` s, ``font_size`` for the titles (None: the window's default), and
    optional handlers (see the module docstring): ``on_click(panel_index, x, y, modifiers)``,
    ``on_key(key)`` and ``on_move(panel_index, x, y)``, each returning a new FigureSpec or None
    (unchanged). ``bgcolor``: the figure's colour (MATLAB's ``set(f,'color',c)``; None: white),
    which a printout or a saved file has too."""
    name: str
    nrows: int
    ncols: int
    panels: list = field(default_factory=list)
    font_size: int | None = None
    on_click: Optional[Callable] = None
    on_key: Optional[Callable] = None
    on_move: Optional[Callable] = None
    bgcolor: tuple | None = None

    def __post_init__(self):
        self.bgcolor = _rgb_or_none(self.bgcolor, "a figure's bgcolor")

    @property
    def interactive(self) -> bool:
        """True when the figure reacts to clicks, keys or mouse moves."""
        return any(f is not None for f in (self.on_click, self.on_key, self.on_move))

    def panel(self, tag):
        """The (first) panel tagged ``tag``, or None."""
        return next((p for p in self.panels if p.tag == tag), None)


# ----------------------------------------------------------------------------------------------
# images
# ----------------------------------------------------------------------------------------------
_MLAB_COLORMAPS = ("gray", "hot", "jet", "hsv", "cool", "copper", "bone", "pink", "flag")


def colormap(cmap, n: int = 256) -> np.ndarray:
    """An N x 3 colormap: MATLAB's ``gray(n)``, ``hot(n)``, ``jet(n)``, ``hsv``, ``cool``,
    ``copper``, ``bone``, ``pink``, ``flag`` (mlab's exact formulas), an mrTools colormap function
    by name (core/colormaps.py: ``eval([name '(' n ')'])``), or an array passed through."""
    if not isinstance(cmap, str):
        a = np.asarray(cmap, dtype=float)
        if a.ndim != 2 or a.shape[1] != 3 or a.shape[0] < 1:
            raise ValueError(f"a colormap is an N x 3 array, got shape {a.shape}")
        return a
    from .. import mlab
    if cmap in _MLAB_COLORMAPS:
        return getattr(mlab, cmap)(int(n))
    from ..core.colormaps import eval_colormap
    return eval_colormap(cmap, int(n))


def image_rgb(img: Image) -> np.ndarray:
    """The rows x cols x 3 colours (0-1 floats) MATLAB draws for ``img``.

    True colour: as given (uint8 divided by 255), clipped to 0-1. Direct mapping (``image``):
    row ``floor(v)`` of the colormap, clamped to 1 ... N. Scaled (``imagesc``): row
    ``fix((v - cmin) / (cmax - cmin) * N) + 1``, clamped -- MATLAB's caxis rule, so cmax itself
    takes the last colour. NaN and -Inf take the first colour and +Inf the last, as in MATLAB
    (the clamped index); a constant image (cmin = cmax) takes the first colour everywhere (+Inf
    still the last). A window draws :func:`image_rgb8` instead: the same rows, 3 bytes a pixel."""
    d = np.asarray(img.data)
    if d.ndim == 3 and d.shape[2] == 3:
        if d.dtype == np.uint8:
            return d.astype(float) / 255.0
        return np.clip(np.nan_to_num(d.astype(float), nan=0.0), 0.0, 1.0)
    return _mapped(img, d, lambda cmap: cmap)


def image_rgb8(img: Image) -> np.ndarray:
    """:func:`image_rgb` as a window draws it: rows x cols x 3 uint8, each colour
    ``round(255*c)`` -- the colormap is rounded once into a lookup table that the colour
    indices select, block by block, so the image costs 3 bytes a pixel instead of image_rgb's
    24 and its temporaries stay a few MB (a 1560 x 1560 montage of a 7T scan: 7 MB, not 170;
    every frame of a montage movie is one such image)."""
    d = np.asarray(img.data)
    if d.ndim == 3 and d.shape[2] == 3:
        if d.dtype == np.uint8:
            return d
        return np.round(255 * np.clip(np.nan_to_num(d.astype(float), nan=0.0), 0.0,
                                      1.0)).astype(np.uint8)
    return _mapped(img, d, lambda cmap: np.round(255 * np.clip(cmap, 0.0, 1.0)).astype(np.uint8))


_BLOCK = 1 << 20                # pixels mapped to colours at a time


def _row_blocks(nrows, ncols):
    step = max(1, _BLOCK // max(int(ncols), 1))
    for r0 in range(0, int(nrows), step):
        yield slice(r0, min(r0 + step, int(nrows)))


def _mapped(img, d, table):
    """The rows x cols x 3 colours of a colormapped image: ``table(cmap)`` (float or uint8
    rows) indexed by :func:`_colour_rows`, one block of rows at a time."""
    if d.ndim != 2:
        raise ValueError(f"an image is rows x cols or rows x cols x 3, got shape {d.shape}")
    cmap = colormap(img.cmap, img.n_colors)
    lut = table(cmap)
    lo = hi = None
    if not img.direct:
        lo, hi = img.clim if img.clim is not None else auto_clim(d)
        lo, hi = float(lo), float(hi)
    out = np.empty(d.shape + (3,), dtype=lut.dtype)
    for rows in _row_blocks(d.shape[0], d.shape[1]):
        out[rows] = lut[_colour_rows(d[rows], img.direct, cmap.shape[0], lo, hi)]
    return out


def _colour_rows(v, direct, m, lo, hi) -> np.ndarray:
    """0-based colormap rows of the values ``v``: ``floor(v)`` (direct) or
    ``fix((v-lo)/(hi-lo)*m) + 1`` (scaled), clamped to 1 ... m -- so +Inf takes the last
    colour -- and NaN the first."""
    v = np.asarray(v, dtype=float)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        if direct:
            k = np.floor(v)
        elif hi > lo:
            k = np.trunc((v - lo) / (hi - lo) * m) + 1    # MATLAB fix (np.fix: deprecated)
        else:                                       # a constant image: the first colour ...
            k = np.where(v == np.inf, float(m), 1.0)    # ... but +Inf (clamped) the last
    k[np.isnan(k)] = 1
    np.clip(k, 1, m, out=k)
    k -= 1
    return k.astype(np.intp)


def _data_limits(v):
    """The finite minimum and maximum of ``v`` (0 and 1 when nothing is finite), by blocks."""
    v = np.asarray(v)
    flat = v.reshape(v.shape[0], -1) if v.ndim >= 2 else v.reshape(1, -1)
    lo, hi = np.inf, -np.inf
    for rows in _row_blocks(flat.shape[0], flat.shape[1]):
        b = np.asarray(flat[rows], dtype=float)
        f = b[np.isfinite(b)]
        if f.size:
            lo, hi = min(lo, float(f.min())), max(hi, float(f.max()))
    if lo > hi:
        return 0.0, 1.0
    return lo, hi


def auto_clim(data) -> tuple:
    """MATLAB's automatic colour limits of a scaled image -- an axes' CLim in CLimMode 'auto',
    what ``imagesc(C)`` leaves: the finite minimum and maximum of ``data``; for constant data
    ``c``, ``(c - 1, c + 1)`` (MATLAB R2025b: CLim [6 8], [-1 1] and [-3.5 -1.5] for constant 7,
    0 and -2.5 -- validation/mraligndisplay_check.m part D), so a constant image takes the
    colormap's middle colour, row ``fix(N/2) + 1`` (gray(256): 0.502); (0, 1) when nothing is
    finite. What every scaled image without a ``clim`` is drawn with (``Image(clim=None)``)."""
    lo, hi = _data_limits(data)
    if lo == hi:
        return lo - 1.0, hi + 1.0
    return lo, hi


def image_extent(img: Image) -> tuple:
    """``(xmin, xmax, ymin, ymax)`` of the area the image covers: half a pixel beyond the
    centres of its first and last columns and rows (MATLAB's image extent; 0.5 ... ncols + 0.5
    by default)."""
    d = np.asarray(img.data)
    nrows, ncols = d.shape[0], d.shape[1]

    def edges(span, n):
        a, b = (1.0, float(n)) if span is None else (float(span[0]), float(span[1]))
        step = (b - a) / (n - 1) if n > 1 else 1.0
        return a - step / 2, b + step / 2
    x0, x1 = edges(img.xdata, ncols)
    y0, y1 = edges(img.ydata, nrows)
    return x0, x1, y0, y1


def panel_ydir(panel: Panel) -> str:
    """'reverse' or 'normal': the panel's ``ydir``, by default 'reverse' when it shows an image
    (MATLAB's ``image`` sets YDir reverse on a new axes) and 'normal' otherwise."""
    if panel.ydir is not None:
        if panel.ydir not in ("normal", "reverse"):
            raise ValueError(f"ydir is 'normal' or 'reverse', got {panel.ydir!r}")
        return panel.ydir
    return "reverse" if panel.image is not None else "normal"


def colorbar_scale(img: Image) -> tuple:
    """``(lo, hi, colors)``: the value range the colorbar of ``img`` spans and its N x 3 colours,
    lowest value first. A scaled image (imagesc): its colour limits -- ``clim``, or MATLAB's
    automatic limits as :func:`image_rgb` takes them (:func:`auto_clim`: the data's finite range;
    a constant image's ``c - 1 ... c + 1``) -- each colour covering (hi - lo)/N; a direct image
    (``image``): the colormap rows, 1 ... N + 1 (colour k covers [k, k + 1), as MATLAB's colorbar
    shows a direct mapping). Equal limits given as ``clim`` are widened to lo ... lo + 1.
    ValueError for a true-colour image, which has no colormap."""
    d = np.asarray(img.data)
    if d.ndim == 3:
        raise ValueError("a true-colour image has no colorbar")
    cmap = colormap(img.cmap, img.n_colors)
    if img.direct:
        return 1.0, float(cmap.shape[0] + 1), cmap
    lo, hi = img.clim if img.clim is not None else auto_clim(d)
    lo, hi = float(lo), float(hi)
    if not hi > lo:
        hi = lo + 1.0
    return lo, hi, cmap


def colorbar_colors(panel: Panel) -> tuple:
    """``(lo, hi, colors)`` the colorbar of ``panel`` shows: its own ``cmap`` over its
    ``limits`` ((0, 1) by default) when it has one, otherwise the panel image's
    :func:`colorbar_scale`. ValueError when there is neither (a true-colour image and a
    colorbar without a colormap)."""
    cb = panel.colorbar
    if cb is not None and cb.cmap is not None:
        lo, hi = cb.limits if cb.limits is not None else (0.0, 1.0)
        return float(lo), float(hi), colormap(cb.cmap)
    if panel.image is None:
        raise ValueError("a colorbar needs a colormap or an image")
    return colorbar_scale(panel.image)


# ----------------------------------------------------------------------------------------------
# filled polygons
# ----------------------------------------------------------------------------------------------
def fill_polygons(trace: Trace, *, counterclockwise: bool = False) -> list:
    """The polygons a 'fill' :class:`Trace` fills: its vertices split where x or y is not finite
    (NaN), as ``(x, y)`` pairs of float arrays in the trace's order. A polygon whose last vertex
    repeats its first loses that repeat (a window closes every polygon, as MATLAB's patch closes
    its faces); a run of fewer than two vertices is no polygon. ``counterclockwise``: each
    polygon's vertices in counter-clockwise order (y up; reversed when its signed area is
    negative) -- all turning the same way, they fill their union under the non-zero winding
    rule, the way a window fills the polygons of one trace."""
    x = np.ravel(np.asarray(trace.x, dtype=float))
    y = np.ravel(np.asarray(trace.y, dtype=float))
    if x.shape != y.shape:
        raise ValueError(f"a 'fill' trace has as many x as y values, got {x.size} and {y.size}")
    breaks = np.flatnonzero(~(np.isfinite(x) & np.isfinite(y)))
    out = []
    for start, stop in zip(np.r_[0, breaks + 1], np.r_[breaks, x.size]):
        px, py = x[start:stop], y[start:stop]
        if px.size > 2 and px[-1] == px[0] and py[-1] == py[0]:
            px, py = px[:-1], py[:-1]              # the closing repeat of the first vertex
        if px.size < 2:
            continue
        if counterclockwise and _signed_area(px, py) < 0:
            px, py = px[::-1], py[::-1]
        out.append((px.copy(), py.copy()))
    return out


def _signed_area(x, y) -> float:
    """The shoelace area of the polygon (x, y): positive when its vertices turn
    counter-clockwise (y up)."""
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def same_layout(a: FigureSpec, b: FigureSpec) -> bool:
    """True when ``b`` puts as many panels as ``a`` in the same cells of the same grid (and with
    the same title font): a window that shows ``a`` can then show ``b`` by redrawing only the
    panels of ``b`` that are not the very objects of ``a`` (module docstring)."""
    if a is None or b is None:
        return False
    if (a.nrows, a.ncols, a.font_size, len(a.panels)) != (b.nrows, b.ncols, b.font_size,
                                                          len(b.panels)):
        return False
    return all((p.row, p.col, p.rowspan, p.colspan) == (q.row, q.col, q.rowspan, q.colspan)
               for p, q in zip(a.panels, b.panels))


# ----------------------------------------------------------------------------------------------
# interaction
# ----------------------------------------------------------------------------------------------
def normalize_modifiers(modifiers) -> frozenset:
    """``modifiers`` (an iterable of names, or one name) as a frozenset of :data:`MODIFIERS`;
    ValueError for an unknown name."""
    if modifiers is None:
        return frozenset()
    if isinstance(modifiers, str):
        modifiers = (modifiers,)
    out = frozenset(str(m).lower() for m in modifiers)
    bad = out - set(MODIFIERS)
    if bad:
        raise ValueError(f"unknown modifier(s) {sorted(bad)}; expected some of {MODIFIERS}")
    return out


def _checked(spec, result, what):
    if result is not None and not isinstance(result, FigureSpec):
        raise TypeError(f"({spec.name} {what}) a handler returns a FigureSpec or None, "
                        f"got {type(result).__name__}")
    return result


def dispatch_click(spec: FigureSpec, panel_index: int, x: float, y: float, modifiers=()):
    """Call ``spec.on_click(panel_index, x, y, modifiers)``: the new FigureSpec, or None when
    the figure has no click handler or the handler changes nothing."""
    if spec is None or spec.on_click is None:
        return None
    return _checked(spec, spec.on_click(int(panel_index), float(x), float(y),
                                        normalize_modifiers(modifiers)), "on_click")


def dispatch_key(spec: FigureSpec, key: str):
    """Call ``spec.on_key(key)``: the new FigureSpec or None."""
    if spec is None or spec.on_key is None:
        return None
    if not isinstance(key, str) or not key:
        raise ValueError(f"a key is a non-empty string, got {key!r}")
    return _checked(spec, spec.on_key(key), "on_key")


def dispatch_move(spec: FigureSpec, panel_index: int, x: float, y: float):
    """Call ``spec.on_move(panel_index, x, y)``: the new FigureSpec or None."""
    if spec is None or spec.on_move is None:
        return None
    return _checked(spec, spec.on_move(int(panel_index), float(x), float(y)), "on_move")
