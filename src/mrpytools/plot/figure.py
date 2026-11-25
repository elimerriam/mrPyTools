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
shown is therefore never modified in place -- build a new one (``dataclasses.replace``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

__all__ = ["Trace", "Panel", "FigureSpec", "Image", "Text", "Colorbar", "MODIFIERS", "KEYS",
           "BLACK", "RED", "GREEN", "GRAY", "CYAN", "MATLAB_COLORS", "COLORBAR_LOCATIONS",
           "colormap", "image_rgb", "image_extent", "panel_ydir", "colorbar_scale",
           "same_layout", "normalize_modifiers", "dispatch_click", "dispatch_key",
           "dispatch_move"]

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


# ----------------------------------------------------------------------------------------------
# the description
# ----------------------------------------------------------------------------------------------
@dataclass
class Trace:
    """One plotted series. ``style``: 'line' | 'points' | 'linepoints' ('k.-') | 'circles'
    ('ro', 'go') | 'bars'; ``color`` an RGB tuple 0-1; ``err`` optional symmetric error-bar half
    height; ``symbol`` a MATLAB marker character ('o', 'v', '^', 's', ...); ``label`` its legend
    entry. For 'bars', ``width`` is the bar width in x units."""
    x: np.ndarray
    y: np.ndarray
    style: str = "line"
    color: tuple = (0.0, 0.0, 0.0)
    width: float = 1.0
    err: np.ndarray | None = None
    symbol: str | None = None
    label: str = ""


@dataclass
class Image:
    """What MATLAB's ``image`` / ``imagesc`` put in an axes.

    * ``data``: rows x cols values, or rows x cols x 3 true colour (0-1 floats, or uint8).
    * ``cmap``: a colormap name ('gray', 'hot', 'jet', an mrTools colormap function, ...;
      :func:`colormap`) or an N x 3 array. Unused for true colour.
    * ``clim``: imagesc's colour limits (``caxis``); None: the data's finite min and max.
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
    horizontally left-aligned, vertically centred on y).

    ``parts``: ``[(string, color), ...]`` -- one line in several colours, drawn one after the
    other from (x, y) (what a row of MATLAB ``text`` calls placed side by side by their extents
    draws, e.g. mlrSpikeDetector's coloured slice numbers); ``text`` is then their
    concatenation (filled in when left empty) and ``color`` is unused."""
    x: float
    y: float
    text: str = ""
    color: tuple = (0.0, 0.0, 0.0)
    halign: str = "left"            # 'left' | 'center' | 'right'
    valign: str = "middle"          # 'top' | 'middle' | 'bottom'
    parts: list = field(default_factory=list)

    def __post_init__(self):
        if self.parts:
            self.parts = [(str(s), tuple(c)) for s, c in self.parts]
            if not self.text:
                self.text = "".join(s for s, _ in self.parts)


#: Where MATLAB's ``colorbar(..., 'location', loc)`` may put a colorbar (the outside ones).
COLORBAR_LOCATIONS = ("eastoutside", "westoutside", "southoutside", "northoutside")


@dataclass
class Colorbar:
    """MATLAB's ``colorbar`` for a panel's :class:`Image`: its colormap as a strip beside the
    axes, with the values as ticks (:func:`colorbar_scale`).

    * ``location``: 'eastoutside' (MATLAB's default: a vertical bar to the right of the axes),
      'westoutside', 'southoutside' (a horizontal bar under them) or 'northoutside';
    * ``label``: its label (``set(get(h,'XLabel'),'string',...)``, ``h.Label.String``)."""
    location: str = "eastoutside"
    label: str = ""

    def __post_init__(self):
        if self.location not in COLORBAR_LOCATIONS:
            raise ValueError(f"colorbar location: one of {COLORBAR_LOCATIONS}, "
                             f"got {self.location!r}")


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


@dataclass
class FigureSpec:
    """A figure: ``name`` (the window title, MATLAB's figure 'name'), an ``nrows`` x ``ncols``
    grid of :class:`Panel` s, ``font_size`` for the titles (None: the window's default), and
    optional handlers (see the module docstring): ``on_click(panel_index, x, y, modifiers)``,
    ``on_key(key)`` and ``on_move(panel_index, x, y)``, each returning a new FigureSpec or None
    (unchanged)."""
    name: str
    nrows: int
    ncols: int
    panels: list = field(default_factory=list)
    font_size: int | None = None
    on_click: Optional[Callable] = None
    on_key: Optional[Callable] = None
    on_move: Optional[Callable] = None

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
    takes the last colour. NaN takes the first colour, as in MATLAB; a constant image (cmin =
    cmax) takes the first colour everywhere."""
    d = np.asarray(img.data)
    if d.ndim == 3 and d.shape[2] == 3:
        if d.dtype == np.uint8:
            return d.astype(float) / 255.0
        return np.clip(np.nan_to_num(d.astype(float), nan=0.0), 0.0, 1.0)
    if d.ndim != 2:
        raise ValueError(f"an image is rows x cols or rows x cols x 3, got shape {d.shape}")
    cmap = colormap(img.cmap, img.n_colors)
    m = cmap.shape[0]
    v = d.astype(float)
    finite = np.isfinite(v)
    if img.direct:
        idx = np.ones(v.shape, dtype=np.int64)
        idx[finite] = np.clip(np.floor(v[finite]), 1, m).astype(np.int64)
    else:
        lo, hi = img.clim if img.clim is not None else _data_limits(v)
        lo, hi = float(lo), float(hi)
        idx = np.ones(v.shape, dtype=np.int64)
        if hi > lo:
            with np.errstate(invalid="ignore", over="ignore"):
                k = np.fix((v[finite] - lo) / (hi - lo) * m) + 1
            idx[finite] = np.clip(k, 1, m).astype(np.int64)
    return cmap[idx - 1]


def _data_limits(v):
    f = v[np.isfinite(v)]
    if f.size == 0:
        return 0.0, 1.0
    return float(f.min()), float(f.max())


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
    lowest value first. A scaled image (imagesc): its colour limits -- ``clim``, or the data's
    finite range as :func:`image_rgb` takes it -- each colour covering (hi - lo)/N; a direct
    image (``image``): the colormap rows, 1 ... N + 1 (colour k covers [k, k + 1), as MATLAB's
    colorbar shows a direct mapping). A constant image's range is widened to lo ... lo + 1.
    ValueError for a true-colour image, which has no colormap."""
    d = np.asarray(img.data)
    if d.ndim == 3:
        raise ValueError("a true-colour image has no colorbar")
    cmap = colormap(img.cmap, img.n_colors)
    if img.direct:
        return 1.0, float(cmap.shape[0] + 1), cmap
    lo, hi = img.clim if img.clim is not None else _data_limits(d.astype(float))
    lo, hi = float(lo), float(hi)
    if not hi > lo:
        hi = lo + 1.0
    return lo, hi, cmap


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
