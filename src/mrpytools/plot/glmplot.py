"""GLM_v2's glmPlot, the GLM analysis' interrogator (mrTools/mrLoadRet/Plugin/GLM_v2/
newGlmAnalysis/glmPlot.m, with its subfunctions eventRelatedPlotTSeries, plotModelTSeries,
initializeFigure, plotEhdr, plotBetas, makeScaleEditButton, makeVisible and changeScale), ported
line by line, Qt-free.

``glm_plot(v, overlayNum, scanNum, x, y, s, roi)`` is called as every interrogator is
(plot/interrogators.py): the clicked voxel and the visible ROIs it falls in. It opens MATLAB's
figure (``mlr.ui.show_figure``: selectGraphWin) -- a column for the voxel and one per ROI, each
with the beta weights of the EVs (bars), the contrast estimates (bars), the estimated
hemodynamic responses of the EVs and of the contrasts (scaled HRFs: lines with markers) and their
error bars; the legends in a column on the right -- and its controls, which MATLAB puts in the
figure as uicontrols, as a modeless parameter dialog beside it (notes/05, "A plot is a
FigureSpec"): per column the error-bar popup (MATLAB's makeVisible), the scale edits of each axes
(makeScaleEditButton / changeScale) and the 'Plot the time series for ...' button
(eventRelatedPlotTSeries), and, when a deconvolution analysis with the same EVs is loaded, the
two toggles 'Show deconvoluted HDR' / 'Hide estimated HDR'. The time-series figure opens in a new
window with its own dialog: a checkbox per EV and 'Subtract unchecked EVs from actual
timeseries' (plotModelTSeries).

What MATLAB draws is kept in a small model of its graphics objects (:class:`GObject` in a
:class:`GAxes`: lines, error bars, bars in MATLAB's order of creation, with MATLAB's colours,
markers, visibility, limits), from which the panels are made; the controls change that model as
MATLAB's callbacks change the objects, and the figure is redrawn (only the panels that changed).
MATLAB's colours: the figure's colour order (initializeFigure: orange, green, blue, purple, red,
cyan, magenta, yellow, then randomColors), bars and markers given their EV's colour explicitly;
lines and error bars take the next colour of the axes' colour order. With ``hold on`` the order
cycles from one plot to the next since R2014b (ColorOrderIndex), and in R2020a and later each
object's SeriesIndex -- its order of creation in the axes, an explicitly coloured object counted
too -- picks its colour: the dashed black baseline drawn first (glmPlot.m:277) takes SeriesIndex
1, so each EV's HDR line takes the colour after its EV's. A visible quirk of MATLAB as the user
runs it (R2025b: section F of validation/glmv2_check.m recorded every object's SeriesIndex and
colours), kept: no number changes, and the legends show each line as drawn (its colour, its
marker's face in the EV's colour, a black edge: glmPlot.m:403, 711), so each curve is identified
from its legend as in MATLAB; ``consistent_colors=True`` gives each line and error bar its EV's
colour. The bars' x limits are MATLAB's automatic ones (:func:`matlab_auto_limits`, a model of its
tick spacing fitted to section F's figures).

The statistics come from the analysis' estimates (analysis/glmv2/estimates.py get_estimates:
with the analysis' noise model when it has one, the effective degrees of freedom of the core).
MATLAB's errors fixed on purpose (docs/differences.md, "GLM_v2: glmPlot"; ``matlab=True`` turns
every fix off, or the keyword of each): the ROI standard error "assuming no spatial correlation"
without its 1/n (``fix_roi_ste``), the bootstrap interval drawn as +- its full width
(``fix_bootstrap_ci``), the time series converted to percent with the junk frames and as the
percent of the ROI's mean over other voxels than those of the model (``fix_tseries``), the FFT's
frequencies one bin off (``fix_fft_frequencies``), the error bars of several HRF components at
the EVs' x (MATLAB errors unless there are as many components as EVs,
``fix_errorbar_positions``); and the crashes MATLAB has with several components, an ROI without
voxels or without a voxel in the r2 clip (the column then says it is the voxel), params without
componentsCombination (an erAnal, an eventRelatedGlm analysis with a derivative: taken as
GLM_v2's 'Or'), the error-bar popup of the voxel column and the time-series figure's legend and EV
checkboxes (R2014b and later: none).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .. import mlab
from ..core.mlr import mlr
from ..core.view import view_get
from ..io.matfile import MatStruct, is_empty
from .figure import BLACK, GRAY, LINE_STYLES, RED, FigureSpec, Panel, Trace

__all__ = ["glm_plot", "GlmPlot", "TSeriesPlot", "GObject", "GAxes", "Column",
           "figure_color_order", "plot_ehdr", "plot_betas", "scale_limits", "roi_estimates",
           "tseries_data", "axes_width", "matlab_tick_step", "matlab_auto_limits", "bar_extent",
           "TICK_CHARS", "GLM_PLOT_TYPES", "NO_ERROR_BARS", "VOXEL_STE", "ROI_STES",
           "BOOTSTRAP_STE", "ROI_BOOTSTRAP_STE", "SUBTRACT", "LINE_WIDTH", "FONT_SIZE"]

#: the analysis types glmPlot.m:27 accepts
GLM_PLOT_TYPES = ("glmAnalStats", "glmAnal", "glmcAnal", "erAnal", "deconvAnal")
#: the error-bar popups' last entry (glmPlot.m:322)
NO_ERROR_BARS = "No error bars"
#: the voxel's error bars (glmPlot.m:162)
VOXEL_STE = "estimate std error"
#: an ROI's three kinds of error bars (glmPlot.m:192, 199, 206)
ROI_STES = ("average (across voxels) of the voxel-wise estimate standard errors",
            "standard error (across voxels) of the voxel-wise estimates",
            "ROI estimate standard error (assuming no spatial correlation)")
#: the bootstrap intervals' entries (glmPlot.m:243, 245), with num2str(alpha)
BOOTSTRAP_STE = "Bootstrap Confidence Intervals (alpha = %s)"
ROI_BOOTSTRAP_STE = ("average (across voxels) of voxel-wise Bootstrap Confidence Intervals "
                     "(alpha = %s)")
#: the time-series figure's checkbox (glmPlot.m:611)
SUBTRACT = "Subtract unchecked EVs from actual timeseries"
#: initializeFigure: DefaultLineLineWidth 2, DefaultAxesFontSize 15
LINE_WIDTH = 2.0
FONT_SIZE = 15
#: plotEhdr's markers (MarkerSize 8)
MARKER_SIZE = 8
#: MATLAB's ErrorBar LineWidth (its own default, not the figure's line width)
ERRORBAR_WIDTH = 0.5
#: MATLAB's ErrorBar CapSize (6 points) as a fraction of the axes' x range, about the same on
#: a glmPlot axes (~350 points wide)
CAP_FRACTION = 0.017
#: color2RGB's names in initializeFigure's order: colors([7 5 6 8 4 3 2 1])
_COLOR_ORDER_NAMES = ("orange", "green", "blue", "purple", "red", "cyan", "magenta", "yellow")
#: the figure's grid in MATLAB's units (getSubplotPosition's subplotXgrid [1.1 1 ... .1 .4] in
#: tenths, subplotYgrid [.8 .6 1 1] in fifths); the uicontrol rows (.1 .1) are the dialog
_X_UNITS = dict(voxel=11, roi=10, gap=1, legend=4)
_Y_UNITS = dict(betas=4, contrasts=3, hdr=5, contrastHdr=5)
#: getSubplotPosition's grid widths (glmPlot.m:120: [1.1 ones(1,nROIs) .1 .4]) and its xMargin
#: (:122), which an axes' OuterPosition width loses: (grid(X) - xMargin) / sum(grid)
_GRID_WIDTHS = dict(voxel=1.1, roi=1.0, gap=.1, legend=.4)
_X_MARGIN = .05
#: MATLAB's automatic tick spacing, modelled (:func:`matlab_tick_step`): the tick labels ('%g')
#: must fit along the axes, each with one character's gap -- sum(len(label) + 1) <= TICK_CHARS
#: times the axes' share of the figure's width. One constant fitted to the figures glmv2_check's
#: section F recorded (R2025b, the graph window as selectGraphWin opens it, initializeFigure's
#: 15-point font): it gives all 18 of their automatic limits and tick lists -- the bars' x limits
#: aligned to ticks 1, 2 and 5 apart in figures of one, two and three columns, the HDR axes' ticks
#: 10 and 20 apart, an empty column's 0..60 (every value from 38.5 to 39.5 does).
TICK_CHARS = 39.0
#: the bars' padding: plotBetas' bars at 1..n (BarWidth 0.8) leave the axes' x limits at
#: [1 - 1.2, n + 1.2] (get(betaAxes,'Xlim') at glmPlot.m:372, the baseline's XData: [-0.2 5.2]
#: and [-0.2 6.2] for 4 and 5 bars in every figure of section F)
_BAR_PAD = 1.2
#: the axes of a column, top to bottom (glmPlot.m:263-284)
AXES_KINDS = ("betas", "contrasts", "hdr", "contrastHdr")
#: the dialog's labels of the axes (their scale edits)
_AXES_LABELS = dict(betas="Beta", contrasts="Contrast", hdr="HDR", contrastHdr="Contrast HDR")


# ==============================================================================================
# small MATLAB pieces
# ==============================================================================================
def _scalar(x, default=None):
    if x is None or is_empty(x):
        return default
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _has(s, name) -> bool:
    """isfield(s, name) and not empty (fieldIsNotDefined's negation)."""
    return isinstance(s, (MatStruct, dict)) and name in s and not is_empty(s[name])


def _cells(x) -> list:
    """A MATLAB cell (object ndarray, list, tuple) as a list; a single value as [value]."""
    if x is None or (not isinstance(x, (list, tuple, str)) and is_empty(x)):
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    return [x]


def _names(x) -> list:
    return [str(n) for n in _cells(x)]


def _five_d(a):
    """d.ehdr as (x, y, z, EVs, components): files drop trailing singleton dimensions."""
    a = np.asarray(a)
    return a.reshape(a.shape + (1,) * (5 - a.ndim)) if a.ndim < 5 else a


def sprintf_f(x, precision=6) -> str:
    """``sprintf('%.<precision>f', x)`` with MATLAB's NaN / Inf."""
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return "%.*f" % (int(precision), x)


def _mstd(a, axis):
    """MATLAB's ``std(a, 0, dim)``: normalised by n - 1, by n (giving 0) when n is 1."""
    a = np.asarray(a, dtype=float)
    n = a.shape[axis]
    if n == 0:
        return np.full(np.delete(np.array(a.shape), axis), np.nan)
    with np.errstate(invalid="ignore"):
        return np.std(a, axis=axis, ddof=1 if n > 1 else 0)


def _mmean(a, axis):
    """MATLAB's ``mean(a, dim)`` (NaN propagates; an empty dimension gives NaN)."""
    a = np.asarray(a, dtype=float)
    if a.shape[axis] == 0:
        return np.full(np.delete(np.array(a.shape), axis), np.nan)
    return np.mean(a, axis=axis)


def _nanmean(a, axis):
    """The Statistics Toolbox's ``nanmean(a, dim)``: NaN where every value is NaN."""
    a = np.asarray(a, dtype=float)
    ok = ~np.isnan(a)
    n = ok.sum(axis=axis)
    s = np.where(ok, a, 0.0).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def _matlab_any(a):
    """MATLAB's ``any(a)``: along the first dimension whose size is not 1 (NaN is ignored --
    any(NaN) is false); a scalar or an empty array as they are."""
    a = np.asarray(a)
    b = (a != 0) & ~np.isnan(a.astype(float))
    if b.ndim == 0 or b.size == 0:
        return b
    dims = [k for k, n in enumerate(b.shape) if n != 1]
    axis = dims[0] if dims else 0
    return np.any(b, axis=axis, keepdims=True)


def _if(a) -> bool:
    """MATLAB's ``if a``: true when a is not empty and every element is non-zero."""
    a = np.asarray(a)
    return a.size > 0 and bool(np.all(a))


def _unique_labels(labels) -> list:
    """Dialog field names must differ: a repeated label gets ' #2', ' #3', ..."""
    out, seen = [], {}
    for lab in labels:
        n = seen.get(lab, 0) + 1
        seen[lab] = n
        out.append(lab if n == 1 else f"{lab} #{n}")
    return out


class MatlabError(RuntimeError):
    """An error MATLAB's glmPlot stops with (raised only with ``matlab=True``)."""


# ==============================================================================================
# initializeFigure: the figure's colour order
# ==============================================================================================
def figure_color_order(number_colors) -> np.ndarray:
    """initializeFigure's ``DefaultAxesColorOrder``: color2RGB's orange, green, blue, purple, red,
    cyan, magenta and yellow (``colors([7 5 6 8 4 3 2 1])``), then mrUtilities' randomColors for
    the colours beyond eight; the first ``number_colors`` rows."""
    from ..analysis.glmv2.plotstims import random_colors
    from ..core.colormaps import color2rgb
    co = np.array([color2rgb(name) for name in _COLOR_ORDER_NAMES], dtype=float)
    n = int(number_colors)
    if n > co.shape[0]:
        co = np.vstack([co, random_colors(n - co.shape[0])])
    return co[:max(n, 0)]


# ==============================================================================================
# MATLAB's automatic limits: the bars' x axes, an empty column's axes
# ==============================================================================================
def axes_width(i_plot, n_rois) -> float:
    """The share of the figure's width of column ``i_plot``'s axes (0: the voxel's, 1..: the
    ROIs'): getSubplotPosition's OuterPosition width, (grid(X) - xMargin) / sum(grid) for the grid
    [1.1 ones(1,nROIs) .1 .4] (glmPlot.m:120-130)."""
    g = _GRID_WIDTHS
    total = g["voxel"] + g["roi"] * int(n_rois) + g["gap"] + g["legend"]
    return ((g["voxel"] if i_plot == 0 else g["roi"]) - _X_MARGIN) / total


def _tick_labels_width(ticks) -> int:
    """The characters of the ticks' '%g' labels, one more each for the gap."""
    return sum(len("%g" % (round(float(t), 10) + 0.0)) + 1 for t in ticks)


def matlab_tick_step(lo, hi, width, *, tick_aligned=True):
    """The step of MATLAB's automatic ticks from ``lo`` to ``hi`` on an axes ``width`` (its share
    of the figure's width) wide, modelled: the smallest of 1, 2 and 5 times a power of ten whose
    '%g' labels fit, each with a character's gap, in :data:`TICK_CHARS` x ``width`` characters.
    ``tick_aligned``: the ticks of the limits rounded outward to the step (MATLAB's automatic
    limits, XLimitMethod 'tickaligned', the default since R2021a); else those within [lo, hi] (the
    axes' limits set). Returns (step, ticks), or None for no range."""
    lo, hi = float(lo), float(hi)
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        return None
    room = TICK_CHARS * float(width)
    k = math.floor(math.log10(hi - lo)) - 2
    for _ in range(60):
        for m in (1.0, 2.0, 5.0):
            step = m * 10.0 ** k
            if tick_aligned:
                a, b = math.floor(lo / step + 1e-9), math.ceil(hi / step - 1e-9)
            else:
                a, b = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
            ticks = [n * step for n in range(a, b + 1)]
            if _tick_labels_width(ticks) <= room:
                return step, ticks
        k += 1
    return None


def matlab_auto_limits(lo, hi, width) -> tuple:
    """MATLAB's automatic limits of data from ``lo`` to ``hi`` on an axes ``width`` wide (R2021a
    and later: rounded outward to the ticks, :func:`matlab_tick_step`); data of no range, v to v:
    [v-1, v+1] (a flat line at 0: [-1, 1])."""
    lo, hi = float(lo), float(hi)
    hit = matlab_tick_step(lo, hi, width)
    if hit is None:
        return (lo - 1.0, hi + 1.0)
    ticks = hit[1]
    return (float(round(ticks[0], 10)) + 0.0, float(round(ticks[-1], 10)) + 0.0)


def bar_extent(n) -> tuple:
    """The x limits plotBetas leaves around its bars at 1..n (one bar per EV, or a group per
    component): [1 - 1.2, n + 1.2] -- what glmPlot.m:372 draws the baseline across, after which
    the axes' limits are MATLAB's automatic ones around it (:func:`matlab_auto_limits`). In every
    figure of section F (4 and 5 bars; R2025b); no recorded figure has grouped bars (several
    components: MATLAB errors before, glmPlot.m:292), given the same padding."""
    return (1.0 - _BAR_PAD, float(n) + _BAR_PAD)


# ==============================================================================================
# a model of the graphics objects glmPlot draws
# ==============================================================================================
@dataclass(eq=False)
class GObject:
    """A graphics object in an axes, with MATLAB's properties that glmPlot sets or reads:
    ``kind`` 'line' | 'errorbar' | 'bar'; ``x`` / ``y`` its XData / YData (a bar object: its
    groups' x and heights); ``color`` a line's or error bar's Color, a bar's FaceColor;
    ``series_index`` its SeriesIndex (the order of creation in the axes); ``err`` an error bar's
    YNegativeDelta = YPositiveDelta; ``marker`` / ``marker_face`` / ``marker_edge`` a line's
    Marker, MarkerFaceColor, MarkerEdgeColor (None: 'none') -- the marker as glmPlot sets it,
    getsymbol's code, which is also the figure's drawing code ('s', 'd', 'p', 'h' read back from
    MATLAB as 'square', 'diamond', 'pentagram', 'hexagram'); ``line_style``; ``width`` its
    LineWidth (a bar's BarWidth); ``x_end`` a bar object's XEndPoints (the centres of its bars);
    ``reference``: a baseline across the axes (drawn as the panel's horizontal line)."""
    kind: str
    x: np.ndarray
    y: np.ndarray
    color: tuple
    series_index: int
    visible: bool = True
    err: Optional[np.ndarray] = None
    marker: Optional[str] = None
    marker_face: Optional[tuple] = None
    marker_edge: Optional[tuple] = None
    line_style: str = "-"
    width: float = LINE_WIDTH
    x_end: Optional[np.ndarray] = None
    bar_draw_width: float = 0.8
    reference: bool = False


class GAxes:
    """An axes of the figure: its objects in the order MATLAB creates them, its colour order (the
    figure's), title, labels, limits and ticks, and ``width``, its share of the figure's width
    (:func:`axes_width`: MATLAB's automatic limits depend on it). ``plot`` / ``errorbar`` /
    ``bar`` are MATLAB's with ``hold on``: each object takes the next SeriesIndex, and a line or
    error bar without a colour of its own takes ``ColorOrder(mod(SeriesIndex-1, n)+1)``.
    ``version`` changes with every change, so that the figure redraws only the axes that
    changed."""

    def __init__(self, kind, column, color_order, *, consistent_colors=False, width=1.0):
        self.kind = kind
        self.column = column
        self.color_order = np.asarray(color_order, dtype=float).reshape(-1, 3)
        self.consistent_colors = bool(consistent_colors)
        self.width = float(width)
        self.objects: list = []
        self.next_series = 1
        self.title = ""
        self.xlabel = ""
        self.ylabel = ""
        self.xlim = None
        self.ylim = None
        self.xticks = None
        self.version = 0

    @property
    def tag(self) -> str:
        return f"{self.kind}:{self.column}"

    def changed(self):
        self.version += 1

    def series_color(self, series_index) -> tuple:
        n = self.color_order.shape[0]
        return tuple(float(c) for c in self.color_order[(int(series_index) - 1) % n])

    def _new(self, **kw) -> GObject:
        o = GObject(series_index=self.next_series, **kw)
        self.next_series += 1
        self.objects.append(o)
        return o

    def plot(self, x, y, line_style="-", color=None, width=LINE_WIDTH, *, reference=False,
             own_colors=None) -> list:
        """``plot(ax, x, Y, spec)``: a line per column of ``Y`` (a vector: one line).
        ``own_colors``: the colour each line would have if the SeriesIndex did not shift it (the
        EV's: ``consistent_colors``)."""
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float)
        ys = y.reshape(-1, 1) if y.ndim == 1 else y
        out = []
        for k in range(ys.shape[1]):
            c = color
            if c is None:
                c = own_colors[k] if self.consistent_colors and own_colors is not None else \
                    self.series_color(self.next_series)
            out.append(self._new(kind="line", x=x.copy(), y=ys[:, k].copy(), color=tuple(c),
                                 line_style=line_style, width=width, reference=reference))
        return out

    def errorbar(self, x, y, err, color=None, *, own_colors=None) -> list:
        """``errorbar(ax, X, Y, E, E, 'lineStyle','none')``: an error bar object per column."""
        y = np.asarray(y, dtype=float)
        ys = y.reshape(-1, 1) if y.ndim == 1 else y
        e = np.asarray(err, dtype=float).reshape(ys.shape)
        x = np.asarray(x, dtype=float)
        xs = np.broadcast_to(x.reshape(-1, 1) if x.ndim == 1 else x, ys.shape)
        out = []
        for k in range(ys.shape[1]):
            c = color
            if c is None:
                c = own_colors[k] if self.consistent_colors and own_colors is not None else \
                    self.series_color(self.next_series)
            out.append(self._new(kind="errorbar", x=np.array(xs[:, k], dtype=float),
                                 y=ys[:, k].copy(), err=e[:, k].copy(), color=tuple(c),
                                 line_style="none", width=ERRORBAR_WIDTH))
        return out

    def bar(self, x, y, face_color, *, x_end=None, draw_width=0.8) -> GObject:
        """``bar(ax, x, y, 'faceColor', c, 'edgecolor', 'none')`` (BarWidth 0.8)."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return self._new(kind="bar", x=x, y=np.atleast_1d(np.asarray(y, dtype=float)).copy(),
                         color=tuple(float(c) for c in face_color), width=0.8,
                         x_end=x.copy() if x_end is None else np.asarray(x_end, dtype=float),
                         bar_draw_width=draw_width)


# ---------------------------------------------------------------------------------- plotEhdr
def plot_ehdr(ax: GAxes, time, ehdr, ehdr_ste=None, ste_only=False, draw_symbols=True):
    """``[h, hSte] = plotEhdr(hAxes, time, ehdr, ehdrSte, lineSymbol, drawSymbols, steOnly)``:
    unless ``ste_only``, a line per EV (column of ``ehdr``) from the axes' colour order, with
    getsymbol's marker (MarkerSize 8, black edge, the EV's colour ``colorOrder(iEv,:)`` as face);
    with ``ehdr_ste``, an error bar object per EV (``'lineStyle','none'``). Returns (lines, error
    bars)."""
    from .interrogators import getsymbol
    co = ax.color_order
    ehdr = np.asarray(ehdr, dtype=float)
    ehdr = ehdr.reshape(-1, 1) if ehdr.ndim == 1 else ehdr
    own = [tuple(co[k % co.shape[0]]) for k in range(ehdr.shape[1])]
    h = []
    if not ste_only:
        h = ax.plot(time, ehdr, "-", own_colors=own)
        if draw_symbols:
            for i, line in enumerate(h, 1):
                line.marker = getsymbol(i)
                line.marker_face = tuple(float(c) for c in co[i - 1])
                line.marker_edge = BLACK
    h_ste = []
    if ehdr_ste is not None:
        t = np.asarray(time, dtype=float).ravel()
        h_ste = ax.errorbar(np.repeat(t[:, None], ehdr.shape[1], axis=1), ehdr, ehdr_ste,
                            own_colors=own)
    return h, h_ste


# --------------------------------------------------------------------------------- plotBetas
def _group_positions(n_series, n_groups):
    """MATLAB's bar geometry for ``bar(Y)``, Y n_groups x n_series: the centres of the bars
    (XEndPoints) and their drawn width. Several series: grouped bars, groups at 1..n_groups, the
    group width min(0.8, n/(n+1.5)) shared by the n series, a bar's drawn width 0.8 of its share.
    One series (one EV: ``bar(econt')`` of a vector is not grouped): a bar at each of 1..n_groups,
    BarWidth 0.8."""
    groups = np.arange(1, n_groups + 1, dtype=float)
    if n_series == 1:
        return [groups], 0.8
    gw = min(0.8, n_series / (n_series + 1.5))
    offsets = (np.arange(1, n_series + 1) - (n_series + 1) / 2.0) * gw / n_series
    return [groups + off for off in offsets], 0.8 * gw / n_series


def plot_betas(ax: GAxes, econt, econtste=None, ste_only=False, *, fix_positions=True,
               matlab_errors=False):
    """``[h, hSte] = plotBetas(hAxes, econt, econtste, steOnly)``: bars of the estimates
    (``econt`` EVs x components) in the EVs' colours ``colorOrder(iEv,:)`` -- with one component
    a bar per EV at x = 1..nEV, no x ticks; with several, grouped bars (a group per component at
    x = 1..nComponents, a bar per EV; ticks at the groups; one EV: one series, a bar of width 0.8
    at each of 1..nComponents, as ``bar`` draws a vector) -- hidden when ``ste_only``, and black
    error bars. The axes' x limits are left where the bars put them, :func:`bar_extent` (the
    column's finalization draws the baseline across them, then makes them MATLAB's automatic
    ones). Returns (bar objects, error bar objects; one per EV).

    MATLAB's error bars are ``errorbar((1:nEV)', econt, econtste)``: with several components an
    object per component at x = 1..nEV -- not at the grouped bars --, which glmPlot stores into
    nEV slots: an error when there are not as many components as EVs (plotBetas.m:759 with
    glmPlot.m:292). Fixed: an error bar object per EV at its bars' centres
    (``fix_positions=False``: MATLAB's positions; ``matlab_errors``: MATLAB's error)."""
    co = ax.color_order
    econt = np.asarray(econt, dtype=float)
    econt = econt.reshape(-1, 1) if econt.ndim == 1 else econt
    n_ev, n_comp = econt.shape
    h = []
    if n_comp == 1:
        for i in range(n_ev):
            h.append(ax.bar(i + 1, econt[i, 0], co[i]))
        ax.xticks = []                         # set(hAxes,'xTickLabel',{}); set(hAxes,'xTick',[])
        ax.xlim = bar_extent(n_ev)             # get(hAxes,'Xlim') now: [-0.2, nEV+1.2]
    else:
        positions, width = _group_positions(n_ev, n_comp)
        for i in range(n_ev):
            h.append(ax.bar(np.arange(1, n_comp + 1), econt[i, :], co[i], x_end=positions[i],
                            draw_width=width))
        ax.xticks = list(range(1, n_comp + 1))
        ax.xlim = bar_extent(n_comp)
        # (xlabel('EV components') labels the current axes -- the column's last, whose 'Time
        # (sec)' then replaces it: MATLAB never shows it)
    if ste_only:
        for o in h:
            o.visible = False
    h_ste = []
    if econtste is not None:
        ste = np.asarray(econtste, dtype=float).reshape(econt.shape)
        if n_comp == 1:
            h_ste = ax.errorbar(np.arange(1, n_ev + 1, dtype=float), econt, ste, BLACK)
        elif fix_positions and not matlab_errors:
            positions, _ = _group_positions(n_ev, n_comp)
            h_ste = [ax.errorbar(positions[i], econt[i, :], ste[i, :], BLACK)[0]
                     for i in range(n_ev)]
        else:
            if n_comp != n_ev and matlab_errors:
                raise MatlabError("Unable to perform assignment because the indices on the left "
                                  "side are not compatible with the size of the right side.")
            h_ste = ax.errorbar(np.arange(1, n_ev + 1, dtype=float), econt, ste, BLACK)
    return h, h_ste


# ------------------------------------------------------------------------ makeScaleEditButton
def scale_limits(values, ste, *, zero_if_all_nan=False):
    """makeScaleEditButton's limits for an axes of ``values`` with error bars ``ste`` (the
    largest of the error-bar choices): ``[nanmin(values - ste), nanmax(values + ste)]`` widened
    as glmPlot.m:772-773 does it, one after the other -- the minimum lowered by 2% of the range,
    then the maximum raised by 2% of the range from that lowered minimum -- and the lower at most
    0 (:775). ``zero_if_all_nan``: the contrast axes' ``if isnan(maxSte), maxSte = 0`` (when
    every one is NaN). None where MATLAB's YLim would be invalid (no finite value, or a range of
    0 at or below 0: MATLAB errors)."""
    values = np.asarray(values, dtype=float)
    ste = np.asarray(ste, dtype=float)
    if zero_if_all_nan and ste.size and np.all(np.isnan(ste)):
        ste = np.zeros(1)
    with np.errstate(invalid="ignore"):
        lo_v = values - ste
        hi_v = values + ste
    if not np.any(np.isfinite(lo_v)) or not np.any(np.isfinite(hi_v)):
        return None
    lo = float(np.nanmin(lo_v))
    hi = float(np.nanmax(hi_v))
    lo = lo - .02 * (hi - lo)                  # minMaxData(1) = minMaxData(1)-.02*diff(minMaxData)
    hi = hi + .02 * (hi - lo)                  # minMaxData(2) = minMaxData(2)+.02*diff(minMaxData)
    lo = min(lo, 0.0)
    if not hi > lo:
        return None
    return (lo, hi)


# ==============================================================================================
# the estimates of a column
# ==============================================================================================
def _estimate_params(params, d, matlab):
    """The params getEstimates is given. Params without componentsCombination (an erAnal --
    eventRelated's deconvolution, its lags as d.ehdr's components -- or mrLoadRet's
    eventRelatedGlm analyses, glmAnal / glmcAnal, whose components are an HRF and its
    derivative; convertOldGlmParams adds no componentsCombination) make getEstimates reshape
    nhdr x nComponents betas into nhdr values when there are several components -- MATLAB errors
    (getEstimates.m:69). Fixed: such an analysis' components are GLM_v2's, combined 'Or' with
    each tested (componentsToTest ones: getGlmTestParamsGUI.m:54-58's defaults; eventRelatedGlm
    too takes a contrast at each HRF component, eventRelatedGlm.m:164-169, never their sum), so
    its responses are hrf x betas -- an erAnal's its estimates at their lags, their standard
    errors its ehdrste -- and a contrast is estimated at each component. An eventRelatedGlm
    analysis' 'contrast' -- 'None', 'All' or a vector, which convertOldGlmParams makes
    params.contrasts -- is dropped when it is text: getEstimates would read the characters' codes
    as a contrast (glmPlot draws contrasts only from d.contrasts, which such an analysis does not
    have)."""
    if params is None or "componentsCombination" in params:
        return params
    p = params
    if "contrasts" in params and isinstance(params["contrasts"], str):
        p = params.copy(deep=False) if isinstance(params, MatStruct) else MatStruct(dict(params))
        p.rmfield("contrasts")
    if matlab:
        return p
    n_comp = _five_d(d.ehdr).shape[4] if _has(d, "ehdr") else 1
    if n_comp <= 1:
        return p
    if p is params:
        p = params.copy(deep=False) if isinstance(params, MatStruct) else MatStruct(dict(params))
    p.componentsCombination = "Or"
    p.componentsToTest = np.ones((1, n_comp))
    return p


def roi_estimates(f, n_voxels, *, fix_roi_ste=True):
    """glmPlot.m:184-210: an ROI's estimates from the voxels' (``f``: getEstimates' output for
    its voxels): the means across voxels, and its three kinds of standard error, stacked along the
    third dimension -- (1) the mean of the voxels' standard errors, (2) the standard error across
    voxels of their estimates, std/sqrt(n), (3) the standard error of the mean of n independent
    estimates, sqrt(mean(se^2)/n) (MATLAB: sqrt(mean(se^2)), the 1/n left out -- too large by
    sqrt(n); ``fix_roi_ste=False``). Returns a MatStruct like getEstimates' with betas,
    contrastBetas, hdr, contrastHdr (means; contrasts None without contrasts) and betaSte,
    contrastBetaSte, hdrSte, contrastHdrSte (... x 3)."""
    e = MatStruct()
    for k in ("betas", "contrastBetas", "hdr", "contrastHdr"):
        e[k] = None if f.get(k) is None else _mmean(f[k], 2)
    third = math.sqrt(n_voxels) if fix_roi_ste else 1.0
    for est, ste in (("betas", "betaSte"), ("contrastBetas", "contrastBetaSte"),
                     ("hdr", "hdrSte"), ("contrastHdr", "contrastHdrSte")):
        if f.get(est) is None:
            e[ste] = None
            continue
        s = np.asarray(f[ste], dtype=float)
        one = _mmean(s, 2)
        two = _mstd(f[est], 2) / math.sqrt(n_voxels)
        with np.errstate(invalid="ignore"):
            three = np.sqrt(_mmean(s ** 2, 2)) / third
        e[ste] = np.stack([one, two, three], axis=2)
    e.time = f.time
    return e


# ==============================================================================================
# the figure
# ==============================================================================================
@dataclass
class Column:
    """A column of the figure: the voxel (``kind`` 'voxel') or an ROI. ``title`` MATLAB's two
    title lines, ``options`` the error-bar popup's entries ('No error bars' last), ``value`` its
    choice (1-based), ``ste_objects`` the error bar objects of each choice (hEhdrSte(:,:,iSte)),
    ``axes`` its GAxes by kind, ``scale_text`` the scale edits' strings by (kind, 'max'|'min'),
    ``button`` the time-series button's label, ``target`` [x, y, s] or the ROI struct,
    ``estimates`` what was plotted, ``n_voxels`` / ``n_total`` (an ROI's voxels in the clip with
    an estimate / in the scan), ``volume_indices`` the voxels' linear indices, ``handles``
    MATLAB's hEhdrSte (EVs + contrasts x plotBetaWeights + 1 x max(3, choices), the error bar
    objects where glmPlot stores them, None where it leaves 0)."""
    kind: str
    title: list
    options: list
    value: int
    ste_objects: dict
    axes: dict
    scale_text: dict
    button: str
    target: object
    estimates: object = None
    n_voxels: int = 1
    n_total: int = 1
    volume_indices: object = None
    label: str = ""
    handles: object = None


def _store(handles, first, last, column, i_ste, objs):
    """``hEhdrSte(first+1:last, column+1, iSte) = h``: one error bar object fills every slot
    (MATLAB's scalar expansion: plotBetas' single object for all the EVs), else one each."""
    n = last - first
    if not objs or n <= 0:
        return
    if len(objs) == 1:
        for r in range(first, last):
            handles[r, column, i_ste - 1] = objs[0]
    else:
        for r, o in zip(range(first, last), objs):
            handles[r, column, i_ste - 1] = o


class GlmPlot:
    """glmPlot's figure and controls for a view, a scan and a voxel (and the ROIs given): the
    computation of glmPlot.m in the constructor, :meth:`spec` (the FigureSpec), the controls'
    dialog (:meth:`params_info`, :meth:`dialog_callback`) and one method per MATLAB callback
    (:meth:`make_visible`, :meth:`change_scale`, :meth:`toggle_deconvolution`,
    :meth:`toggle_estimated`, :meth:`plot_time_series`). Construct it through :func:`glm_plot`
    (which returns None, after MATLAB's message, where MATLAB returns)."""

    dialog_title_suffix = " (controls)"

    def __init__(self, v, overlay_num, scan_num, x, y, s, roi=None, *, matlab=False,
                 fix_roi_ste=None, fix_bootstrap_ci=None, fix_tseries=None,
                 fix_fft_frequencies=None, fix_errorbar_positions=None, consistent_colors=False,
                 _prepared=None):
        self.v = v
        self.matlab = bool(matlab)

        def pick(value):
            return (not self.matlab) if value is None else bool(value)
        self.fix_roi_ste = pick(fix_roi_ste)
        self.fix_bootstrap_ci = pick(fix_bootstrap_ci)
        self.fix_tseries = pick(fix_tseries)
        self.fix_fft_frequencies = pick(fix_fft_frequencies)
        self.fix_errorbar_positions = pick(fix_errorbar_positions)
        self.consistent_colors = bool(consistent_colors)
        self.handle = None
        self.dialog = None
        self.closed = False
        self._generation = 0
        self._last = {}
        self._panels = {}
        self.tseries_plots: list = []
        (self.analysis_type, self.params, self.d, self.r2data, self.r2clip) = _prepared
        self.scan = int(scan_num)
        self.group = view_get(v, "curGroup")
        self.voxel = (int(x), int(y), int(s))
        self._build(roi)

    # -- glmPlot.m, the body -------------------------------------------------------------------
    def _build(self, roi):
        v, d, params = self.v, self.d, self.params
        number_evs = int(round(_scalar(d.nhdr)))
        self.frame_period = float(_scalar(view_get(v, "framePeriod", self.scan)))
        if _has(d, "contrasts"):
            contrasts = np.atleast_2d(np.asarray(d.contrasts, dtype=float))
            number_contrasts = contrasts.shape[0]
            if "EVnames" in d:
                from ..analysis.glmv2.design import make_contrast_names
                self.contrast_names = make_contrast_names(contrasts, _names(d.EVnames))
            else:
                from .glmv2_interrogators import num2str_row
                self.contrast_names = [num2str_row(contrasts[i]) for i in range(number_contrasts)]
        else:
            number_contrasts = 0
            self.contrast_names = []
        if "EVnames" in d:
            self.ev_names = _names(d.EVnames)
        else:
            self.ev_names = [f"{i}: {n}" for i, n in enumerate(_names(d.get("stimNames")), 1)]
        self.number_evs, self.number_contrasts = number_evs, number_contrasts

        self.plot_beta_weights = self.analysis_type in ("glmAnalStats", "glmAnal", "glmcAnal")
        self.plot_deconvolution = False
        self.deconv_d = self.deconv_params = None
        if self.plot_beta_weights:
            self._find_deconvolution()

        self.name = "glmPlot: " + str(params.get("saveName", "") if params is not None else "")
        self.color_order = figure_color_order(max(number_evs, number_contrasts))
        self.est_params = _estimate_params(params, d, self.matlab)
        self.columns: list = []
        self.ehdr_lines: list = []          # hEhdr: the estimated HDR lines (both HDR axes)
        self.deconv_lines: list = []        # hDeconv
        # hBeta, hContrastBeta, hHdr, hContrastHdr: the voxel column's first bars and lines, which
        # its legends show (glmPlot.m:293, 298, 307, 310); the legends are made only when the
        # voxel column is finalized (:369-423: the voxel has an estimate)
        self.legend_objects: dict = {}
        self.legends_made = False
        self.show_deconvolution = False
        self.show_estimated = True
        rois = list(roi or [])
        self.n_rois = len(rois)
        title, buttons = None, None
        for i_plot in range(len(rois) + 1):
            col, title, buttons = self._column(i_plot, rois, title, buttons)
            self.columns.append(col)
        labels = _unique_labels([c.label for c in self.columns])
        for c, lab in zip(self.columns, labels):
            c.label = lab
        if self.plot_deconvolution and self.deconv_lines:
            for o in self.deconv_lines:          # set(hDeconv,'visible','off','MarkerEdgeColor',
                o.visible = False                # 'none','MarkerFaceColor','none')
                o.marker_edge = None
                o.marker_face = None
        self.has_toggles = bool(self.plot_deconvolution and self.deconv_lines)

    def _find_deconvolution(self):
        """glmPlot.m:67-104: a deconvolution analysis (erAnal, deconvAnal) of the same EVs, to
        draw (hidden) under the estimated responses; several: the user picks one (MATLAB's
        buttondlg; none chosen -- the default without a GUI -- means none)."""
        from ..analysis.glmv2.design import convert_old_glm_params
        v = self.v
        er = [a for a in range(1, int(view_get(v, "nAnalyses") or 0) + 1)
              if view_get(v, "analysisType", a) in ("erAnal", "deconvAnal")]
        if not er:
            return
        if len(er) == 1:
            chosen = er[0]
        else:
            names = list(view_get(v, "analysisNames") or [])
            picked = [0, 0]
            while picked is not None and len(picked) > 1:
                picked = mlr.ui.select_from_list(
                    "Choose a deconvolution analysis or press OK if none is required",
                    [names[a - 1] for a in er], None, default=[])
            if picked is None:                  # MATLAB: all(~size(erAnalNum)) -> return
                raise _Cancelled()
            chosen = er[int(picked[0]) - 1] if picked else None
        if chosen is None:
            return
        dd = view_get(v, "d", self.scan, chosen)
        dp = convert_old_glm_params(view_get(v, "analysisParams", chosen))
        if not isinstance(dd, (MatStruct, dict)) or "EVnames" not in dd:
            mlr.warn("(glmPlot) Cannot plot old deconvolution analysis")
        elif "EVnames" in self.d and _names(dd.EVnames) == _names(self.d.EVnames):
            self.plot_deconvolution = True
            self.deconv_d, self.deconv_params = dd, dp
        else:
            # (MATLAB errors when the GLM analysis has no EVnames)
            mlr.warn("(glmPlot) Name of EVs in deconvolution and GLM analyses are incompatible.")

    def _get_estimates(self, d, params, indices):
        """getEstimates; the 'Or' contrasts' standard errors in MATLAB's interleaved order only
        with ``matlab`` or for an analysis computed with MATLAB's statistics (its params' record,
        analysis/glmv2/analysis.py is_matlab_statistics)."""
        from ..analysis.glmv2.analysis import is_matlab_statistics
        from ..analysis.glmv2.estimates import get_estimates
        fix = not (self.matlab or is_matlab_statistics(self.params))
        return get_estimates(d, params, indices, fix_contrast_ste_order=fix)

    def _column(self, i_plot, rois, title, buttons):
        """One pass of glmPlot.m's loop (lines 155-437): the estimates of the voxel (i_plot 0) or
        an ROI, its axes, the error bars of each choice, the deconvolution, the limits, legends
        and labels. ``title`` / ``buttons`` are the previous pass's (MATLAB keeps them when an
        ROI has no voxel)."""
        v, d = self.v, self.d
        nc, pbw = self.number_contrasts, self.plot_beta_weights
        dims = tuple(int(n) for n in np.asarray(self.r2data).shape[:3])
        n_voxels = n_total = 1
        volume_indices = None
        empty = False
        if i_plot == 0:
            x, y, s = self.voxel
            r2 = float(np.asarray(self.r2data)[x - 1, y - 1, s - 1])
            title = ["Voxel (%i,%i,%i)" % (x, y, s), "r2=" + sprintf_f(r2, 3)]
            # (volumeIndices stays [x y s]: the deconvolution is read there too)
            volume_indices = np.array([[x, y, s]])
            e, _ = self._get_estimates(d, self.est_params, volume_indices)
            buttons = [VOXEL_STE]
            target = [x, y, s]
            kind, label = "voxel", "voxel"
            if e is None or e.betas.shape[2] == 0:
                # the voxel has no estimate (outside the analysed box): getEstimates drops it, so
                # MATLAB's loop over the error-bar choices runs no time and the finalization is
                # skipped -- an empty column (and no legends)
                empty = True
            else:
                e = _one_voxel(e)
        else:
            r = rois[i_plot - 1]
            target = r
            kind, label = "roi", f"ROI {r.name}"
            from .glmv2_interrogators import roi_scan_coords
            coords = roi_scan_coords(v, r, self.scan)
            if coords is None and self.matlab:
                # getROICoordinates' [] (an ROI without voxels, or without a transform to the
                # scan): glmPlot.m:173 indexes it (scanCoords(1,:)). An ROI whose voxels all lie
                # outside the scan gives 3 x 0 coordinates instead: no voxel, no error (below)
                raise MatlabError("Index in position 1 exceeds array bounds. Index must not "
                                  "exceed 0.")
            if coords is None or np.size(coords) == 0:
                lin = np.zeros(0, dtype=np.int64)
            else:
                c = np.asarray(coords, dtype=np.int64)
                lin = c[0] + dims[0] * (c[1] - 1) + dims[0] * dims[1] * (c[2] - 1)
            r2flat = np.asarray(self.r2data, dtype=float).ravel(order="F")
            vals = r2flat[lin - 1] if lin.size else np.zeros(0)
            with np.errstate(invalid="ignore"):
                in_clip = (vals > self.r2clip[0]) & (vals < self.r2clip[1])
            n_total = int(in_clip.size)
            if np.any(in_clip):
                f, volume_indices = self._get_estimates(d, self.est_params, lin[in_clip])
            else:
                # getEstimates of no voxel returns estimates of no voxel (section F, roiEmpty:
                # MATLAB draws the column without an error)
                f, volume_indices = None, np.zeros(0, dtype=np.int64)
            n_voxels = 0 if volume_indices is None else int(np.size(volume_indices))
            if n_voxels:
                title = ["ROI %s (n=%i/%i)" % (r.name, n_voxels, n_total),
                         "%s<r2<%s" % (sprintf_f(self.r2clip[0]), sprintf_f(self.r2clip[1]))]
                e = roi_estimates(f, n_voxels, fix_roi_ste=self.fix_roi_ste)
                e.bootstrapBetaCIs = f.get("bootstrapBetaCIs")
                e.bootstrapContrastCIs = f.get("bootstrapContrastCIs")
                buttons = list(ROI_STES)
            else:
                e = f
                empty = True
                if not self.matlab:
                    # MATLAB keeps the previous column's title and error-bar names (the column
                    # then says it is the voxel: section F, roiEmpty)
                    title = ["ROI %s (n=0/%i)" % (r.name, n_total),
                             "%s<r2<%s" % (sprintf_f(self.r2clip[0]), sprintf_f(self.r2clip[1]))]
        options = [] if empty and not self.matlab else list(buttons)
        # mean confidence intervals across voxels (glmPlot.m:240-251)
        bootstrap = "ehdrBootstrapCIs" in d and not empty
        if bootstrap:
            alpha = mlab.num2str(_scalar(self.params.get("alphaConfidenceIntervals"), .05))
            options.append((BOOTSTRAP_STE if i_plot == 0 else ROI_BOOTSTRAP_STE) % alpha)
        ste = self._ste_choices(e, i_plot, bootstrap, empty)

        # ------------------------------------------------------------------- prepare axes
        axes = {}
        if pbw:
            axes["betas"] = self._axes("betas", i_plot)
            axes["betas"].title = "\n".join(title)
            if nc:
                axes["contrasts"] = self._axes("contrasts", i_plot)
        axes["hdr"] = self._axes("hdr", i_plot)
        hdrlen = _scalar(d.get("hdrlen"), None)
        if hdrlen is None:
            hdrlen = float(np.size(e.time)) if e is not None and e.get("time") is not None else 1.0
        base_x = [0.0, (hdrlen + 1) * self.frame_period]
        axes["hdr"].plot(base_x, [0.0, 0.0], "--", BLACK, 1.0, reference=True)
        if nc:
            axes["contrastHdr"] = self._axes("contrastHdr", i_plot)
            axes["contrastHdr"].plot(base_x, [0.0, 0.0], "--", BLACK, 1.0, reference=True)

        # ------------------------------------------------------------------- plot data
        ste_objects = {}
        n_ste = 0 if empty else ste["betaSte"].shape[2]
        with_contrasts = bool(nc) and not empty and e.contrastBetas is not None
        # hEhdrSte = zeros(numberEVs+numberContrasts, plotBetaWeights+1, maxNumberSte) (:156), the
        # error bars stored as glmPlot.m:292-309 stores them (None: MATLAB's 0) -- makeVisible
        # walks it with matlab=True
        n_ev = self.number_evs
        handles = np.full((n_ev + nc, int(pbw) + 1, max(3, n_ste)), None, dtype=object)
        for i_ste in range(1, n_ste + 1):
            objs = []
            only = i_ste != 1
            first = i_ste == 1 and i_plot == 0          # hBeta, hContrastBeta, hHdr, hContrastHdr
            if pbw:
                bars, h = plot_betas(axes["betas"], e.betas, ste["betaSte"][:, :, i_ste - 1],
                                     only, fix_positions=self.fix_errorbar_positions,
                                     matlab_errors=self.matlab)
                objs += h
                _store(handles, 0, n_ev, 0, i_ste, h)
                if first:
                    self.legend_objects["betas"] = bars
                if with_contrasts:
                    bars, h = plot_betas(axes["contrasts"], e.contrastBetas,
                                         ste["contrastBetaSte"][:, :, i_ste - 1], only,
                                         fix_positions=self.fix_errorbar_positions,
                                         matlab_errors=self.matlab)
                    objs += h
                    _store(handles, n_ev, n_ev + nc, 0, i_ste, h)
                    if first:
                        self.legend_objects["contrasts"] = bars
            lines, h = plot_ehdr(axes["hdr"], e.time, e.hdr, ste["hdrSte"][:, :, i_ste - 1],
                                 ste_only=only)
            objs += h
            _store(handles, 0, n_ev, int(pbw), i_ste, h)
            if i_ste == 1:
                self.ehdr_lines += lines
            if first:
                self.legend_objects["hdr"] = lines
            if with_contrasts:
                lines, h = plot_ehdr(axes["contrastHdr"], e.time, e.contrastHdr,
                                     ste["contrastHdrSte"][:, :, i_ste - 1], ste_only=only)
                objs += h
                _store(handles, n_ev, n_ev + nc, int(pbw), i_ste, h)
                if i_ste == 1:
                    self.ehdr_lines += lines
                if first:
                    self.legend_objects["contrastHdr"] = lines
            if only:                            # set(hEhdrSte(:,:,iSte),'visible','off')
                for o in objs:
                    o.visible = False
            ste_objects[i_ste] = objs
        options = options + [NO_ERROR_BARS]

        # the deconvolution (glmPlot.m:344-365), drawn without error bars
        deconv_time = np.zeros(1)
        if self.plot_deconvolution and volume_indices is not None and np.size(volume_indices):
            dp = self.deconv_params
            if nc:
                dp = dp.copy(deep=False) if isinstance(dp, MatStruct) else MatStruct(dict(dp))
                dp.contrasts = self.params.contrasts
            ed, _ = self._get_estimates(self.deconv_d, _estimate_params(dp, self.deconv_d,
                                                                       self.matlab),
                                        volume_indices)
            if ed is not None:
                deconv_time = np.asarray(ed.time, dtype=float).ravel()
                if _if(_matlab_any(_matlab_any(ed.hdr))):
                    lines, _ = plot_ehdr(axes["hdr"], ed.time, _mmean(ed.hdr, 2))
                    self.deconv_lines += lines
                    if nc:
                        if ed.contrastHdr is not None and np.size(ed.contrastHdr):
                            lines, _ = plot_ehdr(axes["contrastHdr"], ed.time,
                                                 _mmean(ed.contrastHdr, 2))
                            self.deconv_lines += lines
                        else:
                            mlr.warn("(glmPlot) Cannot plot contrast for deconvolution analysis")

        # ------------------------------------------------------------------- finalize axes
        scale_text = {}
        if not empty and np.size(e.betas):
            if i_plot == 0:                     # legend(hBeta, EVnames, ...) etc. (:376-418)
                self.legends_made = True
            if pbw:
                a = axes["betas"]
                # the baseline across get(betaAxes,'Xlim') (:372), the bars' extent; the axes'
                # limits then MATLAB's automatic ones (rounded out to its ticks: section F)
                a.plot(a.xlim, [0.0, 0.0], "--", BLACK, 1.0, reference=True)
                a.xlim = matlab_auto_limits(a.xlim[0], a.xlim[1], a.width)
                self._scale(a, e.betas, _nanmax3(ste["betaSte"]), scale_text)
                if i_plot == 0:
                    a.ylabel = "Beta\nEstimates"
                if with_contrasts:
                    a = axes["contrasts"]
                    a.plot(a.xlim, [0.0, 0.0], "--", BLACK, 1.0, reference=True)
                    a.xlim = matlab_auto_limits(a.xlim[0], a.xlim[1], a.width)
                    self._scale(a, e.contrastBetas, _nanmax3(ste["contrastBetaSte"]), scale_text,
                                zero_if_all_nan=True)
                    if i_plot == 0:
                        a.ylabel = "Contrast\nEstimates"
            t_end = float(np.asarray(e.time, dtype=float).ravel()[-1])
            xmax = max(float(deconv_time[-1]), t_end) + self.frame_period / 2
            a = axes["hdr"]
            a.xlim = (0.0, xmax)
            with np.errstate(invalid="ignore"):
                self._scale(a, e.hdr, np.abs(_nanmax3(ste["hdrSte"])), scale_text)
            if i_plot == 0:
                a.ylabel = "Scaled HRF\n% Signal change"
            if nc:
                a = axes["contrastHdr"]
                a.xlim = (0.0, xmax)
                if with_contrasts:
                    self._scale(a, e.contrastHdr, _nanmax3(ste["contrastHdrSte"]), scale_text,
                                zero_if_all_nan=True)
                if i_plot == 0:
                    a.ylabel = "Scaled Contrast HRF\n% Signal change"
                a.xlabel = "Time (sec)"
            else:
                axes["hdr"].xlabel = "Time (sec)"
        else:
            # no estimate: the finalization is skipped (:369) and the axes keep MATLAB's
            # automatic limits -- [0 1] for an empty axes, around the baseline for an HDR axes
            # holding only that (section F, roiEmpty: 0..60 and -1..1); an axes with the
            # deconvolution's responses keeps the window's
            for a in axes.values():
                if not a.objects:
                    a.xlim, a.ylim = (0.0, 1.0), (0.0, 1.0)
                elif all(o.reference for o in a.objects):
                    a.xlim = matlab_auto_limits(base_x[0], base_x[1], a.width)
                    a.ylim = (-1.0, 1.0)
        col = Column(kind=kind, title=list(title), options=options, value=1,
                     ste_objects=ste_objects, axes=axes, scale_text=scale_text,
                     button="Plot the time series for " + title[0], target=target, estimates=e,
                     n_voxels=n_voxels, n_total=n_total, volume_indices=volume_indices,
                     label=label, handles=handles)
        return col, title, buttons

    def _axes(self, kind, column) -> GAxes:
        return GAxes(kind, column, self.color_order, consistent_colors=self.consistent_colors,
                     width=axes_width(column, self.n_rois))

    def _scale(self, ax, values, ste, scale_text, *, zero_if_all_nan=False):
        """makeScaleEditButton: the axes' YLim and the two edits' strings (num2str)."""
        lim = scale_limits(values, ste, zero_if_all_nan=zero_if_all_nan)
        if lim is None:
            # MATLAB's YLim would be invalid (it errors): the axes keep automatic limits
            scale_text[(ax.kind, "max")] = ""
            scale_text[(ax.kind, "min")] = ""
            return
        ax.ylim = lim
        scale_text[(ax.kind, "max")] = mlab.num2str(lim[1])
        scale_text[(ax.kind, "min")] = mlab.num2str(lim[0])

    def _ste_choices(self, e, i_plot, bootstrap, empty):
        """The error bars of each popup choice, stacked along the third dimension (betaSte,
        contrastBetaSte, hdrSte, contrastHdrSte), the bootstrap intervals last (glmPlot.m:
        240-251: no value for the responses). MATLAB draws a stored interval -- its full width,
        getGlmStatistics.m:890 -- as +- that width, twice its width; fixed: +- half of it
        (``fix_bootstrap_ci``)."""
        out = {}
        if empty or e is None:
            return {k: np.zeros((0, 0, 0)) for k in ("betaSte", "contrastBetaSte", "hdrSte",
                                                      "contrastHdrSte")}
        for k in ("betaSte", "contrastBetaSte", "hdrSte", "contrastHdrSte"):
            a = e.get(k)
            if a is None:
                out[k] = None
                continue
            a = np.asarray(a, dtype=float)
            out[k] = a.reshape(a.shape + (1,) * (3 - a.ndim)) if a.ndim < 3 else a
        if bootstrap:
            half = 2.0 if self.fix_bootstrap_ci else 1.0
            for k, ci in (("betaSte", "bootstrapBetaCIs"),
                          ("contrastBetaSte", "bootstrapContrastCIs")):
                if out[k] is None:
                    continue
                cis = e.get(ci)
                add = None
                if cis is not None and np.size(cis):
                    try:
                        add = _mmean(np.asarray(cis, dtype=float).reshape(
                            out[k].shape[:2] + (-1,)), 2) / half
                    except ValueError:          # (MATLAB errors: sizes that do not match)
                        add = None
                if add is None:
                    add = np.full(out[k].shape[:2], np.nan)
                out[k] = np.concatenate([out[k], add[:, :, None]], axis=2)
            for k in ("hdrSte", "contrastHdrSte"):
                if out[k] is not None:
                    out[k] = np.concatenate([out[k], np.full(out[k].shape[:2] + (1,), np.nan)],
                                            axis=2)
        return out

    # -- the figure ----------------------------------------------------------------------------
    def _layout(self):
        """(rows, ncols, {kind: (row, rowspan)}, column starts, legend column)."""
        rows = {}
        r = 0
        for kind in AXES_KINDS:
            if kind in ("betas", "contrasts") and not self.plot_beta_weights:
                continue
            if kind in ("contrasts", "contrastHdr") and not self.number_contrasts:
                continue
            rows[kind] = (r, _Y_UNITS[kind])
            r += _Y_UNITS[kind]
        starts = [0]
        for _ in self.columns[1:]:
            starts.append(starts[-1] + (_X_UNITS["voxel"] if len(starts) == 1 else
                                        _X_UNITS["roi"]))
        last = starts[-1] + (_X_UNITS["voxel"] if len(self.columns) == 1 else _X_UNITS["roi"])
        legend_col = last + _X_UNITS["gap"]
        return r, legend_col + _X_UNITS["legend"], rows, starts, legend_col

    def spec(self) -> FigureSpec:
        """The figure for the current state: the panels of every column, then the legends. A
        panel whose axes did not change since the last spec is the very same object."""
        nrows, ncols, rows, starts, legend_col = self._layout()
        panels = []
        for k, col in enumerate(self.columns):
            span = _X_UNITS["voxel"] if k == 0 else _X_UNITS["roi"]
            for kind in AXES_KINDS:
                ax = col.axes.get(kind)
                if ax is None:
                    continue
                key = ax.tag
                hit = self._panels.get(key)
                if hit is not None and hit[0] == ax.version:
                    panels.append(hit[1])
                    continue
                p = _axes_panel(ax, rows[kind][0], starts[k], rows[kind][1], span)
                self._panels[key] = (ax.version, p)
                panels.append(p)
        legends = self._legends(rows, legend_col)
        panels += legends
        return FigureSpec(self.name, nrows, ncols, panels, font_size=FONT_SIZE)

    def _legends(self, rows, legend_col):
        """glmPlot.m:378, 392, 403, 416: the legends of the voxel column's first bars and lines
        (hBeta, hContrastBeta, hHdr, hContrastHdr), each entry looking as the object is drawn --
        a bar's face colour; a line's colour and width with its marker, the marker's face in the
        EV's colour and its black edge (plotEhdr, glmPlot.m:711) -- in the legend column (panels
        without axes holding only the legend). None when the voxel column has no estimate:
        MATLAB makes the legends while finalizing its axes, which it skips then (:369)."""
        hit = self._panels.get("legends")
        if hit is not None:
            return hit[1]
        out = []
        if self.legends_made:
            span = _X_UNITS["legend"]
            objs = self.legend_objects
            for kind, names in (("betas", self.ev_names), ("contrasts", self.contrast_names),
                                ("hdr", self.ev_names), ("contrastHdr", self.contrast_names)):
                if not objs.get(kind) or kind not in rows:
                    continue
                entries = [_legend_entry(n, o) for n, o in zip(names, objs[kind])]
                out.append(_legend_panel(entries, rows[kind], legend_col, span,
                                         "legend:" + kind))
        self._panels["legends"] = (0, out)
        return out

    # -- the controls --------------------------------------------------------------------------
    def params_info(self) -> list:
        """The figure's uicontrols as the dialog's rows: per column its error-bar popup, the
        scale edits of its axes (max, min) and its time-series button; then the deconvolution
        toggles."""
        info = []
        for k, col in enumerate(self.columns):
            info.append([self._popup_name(col), list(col.options), "type=popupmenu",
                         "The error bars shown (MATLAB's popup under the column)"])
            for kind in AXES_KINDS:
                if (kind, "max") not in col.scale_text:
                    continue
                for which in ("max", "min"):
                    info.append([self._scale_name(col, kind, which),
                                 col.scale_text[(kind, which)], "type=string",
                                 f"The {which} of the {_AXES_LABELS[kind]} axes' y scale "
                                 "(MATLAB's edit box beside it)"])
            info.append([f"tseries{k}", 0, "type=pushbutton", f"buttonString={col.button}",
                         "callback", self._tseries_callback(k),
                         "Opens the time series of the voxel or the ROI, with the model, in a new "
                         "window"])
        if self.has_toggles:
            info.append(["Show deconvoluted HDR", 1 if self.show_deconvolution else 0,
                         "type=checkbox", "The deconvolution analysis' responses (MATLAB's "
                         "'Show deconvoluted HDR' / 'Hide deconvoluted HDR' button)"])
            info.append(["Show estimated HDR", 1 if self.show_estimated else 0, "type=checkbox",
                         "The estimated responses (MATLAB's 'Hide estimated HDR' / 'Show "
                         "estimated HDR' button)"])
        return info

    @staticmethod
    def _popup_name(col):
        return f"Error bars ({col.label})"

    @staticmethod
    def _scale_name(col, kind, which):
        return f"{_AXES_LABELS[kind]} {which} ({col.label})"

    def _tseries_callback(self, k):
        def fn(*args):
            try:
                return self.plot_time_series(k)
            except Exception as e:  # noqa: BLE001  (a callback's error is reported, as MATLAB's)
                from ..core.ui import report_error
                report_error(e, "(glmPlot) time series")
            return None
        return fn

    def defaults(self) -> dict:
        from ..core.paramsinfo import defaults_of, parse_params_info
        return defaults_of(parse_params_info(self.params_info()))

    def dialog_callback(self, values):
        """An edit in the controls: MATLAB's callback of the control edited, then the figure
        redrawn."""
        if self.closed:
            return None
        values = dict(values)
        old = self._last
        self._last = dict(values)
        changed = False
        for col in self.columns:
            name = self._popup_name(col)
            if name in values and values[name] != old.get(name) and values[name] in col.options:
                try:
                    self.make_visible(col, col.options.index(values[name]) + 1)
                except MatlabError as err:      # (matlab=True: MATLAB's callback error)
                    mlr.warn(f"(glmPlot) {err}")
                changed = True
            for (kind, which) in list(col.scale_text):
                name = self._scale_name(col, kind, which)
                if name in values and str(values[name]) != str(old.get(name)):
                    changed = self.change_scale(col, kind, which, values[name]) or changed
        if self.has_toggles:
            for name, fn in (("Show deconvoluted HDR", self.toggle_deconvolution),
                             ("Show estimated HDR", self.toggle_estimated)):
                if name in values and _num(values[name]) != _num(old.get(name)):
                    fn(bool(_num(values[name])))
                    changed = True
        if changed:
            self.draw()
        return None

    def make_visible(self, col, value):
        """makeVisible for a popup: every error bar of the column hidden, then those of choice
        ``value`` (1-based) shown unless it is 'No error bars'. MATLAB's handle array holds zeros
        where nothing was stored -- the voxel column's, where the ROIs' other choices would be --
        and setting 'visible' on handle 0, the root, errors: its call hides the error bars stored
        before the first zero (all of the voxel's), then stops, so they cannot be shown again
        (section F). Fixed here; ``matlab=True`` does as MATLAB and raises its error."""
        if isinstance(col, int):
            col = self.columns[col]
        col.value = int(value)
        try:
            if self.matlab and col.handles is not None:
                self._matlab_make_visible(col)
                return
            for objs in col.ste_objects.values():
                for o in objs:
                    o.visible = False
            if col.value != len(col.options):
                for o in col.ste_objects.get(col.value, []):
                    o.visible = True
        finally:
            for ax in col.axes.values():
                ax.changed()

    def _matlab_make_visible(self, col):
        """``set(hAxes,'visible','off')``, then ``set(hAxes(:,:,handleNum),'visible','on')``
        unless 'No error bars': the handles in MATLAB's (column-major) order, a 0 an error."""
        root = "Unrecognized property visible for class Root."
        for o in col.handles.ravel(order="F"):
            if o is None:
                raise MatlabError(root)
            o.visible = False
        if col.value != len(col.options) and col.value <= col.handles.shape[2]:
            for o in col.handles[:, :, col.value - 1].ravel(order="F"):
                if o is None:
                    raise MatlabError(root)
                o.visible = True

    def change_scale(self, col, kind, which, text) -> bool:
        """changeScale: the axes' y min or max set to ``str2num`` of the edit's text (an
        invalid number or limits that do not increase change nothing, as MATLAB's error).
        Returns whether the axes changed."""
        from ..core.mlrutil import str2num
        if isinstance(col, int):
            col = self.columns[col]
        ax = col.axes[kind]
        col.scale_text[(kind, which)] = str(text)
        try:
            val = str2num(str(text)) if not isinstance(text, (int, float)) else float(text)
        except Exception:  # noqa: BLE001
            val = None
        if val is None or np.size(val) != 1:
            mlr.warn(f"(glmPlot) '{text}' is not a number")
            return False
        val = float(np.ravel(np.asarray(val, dtype=float))[0])
        lo, hi = ax.ylim if ax.ylim is not None else (None, None)
        if which == "min":
            lo = val
        else:
            hi = val
        if lo is None or hi is None or not hi > lo:
            mlr.warn("(glmPlot) the y scale's minimum must be below its maximum")
            return False
        ax.ylim = (lo, hi)
        ax.changed()
        return True

    def toggle_deconvolution(self, on):
        """makeVisible for 'Show deconvoluted HDR': the deconvolution's lines (no markers)."""
        self.show_deconvolution = bool(on)
        for o in self.deconv_lines:
            o.visible = self.show_deconvolution
        self._touch_hdr()

    def toggle_estimated(self, on):
        """makeVisible for 'Hide estimated HDR': the estimated responses' lines (their error
        bars stay)."""
        self.show_estimated = bool(on)
        for o in self.ehdr_lines:
            o.visible = self.show_estimated
        self._touch_hdr()

    def _touch_hdr(self):
        for col in self.columns:
            for kind in ("hdr", "contrastHdr"):
                if kind in col.axes:
                    col.axes[kind].changed()

    def plot_time_series(self, k, *, show=True):
        """The time-series button of column ``k`` (eventRelatedPlotTSeries): a new window with
        the voxel's or the ROI's time series, the stimuli, the model, their FFTs and the EV
        checkboxes. Returns the :class:`TSeriesPlot` (None when there is nothing to plot)."""
        col = self.columns[int(k)]
        tp = TSeriesPlot.make(self.v, self.params, self.d, col.target, self.scan, self.group,
                              fix_tseries=self.fix_tseries,
                              fix_fft_frequencies=self.fix_fft_frequencies, matlab=self.matlab)
        if tp is None:
            return None
        self.tseries_plots.append(tp)
        if show:
            tp.show()
        return tp

    # -- the window ----------------------------------------------------------------------------
    def show(self):
        """selectGraphWin and the controls beside it. Returns self."""
        self.handle = mlr.ui.show_figure(self.spec())
        if self.handle is not None:
            self.handle.on_close(self._figure_closed)
        self._last = self.defaults()
        self._open_dialog()
        return self

    def _open_dialog(self):
        self._generation += 1
        gen = self._generation
        self.dialog = mlr.ui.params_dialog(
            self.name + self.dialog_title_suffix, self.params_info(), dict(self._last),
            callback=lambda p, g=gen: self._from_dialog(g, p),
            cancel_callback=lambda g=gen: self._dialog_closed(g))

    def _from_dialog(self, gen, values):
        if gen != self._generation or self.closed:
            return None
        return self.dialog_callback(values)

    def _dialog_closed(self, gen):
        if gen == self._generation:
            self.dialog = None

    def draw(self) -> bool:
        if self.closed or self.handle is None:
            return False
        return self.handle.update(self.spec())

    def _figure_closed(self):
        """The figure went (closed, or replaced in its window): its controls go with it."""
        self.handle = None
        self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self._generation += 1
        h, self.handle = self.handle, None
        if h is not None:
            h.close()
        dlg, self.dialog = self.dialog, None
        if dlg is not None:
            try:
                dlg.close()
            except RuntimeError:              # (its Qt object is already gone)
                pass


def _num(x):
    try:
        return float(np.ravel(np.asarray(x, dtype=float))[0])
    except (TypeError, ValueError, IndexError):
        return None


def _one_voxel(e):
    """getEstimates' output for one voxel as MATLAB holds it: the trailing voxel dimension of
    one dropped (EVs x components, samples x EVs, ...); the bootstrap intervals as they are."""
    out = e.copy(deep=False)
    for k in ("betas", "betaSte", "contrastBetas", "contrastBetaSte", "hdr", "hdrSte",
              "contrastHdr", "contrastHdrSte"):
        a = e.get(k)
        if a is not None and np.ndim(a) == 3:
            out[k] = np.asarray(a)[:, :, 0]
    return out


def _nanmax3(a):
    """``max(a, [], 3)`` (NaN ignored unless every value is NaN); a missing array: None."""
    if a is None:
        return None
    a = np.asarray(a, dtype=float)
    if a.shape[2] == 0:
        return np.full(a.shape[:2], np.nan)
    with np.errstate(invalid="ignore"):
        ok = ~np.isnan(a)
        out = np.where(ok, a, -np.inf).max(axis=2)
    return np.where(ok.any(axis=2), out, np.nan)


class _Cancelled(Exception):
    """The user cancelled the choice of a deconvolution analysis (glmPlot returns)."""


# ==============================================================================================
# GAxes -> Panel
# ==============================================================================================
def _trace(x, y, style, color, **kw):
    """A :class:`Trace` (its fields as keywords: width, symbol, label, linestyle, alpha,
    markerfacecolor, edgecolor)."""
    return Trace(np.asarray(x, dtype=float), np.asarray(y, dtype=float), style, tuple(color),
                 **kw)


def _errorbar_trace(o: GObject, xlim):
    """An error bar object as one line of NaN-separated vertical segments with caps."""
    x, y, e = (np.asarray(a, dtype=float).ravel() for a in (o.x, o.y, o.err))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(e)
    x, y, e = x[ok], y[ok], e[ok]
    if xlim is not None:
        span = float(xlim[1] - xlim[0])
    elif x.size > 1:
        span = float(x.max() - x.min())
    else:
        span = 1.0
    cap = CAP_FRACTION * span / 2
    nan = np.full(x.size, np.nan)
    xs = np.column_stack([x, x, nan, x - cap, x + cap, nan, x - cap, x + cap, nan]).ravel()
    ys = np.column_stack([y - e, y + e, nan, y - e, y - e, nan, y + e, y + e, nan]).ravel()
    return _trace(xs, ys, "line", o.color, width=1.0)


def _line_trace(o: GObject):
    """A line object as one trace: its colour, width and line style, and -- when its marker has
    a face or an edge (plotEhdr: getsymbol's marker, MarkerFaceColor the EV's colour,
    MarkerEdgeColor 'k') -- its markers on it, filled and outlined so; the deconvolution's lines
    (face and edge 'none', glmPlot.m:444) without markers. None: nothing to draw."""
    if o.marker and (o.marker_face is not None or o.marker_edge is not None):
        if o.line_style == "none":
            return _trace(o.x, o.y, "points", o.color, width=o.width, symbol=o.marker,
                          markerfacecolor=o.marker_face, edgecolor=o.marker_edge)
        return _trace(o.x, o.y, "linepoints", o.color, width=o.width, symbol=o.marker,
                      linestyle=o.line_style, markerfacecolor=o.marker_face,
                      edgecolor=o.marker_edge)
    if o.line_style == "none":
        return None
    return _trace(o.x, o.y, "line", o.color, width=o.width, linestyle=o.line_style)


def _axes_panel(ax: GAxes, row, col, rowspan, colspan) -> Panel:
    traces, hlines = [], []
    for o in ax.objects:
        if not o.visible:
            continue
        if o.kind == "line":
            if o.reference:
                hlines.append((float(o.y[0]), o.color, o.line_style))
                continue
            t = _line_trace(o)
            if t is not None:
                traces.append(t)
        elif o.kind == "errorbar":
            traces.append(_errorbar_trace(o, ax.xlim))
        elif o.kind == "bar":
            xe = np.asarray(o.x_end, dtype=float)
            y = np.asarray(o.y, dtype=float)
            ok = np.isfinite(y)
            if ok.any():
                traces.append(_trace(xe[ok], y[ok], "bars", o.color, width=o.bar_draw_width))
    return Panel(row, col, rowspan=rowspan, colspan=colspan, title=ax.title, xlabel=ax.xlabel,
                 ylabel=ax.ylabel, traces=traces, xlim=ax.xlim, ylim=ax.ylim, xticks=ax.xticks,
                 hlines=hlines, tag=ax.tag)


def _legend_entry(label, o: GObject):
    """The legend entry of a graphics object (MATLAB's legend shows it as drawn): a bar's face
    colour as a filled box; a line with its width, line style and markers."""
    if o.kind == "bar":
        return (label, "fill", o.color, None)
    style = o.line_style if o.line_style in LINE_STYLES else "-"
    if o.marker and (o.marker_face is not None or o.marker_edge is not None):
        return (label, "linepoints", o.color, o.marker,
                dict(width=o.width, linestyle=style, markerfacecolor=o.marker_face,
                     edgecolor=o.marker_edge))
    return (label, "line", o.color, None, dict(width=o.width, linestyle=style))


def _legend_panel(entries, rows, col, colspan, tag) -> Panel:
    """A panel without axes that holds only a legend (MATLAB's legend placed beside the axes):
    one item per entry, outside the panel's limits, carrying the entry's label and look -- a bar's
    or a patch's ('fill': a filled box, as MATLAB's legend shows them), a line's, a marker's.
    An entry is ``(label, style, color, symbol)`` or ``(label, style, color, symbol, fields)``,
    ``fields`` more of the Trace's (linestyle, width, markerfacecolor, edgecolor)."""
    row, rowspan = rows
    traces = []
    for entry in entries:
        label, style, color, symbol = entry[:4]
        fields = dict(entry[4]) if len(entry) > 4 else {}
        if style == "fill":
            traces.append(_trace([-10.0, -9.0, -9.0, -10.0], [-10.0, -10.0, -9.0, -9.0], "fill",
                                 color, label=str(label), **fields))
        else:
            traces.append(_trace([-10.0], [-10.0], style, color, symbol=symbol, label=str(label),
                                 **fields))
    return Panel(row, col, rowspan=rowspan, colspan=colspan, traces=traces, legend=True,
                 axis_off=True, xlim=(0.0, 1.0), ylim=(0.0, 1.0), tag=tag)


# ==============================================================================================
# eventRelatedPlotTSeries and plotModelTSeries
# ==============================================================================================
def _roi_voxel_tseries(v, coords, scan, group, first, n_frames):
    """The time series (voxels x frames, double: loadROITSeries' 'block' class) of the ROI's
    voxels ``coords`` (3 x n), frames first+1 .. first+n_frames, read a part of a slice at a time
    (analysis/glmv2/rois.py read_box_voxels: never the whole box); the voxels in the box's
    column-major order, returned with their coordinates in that order."""
    from ..analysis.glmv2.rois import read_box_voxels
    c = np.asarray(coords, dtype=np.int64)[:3]
    lo, hi = c.min(axis=1), c.max(axis=1)
    bdims = hi - lo + 1
    mask = np.zeros(tuple(int(n) for n in bdims), dtype=bool)
    mask[c[0] - lo[0], c[1] - lo[1], c[2] - lo[2]] = True
    lin = (c[0] - lo[0]) + bdims[0] * ((c[1] - lo[1]) + bdims[1] * (c[2] - lo[2]))
    order = np.argsort(lin, kind="stable")
    box = np.column_stack([lo, hi]).astype(float)
    ts = read_box_voxels(view_get(v, "tseriesPathStr", scan, group), box, mask, int(first),
                         int(n_frames), "double", int(view_get(v, "nSlices", scan, group)))
    return ts, c[:, order]


def tseries_data(v, d, target, scan, group, *, fix_tseries=True):
    """eventRelatedPlotTSeries' data (glmPlot.m:485-502): the voxel's (``target`` [x, y, s]) or
    the ROI's (an ROI struct) time series in percent signal change over the analysed frames, and
    the estimates its model is made of. Returns a dict: ``title``, ``actual`` (nFrames),
    ``ehdr`` (EVs x components), ``n_voxels`` (an ROI: the voxels averaged), or None (an ROI
    without voxel in the scan: MATLAB errors).

    MATLAB converts the series to percent with the mean of *every* frame, junk frames included,
    then drops those (the GLM converts with the analysed frames' mean: a junk frame much
    brighter shifts the whole plotted series against the model); and for an ROI it takes the
    percent of the voxels' mean series -- each voxel weighted by its baseline -- over every voxel
    with a time series, while the model averages the estimates (each voxel by its own baseline,
    as the GLM fits them) of the voxels that have one (nanmean). Fixed (``fix_tseries``): the
    analysed frames, each voxel in percent of its own mean, averaged over the voxels with an
    estimate -- exactly the series the model was fitted to, so 'Subtract unchecked EVs' leaves
    the residuals of the EVs checked -- and the title says how many voxels that is ('ROI name
    Time Series (n=7)'). As MATLAB's, an ROI's series is not restricted to the r2 clip of its
    column (the column's button names that column's voxels: 'ROI name (n=6/7)')."""
    from ..io.tseries import load_tseries
    junk = int(_scalar(view_get(v, "junkFrames", scan, group), 0))
    n_frames = int(_scalar(view_get(v, "nFrames", scan, group)))
    ehdr_vol = _five_d(d.ehdr)
    if isinstance(target, (list, tuple, np.ndarray)) and not isinstance(target, MatStruct):
        x, y, s = (int(t) for t in np.ravel(target)[:3])
        ts = np.asarray(load_tseries(v, scan, s, None, x, y, group=group)).ravel()
        if fix_tseries:
            ts = np.asarray(ts[junk:junk + n_frames], dtype=float)
            with np.errstate(invalid="ignore", divide="ignore"):
                actual = (ts - ts.mean()) / ts.mean() * 100
        else:
            # (MATLAB keeps loadTSeries' class: single with that defaultPrecision)
            with np.errstate(invalid="ignore", divide="ignore"):
                actual = (ts - ts.mean()) / ts.mean() * 100
            actual = np.asarray(actual[junk:junk + n_frames], dtype=float)
        ehdr = np.asarray(ehdr_vol[x - 1, y - 1, s - 1], dtype=float)
        return dict(title="Voxel %i,%i,%i Time Series" % (x, y, s), actual=actual, ehdr=ehdr,
                    n_voxels=1)
    from .glmv2_interrogators import roi_scan_coords
    roi = target
    coords = roi_scan_coords(v, roi, scan, group)
    if coords is None or np.size(coords) == 0:
        mlr.warn(f"(glmPlot) ROI {roi.name} has no voxel in scan {scan}")
        return None
    if fix_tseries:
        ts, c = _roi_voxel_tseries(v, coords, scan, group, junk, n_frames)
    else:
        total = _scalar(view_get(v, "totalFrames", scan, group), None)
        total = int(total) if total is not None else junk + n_frames
        ts, c = _roi_voxel_tseries(v, coords, scan, group, 0, total)
    finite = ~np.isnan(ts).any(axis=1)                 # loadROITSeries drops voxels with NaNs
    n_nan = int((~finite).sum())
    if n_nan:
        mlr.disp(f"(loadROITSeries) Deleted {n_nan}/{ts.shape[0]} "
                 f"({100 * n_nan / ts.shape[0]:0.2f}%) voxels with NaNs in timeseries in ROI "
                 f"{roi.name}")
    ts, c = ts[finite], c[:, finite]
    ehdr_vox = np.asarray(ehdr_vol[c[0] - 1, c[1] - 1, c[2] - 1], dtype=float)   # (n, EVs, comps)
    if fix_tseries:
        has = ~np.all(np.isnan(ehdr_vox.reshape(ehdr_vox.shape[0], -1)), axis=1)
        if has.any():
            ts, ehdr_vox = ts[has], ehdr_vox[has]
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = ts.mean(axis=1, keepdims=True)
            actual = _mmean((ts - mu) / mu * 100, 0) if ts.shape[0] else np.full(n_frames,
                                                                                np.nan)
    else:
        mean_ts = _mmean(ts, 0) if ts.shape[0] else np.full(ts.shape[1], np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            actual = (mean_ts - mean_ts.mean()) / mean_ts.mean() * 100
        actual = actual[junk:junk + n_frames]
    ehdr = _nanmean(ehdr_vox, 0) if ehdr_vox.shape[0] else \
        np.full(ehdr_vol.shape[3:], np.nan)
    title = f"ROI {roi.name} Time Series"
    if fix_tseries:
        # the voxels averaged: every voxel of the ROI with a time series and an estimate -- not
        # only the column's (those in the r2 clip, whose number the button that opens this
        # figure shows: "(n=6/7)"), as MATLAB's figure, whose title says neither
        title += " (n=%i)" % int(ts.shape[0])
    return dict(title=title, actual=np.asarray(actual, dtype=float), ehdr=ehdr,
                n_voxels=int(ts.shape[0]))


def _hstims_are_objects(sp) -> bool:
    """Whether plotStims' hStims is a graphics array (glmPlot.m:560 then picks no EV): its first
    assignment (plotStims.m:68) makes it -- plotFrame's single patch, from the block's top to its
    bottom (:89-92), when the first stimulus pattern drawn holds one stimulus; its zeros(1,n) of
    stripes, the first ending above the bottom (:94-103), when it holds several. ``sp`` the
    :class:`StimsPlot` (its patches in MATLAB's drawing order)."""
    if not sp.patches:
        return False
    y = np.asarray(sp.patches[0][1], dtype=float)
    return bool(np.isclose(float(np.min(y)), float(sp.bottom)))


class TSeriesPlot:
    """eventRelatedPlotTSeries' figure (a new window: the time series with the stimuli, the
    model, the run transitions; the FFTs; the legend) and its controls (plotModelTSeries: a
    checkbox per EV drawn, 'Subtract unchecked EVs from actual timeseries'). Build it with
    :meth:`make`.

    MATLAB's legend lists the EVs ``legendString(h>0)`` picks (glmPlot.m:560), h plotStims'
    hStims, which its first assignment makes (plotStims.m:68): a Patch when the first stimulus
    pattern drawn holds one EV -- and ``h>0`` on graphics objects is false in R2025b (no error):
    no EV in the legend, as in every figure of section F -- or a double array of handles when it
    holds several (the EVs drawn). Either way no EV checkbox exists since R2014b: their loop
    (:618-622) places each with ``findobj(legend,'string',name)``, which finds nothing in a
    legend without text children -- with EVs in the legend the callback errors there, after
    drawing. 'Subtract unchecked EVs' then reads no checkbox (whichEVs = []): the model of every
    EV is drawn and, when it is checked, subtracted. Fixed: every EV drawn in the legend with a
    checkbox, plotModelTSeries as written (``matlab=True``: MATLAB's legend, no checkbox, its
    'Subtract'; ``matlab_error`` the callback's error, if any)."""

    def __init__(self, data, d, *, fix_fft_frequencies=True, matlab=False):
        from ..analysis.glmv2.plotstims import plot_stims, stims_panel
        self.matlab = bool(matlab)
        self.matlab_error = None
        self.title = data["title"]
        self.n_voxels = data["n_voxels"]
        actual = np.asarray(data["actual"], dtype=float)
        self.actual0 = actual
        self.ehdr = np.atleast_2d(np.asarray(data["ehdr"], dtype=float))
        tr = float(_scalar(d.tr))
        self.tr = tr
        n_hdr = int(round(_scalar(d.nhdr)))
        self.color_order = figure_color_order(n_hdr)          # initializeFigure(fignum, d.nhdr)
        acq = _scalar(d.get("acquisitionDelay"), None)
        if acq is None:
            acq = tr / 2
        n = actual.size
        self.time = mlab.mrem(acq, tr) + tr * np.arange(n)
        if fix_fft_frequencies:
            # abs(fft(x))(1:floor(end/2)) starts at frequency 0
            self.frequencies = np.arange(n // 2) / n / tr
        else:
            # MATLAB pairs component k (frequency (k-1)/(n tr)) with k/(n tr)
            self.frequencies = np.arange(1, n // 2 + 1) / n / tr
        design_ss = _scalar(d.get("designSupersampling"), 1.0) or 1.0
        if "EVmatrix" in d and "EVnames" in d:
            onsets, durations, legend = d.EVmatrix, None, _names(d.EVnames)
        elif "stimDurations" in d and "stimvol" in d:
            onsets, durations, legend = _cells(d.stimvol), _cells(d.stimDurations), \
                _names(d.get("stimNames"))
        elif "stimvol" in d:
            onsets, durations, legend = _cells(d.stimvol), None, _names(d.get("stimNames"))
        else:
            raise ValueError("(glmPlot) the analysis has no stimulus times (EVmatrix or stimvol)")
        run_transitions = d.get("runTransitions") if "runTransitions" in d else None
        with np.errstate(invalid="ignore"):
            ylim = (float(np.nanmin(actual)), float(np.nanmax(actual))) if \
                np.isfinite(actual).any() else (0.0, 1.0)
        self.stims = plot_stims(onsets, durations, tr / design_ss, self.color_order, ylim,
                                run_transitions)
        self._stims_panel = stims_panel(self.stims)
        drawn = [k for k, on in enumerate(self.stims.drawn) if on]
        self.drawn = drawn                                    # hStims > 0 as handles
        if not self.matlab:
            self.legend_evs = drawn
            self.box_evs = drawn
        else:
            self.legend_evs = [] if _hstims_are_objects(self.stims) else drawn
            self.box_evs = []
            if self.legend_evs:
                # thisPosition(1) of get(findobj(...),'position') -- found nothing (:619-620)
                self.matlab_error = ("Index exceeds the number of array elements. Index must "
                                     "not exceed 0.")
        self.ev_labels = _unique_labels([legend[k] if k < len(legend) else str(k + 1)
                                         for k in self.box_evs])
        self.legend_strings = [legend[k] if k < len(legend) else "" for k in self.legend_evs] + \
            ["Actual Time Series", "Model Time Series"] + \
            (["Run transitions"] if self.stims.transitions else [])
        self.ylim = self.stims.ylim
        self.xlim = (0.0, float(math.ceil(self.time[-1] + 1))) if n else (0.0, 1.0)

        # the model (glmPlot.m:570-583)
        scm = np.atleast_2d(np.asarray(d.scm, dtype=float))
        self.empty = [int(k) - 1 for k in np.ravel(np.asarray(d.emptyEVcomponents, dtype=float))] \
            if _has(d, "emptyEVcomponents") else []
        self.has_model = scm.shape[1] == self.ehdr.size
        keep = [k for k in range(scm.shape[1]) if k not in set(self.empty)]
        self.scm = scm[:, keep]
        self.model0 = None
        if self.has_model:
            self.model0 = self.scm @ self.ehdr.reshape(-1)[keep]   # reshape(ehdr',[],1)
            if self.model0.size != n:
                mlr.warn(f"(glmPlot) the model has {self.model0.size} frames, the time series "
                         f"{n}: not drawn")
                self.has_model = False
                self.model0 = None
        self.checked = [True] * len(self.box_evs)
        self.subtract = True
        self.actual = self.actual0
        self.model = self.model0
        self.handle = None
        self.dialog = None
        self.closed = False
        self._generation = 0
        self._last = {}
        self._legend = None

    @classmethod
    def make(cls, v, params, d, target, scan, group, *, fix_tseries=True,
             fix_fft_frequencies=True, matlab=False):
        mlr.disp("(glmPlot) Plotting time series")
        with mlr.ui.wait_cursor():
            data = tseries_data(v, d, target, scan, group, fix_tseries=fix_tseries)
        if data is None:
            return None
        return cls(data, d, fix_fft_frequencies=fix_fft_frequencies, matlab=matlab)

    # -- plotModelTSeries ------------------------------------------------------------------------
    def which_evs(self):
        """The EVs (rows of ehdr) checked: those without a checkbox (never on) count as checked.
        (MATLAB pairs the k-th checkbox with the k-th EV, drawn or not.)"""
        out = np.ones(self.ehdr.shape[0], dtype=bool)
        for k, on in zip(self.box_evs, self.checked):
            out[k] = bool(on)
        return out

    def _masks(self):
        """(the EVs in the model, the EVs whose model 'Subtract' takes from the series)."""
        if self.matlab and not self.box_evs:
            # MATLAB's whichEVs is get([],'value') = []: evHdr(~whichEVs,:) = 0 and
            # ehdr(whichEVs,:) = 0 zero nothing -- the whole model, drawn and subtracted
            every = np.ones(self.ehdr.shape[0], dtype=bool)
            return every, every
        which = self.which_evs()
        return which, ~which

    def plot_model_tseries(self):
        """plotModelTSeries: the model of the EVs checked, and -- with 'Subtract' -- the actual
        time series minus the model of the EVs unchecked; the FFTs follow."""
        in_model, subtracted = self._masks()
        keep = [k for k in range(self.ehdr.size) if k not in set(self.empty)]
        if not self.has_model:
            return
        ev = self.ehdr.copy()
        ev[~in_model, :] = 0
        self.model = self.scm @ ev.reshape(-1)[keep]
        if self.subtract:
            eh = self.ehdr.copy()
            eh[~subtracted, :] = 0
            self.actual = self.actual0 - self.scm @ eh.reshape(-1)[keep]
        else:
            self.actual = self.actual0

    @staticmethod
    def fft_half(x):
        """``abs(fft(x))``, the first floor(n/2) components."""
        x = np.asarray(x, dtype=float)
        return np.abs(np.fft.fft(x))[:x.size // 2]

    # -- the figure ------------------------------------------------------------------------------
    def spec(self) -> FigureSpec:
        sp = self._stims_panel
        traces = list(sp.traces)
        traces.append(_trace(self.time, self.actual, "linepoints", BLACK))
        if self.has_model:
            traces.append(_trace(self.time, self.model, "line", RED, linestyle="--"))
        ts = Panel(0, 0, colspan=6, xlabel="Time (s)", ylabel="Percent Signal Change",
                   traces=traces, xlim=self.xlim, ylim=self.ylim, vlines=list(sp.vlines),
                   hlines=[(0.0, GRAY, "--")], tag="tseries")
        f_traces = [_trace(self.frequencies, self.fft_half(self.actual), "linepoints", BLACK)]
        if self.has_model:
            f_traces.append(_trace(self.frequencies, self.fft_half(self.model), "line", RED,
                                   linestyle="--"))
        fft = Panel(1, 2, colspan=4, xlabel="Frequencies (Hz)", ylabel="FFT", traces=f_traces,
                    xlim=(0.0, 1 / self.tr / 2), tag="fft")
        if self._legend is None:
            entries = [(lab, "fill", tuple(self.color_order[k]), None)
                       for lab, k in zip(self.legend_strings, self.legend_evs)]
            entries.append(("Actual Time Series", "linepoints", BLACK, None))       # 'k.-'
            entries.append(("Model Time Series", "line", RED, None,                 # '--r'
                            dict(linestyle="--")))
            if self.stims.transitions:
                entries.append(("Run transitions", "line", BLACK, None,             # plotStims'
                                dict(linestyle=":")))                               # ':k'
            self._legend = _legend_panel(entries, (1, 1), 1, 1, "legend")
        return FigureSpec(self.title, 2, 6, [ts, self._legend, fft], font_size=FONT_SIZE)

    def params_info(self) -> list:
        info = [[lab, 1 if on else 0, "type=checkbox",
                 "Include this EV in the model (MATLAB's checkbox beside its legend entry)"]
                for lab, on in zip(self.ev_labels, self.checked)]
        info.append([SUBTRACT, 1 if self.subtract else 0, "type=checkbox",
                     "Subtract the model of the unchecked EVs from the actual time series"])
        return info

    def callback(self, values):
        """A checkbox changed: plotModelTSeries, then the figure redrawn."""
        if self.closed:
            return None
        values = dict(values)
        self.checked = [bool(_num(values.get(lab, 1 if on else 0)))
                        for lab, on in zip(self.ev_labels, self.checked)]
        self.subtract = bool(_num(values.get(SUBTRACT, 1)))
        self.plot_model_tseries()
        if self.handle is not None:
            self.handle.update(self.spec())
        return None

    def show(self):
        """A new graph window (selectGraphWin(0,'Make new')) and the controls."""
        self.handle = mlr.ui.show_figure(self.spec(), new=True)
        if self.handle is not None:
            self.handle.on_close(self._figure_closed)
        self._generation += 1
        gen = self._generation
        self.dialog = mlr.ui.params_dialog(
            self.title, self.params_info(), None,
            callback=lambda p, g=gen: self.callback(p) if g == self._generation else None,
            cancel_callback=lambda g=gen: self._dialog_closed(g))
        return self

    def _dialog_closed(self, gen):
        if gen == self._generation:
            self.dialog = None

    def _figure_closed(self):
        self.handle = None
        self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self._generation += 1
        h, self.handle = self.handle, None
        if h is not None:
            h.close()
        dlg, self.dialog = self.dialog, None
        if dlg is not None:
            try:
                dlg.close()
            except RuntimeError:
                pass


# ==============================================================================================
# the interrogator
# ==============================================================================================
def _prepare(v, scan_num):
    """glmPlot.m:19-40: the analysis' type, params (convertOldGlmParams), d, the r2 overlay and
    its clip -- or None after MATLAB's message where it returns."""
    from ..analysis.glmv2.design import convert_old_glm_params
    analysis_type = view_get(v, "analysisType")
    params = convert_old_glm_params(view_get(v, "analysisParams"))
    if analysis_type is None or is_empty(analysis_type):
        mlr.warn("(glmPlot) No analysis is loaded")
        return None
    if analysis_type not in GLM_PLOT_TYPES:
        mlr.disp(f"(glmPlot) Wrong type of analysis ({analysis_type})")
        return None
    # (MATLAB reads viewGet(thisView,'d'): the current scan's -- the scan the interrogator is
    # called with)
    d = view_get(v, "d", scan_num)
    if d is None or is_empty(d):
        mlr.disp("(glmPlot) No GLM analysis for scanNum %i" % int(scan_num))
        return None
    r2data = view_get(v, "overlayData", scan_num, 1)
    clip = np.ravel(np.asarray(view_get(v, "overlayClip", 1), dtype=float))
    params = MatStruct() if params is None or is_empty(params) else params
    return str(analysis_type), params, d, np.asarray(r2data), (float(clip[0]), float(clip[1]))


def glm_plot(v, overlay_num, scan_num, x, y, s, roi=None, *, shift_down=False, show=True,
             matlab=False, fix_roi_ste=None, fix_bootstrap_ci=None, fix_tseries=None,
             fix_fft_frequencies=None, fix_errorbar_positions=None, consistent_colors=False):
    """``glmPlot(thisView, overlayNum, scanNum, x, y, s, roi)``: the GLM analysis' figure for the
    voxel (x, y, s) of the scan and the ROIs ``roi`` (structs: the visible ROIs the click falls
    in), with its controls in a dialog beside it (module docstring).

    Returns None -- after MATLAB's message where glmPlot returns (no analysis, another type, no d
    for the scan, the choice of a deconvolution analysis cancelled), or once the figure is shown
    -- or, with ``show=False``, the :class:`GlmPlot` (nothing shown: ``.spec()`` is the figure,
    its methods are the controls' callbacks). ``matlab=True`` reproduces MATLAB's numbers where
    the port fixes them (each fix has its keyword too: ``fix_roi_ste``, ``fix_bootstrap_ci``,
    ``fix_tseries``, ``fix_fft_frequencies``, ``fix_errorbar_positions``) and raises MATLAB's
    error for a crash of the figure; ``consistent_colors``: each line and error bar in its EV's
    colour (MATLAB's SeriesIndex shifts them). ``shift_down`` is ignored, as by MATLAB."""
    prepared = _prepare(v, scan_num)
    if prepared is None:
        return None
    try:
        gp = GlmPlot(v, overlay_num, scan_num, x, y, s, roi, matlab=matlab,
                     fix_roi_ste=fix_roi_ste, fix_bootstrap_ci=fix_bootstrap_ci,
                     fix_tseries=fix_tseries, fix_fft_frequencies=fix_fft_frequencies,
                     fix_errorbar_positions=fix_errorbar_positions,
                     consistent_colors=consistent_colors, _prepared=prepared)
    except _Cancelled:
        return None
    if not show:
        return gp
    gp.show()
    return None
