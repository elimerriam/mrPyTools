"""pRFv2's ``pRFPlot.m``: the interrogator of the pRF analysis' overlays (r2, polarAngle,
eccentricity, rfHalfWidth name it), registered by plugins/pRFv2.py.

A click on a voxel the analysis fitted shows, in the graph window (selectGraphWin):

* the voxel's time series ('k.-') with the model's response ('r-'), the runs' boundaries of a
  concatenation, and the two-line title -- [x y z], r^2, polarAngle (degrees), eccentricity,
  rfHalfWidth, rfType, the RF centre [x= y=] and the correlation of each run --, with the grey
  rectangle that marks the five volumes shown below;
* the RF (imagesc of the model's RF on the stimulus' degrees, axis equal and tight, white dotted
  axes at 0);
* the canonical HRF ('lag: tau:');
* the stimulus of five volumes (t-4 .. t, starting at t = 50) in grey with the RF in red over
  it: moving the mouse over the time series moves the rectangle and the five volumes
  (pRFPlotMoveMouse) -- the figure's ``on_move``.

The RF and the five stimulus panels are drawn right side up with their y axis' labels the
stimulus' y, upwards (:func:`stimulus_grid_image`: the images unflipped, ydir 'normal', MATLAB's
``axis xy``). MATLAB draws ``flipud(rfModel')`` and ``flipud(im')`` with imagesc / image, which
leave the axes' YDir 'reverse' (axis ij) and their YData rising: the pictures are right side up
too, but the y ticks run from -h/2 at the top to +h/2 at the bottom, so an RF in the upper field
sits next to a negative label (the title's [x= y=] is right) -- ``matlab=True`` (:class:`PRFPlot`,
:func:`prf_plot`) draws them so (docs/differences.md, "pRFPlot").

The model comes from analysis/prf/fit.py pRFFit (getModelResponse with the voxel's stored
params) -- computed with the model the analysis' voxels were fitted with, which its d names
(:func:`analysis_model`: a 'gaussian-DoG-CSS' analysis MATLAB made holds pRF_divNorm fits, one
the port made pRF_DoG_CSS fits; said once per analysis when it is not what the rfType runs
now). A voxel the analysis did not fit -- or any voxel with Shift held down -- is fitted
now (pRFFit's interrogator form, with the analysis' model; with Shift its parameter dialog asks
again, and those parameters decide) and the four overlays get its values (overlayDataReplace),
as MATLAB does; no figure then (pRFFit's own 'pRFFit_getModelResidual' window shows the fit).

When the click is inside ROIs (and without Shift), the window 'pRFPlotROI' shows each ROI's
voxels above the r2 overlay's minimum (pRFPlotROI): the RF coverage (circles of rfHalfWidth,
darker for higher r2), the RF centres, eccentricity against rfHalfWidth with an r2-weighted
line fitted within 6 degrees, and for gaussian-hdr the histograms of the HRF parameters with
jgMatlab's plotmean (an arrow and the mean's value: :func:`plot_mean`). As MATLAB's global
gpRFPlotROI, it is drawn again only when the ROIs, the r2 minimum, the analysis, the scan or
the group changed. MATLAB's ``axis square`` there (a square box with the stimulus' limits) has
no FigureSpec equivalent: the coverage and centre panels keep MATLAB's limits and take their
grid cell's shape (docs/differences.md, "pRF analysis (v2)").

The time series' axis is MATLAB's ``axis tight`` once, when the figure is drawn -- around the
time series and the rectangle at :data:`START_T` --, and pRFPlotMoveMouse follows the mouse
inside that axis; vline / hline are MATLAB's dotted black ('k:') by default.

The port's own rfType 'gaussian-elliptical' (analysis/prf/models.py pRF_elliptical; MATLAB's
pRFv2 has no such model): the title adds the voxel's sigmaRatio and theta (degrees; NaN for a
circle) from their overlays after rfHalfWidth (the equal-area SD), MATLAB's line unchanged for
the other rfTypes; the RF panel shows the model's RF, the ellipse; for an analysis whose model
has a shape -- the overlays sigmaRatio and theta among its extra_overlays (:data:`SHAPE_OVERLAYS`)
-- pRFPlotROI draws each RF's 1-SD ellipse from the voxel's overlays alone, semi-axes
rfHalfWidth*sqrt(sigmaRatio) along theta and rfHalfWidth/sqrt(sigmaRatio) across (at the install
the fit's rfWidth*sigmaRatio and rfWidth), so that a voxel fitted again with Shift -- whose values
go into the overlays only -- shows its new shape, and a NaN theta (a circle; a Shift refit with an
rfType that has no shape) the circle of rfHalfWidth (:class:`_Ellipses`, :func:`plot_ellipse`);
the other rfTypes keep MATLAB's circles of rfHalfWidth. A voxel fitted now gets rfHalfWidth and
the model's own overlays from the model's overlay_values, as the driver's.

The port's own hrfType 'GLMsingle library' (analysis/prf/hrflibrary.py; docs/differences.md, "the
port's own HRF option 'GLMsingle library'"): a stored voxel's model is pRFFit's getModelResponse
with the voxel's library HRF -- d.hrfIndex (else the analysis' hrfIndex overlay there) --, and
the HRF panel draws that kernel (getModelResponse's canonical: the response the fit convolved
with -- to a stimulus lasting one time step of the stimulus -- sampled at the frame period, as
MATLAB's panel samples the canonical gamma at the frame period)
titled "HRF k of 20 (GLMsingle)" instead of MATLAB's "lag: tau:" (unchanged for the canonical
HRF); a voxel fitted now (or again with Shift, whose dialog can change hrfType) sets the hrfIndex
overlay too -- the fit's hrfIndex, NaN for a fit with the canonical HRF; neither passes hrfIndex
to the fit, which chooses the HRF again.
"""

from __future__ import annotations

import numpy as np

from ..analysis.prf.hrflibrary import LIBRARY, LIBRARY_SIZE, hrf_type
from ..core import memo
from ..core.mlr import mlr
from ..core.view import view_get, view_set
from ..io.matfile import MatStruct, is_empty
from ..mlab import as_cell_items, mcolon, mround
from .figure import BLACK, FigureSpec, Image, Panel, Trace

__all__ = ["prf_plot", "pRFPlot", "PRFPlot", "prf_plot_roi_spec", "r2d", "plot_circle",
           "plot_ellipse", "parula", "plot_mean", "analysis_model", "stimulus_grid_image",
           "ROI_WINDOW", "START_T", "TITLE_SHAPE", "SHAPE_OVERLAYS", "HRF_TITLE"]

#: mlrSmartfig('pRFPlotROI','reuse')
ROI_WINDOW = "pRFPlotROI"
#: gpRFPlot.t: the first volume of the stimulus panels ('FIX: Start time')
START_T = 50
#: the model's own overlays the title shows after rfHalfWidth (pRF_elliptical's shape)
TITLE_SHAPE = ("sigmaRatio", "theta")
#: the overlays of a model's shape (models.Model.extra_overlays: pRF_elliptical's) from which,
#: with rfHalfWidth, pRFPlotROI draws each RF's ellipse (:class:`_Ellipses`)
SHAPE_OVERLAYS = ("sigmaRatio", "theta")
#: the HRF panel's title for a voxel of an analysis fitted with hrfType 'GLMsingle library'
#: (``%i``: its hrfIndex, the library's size, hrflibrary.LIBRARY_SIZE)
HRF_TITLE = "HRF %i of %i (GLMsingle)"
#: the overlay of each voxel's library HRF (analysis/prf/driver.py HRF_INDEX_OVERLAY)
_HRF_INDEX = "hrfIndex"
WHITE = (1.0, 1.0, 1.0)
RECT_GRAY = (0.7, 0.7, 0.7)

_ROI_STATE: dict = {}             # MATLAB's global gpRFPlotROI

# MATLAB's default colormap since R2014b, parula, which imagesc uses in pRFPlot's RF panel: its
# exact 256 entries are MathWorks' table; these anchors (every tenth of the map, read off
# parula(11) to four decimals) interpolated linearly give a map within ~0.01 of it.
_PARULA_ANCHORS = np.array([
    [0.2422, 0.1504, 0.6603], [0.2803, 0.2782, 0.9221], [0.2440, 0.4358, 0.9988],
    [0.1540, 0.5902, 0.9218], [0.0297, 0.7082, 0.8163], [0.1938, 0.7758, 0.6251],
    [0.5044, 0.7993, 0.3480], [0.8634, 0.7406, 0.1596], [0.9892, 0.8136, 0.1885],
    [0.9572, 0.9070, 0.1182], [0.9769, 0.9839, 0.0805]])


def parula(m=256) -> np.ndarray:
    """MATLAB's parula(m), approximated (see _PARULA_ANCHORS)."""
    pos = np.linspace(0, 1, _PARULA_ANCHORS.shape[0])
    q = np.linspace(0, 1, int(m))
    return np.column_stack([np.interp(q, pos, _PARULA_ANCHORS[:, k]) for k in range(3)])


def _num(x, default=None):
    if x is None or is_empty(x):
        return default
    a = np.ravel(np.asarray(x, dtype=float))
    return float(a[0]) if a.size else default


def r2d(angle):
    """pRFPlot.m's r2d: radians to degrees, wrapped into [-360, 360]."""
    deg = np.asarray(angle, dtype=float) / (2 * np.pi) * 360
    while np.sum(deg > 360):
        deg = deg - (deg > 360) * 360
    while np.sum(deg < -360):
        deg = deg + (deg < -360) * 360
    return deg


def plot_circle(xc, yc, radius, color) -> Trace:
    """plotCircle: the circle of points 0:0.01:2*pi, 'k-' in ``color``."""
    a = mcolon(0, 0.01, 2 * np.pi).ravel()
    return Trace(xc + radius * np.cos(a), yc + radius * np.sin(a), "line", tuple(color))


def plot_ellipse(xc, yc, major, minor, theta, color) -> Trace:
    """The ellipse around (xc, yc) with the semi-axis ``major`` along the direction ``theta``
    (radians, counter-clockwise from +x) and ``minor`` across it, at plotCircle's points
    0:0.01:2*pi, a line in ``color``: pRFPlotROI's coverage of an elliptical pRF (its 1-SD
    contour: :class:`_Ellipses`). A non-finite theta counts as 0."""
    a = mcolon(0, 0.01, 2 * np.pi).ravel()
    th = float(theta) if np.isfinite(theta) else 0.0
    c, s = np.cos(th), np.sin(th)
    u = major * np.cos(a)
    w = minor * np.sin(a)
    return Trace(xc + u * c - w * s, yc + u * s + w * c, "line", tuple(color))


def stimulus_grid_image(a, *, matlab=False):
    """``(data, ydir)``: how a panel draws an array on the stimulus' grid -- ``a[i, j]`` at
    (stimX[i, j], stimY[i, j]) with stimY rising along j, as pRFFit's rfModel and the analysis'
    stimulus images are (stim.y rises with the second index: y up, as mgl drew them) -- for an
    :class:`~mrpytools.plot.figure.Image` with ``ydata=(stimY[0, 0], stimY[0, -1])`` and its
    panel's ``ydir``. ``a`` is x by y (or x by y by 3, true colour).

    By default ``a`` transposed, row 1 the lowest y, with ydir 'normal' (MATLAB's ``axis xy``):
    each row drawn at its own y, so the picture is right side up and the y axis' labels are the
    stimulus' y. ``matlab``: MATLAB's ``flipud(a')`` -- pRFPlot.m's and pRFFit.m's dispModelFit's
    imagesc / image --, with the YDir 'reverse' that imagesc and image give a new axes (axis ij,
    which nothing sets back): the highest y in row 1, at the top, so the picture is right side up
    as well, but the YData rise from the top row, so the y ticks run from -h/2 at the top to +h/2
    at the bottom -- an RF in the upper field sits next to a negative label."""
    data = np.swapaxes(np.asarray(a), 0, 1)
    if matlab:
        return np.flipud(data), "reverse"
    return data, "normal"


def _matlab_f2(x) -> str:
    """MATLAB's sprintf('%0.2f', x): NaN, Inf and -Inf as MATLAB writes them."""
    x = float(x)
    if np.isnan(x):
        return "NaN"
    if np.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return "%0.2f" % x


def _sprintf_list(r) -> str:
    """num2str(r,'%0.2f ') of a row: the numbers each with two decimals, separated by blanks
    (MATLAB's num2str trims the format's trailing blank)."""
    return " ".join("%0.2f" % float(x) for x in np.ravel(r))


def _overlay_data(v, scan, name):
    num = view_get(v, "overlayNum", name)
    if num is None or is_empty(num):
        return None
    return view_get(v, "overlayData", scan, num)


def _as3d(a) -> np.ndarray:
    """An overlay as x by y by z: MATLAB drops trailing singleton dimensions (a one-slice scan's
    overlay is 2-D) and indexes ``r2(x,y,z)`` all the same."""
    a = np.asarray(a, dtype=float)
    return a.reshape(a.shape + (1,) * (3 - a.ndim)) if a.ndim < 3 else a


# ==============================================================================================
# the figure
# ==============================================================================================
class PRFPlot:
    """MATLAB's global gpRFPlot and the figure it draws: ``spec()`` builds it for the current
    time ``t``; ``on_move`` (pRFPlotMoveMouse) follows the mouse over the time series.
    ``shape``: (name, value) pairs the title shows after rfHalfWidth -- the elliptical pRF's
    sigmaRatio and theta (:data:`TITLE_SHAPE`); none (MATLAB's title) for the other rfTypes.
    ``hrf_index``: the voxel's GLMsingle library HRF (hrfType 'GLMsingle library'), which the
    HRF panel's title names (:data:`HRF_TITLE`); None: MATLAB's 'lag: tau:' title.
    ``matlab``: the RF and stimulus panels as MATLAB draws them -- right side up, their y labels
    upside down (:func:`stimulus_grid_image`) --, in every redraw the mouse makes too; by default
    right side up with the stimulus' y as labels."""

    def __init__(self, d, model, xyz, values, rf_type, r, shape=(), hrf_index=None, *,
                 matlab=False):
        self.d = d
        self.model = model
        self.xyz = xyz
        self.values = values               # (r2, polarAngle, eccentricity, rfHalfWidth)
        self.shape = tuple(shape)
        self.hrf_index = hrf_index
        self.matlab = bool(matlab)
        self.rf_type = rf_type
        self.r = np.ravel(np.asarray(r, dtype=float)) if r is not None else np.zeros(0)
        self.t = START_T
        self.tseries = np.ravel(np.asarray(model.tSeries, dtype=float))
        self.response = np.ravel(np.asarray(model.modelResponse, dtype=float))
        self.rf = np.asarray(model.rfModel, dtype=float)
        self._fixed = None
        # MATLAB's axis tight, once, after the rectangle (at START_T) and the time series were
        # drawn (the model, drawn after it, does not widen it): the axis pRFPlotMoveMouse's test
        # reads at every move
        n = self.tseries.size
        self.lo = float(np.nanmin(self.tseries)) if n else 0.0
        self.hi = float(np.nanmax(self.tseries)) if n else 0.0
        self.xlim = (min(1.0, START_T - 4.0), float(max(n, START_T)))
        self.ylim = (self.lo, self.hi) if self.hi > self.lo else None

    # -- the panels ---------------------------------------------------------------------------
    def _ts_panel(self) -> Panel:
        ts = self.tseries
        n = ts.size
        lo, hi = self.lo, self.hi
        t = self.t
        rect = Trace(np.array([t - 4, t, t, t - 4, t - 4], dtype=float),
                     np.array([lo, lo, hi, hi, lo]), "fill", RECT_GRAY, edgecolor=RECT_GRAY)
        frames = np.arange(1, n + 1, dtype=float)
        traces = [rect, Trace(frames, ts, "linepoints", BLACK, symbol="."),
                  Trace(np.arange(1, self.response.size + 1, dtype=float), self.response,
                        "line", (1.0, 0.0, 0.0))]
        ci = self.d.concatInfo
        vlines = []
        if int(_num(ci.n, 1)) > 1:
            rt = np.asarray(ci.runTransition, dtype=float).reshape(-1, 2)
            vlines = [(float(x), BLACK, ":") for x in rt[1:, 0]]      # (vline's 'k:')
        r2, pa, ecc, hw = self.values
        x0 = ecc * np.cos(pa)
        y0 = ecc * np.sin(pa)
        # (the elliptical pRF's shape after rfHalfWidth -- MATLAB's sprintf of NaN: a circle's
        # theta --; nothing for the other rfTypes: MATLAB's title as it is)
        shape = "".join(" %s=%s" % (name, _matlab_f2(value)) for name, value in self.shape)
        title = ("[%i %i %i] r^2=%0.2f polarAngle=%0.2f eccentricity=%0.2f rfHalfWidth=%0.2f%s "
                 "%s [x=%0.2f y=%0.2f]\n%s" % (self.xyz[0], self.xyz[1], self.xyz[2], r2,
                                              float(r2d(pa)), ecc, hw, shape, self.rf_type, x0,
                                              y0, _sprintf_list(self.r)))
        return Panel(0, 0, rowspan=4, colspan=4, title=title, xlabel="Time (volumes)",
                     ylabel="BOLD (%)", traces=traces, vlines=vlines, xlim=self.xlim,
                     ylim=self.ylim, tag="tseries")

    def _rf_panel(self) -> Panel:
        """The RF: imagesc(stimX(:,1), stimY(1,:), ...) of the model's RF, axis equal and tight,
        hline(0) / vline(0) 'w:' -- right side up with the stimulus' y as the y axis' labels
        (``matlab``: MATLAB's flipud(rfModel') in its axis ij, the labels upside down:
        :func:`stimulus_grid_image`)."""
        sx = np.asarray(self.d.stimX, dtype=float)
        sy = np.asarray(self.d.stimY, dtype=float)
        img, ydir = stimulus_grid_image(self.rf, matlab=self.matlab)
        image = Image(img, cmap=parula(256), xdata=(float(sx[0, 0]), float(sx[-1, 0])),
                      ydata=(float(sy[0, 0]), float(sy[0, -1])))
        y0, y1 = float(sy[0, 0]), float(sy[0, -1])
        return Panel(1, 4, rowspan=3, image=image, ydir=ydir, equal=True,
                     hlines=[(0.0, WHITE, ":")],
                     traces=[Trace(np.array([0.0, 0.0]), np.array([y0, y1]), "line", WHITE,
                                   linestyle=":")], tag="rf")

    def _hrf_panel(self) -> Panel:
        c = self.model.canonical
        if self.hrf_index is not None:
            # (hrfType 'GLMsingle library': the voxel's kernel, getModelResponse's canonical)
            title = HRF_TITLE % (int(self.hrf_index), LIBRARY_SIZE)
        else:
            p = self.model.p.canonical
            title = "lag: %0.2f tau: %0.2f" % (_num(p.timelag), _num(p.tau))
        return Panel(0, 4, title=title,
                     traces=[Trace(np.ravel(np.asarray(c.time, dtype=float)),
                                   np.ravel(np.asarray(c.hrf, dtype=float)), "line", BLACK)],
                     tag="hrf")

    def stim_panels(self, t) -> list:
        """plotStim(t): the five volumes t-4 .. t, the stimulus in grey (0.7) with the RF (0.3)
        added in red, right side up with the stimulus' y as the y axis' labels (``matlab``:
        MATLAB's flipud of the transposed images in image's axis ij, the labels upside down:
        :func:`stimulus_grid_image`)."""
        panels = []
        ci = self.d.concatInfo
        which_scan = np.ravel(np.asarray(ci.whichScan, dtype=float))
        which_vol = np.ravel(np.asarray(ci.whichVolume, dtype=float))
        tjf = np.ravel(np.asarray(ci.get("totalJunkedFrames", 0), dtype=float))
        stims = list(as_cell_items(self.d.stim))
        sx = np.asarray(self.d.stimX, dtype=float)
        sy = np.asarray(self.d.stimY, dtype=float)
        for i in range(1, 6):
            thist = int(t - 5 + i)
            panel = Panel(4, i - 1, tag=f"stim{i}")
            if 1 <= thist <= which_scan.size:
                scan = int(which_scan[thist - 1])
                vol = int(which_vol[thist - 1])
                junk = int(tjf[min(scan, tjf.size) - 1]) if tjf.size else 0
                im = np.asarray(stims[scan - 1].im, dtype=float)[:, :, vol + junk - 1]
                gray = 0.7 * im
                red = 0.7 * im + 0.3 * self.rf
                rgb, ydir = stimulus_grid_image(np.stack([red, gray, gray], axis=2),
                                                matlab=self.matlab)
                panel = Panel(4, i - 1, title="t=%i" % thist, equal=True, ydir=ydir,
                              image=Image(np.clip(rgb, 0, 1), direct=False,
                                          xdata=(float(sx[0, 0]), float(sx[-1, 0])),
                                          ydata=(float(sy[0, 0]), float(sy[0, -1]))),
                              hlines=[(0.0, WHITE, ":")],
                              traces=[Trace(np.array([0.0, 0.0]),
                                            np.array([float(sy[0, 0]), float(sy[0, -1])]),
                                            "line", WHITE, linestyle=":")],
                              tag=f"stim{i}")
            panels.append(panel)
        return panels

    def spec(self) -> FigureSpec:
        if self._fixed is None:
            self._fixed = (self._rf_panel(), self._hrf_panel())
        rf, hrf = self._fixed
        panels = [self._ts_panel(), rf, hrf] + self.stim_panels(self.t)
        return FigureSpec("pRFPlot", 5, 5, panels, on_move=self.on_move)

    def on_move(self, panel_index, x, y):
        """pRFPlotMoveMouse: over the time series -- inside its axis, which axis tight fixed when
        the figure was drawn --, the rectangle and the five volumes follow the mouse's volume
        (round(x))."""
        if panel_index != 0 or x is None or y is None:
            return None
        coord = int(mround(x))
        y_round = float(mround(y))
        (x0, x1), (y0, y1) = self.xlim, self.ylim or (self.lo, self.hi)
        if not (x0 <= coord <= x1 and y0 <= y_round <= y1):
            return None
        if coord == self.t:
            return None
        self.t = coord
        return self.spec()


# ==============================================================================================
# pRFPlotROI
# ==============================================================================================
def _model_of(a, d):
    """The models.Model whose fits the scan's ``d`` of the pRF analysis ``a`` holds:
    models.analysis_model of it (with the analysis' rfType), else the rfType's dispatch."""
    from ..analysis.prf import models as M
    fit = a.params.get("pRFFit") if a.get("params") is not None else None
    rf_type = str(fit.get("rfType", "") or "gaussian") if fit is not None else "gaussian"
    name = M.analysis_model(rf_type, d)
    return M.model_by_name(name) if name is not None else M.get_model(rf_type)


class _Ellipses:
    """The 1-SD ellipses pRFPlotROI draws for an analysis whose model has a shape (:meth:`of`),
    from each voxel's overlays alone -- semi-axes rfHalfWidth*sqrt(sigmaRatio) along theta
    (degrees in the overlay) and rfHalfWidth/sqrt(sigmaRatio) across: rfHalfWidth is the
    equal-area SD rfWidth*sqrt(sigmaRatio), so at the install these are the fit's
    rfWidth*sigmaRatio and rfWidth (to rounding), and a voxel pRFPlot fitted later -- one d does
    not hold, or any voxel with Shift, whose new values go into the overlays only while d keeps
    the old fit -- shows the shape its overlays now hold. A NaN theta (a circle, sigmaRatio
    exactly 1; a voxel fitted again with Shift and an rfType that has no shape, NaN in both) or
    a sigmaRatio that is no finite positive number: the circle of rfHalfWidth, MATLAB's."""

    def __init__(self, overlays):
        self.overlays = overlays            # (name -> the scan's overlay, flat in MATLAB's order)

    @classmethod
    def of(cls, v, scan, model):
        """The ellipses of the view's analysis for ``scan``, or None (MATLAB's circles): when the
        model of its voxels (``model``, a models.Model) has the shape's overlays among its
        extra_overlays (:data:`SHAPE_OVERLAYS`) and the analysis holds both for the scan."""
        if not set(SHAPE_OVERLAYS) <= set(getattr(model, "extra_overlays", ())):
            return None
        overlays = {}
        for name in SHAPE_OVERLAYS:
            data = _overlay_data(v, scan, name)
            if data is None or is_empty(data):
                return None
            overlays[name] = np.asarray(data, dtype=float).ravel(order="F")
        return cls(overlays)

    def axes(self, lin, half_width):
        """(major, minor, theta in radians) of the voxel at linear index ``lin`` (0-based) whose
        rfHalfWidth is ``half_width``."""
        hw = float(half_width)
        ratio = float(self.overlays["sigmaRatio"][int(lin)])
        theta = float(self.overlays["theta"][int(lin)])
        if not (np.isfinite(theta) and np.isfinite(ratio) and ratio > 0):
            return hw, hw, 0.0                                  # (no shape: the circle)
        root = float(np.sqrt(ratio))
        return hw * root, hw / root, float(np.deg2rad(theta))


def prf_plot_roi_spec(v, rois, d, a, r2, eccentricity, polar_angle, rf_half_width, minr2,
                      scan=None):
    """pRFPlotROI's figure for the ROIs ``rois`` (structs with ``name``): per ROI the RF
    coverage, the RF centres, eccentricity against rfHalfWidth and, for gaussian-hdr, the HRF
    parameters' histograms. A FigureSpec for the window 'pRFPlotROI'. ``r2`` ... ``rf_half_width``
    and ``d`` are the scan ``scan``'s (pRFPlot's: the interrogated scan; None: the view's current
    scan). The coverage is MATLAB's circles of rfHalfWidth, and for an analysis whose model has a
    shape each RF's 1-SD ellipse from the scan's overlays (:func:`plot_ellipse`,
    :class:`_Ellipses`)."""
    from ..core.roi_coords import get_roi_coordinates
    sx = np.asarray(d.stimX, dtype=float)
    sy = np.asarray(d.stimY, dtype=float)
    min_x, max_x, min_y, max_y = sx.min(), sx.max(), sy.min(), sy.max()
    fit = a.params.pRFFit
    if scan is None:
        scan = view_get(v, "curScan")
    ellipses = _Ellipses.of(v, scan, _model_of(a, d))
    if fit.get("rfType") == "gaussian-hdr":
        rows_per_roi = 2
        if _num(fit.get("diffOfGamma"), 0):
            plot_params = [4, 5, 6, 7, 8]
            names = ["timelag", "tau", "amplitudeRatio", "timelag2", "tau2"]
            ncols = 5
        else:
            plot_params, names, ncols = [4, 5], ["timelag", "tau"], 3
    else:
        rows_per_roi, ncols, plot_params, names = 1, 3, [], []
    dims = [int(x) for x in np.ravel(view_get(v, "scanDims"))[:3]]
    r2f, eccf = np.asarray(r2, dtype=float).ravel(order="F"), \
        np.asarray(eccentricity, dtype=float).ravel(order="F")
    paf, hwf = np.asarray(polar_angle, dtype=float).ravel(order="F"), \
        np.asarray(rf_half_width, dtype=float).ravel(order="F")
    panels = []
    for k, roi in enumerate(rois):
        name = roi.name if isinstance(roi, MatStruct) else str(roi)
        coords, _ = get_roi_coordinates(v, name)
        if coords is None:
            continue
        lin = ((coords[0] - 1) + dims[0] * (coords[1] - 1) + dims[0] * dims[1] * (coords[2] - 1)
               ).astype(np.int64)
        this = r2f[lin]
        lin = lin[this > minr2]
        order = np.argsort(r2f[lin], kind="stable")
        lin = lin[order]
        tr2, tecc, tpa, thw = r2f[lin], eccf[lin], paf[lin], hwf[lin]
        tx, ty = tecc * np.cos(tpa), tecc * np.sin(tpa)
        top = np.nanmax(tr2) if tr2.size else 1.0
        row = k * rows_per_roi
        circles, dots, scat = [], [], []
        for i in range(tx.size):
            if np.isnan(tr2[i]):
                continue
            c = tuple(float(q) for q in (1 - np.ones(3) * tr2[i] / top))
            if ellipses is not None:
                major, minor, theta = ellipses.axes(lin[i], thw[i])
                circles.append(plot_ellipse(tx[i], ty[i], major, minor, theta, c))
            else:
                circles.append(plot_circle(tx[i], ty[i], thw[i], c))
            dots.append(Trace(np.array([tx[i]]), np.array([ty[i]]), "points", c, symbol="."))
            scat.append(Trace(np.array([tecc[i]]), np.array([thw[i]]), "points", c, symbol="."))
        zero = [(0.0, BLACK, ":")]                     # (hline(0) / vline(0): 'k:')
        # MATLAB's axis square -- a square box, the limits kept, so x and y units differ: a
        # FigureSpec has no box aspect, so these two panels take their grid cell's shape with
        # the limits as MATLAB's (equal=False: not axis equal, which would lock the units)
        panels.append(Panel(row, 0, title="%s rf (r2 cutoff: %0.2f)" % (name, minr2),
                            xlabel="x (deg)", ylabel="y (deg)", traces=circles,
                            xlim=(min_x, max_x), ylim=(min_y, max_y), hlines=zero,
                            vlines=zero))
        panels.append(Panel(row, 1, title="%s centers" % name, xlabel="x (deg)",
                            ylabel="y (deg)", traces=dots, xlim=(min_x, max_x),
                            ylim=(min_y, max_y), hlines=zero, vlines=zero))
        ind = tecc <= 6
        third = Panel(row, 2, traces=scat)
        if np.any(ind):
            w = np.diag(tr2[ind])
            X = np.column_stack([tecc[ind], np.ones(int(ind.sum()))])
            yv = thw[ind]
            try:
                beta = np.linalg.inv(X.T @ w @ X) @ (X.T @ w) @ yv
            except np.linalg.LinAlgError:
                beta = None
            top_axis = min(max_x, max_y)
            if beta is not None:
                scat = scat + [Trace(np.array([0.0, top_axis]),
                                     np.array([0.0, top_axis]) * beta[0] + beta[1], "line",
                                     BLACK)]
            third = Panel(row, 2, traces=scat, xlim=(0.0, top_axis), ylim=(0.0, top_axis),
                          xlabel="Eccentricity (deg)", ylabel="RF half width (deg)",
                          equal=True)                   # (axis square of equal limits)
        else:
            mlr.disp("(pRFPlot) No matching fits to plot with eccentricity less than %f" % 6)
        panels.append(third)
        if plot_params:
            d_lin = np.ravel(np.asarray(d.linearCoords, dtype=float)).astype(np.int64) - 1
            _, d_idx, _ = np.intersect1d(d_lin, lin, return_indices=True)
            params = np.asarray(d.params, dtype=float)
            for i, (pnum, pname) in enumerate(zip(plot_params, names)):
                vals = params[pnum - 1, d_idx] if params.shape[0] >= pnum else np.zeros(0)
                counts, edges = _hist10(vals)
                centres = (edges[:-1] + edges[1:]) / 2
                ylim = _hist_ylim(counts)
                traces = [Trace(centres, counts, "bars", BLACK,
                                width=float(edges[1] - edges[0]) if edges.size > 1 else 1.0)]
                arrow, texts = plot_mean(vals, (float(edges[0]), float(edges[-1])), ylim)
                panels.append(Panel(row + 1, i, xlabel=pname, ylabel="n", ylim=ylim,
                                    traces=traces + arrow, texts=texts))
    return FigureSpec(ROI_WINDOW, max(1, len(rois) * rows_per_roi), ncols, panels)


def _hist_ylim(counts) -> tuple:
    """The y limits of hist's bars: from 0 to the largest count, rounded up to MATLAB's ticks
    (plot/editstimfile.py auto_limits' model of MATLAB's automatic limits)."""
    from .editstimfile import auto_limits
    top = float(np.max(counts)) if np.size(counts) else 0.0
    if top <= 0:
        return (0.0, 1.0)
    return (0.0, float(auto_limits(0.0, top, 5)[1]))


def plot_mean(vals, xlim, ylim):
    """jgMatlab's plotmean(dist) as pRFPlotROI calls it after each HRF parameter's histogram
    (``if exist('plotmean')==2``: jgMatlab is on the user's path): an arrow at the mean
    (nanmean) pointing down, from 2/20 to 5/20 of the axis height below its top, and the mean as
    a text centred 1/20 below the top, with two decimals more than its leading zeros
    (``'%0.<i+2>f'``). Returns (traces, texts) for the panel; nothing for no value. (arrow.m
    sizes its head in pixels; here the head is 1/20 of the height long and 1/30 of the width
    wide.)"""
    from .figure import Text
    v = np.ravel(np.asarray(vals, dtype=float))
    if v.size == 0:
        return [], []
    m = float(np.nanmean(v)) if v.size > 1 else float(v[0])
    if not np.isfinite(m):
        return [], []
    y0, y1 = ylim
    h = y1 - y0
    ytexttop, ytop, ybot = y1 - h / 20, y1 - 2 * h / 20, y1 - 5 * h / 20
    i = 0
    while i < 10 and np.floor(m * 10.0 ** i) == 0:      # (~floor(m*10^i)>0)
        i += 1
    text = "%0.*f" % (i + 2, m)
    half = (xlim[1] - xlim[0]) / 60 if xlim[1] > xlim[0] else 0.05
    head = Trace(np.array([m - half, m + half, m]), np.array([ybot + h / 20, ybot + h / 20, ybot]),
                 "fill", BLACK, edgecolor=BLACK)
    stem = Trace(np.array([m, m]), np.array([ytop, ybot + h / 20]), "line", BLACK)
    return [stem, head], [Text(m, ytexttop, text, halign="center", valign="middle")]


def _hist10(vals):
    from ..mlab import hist
    vals = np.ravel(np.asarray(vals, dtype=float))
    if vals.size == 0:
        return np.zeros(10), np.linspace(0, 1, 11)
    counts, centres = hist(vals, 10)
    centres = np.ravel(np.asarray(centres, dtype=float))
    step = centres[1] - centres[0] if centres.size > 1 else 1.0
    edges = np.concatenate([centres - step / 2, [centres[-1] + step / 2]])
    return np.ravel(np.asarray(counts, dtype=float)), edges


def _plot_roi(v, roi, d, a, r2, eccentricity, polar_angle, rf_half_width, shift_down, scan=None):
    """pRFPlotROI: the ROI window, drawn again only when something it shows changed. ``d`` and
    the overlays are the scan ``scan``'s (pRFPlot's interrogated scan)."""
    if not roi:
        return None
    minr2 = _num(view_get(v, "overlayMin", "r2"), 0.0)
    state = {"roi": tuple(r.name if isinstance(r, MatStruct) else str(r) for r in roi),
             "minr2": minr2, "a": (a.get("name"), a.get("date")),
             "scanNum": view_get(v, "curScan"), "groupNum": view_get(v, "curGroup")}
    replot = shift_down or any(_ROI_STATE.get(k) != val for k, val in state.items())
    _ROI_STATE.update(state)
    if not replot:
        return None
    mlr.disp("(pRFPlot) Displaying ROI fig")
    spec = prf_plot_roi_spec(v, roi, d, a, r2, eccentricity, polar_angle, rf_half_width, minr2,
                             scan=scan)
    return mlr.ui.show_figure(spec, name=ROI_WINDOW)


# ==============================================================================================
# the interrogator
# ==============================================================================================
#: the analyses (name, date) whose model pRFPlot has named already (said once per analysis): a
#: registered memo cache (core/memo.py), emptied with the others by close_session / delete_view
_MODEL_SAID = memo.register("plot.prfplot.model_said", limit=64)


def analysis_model(a, scan):
    """The model file the voxels of the pRF analysis ``a`` were fitted with, for scan ``scan``:
    models.analysis_model of its d (the analysis' rfType and the d's parameter names, else the
    rows of its params) -- else the one model its other scans hold --, None when nothing tells
    (then pRFFit's dispatch decides). An analysis MATLAB's pRFv2 made with 'gaussian-DoG-CSS'
    holds pRF_divNorm fits."""
    from ..analysis.prf import models as M
    fit = a.params.get("pRFFit") if a.get("params") is not None else None
    rf_type = str(fit.get("rfType", "") or "gaussian") if fit is not None else "gaussian"
    cells = list(as_cell_items(a.get("d"))) if a.get("d") is not None else []
    if 1 <= scan <= len(cells):
        name = M.analysis_model(rf_type, cells[scan - 1]) if cells[scan - 1] is not None \
            else None
        if name is not None:
            return name
    others = {M.analysis_model(rf_type, c) for c in cells if isinstance(c, MatStruct)}
    others.discard(None)
    return others.pop() if len(others) == 1 else None


def _say_model(a, model, rf_type, matlab):
    """Name the analysis' model once when it is not what its rfType runs now."""
    from ..analysis.prf import models as M
    if model is None or model == M.prf_model_name(rf_type, matlab):
        return
    key = (a.get("name"), a.get("date"))
    if key in _MODEL_SAID:
        return
    _MODEL_SAID.put(key, True)
    why = (" (MATLAB's pRFv2 fits the divNorm model for 'gaussian-DoG-CSS')"
           if rf_type == "gaussian-DoG-CSS" and model == "pRF_divNorm" else "")
    mlr.disp("(pRFPlot) The voxels of analysis '%s' (rfType '%s') were fitted with %s.m%s: its "
             "model time courses and fits are computed with it" % (a.get("name"), rf_type, model,
                                                                  why))


def _fit_model(fit, model, rf_type, matlab):
    """The models.Model of a fit pRFPlot made now: the one the fit's rfType and number of
    parameters name (models.model_from_params) -- with Shift the parameters asked again may name
    another rfType than the analysis' --, else the analysis' (``model``), else the dispatch."""
    from ..analysis.prf import models as M
    fit_rf = str(fit.get("rfType") or rf_type)
    name = M.model_from_params(fit_rf, None, np.size(fit.get("params")))
    if name is None:
        name = model or M.prf_model_name(fit_rf, matlab)
    return M.model_by_name(name)


def _analysis_model_of(model, rf_type, matlab):
    """The models.Model of the analysis' voxels: ``model`` (:func:`analysis_model`'s name), else
    the rfType's dispatch."""
    from ..analysis.prf import models as M
    return M.model_by_name(model) if model is not None else M.get_model(rf_type, matlab)


def prf_plot(v, overlay_num, scan, x, y, z, roi=None, shift_down=False, *, show=True,
             matlab=False):
    """pRFPlot(v, overlayNum, scanNum, x, y, z, roi): the figure (module docstring) as a
    FigureSpec, or None where MATLAB prints why and returns, or when the voxel is fitted now.
    ``show=False``: the spec only (no ROI window). The model is the one the analysis' voxels
    were fitted with (:func:`analysis_model`) -- for the stored voxels and for a voxel fitted
    now --; with Shift the parameters asked again decide. ``matlab``: pRFFit's (MATLAB's
    dispatch where the analysis does not tell), and the RF and stimulus panels as MATLAB draws
    them, their y labels upside down (:class:`PRFPlot`). A voxel fitted now gets its r2,
    polarAngle and eccentricity, and rfHalfWidth and the analysis model's own overlays
    (pRF_elliptical's shape) from the fit's model's overlay_values -- the fit's std for the
    model files, as MATLAB's (NaN in an overlay of the analysis' model that the fit's model,
    asked again with Shift, does not have) -- and, in an analysis fitted with hrfType
    'GLMsingle library', the hrfIndex overlay the fit's hrfIndex (NaN for a Shift refit with
    the canonical HRF). A stored voxel of such an analysis: getModelResponse with its hrfIndex
    (d.hrfIndex, else the overlay's; none: said, and None), the HRF panel that kernel, titled
    :data:`HRF_TITLE`."""
    from ..analysis.prf.fit import pRFFit
    roi = list(roi or [])
    a = view_get(v, "analysis")
    if a is None or a.get("type") != "pRFAnal":
        mlr.disp("(pRFPlot) pRF analysis has not been run on this scan")
        return None
    d = view_get(v, "d", scan)
    if d is None or is_empty(d):
        mlr.disp("(pRFPlot) Could not find d structure for this scan")
        return None
    r2 = _overlay_data(v, scan, "r2")
    if r2 is None or is_empty(r2):
        mlr.disp("(pRFPlot) pRF analysis has not been run on this scan")
        return None
    pa = _overlay_data(v, scan, "polarAngle")
    ecc = _overlay_data(v, scan, "eccentricity")
    hw = _overlay_data(v, scan, "rfHalfWidth")
    xi, yi, zi = int(x) - 1, int(y) - 1, int(z) - 1
    values = tuple(float(_as3d(o)[xi, yi, zi]) for o in (r2, pa, ecc, hw))
    if not shift_down and show:
        _plot_roi(v, roi, d, a, r2, ecc, pa, hw, shift_down, scan=scan)
    dims = [int(q) for q in np.ravel(view_get(v, "scanDims", scan))[:3]]
    lin = xi + dims[0] * yi + dims[0] * dims[1] * zi + 1
    which = np.flatnonzero(np.ravel(np.asarray(d.linearCoords, dtype=float)) == lin)
    fit_params = a.params.pRFFit
    rf_type = str(fit_params.get("rfType", "") or "gaussian")
    model = analysis_model(a, int(scan))
    own = _analysis_model_of(model, rf_type, matlab)
    if not shift_down:
        _say_model(a, model, rf_type, matlab)
    if which.size == 0 or shift_down:
        # (a voxel the analysis does not hold, fitted now: on the analysis' own stimulus grid --
        #  MATLAB's for an analysis made by MATLAB or by the port before 2026-12-08, the drawn
        #  pixel centres otherwise -- so that it agrees with its neighbours)
        from ..analysis.prf import merge as prf_merge, stimulus as prf_stimulus
        grid = prf_merge.stim_grid_used(d)
        centres = None if grid is None else grid == prf_stimulus.PIXEL_CENTRES
        if shift_down:
            fit = pRFFit(v, overlay_num, scan, x, y, z, roi, shift_down=True, matlab=matlab,
                         pixel_centres=centres)
        else:
            fit = pRFFit(v, overlay_num, scan, x, y, z, roi, fitTypeParams=fit_params,
                         model=model, matlab=matlab, pixel_centres=centres)
        if fit is None:
            return None
        pa_fit = float(np.ravel(fit.polarAngle)[0])
        ov = _fit_model(fit, model, rf_type, matlab).overlay_values(
            np.asarray(fit.params, dtype=float).ravel(), pa_fit)
        # (the analysis' overlays -- pRF.m's four, its model's own, hrfIndex -- from the pRF
        #  per-voxel field table: a 'fit' field from the fit struct's field of that name --
        #  hrfIndex NaN for the canonical HRF: Shift may have changed hrfType --, a 'model' field
        #  from the fit's model's overlay_values -- NaN for one of the analysis' model that the
        #  fit's model, asked again with Shift, does not have)
        from ..analysis.prf import fields as prf_fields
        for name in prf_fields.overlay_fields(own.extra_overlays, library=True):
            field = prf_fields.FIELDS[name]
            old = _overlay_data(v, scan, name)
            if field.which != "always" and (old is None or is_empty(old)):
                continue                        # (an overlay the analysis lacks: a model's own,
                #                                  hrfIndex)
            old = np.asarray(old, dtype=float)
            data = _as3d(old).copy()
            value = (fit[name] if name in fit else np.nan) if field.source == "fit" else \
                ov.get(name, np.nan)
            data[xi, yi, zi] = float(np.ravel(value)[0])
            view_set(v, "overlayDataReplace", data.reshape(old.shape), name)
        mlr.refresh_display(view_get(v, "viewNum"))
        return None
    k = int(which[0])
    r = np.asarray(d.r, dtype=float)[k, :] if np.size(d.r) else np.zeros(0)
    params = np.asarray(d.params, dtype=float)[:, k]
    params_info = d.get("paramsInfo")
    # (mrPyTools' cross-validated mode without the fit of all runs: the d holds no fit to draw)
    from ..analysis.prf import signature as prf_signature
    plan = prf_signature.cv_plan_of(d)
    if plan is not None and plan.full_fit is False and not np.any(np.isfinite(params)):
        mlr.disp("(pRFPlot) Voxel [%i %i %i] of analysis '%s' has no fit of all runs: the analysis "
                 "was cross-validated without it (crossvalFullFit off), so there is no model to "
                 "plot -- its folds' results are in the overlays cvR2 and cvr and in "
                 "d.crossValidation" % (int(x), int(y), int(z), a.get("name")))
        return None
    # (hrfType 'GLMsingle library': the model with the voxel's HRF, which getModelResponse needs)
    hrf_index = None
    if hrf_type(fit_params) == LIBRARY:
        hrf_index = _stored_hrf_index(v, d, k, scan, (xi, yi, zi))
        if hrf_index is None:
            mlr.disp("(pRFPlot) Voxel [%i %i %i] of analysis '%s' has no hrfIndex (d.hrfIndex, the "
                     "hrfIndex overlay): its fit failed, or it was added by MATLAB's Continue "
                     "(fitted with the canonical HRF). Its model with the GLMsingle library cannot "
                     "be computed" % (int(x), int(y), int(z), a.get("name")))
            return None
    hrf = {} if hrf_index is None else {"hrfIndex": float(hrf_index)}
    m = pRFFit(v, scan, x, y, z, stim=d.stim, getModelResponse=1, params=params.reshape(1, -1),
               concatInfo=d.concatInfo, fitTypeParams=fit_params, paramsInfo=params_info,
               model=model, matlab=matlab, **hrf)
    if m is None:
        return None
    # (the elliptical pRF's sigmaRatio and theta in the title, from their overlays as the four)
    shape = []
    for name in (n for n in own.extra_overlays if n in TITLE_SHAPE):
        data = _overlay_data(v, scan, name)
        shape.append((name, float(_as3d(data)[xi, yi, zi]) if data is not None
                      and not is_empty(data) else np.nan))
    plot = PRFPlot(d, m, (int(x), int(y), int(z)), values, str(fit_params.get("rfType", "")), r,
                   shape=shape, hrf_index=hrf_index, matlab=matlab)
    return plot.spec()


def _stored_hrf_index(v, d, k, scan, xyz):
    """The library HRF (1-based, an int) of the voxel ``k`` of ``d`` -- d.hrfIndex, else the
    scan's hrfIndex overlay at ``xyz`` (0-based) --, or None when neither has a finite one."""
    for value in (_row_value(d.get("hrfIndex"), k), _overlay_value(v, scan, _HRF_INDEX, xyz)):
        if value is not None and np.isfinite(value):
            return int(value)
    return None


def _row_value(row, k):
    """Element ``k`` of a d's per-voxel row (a float), or None."""
    if row is None or is_empty(row):
        return None
    a = np.ravel(np.asarray(row, dtype=float))
    return float(a[k]) if k < a.size else None


def _overlay_value(v, scan, name, xyz):
    """The value of the scan's overlay ``name`` at ``xyz`` (0-based), or None."""
    data = _overlay_data(v, scan, name)
    if data is None or is_empty(data):
        return None
    return float(_as3d(data)[xyz])


#: MATLAB's name of :func:`prf_plot`
pRFPlot = prf_plot
