"""Plots > Spike detection (``Plot/mlrSpikeDetector.m``): the driver, the interactive figure and
its modeless controller dialog. The arithmetic (calcSpikeInfo, the parameter dialog and the three
stages of the computation) is analysis/spikes.py.

:func:`mlr_spike_detector` is ``mlrSpikeDetector(v, scanNum, groupNum, 'criterion=..',
'dispfigs=..', 'recompute=..')``: the scan's stored spikeInfo (viewGet 'spikeInfo') is shown;
without one (or with ``recompute``) the dialog asks for the criterion and the scans, the spike
detection runs -- in the background with Cancel when the GUI passes its job runner -- each
scan's spikeInfo is stored and the session saved, then the figure opens.

:class:`SpikeFigure` is initSpikeFigure / setNewScan / setCriterion / spikePlotImage and the
mouse and key callbacks, as a FigureSpec (plot/figure.py) on a 4 x 5 grid: the slices' mean time
courses with a cursor that follows the mouse (top left), the spike matrix -- the largest FFT z
value of every slice and frame, gray from 0 to 8, a colorbar under it, a green box around each
slice/frame with a component above the current criterion and a magenta cursor box -- (bottom
left), the image of the cursor's slice and frame and its FFT with the spike's components in green
(right; both through imageg). A click on the matrix or an arrow key moves the cursor. The
controller (spikePlotController) chooses among the scans with spike information, changes the
criterion (not below the one computed with) and recomputes; OK stores the spikeInfo with the
current criterion and cursor (viewSet, not saved -- as MATLAB) and closes the figure.
"""

from __future__ import annotations

import numpy as np

from .. import mlab
from ..analysis.spikes import (DEFAULT_CRITERION, compute_spike_detector, has_zvalues,
                               install_spike_detector, prepare_spike_detector,
                               spike_count, spike_detector_params, spike_locations, spike_rows)
from ..core.jobs import JobBusy, Task, old_style_progress, run_task
from ..core.mlr import mlr
from ..core.prefs import get_pref
from ..core.view import view_get, view_set
from ..io.matfile import MatStruct, is_empty
from ..io.tseries import read_tseries
from .figure import (BLACK, MATLAB_COLORS, Colorbar, FigureSpec, Image, Panel, Text, Trace,
                     with_cursors)

__all__ = ["mlr_spike_detector", "spike_detection_command", "show_spike_figure", "SpikeFigure",
           "imageg", "box_trace", "controller_labels", "TITLE_MATRIX", "TASK_NAME"]

#: The registry name of Plots > Spike detection: its background job is reported under its title.
TASK_NAME = "plotSpikeDetection"
TITLE_MATRIX = ("Spike matrix: Use mouse or arrow keys to move the cursor and display "
                "corresponding image, FFT and spikes")
_GREEN, _MAGENTA = MATLAB_COLORS["g"], MATLAB_COLORS["m"]
# boxXcoords/boxYcoords: MATLAB plots the four sides as two 4-point lines; one closed square here
_BOX_X = np.array([-0.5, 0.5, 0.5, -0.5, -0.5])
_BOX_Y = np.array([-0.5, -0.5, 0.5, 0.5, -0.5])


# ==============================================================================================
# helpers
# ==============================================================================================
def imageg(d, gamma=0.5):
    """mlrSpikeDetector's imageg without the drawing: the image transposed if it has more rows
    than columns (``size(d,2) < size(d,1)``), scaled to 0-1 by its min and max (NaNs ignored),
    raised to ``gamma`` and floored to 0-255 -- shown with ``image`` and gray(256), so value v is
    gray row floor(v). Returns ``(image, transposed)``."""
    d = np.asarray(d, dtype=float)
    if d.ndim != 2:
        d = d.reshape(d.shape[0], -1, order="F")
    transposed = d.shape[1] < d.shape[0]
    if transposed:
        d = d.T
    finite = d[~np.isnan(d)]
    imax = float(finite.max()) if finite.size else np.nan
    imin = float(finite.min()) if finite.size else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (d - imin) / (imax - imin)
        d = np.power(d, gamma)
        d = np.floor(255 * d)
    return d, transposed


def box_trace(xs, ys, color, width=1.0) -> Trace:
    """Squares of side 1 centred on (xs[i], ys[i]) -- MATLAB's ``plot(x+boxXcoords,
    y+boxYcoords)`` -- as one line trace (NaNs between the squares)."""
    xs, ys = np.ravel(np.asarray(xs, float)), np.ravel(np.asarray(ys, float))
    if xs.size == 0:
        return Trace(np.zeros(0), np.zeros(0), "line", tuple(color), width)
    bx = (xs[:, None] + np.append(_BOX_X, np.nan)[None, :]).ravel()[:-1]
    by = (ys[:, None] + np.append(_BOX_Y, np.nan)[None, :]).ravel()[:-1]
    return Trace(bx, by, "line", tuple(color), width)


def _defined(info, field) -> bool:
    """fieldIsNotDefined's negation: the field exists and is not empty."""
    return field in info and not is_empty(info[field])


def _num(x) -> float:
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def controller_labels(v, info, group_num=None) -> list:
    """spikePlotController's popup: '<scan>: <description> (<n> spikes at z><criterion>)' for
    every scan of the group with spike information -- the current scan from ``info`` (the
    figure's spikeInfo, with its current criterion), the others from viewGet 'spikeInfo' --,
    the current scan first (putOnTopOfList)."""
    group_num = int(_num(info.groupNum)) if group_num is None else int(group_num)
    current = int(_num(info.scanNum))
    labels, top = [], None
    for i in range(1, int(view_get(v, "nScans", group_num) or 0) + 1):
        si = info if i == current else view_get(v, "spikeInfo", i, group_num)
        if si is None or is_empty(si):
            continue
        if not _defined(si, "currentCriterion"):
            criterion, n = _num(si.criterion), spike_count(si)
        else:
            criterion = _num(si.currentCriterion)
            n = int(_num(si.currentSpikeNumber)) if _defined(si, "currentSpikeNumber") else \
                spike_count(si)
        label = "%i: %s (%i spikes at z>%.2f)" % (
            i, view_get(v, "description", i, int(_num(si.groupNum))), n, criterion)
        labels.append(label)
        if i == current:
            top = label
    if top is None:
        return labels
    return [top] + [x for x in labels if x != top]


# ==============================================================================================
# the figure
# ==============================================================================================
class SpikeFigure:
    """mlrSpikeDetector's figure and controller for one view and spikeInfo (initSpikeFigure).

    The state is MATLAB's ``gData``: ``info`` -- the spikeInfo, to which the cursor and
    criterion are added as MATLAB adds them (currentSpike, currentFrame, currentSlice,
    currentCriterion, currentSpikeNumber) --, the slices' colours and the time-series cursor.
    :meth:`spec` is the figure; :meth:`on_click` / :meth:`on_key` / :meth:`on_move` are its
    handlers (MouseDownCallback, KeypressCallback, MouseMotionCallback). :meth:`show` opens the
    figure (selectGraphWin) and the controller dialog; :meth:`controller_callback`,
    :meth:`ok`, :meth:`cancel` and :meth:`recompute` are the dialog's callbacks.

    Two MATLAB errors are corrected (docs/differences.md; True reproduces MATLAB):

    * ``matlab_frame=False``: the image and FFT of frame f are read from the time-series file's
      frame junkFrames + f -- the frame calcSpikeInfo analysed (MATLAB reads file frame f, so
      with junk frames the image, its FFT and the green components come from different frames);
    * ``matlab_boxes=False``: on an image that imageg transposed (more rows than columns), the
      green boxes of the spike's components are transposed too (MATLAB draws them at the
      untransposed positions: "why should x and y be inverted (and does that matter ?)").
    """

    def __init__(self, v, spike_info, *, runner=None, matlab_frame=False, matlab_boxes=False):
        if spike_info is None or is_empty(spike_info):
            raise ValueError("(mlrSpikeDetector) no spikeInfo to show")
        self.v = v
        self.runner = runner
        self.matlab_frame = bool(matlab_frame)
        self.matlab_boxes = bool(matlab_boxes)
        self.info = spike_info.copy(deep=False)
        self.handle = None
        self.dialog = None
        self._gen = 0                    # the controller dialog's generation (stale callbacks)
        self.cursor_x = 1.0              # the time-series cursor (its xData is [1 1] at first)
        self._spec = None                # the last figure built
        self._boxed = None               # (key, boxed spikes): boxed_spikes' last answer
        self._panels = {}
        self._keys = {}
        self._set_colors()
        self.set_new_scan()

    # -- MATLAB's gData pieces ---------------------------------------------------------------
    @property
    def dim(self):
        """spikeInfo.dim: (nx, ny, nSlices, nFrames)."""
        return tuple(int(x) for x in np.ravel(np.asarray(self.info.dim, dtype=float))[:4])

    @property
    def scan_num(self) -> int:
        return int(_num(self.info.scanNum))

    @property
    def group_num(self) -> int:
        return int(_num(self.info.groupNum))

    def _set_colors(self):
        # colorOrder = hsv(dim(3)+2); colorOrder(3:end,:)
        self.colors = mlab.hsv(self.dim[2] + 2)[2:]

    def _slice_means(self):
        sm = np.asarray(self.info.sliceMeans, dtype=float)
        return sm.reshape(self.dim[2], -1)

    def _ylim(self):
        """tSeriesYlim = [floor(min(sliceMeans(:))) ceil(max(sliceMeans(:)))] (NaNs ignored, as
        min/max; a flat time course, where MATLAB's set(...,'yLim',[a a]) errors, gets a +-1
        range)."""
        sm = self._slice_means()
        f = sm[np.isfinite(sm)]
        if f.size == 0:
            return (0.0, 1.0)
        lo, hi = float(np.floor(f.min())), float(np.ceil(f.max()))
        if not hi > lo:
            lo, hi = lo - 1.0, hi + 1.0
        return (lo, hi)

    def figure_name(self) -> str:
        """The figure's name: 'Spike Detector - <group>:<scan> <description> (<file>)'."""
        g, s = self.group_num, self.scan_num
        return "Spike Detector - %s:%i %s (%s)" % (
            view_get(self.v, "groupName", g), s, view_get(self.v, "description", s, g),
            self.info.filename)

    # -- setNewScan, setCriterion, spikePlotImage ----------------------------------------------
    def set_new_scan(self):
        """setNewScan: the time-series limits, the spike matrix, the cursor (the first spike,
        or the middle of the matrix without spikes, unless the spikeInfo keeps one) and the
        criterion (the larger of the computed and the current one), then setCriterion."""
        info = self.info
        self._ylim_now = self._ylim()
        if self.colors.shape[0] != self.dim[2]:
            self._set_colors()           # (MATLAB keeps the first scan's: an index error)
        n = spike_count(info)
        if not n:
            info.currentSpike = 0.0
        elif not _defined(info, "currentSpike"):
            info.currentSpike = 1.0
        if not _defined(info, "currentFrame") or not _defined(info, "currentSlice"):
            k = int(_num(info.currentSpike))
            if k:
                info.currentFrame = float(spike_rows(info, "time")[k - 1])
                info.currentSlice = float(spike_rows(info, "slice")[k - 1])
            else:
                info.currentFrame = float(mlab.mround(self.dim[3] / 2))
                info.currentSlice = float(mlab.mround(self.dim[2] / 2))
        if not _defined(info, "currentCriterion"):
            info.currentCriterion = float(_num(info.criterion))
        else:
            info.currentCriterion = max(_num(info.criterion), _num(info.currentCriterion))
        self.set_criterion(_num(info.currentCriterion))

    def boxed_spikes(self, criterion=None) -> list:
        """The (1-based) spikes setCriterion boxes: those with a component above ``criterion``
        (default: the current one); every spike of an old spikeInfo without z values."""
        info = self.info
        criterion = _num(info.currentCriterion) if criterion is None else float(criterion)
        key = (criterion, id(info), id(info.get("spikelocs")), spike_count(info))
        if self._boxed is not None and self._boxed[0] == key:
            return list(self._boxed[1])
        n = spike_count(info)
        if not has_zvalues(info):
            out = list(range(1, n + 1))
        else:
            out = [k for k in range(1, n + 1) if np.any(
                np.ravel(np.asarray(spike_locations(info, k).zValue, dtype=float)) > criterion)]
        self._boxed = (key, out)
        return list(out)

    def set_criterion(self, criterion):
        """setCriterion: the current criterion, the green boxes around the slices/frames with a
        component above it, the spike count in the time-series title, then spikePlotImage on
        the current spike."""
        info = self.info
        info.currentCriterion = float(criterion)
        if spike_count(info) and not has_zvalues(info):
            mlr.warn("(mlrSpikeDetector:setCriterion) There is no zValue information in "
                     "spikeInfo, please recompute spike detection for this scan.")
        info.currentSpikeNumber = float(len(self.boxed_spikes()))
        self.plot_image(int(_num(info.currentSpike)))

    def plot_image(self, spike_num=0):
        """spikePlotImage: with a spike number the cursor goes to that spike, with 0 the spike
        at the cursor's slice and frame (if any) becomes the current one; the panels follow."""
        info = self.info
        if not spike_num:
            hits = np.flatnonzero((spike_rows(info, "slice") == _num(info.currentSlice))
                                  & (spike_rows(info, "time") == _num(info.currentFrame)))
            spike_num = int(hits[0]) + 1 if hits.size else 0
        else:
            info.currentFrame = float(spike_rows(info, "time")[spike_num - 1])
            info.currentSlice = float(spike_rows(info, "slice")[spike_num - 1])
        info.currentSpike = float(spike_num)

    # -- the panels ---------------------------------------------------------------------------
    def _matrix_panel(self):
        """The spike matrix; the magenta box around the cursor's slice and frame is its cursor
        (figure.with_cursors): a click or a key moves it without redrawing the matrix."""
        info = self.info
        nslices, nframes = self.dim[2], self.dim[3]
        key = (id(info.get("maxZvalue")), tuple(self.boxed_spikes()), nslices, nframes)
        if self._keys.get("matrix") != key:
            maxz = info.get("maxZvalue")
            data = np.zeros((nslices, nframes)) if maxz is None else \
                np.asarray(maxz, dtype=float).reshape(nslices, nframes)
            boxed = self.boxed_spikes()
            t, s = spike_rows(info, "time"), spike_rows(info, "slice")
            traces = [box_trace([t[k - 1] for k in boxed], [s[k - 1] for k in boxed], _GREEN)]
            p = Panel(1, 0, rowspan=3, colspan=3, title=TITLE_MATRIX, xlabel="Frame number",
                      ylabel="Slice number", image=Image(data, cmap="gray", clim=(0.0, 8.0)),
                      ydir="normal", xlim=(0.5, nframes + 0.5), ylim=(0.5, nslices + 0.5),
                      traces=traces, colorbar=Colorbar("southoutside",
                                                       "Max FFT Z value in Slice/Frame"),
                      tag="matrix")
            self._keys["matrix"], self._panels["matrix"] = key, p
            self._keys.pop("matrix cursor", None)
        cursor = (_num(info.currentFrame), _num(info.currentSlice))
        if self._keys.get("matrix cursor") != cursor:
            self._panels["matrix cursor"] = with_cursors(
                self._panels["matrix"], [box_trace([cursor[0]], [cursor[1]], _MAGENTA, 3.0)])
            self._keys["matrix cursor"] = cursor
        return self._panels["matrix cursor"]

    def _tseries_panel(self):
        """The slices' mean time courses; the black line at the cursor's frame is its cursor
        (MATLAB's plot([x x], tSeriesYlim, 'k'), moved by the mouse): a move redraws one line,
        not the 50-odd traces."""
        info = self.info
        nslices, nframes = self.dim[2], self.dim[3]
        cur = int(_num(info.currentSlice))
        n_boxed = int(_num(info.currentSpikeNumber))
        crit = _num(info.currentCriterion)
        key = (id(info.get("sliceMeans")), cur, n_boxed, crit, self._ylim_now)
        lo, hi = self._ylim_now
        if self._keys.get("tseries") != key:
            sm = self._slice_means()
            x = np.arange(1, nframes + 1, dtype=float)
            order = list(range(cur + 1, nslices + 1)) + list(range(1, cur))
            traces = [Trace(x, sm[k - 1], "linepoints", tuple(self.colors[k - 1]), 1.0)
                      for k in order]
            if 1 <= cur <= nslices:
                traces.append(Trace(x, sm[cur - 1], "linepoints", tuple(self.colors[cur - 1]),
                                    2.0))
            labels = Text(10.0, hi, valign="top", parts=[("Slices: ", BLACK)] + [
                ("%i " % k, tuple(self.colors[k - 1])) for k in range(1, nslices + 1)])
            title = ("%i spikes found at z>%0.1f)\n(Note that spike detection is done on each "
                     "FFT component not on the mean of the slice)" % (n_boxed, crit))
            p = Panel(0, 0, colspan=3, title=title,
                      ylabel="Mean over each slice\n(% signal change)", xlim=(0.0, float(nframes)),
                      ylim=(lo, hi), traces=traces, texts=[labels], tag="tseries")
            self._keys["tseries"], self._panels["tseries"] = key, p
            self._keys.pop("tseries cursor", None)
        if self._keys.get("tseries cursor") != self.cursor_x:
            x = self.cursor_x
            self._panels["tseries cursor"] = with_cursors(
                self._panels["tseries"], [Trace(np.array([x, x]), np.array([lo, hi]), "line",
                                                BLACK, 1.0)])
            self._keys["tseries cursor"] = self.cursor_x
        return self._panels["tseries cursor"]

    def file_frame(self, frame=None) -> int:
        """The frame of the time-series file that holds (junk-removed) frame ``frame`` (default:
        the cursor's): junkFrames + frame, or frame itself with ``matlab_frame``."""
        frame = int(_num(self.info.currentFrame)) if frame is None else int(frame)
        if self.matlab_frame:
            return frame
        return int(view_get(self.v, "junkFrames", self.scan_num, self.group_num) or 0) + frame

    def read_image(self, slice_num=None, frame=None) -> np.ndarray:
        """``loadTSeries(v, scanNum, slice, frame)`` of the spikeInfo's group (read directly:
        MATLAB switches the view to that group first) -- the frame of :meth:`file_frame`. The
        file's frame count is viewGet 'totalFrames' (junkFrames + nFrames when the scan does not
        store it, as the computation's prepare stage takes it)."""
        g, s = self.group_num, self.scan_num
        slice_num = int(_num(self.info.currentSlice)) if slice_num is None else int(slice_num)
        path = view_get(self.v, "tseriesPathStr", s, g)
        junk = int(view_get(self.v, "junkFrames", s, g) or 0)
        used = int(view_get(self.v, "nFrames", s, g) or 0)
        total = view_get(self.v, "totalFrames", s, g)
        total = junk + used if is_empty(total) else int(_num(total))
        data = read_tseries(path, slice_num, self.file_frame(frame),
                            precision=get_pref("defaultPrecision") or "double",
                            nslices=view_get(self.v, "nSlices", s, g),
                            nframes=max(total, junk + used))
        return np.asarray(data, dtype=float).reshape(self.dim[0], self.dim[1], order="F")

    def _image_panels(self):
        info = self.info
        sl, fr = int(_num(info.currentSlice)), int(_num(info.currentFrame))
        spike = int(_num(info.currentSpike))
        crit = _num(info.currentCriterion)
        key = (self.scan_num, sl, fr, spike, crit, self.file_frame(fr))
        if self._keys.get("image") == key:
            return self._panels["image"], self._panels["fft"]
        data = self.read_image(sl, fr)
        img, _ = imageg(data, 0.5)
        image_panel = Panel(0, 3, rowspan=2, colspan=2,
                            title="Slice %i, Frame %i\n(Normalized intensity values)" % (sl, fr),
                            image=Image(img, cmap="gray", direct=True), equal=True,
                            axis_off=True, tag="image")
        # data(isnan(data)) = nanmean(data(:)); abs(fftshift(fft2(data)))
        finite = data[~np.isnan(data)]
        fill = float(finite.mean()) if finite.size else np.nan
        fft = np.abs(np.fft.fftshift(np.fft.fft2(np.where(np.isnan(data), fill, data))))
        fimg, transposed = imageg(fft, 0.5)
        traces = []
        if spike:
            loc = spike_locations(info, spike)
            xs = np.ravel(np.asarray(loc.x, dtype=float), order="F")
            ys = np.ravel(np.asarray(loc.y, dtype=float), order="F")
            if has_zvalues(info):
                keep = np.ravel(np.asarray(loc.zValue, dtype=float)) > crit
            else:
                mlr.warn("(mlrSpikeDetector:setCriterion) There is no zValue information in "
                         "spikeInfo, please recompute spike detection for this scan.")
                keep = np.ones(xs.size, dtype=bool)
            # MATLAB: the box of component (x, y) at plot (y, x) -- right unless transposed
            px, py = (xs, ys) if (transposed and not self.matlab_boxes) else (ys, xs)
            traces.append(box_trace(px[keep], py[keep], _GREEN, 1.0))
        fft_panel = Panel(2, 3, rowspan=2, colspan=2,
                          title="FFT\nComponents highlighted in green: z>%.2f" % crit,
                          image=Image(fimg, cmap="gray", direct=True), equal=True,
                          axis_off=True, traces=traces, tag="fft")
        self._keys["image"] = key
        self._panels["image"], self._panels["fft"] = image_panel, fft_panel
        return image_panel, fft_panel

    def spec(self) -> FigureSpec:
        """The figure (initSpikeFigure's layout: 4 x 5 subplots), with its handlers."""
        image_panel, fft_panel = self._image_panels()
        self._spec = FigureSpec(self.figure_name(), 4, 5,
                                [image_panel, fft_panel, self._tseries_panel(),
                                 self._matrix_panel()],
                                on_click=self.on_click, on_key=self.on_key, on_move=self.on_move)
        return self._spec

    # -- the figure's callbacks ---------------------------------------------------------------
    def _panel_tag(self, i):
        """The tag of panel ``i`` of the figure shown (the last spec built)."""
        spec = self._spec if self._spec is not None else self.spec()
        return spec.panels[i].tag if 0 <= i < len(spec.panels) else None

    def on_click(self, i, x, y, modifiers=frozenset()):
        """MouseDownCallback: a click on the spike matrix moves the cursor to the rounded
        frame (x) and slice (y) and shows that slice and frame."""
        if self._panel_tag(i) != "matrix":
            return None
        f, s = int(mlab.mround(x)), int(mlab.mround(y))
        if not (0 < f <= self.dim[3] and 0 < s <= self.dim[2]):
            return None
        self.info.currentSlice, self.info.currentFrame = float(s), float(f)
        self.plot_image(0)
        return self.spec()

    def on_key(self, key):
        """KeypressCallback: left/right a frame back/on, up/down a slice up/down (clamped)."""
        info = self.info
        f, s = int(_num(info.currentFrame)), int(_num(info.currentSlice))
        if key == "left":
            f = max(f - 1, 1)
        elif key == "right":
            f = min(f + 1, self.dim[3])
        elif key == "up":
            s = min(s + 1, self.dim[2])
        elif key == "down":
            s = max(s - 1, 1)
        else:
            return None
        info.currentFrame, info.currentSlice = float(f), float(s)
        self.plot_image(0)
        return self.spec()

    def on_move(self, i, x, y):
        """MouseMotionCallback: over the spike matrix, or within the time-series axes' limits,
        the time-series cursor moves to the frame under the mouse (only that panel redraws)."""
        tag = self._panel_tag(i)
        f = int(mlab.mround(x))
        if tag == "matrix":
            ok = 0 < f <= self.dim[3] and 0 < int(mlab.mround(y)) <= self.dim[2]
        elif tag == "tseries":
            lo, hi = self._ylim_now
            yy = float(mlab.mround(y))
            ok = 0 < f <= self.dim[3] and lo < yy <= hi
        else:
            ok = False
        if not ok or float(f) == self.cursor_x:
            return None
        self.cursor_x = float(f)
        return self.spec()

    # -- showing it ---------------------------------------------------------------------------
    def show(self):
        """Open the figure in the graph window (selectGraphWin) and the controller dialog.
        Returns self."""
        self.handle = mlr.ui.show_figure(self.spec())
        self.handle.on_close(self._figure_closed)
        self.controller()
        return self

    def redraw(self):
        """Show the current state in the figure's window (if it is open)."""
        if self.handle is not None and not self.handle.closed:
            self.handle.update(self.spec())

    def _figure_closed(self):
        """The figure went (closed by the user or by code, or replaced in its graph window):
        the controller dialog goes too."""
        self.handle = None
        self._close_dialog()

    def _close_figure(self):
        h, self.handle = self.handle, None
        if h is not None:
            h.close()

    def _close_dialog(self):
        self._gen += 1                   # its callbacks are stale from now on
        d, self.dialog = self.dialog, None
        if d is not None:
            try:
                d.close()
            except RuntimeError:         # (its Qt object is already deleted)
                pass

    def store(self):
        """viewSet(v,'spikeInfo',spikeInfo,scanNum,groupNum): the spikeInfo with the current
        criterion and cursor (not saved, as in MATLAB)."""
        view_set(self.v, "spikeInfo", self.info.copy(deep=False), self.scan_num, self.group_num)

    # -- the controller dialog (spikePlotController) -------------------------------------------
    def controller_info(self) -> list:
        """spikePlotController's paramsInfo: the scan popup, the Recompute button and the
        criterion (not below the one the spikes were detected with)."""
        info = self.info
        crit0 = _num(info.criterion)
        return [["scanNum", controller_labels(self.v, info), "Scan number to view"],
                ["recompute", 0, "type=pushbutton", "buttonString=Recompute spike detection",
                 "callback", self._recompute_button, "Recomputer spike detection"],
                ["criterion", max(crit0, _num(info.currentCriterion)),
                 "minmax=[%r inf]" % crit0, "incdec=[-.5 .5]",
                 "To change the value of the criterion used (must be > criterion used for "
                 "computing the detection)"]]

    def controller(self):
        """(Re)open the controller dialog -- in place of the open one (MATLAB rebuilds its
        dialog to change the popup's entries)."""
        info_rows = self.controller_info()
        defaults = {"scanNum": info_rows[0][1][0] if info_rows[0][1] else "",
                    "criterion": info_rows[2][1]}
        old = self.dialog
        self._gen += 1
        gen = self._gen
        kw = {} if old is None else {"replace": old}
        self.dialog = mlr.ui.params_dialog(
            "mlrSpikeDetector", info_rows, defaults,
            callback=lambda p, g=gen: self._if_current(g, self.controller_callback, p),
            ok_callback=lambda p, g=gen: self._if_current(g, self.ok, p),
            cancel_callback=lambda g=gen: self._if_current(g, self.cancel), **kw)
        return self.dialog

    def _if_current(self, gen, fn, *args):
        if gen != self._gen:
            return None                  # a dialog that was replaced or closed
        return fn(*args)

    def controller_callback(self, params):
        """spikePlotCallback: another scan stores the current spikeInfo and shows the new
        scan's; a new criterion re-boxes the spikes. Either rebuilds the dialog."""
        scan = int(float(str(params.get("scanNum", "")).split(":")[0] or 0))
        if scan and scan != self.scan_num:
            self.store()
            new = view_get(self.v, "spikeInfo", scan, self.group_num)
            if new is None or is_empty(new):
                mlr.warn("(mlrSpikeDetector) No spike information for scan %i" % scan)
                return None
            self.info = new.copy(deep=False)
            self._keys.clear()
            self.set_new_scan()
            self.redraw()
            self.controller()
        elif "criterion" in params and float(np.ravel(params["criterion"])[0]) \
                != _num(self.info.currentCriterion):
            self.set_criterion(float(np.ravel(params["criterion"])[0]))
            self.redraw()
            self.controller()
        return None

    def ok(self, params=None):
        """spikePlotOKCallback: store the spikeInfo, close the figure."""
        self.dialog = None
        self._gen += 1
        self.store()
        self._close_figure()

    def cancel(self):
        """The dialog's Cancel (or its close box): the figure closes, nothing is stored (MATLAB's
        modeless controller has no Cancel)."""
        self.dialog = None
        self._gen += 1
        self._close_figure()

    def _recompute_button(self):
        try:
            return self.recompute()
        except JobBusy as e:             # (the GUI runs one job at a time)
            mlr.warn(f"(mlrSpikeDetector) {e}: try again when it has finished")
            return None

    def recompute(self):
        """spikePlotRecomputeCallback: store the spikeInfo, close the figure (and the dialog),
        then mlrSpikeDetector(v, scanNum, groupNum, 'recompute=1'). While the GUI's job runner
        is busy with another analysis nothing happens but a warning (one job at a time)."""
        _refuse_if_busy(self.runner)
        self.store()
        scan, group = self.scan_num, self.group_num
        self._close_figure()
        self._close_dialog()
        return mlr_spike_detector(self.v, scan, group, recompute=True, runner=self.runner,
                                  matlab_frame=self.matlab_frame,
                                  matlab_boxes=self.matlab_boxes)


def _refuse_if_busy(runner):
    """JobBusy -- what the job runner's submit raises -- when ``runner`` is computing another
    job: said before the parameter dialog, not after it."""
    if runner is not None and getattr(runner, "busy", False):
        job = getattr(runner, "job", None)
        raise JobBusy(f"{job.task.title} is still running" if job is not None
                      else "a job is running")


def show_spike_figure(v, spike_info, *, runner=None, **options) -> SpikeFigure:
    """initSpikeFigure + spikePlotController: the figure for ``spike_info`` in the graph window
    and its controller dialog. Returns the :class:`SpikeFigure`."""
    return SpikeFigure(v, spike_info, runner=runner, **options).show()


# ==============================================================================================
# the driver and the menu item
# ==============================================================================================
def mlr_spike_detector(v, scan_num=None, group_num=None, *, criterion=DEFAULT_CRITERION,
                       dispfigs=True, recompute=False, params=None, save=True, runner=None,
                       progress=None, matlab_frame=False, matlab_boxes=False):
    """``v = mlrSpikeDetector(v, scanNum, groupNum, <'criterion=4'>, <'dispfigs=1'>,
    <'recompute=0'>)``.

    The scan's stored spikeInfo is used; without one, or with ``recompute``, the parameter
    dialog asks (``params``: its answer, no dialog -- analysis/spikes.py
    spike_detector_params), calcSpikeInfo runs for each included scan, each spikeInfo is stored
    and the session saved (``save``), and the scan asked for is shown (the first included one
    if it was not included). ``dispfigs``: show the figure and its controller.

    The computation runs in three stages (analysis/spikes.py): to the end in this thread
    (``progress(text, fraction)``), or -- given a job ``runner`` (the GUI's) -- in the
    background, with the started job returned at once and the figure shown when it is
    installed. Returns the spikeInfo shown (None if cancelled or nothing was computed), or the
    background job. A stored spikeInfo is shown whatever the runner is doing; computing while
    it runs another job raises :class:`~mrpytools.core.jobs.JobBusy` before the dialog opens
    (one job at a time). ``matlab_frame`` / ``matlab_boxes``: :class:`SpikeFigure`. In a session
    open read-only (the GUI's --read-only) computing -- which saves -- is refused before the
    dialog (core/mlr.py read_only_message as a warning; None); a stored spikeInfo is shown."""
    if scan_num is None or is_empty(scan_num):
        scan_num = view_get(v, "curScan")
    if group_num is None or is_empty(group_num):
        group_num = view_get(v, "curGroup")
    if isinstance(group_num, str):
        group_num = view_get(v, "groupNum", group_num)
    scan_num, group_num = int(scan_num), int(group_num)
    options = {"matlab_frame": matlab_frame, "matlab_boxes": matlab_boxes}
    spike_info = view_get(v, "spikeInfo", scan_num, group_num)
    if is_empty(spike_info) or recompute:
        from ..core.mlr import read_only_message
        if save and mlr.read_only:          # (the figure's Recompute too: the menu refuses first)
            mlr.warn(read_only_message("Spike detection"))
            return None
        _refuse_if_busy(runner)
        progress = old_style_progress(progress)
        if params is None:
            params = spike_detector_params(v, group_num, scan_num, criterion)
        if params is None or not any(params.get("include", [1])):
            return None
        job = prepare_spike_detector(v, params, group_num=group_num, scan_num=scan_num,
                                     save=save)

        def install(view, result):
            info = install_spike_detector(view, result)
            if dispfigs and info is not None and not is_empty(info):
                show_spike_figure(view, info, runner=runner, **options)
            return info
        return run_task(Task(TASK_NAME, v, job, compute_spike_detector, install), runner,
                        progress)
    if dispfigs:
        show_spike_figure(v, spike_info, runner=runner, **options)
    return spike_info


def spike_detection_command(v, runner=None):
    """Plots > Spike detection (plotSpikeDetection_Callback, mrLoadRetGUI.m:2633):
    mlrSpikeDetector(view, curScan, curGroup), computing in the background with the GUI's job
    runner. The item stays usable while another analysis computes (a stored spikeInfo is only
    shown); when it would have to compute meanwhile it refuses with a warning, as the window
    refuses a second analysis."""
    try:
        return mlr_spike_detector(v, view_get(v, "curScan"), view_get(v, "curGroup"),
                                  runner=runner)
    except JobBusy as e:
        mlr.warn(f"(mlrSpikeDetector) {e}: wait for it to finish, or cancel it, before "
                 f"computing spike detection")
        return None
