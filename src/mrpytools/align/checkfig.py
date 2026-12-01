"""mrAlign's Check Alignment menu: Show Mosaic -- checkAlignmentGUI (mrTools/mrAlign/
checkAlignmentGUI.m and .fig) -- and Joint Histogram (mrAlignGUI.m
jointHistogramMenuItem_Callback).

checkAlignmentGUI(vol1, vol2, vol3, correction) shows three volumes side by side, one slice at a
time: the (reduced, corrected) inplanes, the mosaic of inplanes and interpolated volume, the
interpolated volume -- each ``imagesc`` with its own colour scaling, gray(256), ``axis image``,
``axis off``, in axes at [.01 .15 .32 .80], [.34 .15 .32 .80] and [.67 .15 .32 .80] -- with a
'Slices' slider (Min 1, Max nSlices, SliderStep [1/(n-1) 10/(n-1)], at 1), three buttons that
recompute the check without correction, with intensity/contrast correction, and with it and the
contrast reversed (checkAlignment(0|1|2)), and OK. The window's title says which correction the
images have. MATLAB waits for OK (``uiwait``; mrAlign's other callbacks still run meanwhile).

The port (notes/05, notes/06: a FigureSpec driven by a modeless dialog, as plot/mlrvol.py): the
three images are a FigureSpec in the named window 'checkAlignmentGUI' (GUIDE's singleton: a
second Show Mosaic reuses it), a row of three equal cells on the colour MATLAB shows
(:data:`WINDOW_COLOR`: R2025b's default figure colour -- MATLAB does not show the .fig's grey,
FIGURE['Color']); each image takes MATLAB's automatic colour limits (plot/figure.py
``auto_clim``: a constant slice is drawn in the middle grey MATLAB draws, not black). The
controls MATLAB puts under the images are the rows of a modeless dialog beside it, titled as
the window -- the slider a number field with arrows (its small step; ``round=1``, as the callback
rounds the value), the three buttons push buttons, OK the dialog's OK (Cancel and the dialog's
close button close too). :class:`CheckAlignmentGUI` has a method per callback
(:meth:`~CheckAlignmentGUI.opening`, :meth:`~CheckAlignmentGUI.slice_slider`,
:meth:`~CheckAlignmentGUI.recompute`, :meth:`~CheckAlignmentGUI.ok`); all Qt-free. The window's
layout as checkAlignmentGUI.fig and the callback have it -- size, colour, the controls' tags,
labels and positions (read with io/matfile.py), the subplot positions -- is :data:`FIGURE`,
:data:`CONTROLS` and :data:`AXES_POSITIONS`. They are a record only (the tests compare them with
the .fig and with MATLAB's live figure): a FigureSpec places its panels in a grid, with no axes
positions, and the controls are in the dialog; they are there for a window that wants to draw
the controls in the figure, as MATLAB does.
:func:`show_check_alignment` is showMosaicMenuItem_Callback's display,
:func:`show_joint_histogram` the joint histogram: ``imagesc(log(h))``, gray, ``axis image``,
``axis off``, in a new window that closes at the next key press in it (MATLAB prints 'Press a key
to continue...' and waits in ``pause``, then closes the figure).

Validated against MATLAB R2025b (validation/mraligndisplay_check.m part D: 5 and 12 slices, a
constant slice; tests/test_align_display_reference.py): the titles, the window's colour, the
controls, the slider (SliderStep ``[1/(n-1) 10/(n-1)]`` kept as set, also above 1 for fewer than
11 slices), the axes, every image and its colours, the slider's callback.

The numbers -- the volumes, the mosaic, the histogram and their warnings -- come from
align/compute.py (``mosaic_data``, ``check_alignment``, ``joint_histogram``).

Not MATLAB's (docs/differences.md, 'mrAlign: the image, the Talairach tool, Check Alignment'):
closing the window closes the dialog too (MATLAB's OutputFcn then fails on the deleted figure); a
recompute that fails reports its error and leaves the window as it was; the window has the graph
windows' File menu (the .fig's MenuBar is 'none'); the joint histogram's window is titled 'Joint
Histogram' (MATLAB's ``figure`` is 'Figure n') and does not block mrAlign (MATLAB's ``pause``
does); its menu item cannot run in MATLAB at all (``regInplanes`` is not in mrTools).
"""

from __future__ import annotations

import numpy as np

from .. import mlab
from ..core.mlr import mlr
from ..plot.figure import FigureSpec, Image, Panel, auto_clim

__all__ = ["CheckAlignmentGUI", "check_alignment_gui", "show_check_alignment",
           "show_joint_histogram", "open_check_alignment", "TITLES", "FIGURE", "CONTROLS",
           "AXES_POSITIONS", "WINDOW_NAME", "BUTTONS", "WINDOW_COLOR"]

#: checkAlignmentGUI_OpeningFcn's window titles, by correction (varargin{4})
TITLES = {0: "Check Alignment Without Intensity/Contrast Correction",
          1: "Check Alignment With Intensity/Contrast Correction",
          2: "Check Alignment With Intensity/Contrast Correction and Reverse Contrast"}
#: the named window (GUIDE's singleton figure, Tag checkAlignmentFigure)
WINDOW_NAME = "checkAlignmentGUI"
#: sliceSlider_Callback's subplot positions (normalized [left bottom width height]): vol1, vol2,
#: vol3 side by side -- a record (the window's FigureSpec is a 1 x 3 grid of equal cells)
AXES_POSITIONS = ((0.01, 0.15, 0.32, 0.80), (0.34, 0.15, 0.32, 0.80), (0.67, 0.15, 0.32, 0.80))
#: checkAlignmentGUI.fig's figure (io/matfile.py loadmat(...)['hgS_070000'].properties):
#: Position in characters, Color, Name (replaced by TITLES), MenuBar none, NumberTitle off -- a
#: record of the .fig (MATLAB R2025b does not show its Color: :data:`WINDOW_COLOR`)
FIGURE = {"Tag": "checkAlignmentFigure", "Units": "characters",
          "Position": (103.71428571428571, 26.285714285714285, 176.85714285714286,
                       35.14285714285714),
          "Color": (0.7019607843137254, 0.7019607843137254, 0.7019607843137254),
          "Name": "checkAlignmentGUI", "MenuBar": "none", "NumberTitle": "off"}
#: the window's colour: what MATLAB R2025b shows for checkAlignmentGUI's figure -- its (light)
#: theme's default figure colour, 245/255 grey, not the .fig's Color (FIGURE['Color'], 0.702):
#: ``get(fig,'Color')`` of the live figure, validation/mraligndisplay_check.m part D (2026-12-01)
WINDOW_COLOR = (245 / 255, 245 / 255, 245 / 255)
#: checkAlignmentGUI.fig's uicontrols in its order: (Tag, Style, String, Position in characters,
#: FontSize, the callback it runs)
CONTROLS = (
    ("sliceSlider", "slider", "Slider",
     (2.571428571428571, 0.7857142857142794, 40.14285714285714, 1.5714285714285714), 10.0,
     "sliceSlider_Callback"),
    ("okButton", "pushbutton", "OK",
     (163.14285714285714, 0.8571428571428533, 10.0, 2.7857142857142856), 12.0,
     "okButton_Callback"),
    ("sliceText", "text", "Slices",
     (18.999999999999982, 2.714285714285702, 8.0, 1.5), 12.0, ""),
    ("pushbutton2", "pushbutton", "Check Without Correction",
     (48.714285714285666, 0.7857142857142794, 27.857142857142847, 2.7857142857142856), 12.0,
     "recomputeMosaicWithoutCorrection_Callback"),
    ("pushbutton3", "pushbutton", "Check With Correction",
     (79.42857142857126, 0.7857142857142794, 25.857142857142847, 2.7857142857142856), 12.0,
     "recomputeMosaicWithCorrection_Callback"),
    ("pushbutton4", "pushbutton", "Check With Correction and Contrast Reverse",
     (107.9999999999997, 0.7857142857142794, 46.57142857142857, 2.7857142857142856), 12.0,
     "recomputeMosaicWithReverseCorrection_Callback"),
)
#: the recompute buttons: (dialog row name, label, correction)
BUTTONS = (("checkWithoutCorrection", "Check Without Correction", 0),
           ("checkWithCorrection", "Check With Correction", 1),
           ("checkWithReverseCorrection", "Check With Correction and Contrast Reverse", 2))

_OPEN = [None]


def open_check_alignment():
    """The checkAlignmentGUI window open now, or None."""
    g = _OPEN[0]
    return g if g is not None and not g.closed else None


def _volume3(v) -> np.ndarray:
    a = np.asarray(v)
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3:
        raise ValueError(f"(checkAlignmentGUI) a volume is 3-D, got shape {a.shape}")
    return a


class CheckAlignmentGUI:
    """checkAlignmentGUI's figure and its callbacks (module docstring). ``vols`` the three
    volumes (handles.vol1-3), ``correction``, ``title``, ``n_slices``, ``slice`` (the slider's
    value, rounded as the callback rounds it), ``handle`` the figure, ``dialog`` the controls
    (None without a GUI), ``closed``."""

    def __init__(self, state):
        self.state = state
        self.vols = None
        self.correction = None
        self.title = FIGURE["Name"]
        self.n_slices = 1
        self.slice = 1
        self.slider_value = 1.0
        self.handle = None
        self.dialog = None
        self.closed = False
        self._generation = 0

    # -- checkAlignmentGUI_OpeningFcn ---------------------------------------------------------
    def opening(self, vol1, vol2, vol3, correction):
        """checkAlignmentGUI_OpeningFcn(..., vol1, vol2, vol3, correction): the title for the
        correction, the slider reset (Value 1, Min 1, Max nSlices = size(vol1, 3)), slice 1
        shown."""
        correction = int(correction)
        if correction not in TITLES:
            # (MATLAB: 'title' is undefined and set(...,'Name',title) fails)
            raise ValueError(f"(checkAlignmentGUI) correction is 0, 1 or 2, got {correction!r}")
        self.vols = [_volume3(vol1), _volume3(vol2), _volume3(vol3)]
        self.correction = correction
        self.title = TITLES[correction]
        self.n_slices = int(self.vols[0].shape[2])
        self.slider_value = 1.0
        self.slice = 1
        self.open_controls()
        return self.slice_slider(1.0)

    def slider_settings(self) -> dict:
        """The slider as OpeningFcn sets it: Value, Min, Max, SliderStep."""
        n = self.n_slices
        with np.errstate(divide="ignore"):
            step = (1.0 / (n - 1), 10.0 / (n - 1)) if n > 1 else (np.inf, np.inf)
        return {"Value": self.slider_value, "Min": 1.0, "Max": float(n), "SliderStep": step}

    # -- sliceSlider_Callback -----------------------------------------------------------------
    def slice_slider(self, value):
        """sliceSlider_Callback: ``slice = round(get(hObject,'Value'))``; the three images of
        that slice. Returns the figure."""
        if self.closed:
            return None
        self.slider_value = float(value)
        self.slice = int(mlab.mround(self.slider_value))
        return self.draw()

    def panels(self) -> list:
        """The three axes: ``imagesc(vol(:,:,slice))``, ``axis image``, ``axis off``,
        ``colormap(gray(256))`` -- each scaled to its own slice with MATLAB's automatic colour
        limits (``auto_clim``: a constant slice is drawn in the colormap's middle grey, as
        MATLAB's CLim [c-1 c+1] draws it)."""
        k = self.slice - 1
        out = []
        for i, v in enumerate(self.vols):
            data = v[:, :, k] if 0 <= k < v.shape[2] else np.full(v.shape[:2], np.nan)
            data = np.asarray(data, dtype=float)
            out.append(Panel(0, i, image=Image(data, cmap=mlab.gray(256), clim=auto_clim(data)),
                             equal=True, axis_off=True, tag=f"vol{i + 1}"))
        return out

    def spec(self) -> FigureSpec:
        """The figure: the three images in a row on MATLAB's window colour
        (:data:`WINDOW_COLOR`), titled for the correction."""
        return FigureSpec(self.title, 1, 3, self.panels(), bgcolor=WINDOW_COLOR)

    def draw(self):
        if self.closed:
            return None
        spec = self.spec()
        if self.handle is None or self.handle.closed:
            self.handle = mlr.ui.show_figure(spec, name=WINDOW_NAME)
            h = self.handle
            h.on_close(lambda h=h: self._figure_closed(h))
        else:
            self.handle.update(spec)
        return spec

    # -- the controls -------------------------------------------------------------------------
    def params_info(self) -> list:
        """The figure's uicontrols as dialog rows: the slider (its label 'Slices'), the three
        recompute buttons (OK is the dialog's)."""
        rows = [["Slices", float(self.slice), "incdec=[-1 1]", "round=1",
                 "minmax=[1 %i]" % max(self.n_slices, 1),
                 "The slice shown (MATLAB's slider: its arrows step one slice)"]]
        for name, label, c in BUTTONS:
            rows.append([name, 0, "type=pushbutton", f"buttonString={label}", "callback",
                         self._button, "callbackArg", c,
                         f"Recompute the check: checkAlignment({c}) ({TITLES[c][16:]})"])
        return rows

    def open_controls(self):
        """The dialog (built again in place when it is open: the slider's range and the title
        follow the volumes)."""
        if self.closed:
            return None
        from ..core.paramsinfo import defaults_of, parse_params_info
        self._generation += 1
        gen = self._generation
        info = self.params_info()
        values = defaults_of(parse_params_info(info))
        old = self.dialog
        self.dialog = mlr.ui.params_dialog(
            self.title, info, values,
            callback=lambda p, g=gen: self._dialog_callback(g, p),
            ok_callback=lambda p=None, g=gen: self._dialog_end(g),
            cancel_callback=lambda g=gen: self._dialog_end(g),
            replace=old)
        return self.dialog

    def _dialog_callback(self, gen, values):
        if gen != self._generation or self.closed:
            return
        v = values.get("Slices")
        if v is not None and float(np.ravel(v)[0]) != self.slider_value:
            self.slice_slider(float(np.ravel(v)[0]))

    def _dialog_end(self, gen):
        if gen == self._generation and not self.closed:
            self.dialog = None
            self.ok()

    def _button(self, correction):
        from ..core.ui import report_error
        try:
            self.recompute(correction)
        except Exception as e:  # noqa: BLE001  (a button's failure must not kill the window)
            report_error(e, "(checkAlignmentGUI)")

    def recompute(self, correction):
        """The buttons: recomputeMosaicWithoutCorrection / WithCorrection /
        WithReverseCorrection_Callback -- ``[inplanes,volume,mosaic] = checkAlignment(c)``, then
        OpeningFcn(inplanes, mosaic, volume, c)."""
        if self.closed:
            return None
        from . import compute
        out = compute.check_alignment(self.state, int(correction))
        if out is None:
            return None
        inplanes, volume, mosaic = out
        return self.opening(inplanes, mosaic, volume, int(correction))

    # -- the end ------------------------------------------------------------------------------
    def ok(self):
        """okButton_Callback: uiresume -- the OutputFcn closes the figure."""
        self.close()

    def _figure_closed(self, h):
        if h is self.handle and not self.closed:
            self.handle = None
            self.close()

    def close(self):
        """Close the figure and the dialog."""
        if self.closed:
            return
        self.closed = True
        self._generation += 1
        d, self.dialog = self.dialog, None
        if d is not None:
            try:
                d.close()
            except RuntimeError:
                pass
        h, self.handle = self.handle, None
        if h is not None and not h.closed:
            h.close()
        if _OPEN[0] is self:
            _OPEN[0] = None
        self.vols = None


def check_alignment_gui(state, vol1, vol2, vol3, correction) -> CheckAlignmentGUI:
    """``checkAlignmentGUI(vol1, vol2, vol3, correction)``: the window (the open one again, as
    GUIDE's singleton) with these volumes."""
    gui = open_check_alignment()
    if gui is None:
        gui = CheckAlignmentGUI(state)
        _OPEN[0] = gui
    gui.state = state
    gui.opening(vol1, vol2, vol3, correction)
    return gui


def show_check_alignment(state):
    """Check Alignment > Show Mosaic (showMosaicMenuItem_Callback): the corrected volumes and
    the mosaic from align/compute.py ``mosaic_data`` -- the ones the last correction left, or
    recomputed, with its warnings -- in checkAlignmentGUI. Returns the window, or None (nothing
    to show: compute warned)."""
    from . import compute
    out = compute.mosaic_data(state)
    if out is None:
        return None
    inplanes, mosaic, volume, correction = out
    return check_alignment_gui(state, inplanes, mosaic, volume, correction)


def show_joint_histogram(state):
    """Check Alignment > Joint Histogram (jointHistogramMenuItem_Callback): the joint histogram
    of the inplanes and the interpolated volume (align/compute.py ``joint_histogram``, MATLAB's
    ``flipud(hist2(...))``) as ``imagesc(log(histogram))``, ``axis image``, gray, ``axis off`` in
    a new window that closes at the next key press in it ('Press a key to continue...').
    Returns the window's handle, or None."""
    from . import compute
    h = compute.joint_histogram(state)
    if h is None:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        data = np.log(np.asarray(h, dtype=float))
    holder = {}

    def on_key(key):
        handle = holder.get("handle")
        if handle is not None and not handle.closed:
            handle.close()                          # close(FF) after pause
        return None

    spec = FigureSpec("Joint Histogram", 1, 1,
                      [Panel(0, 0, image=Image(data, cmap=mlab.gray(256), clim=auto_clim(data)),
                             equal=True, axis_off=True, tag="jointHistogram")],
                      on_key=on_key)
    handle = mlr.ui.show_figure(spec, new=True)
    holder["handle"] = handle
    mlr.disp("Press a key to continue...")
    return handle
