"""File > Print...: mrPrint (mrLoadRet/GUI/mrPrint.m), a print-ready figure of the view.

    from mrpytools.plot.mrprint import mr_print
    spec = mr_print(v)                       # the options dialog, then the figure in the graph window
    spec = mr_print(v, use_default=True)     # mrPrint(v,'useDefault=1'): the dialog's defaults
    spec = mr_print(v, params={"backgroundColor": "black"}, show=False)   # scripts, tests

MATLAB's mrPrint redraws the view (refreshMLRDisplay), asks for the figure's options
(mrParamsDialog 'Print figure options': the title, a white or black background, the colour
bar's place and title; for a flat map a mask; for ROIs their line width, colour, labels and --
on a flat map -- smoothed outlines; for a surface a two-tone curvature and the ROIs' alpha;
an upsampling factor), then draws a figure named 'Print figure' in the graph window: the image
(masked, upsampled, with the smoothed ROI outlines painted in), the ROI lines and their name
labels, the colour bar and the title -- or, for a surface, the surface (and the bases shown
with it) seen as in the main window, with its ROIs as translucent patches. Its print dialog is
commented out (mrPrint.m:451-452): the user prints the figure from its window. Here the figure
is a :class:`~mrpytools.plot.figure.FigureSpec` (every number computed here, without Qt) shown
with ``mlr.ui.show_figure``; its graph window (gui/graphwindow.py) prints it -- File > Print...,
Qt's print dialog, which on macOS also saves a PDF -- and saves it -- File > Save As..., PDF or
SVG (lines and text as vectors) or PNG / TIFF / JPEG. mrPrint's one-time warning about colours
in printouts points there.

The pieces, each a port of a part of mrPrint.m (line numbers in the docstrings):

* :func:`print_params_info` -- the dialog's rows; :func:`mr_print` -- the command;
  :func:`print_figure` -- the FigureSpec for given parameters;
* :func:`print_image` -- the image of a flat map or a volume slice: :func:`circular_mask` /
  'Remove black' masks, upsampling (mrTools' upSample / upBlur: io/flat.py), the smoothed ROI
  outlines (:func:`roi_perimeter_rgb`, getROIPerimeterRGB: blur, the Image Processing
  Toolbox's strel / imdilate / imerode / imfill / bwperim -- render/imgproc.py), an ROI as a
  mask (whichROIisMask);
* :func:`roi_lines` -- the ROI lines (clipped to a circular aperture) and :func:`roi_labels`;
* :func:`print_colorbar` -- the colour bar: the main window's colormap and labels;
* :func:`surface_image` -- a surface seen as setMLRViewAngle shows it, drawn by
  :func:`render_surface`, a z-buffer rasteriser of MATLAB's unlit 'interp' patches (numpy), so
  that the surface figure is an image too: it prints and saves as the others do.

Deviations from MATLAB (docs/differences.md, "File > Print..."), each reproduced by
``matlab=True``: the ROI labels carry each ROI's own name (MATLAB pairs the outlines, in ROI
order, with the names in visibleROIs' order -- the selected ROI last -- so with several ROIs
the names land on the wrong outlines); the colour bar's five labels sit at its ends and
quarters (MATLAB gives the new bar the main window's tick positions, 0.5 ... 256.5, on a bar
that spans 0 to 1); an upsampled image whose mask holds nothing stays (MATLAB divides by the
mask's maximum, 0, and the image turns NaN); whichROIisMask works without roiSmooth, with
upsampling and on non-square images (MATLAB errors), and a number that is not an ROI's -- past
the last ROI, a fraction, a negative number: MATLAB's ``r == whichROIisMask`` matches none and
it errors -- is ignored with a warning; the smoothed outlines reach the whole width of a
non-square flat map (MATLAB's canvas is transposed: the columns beyond the image's height lose
their outlines); a line width of 0 draws no ROIs, as its help says (MATLAB fills a smoothed ROI
black when filledPerimeter is 0), and a line width whose double is not whole (1.25) makes a
square of round(2*width) (MATLAB's strel errors); the multi-axis display prints the
single-axis image of the current orientation (MATLAB errors); a
surface shown with others (multiDisplay) is drawn where the main window draws it, each with its
own ROIs (MATLAB draws such a base in its own coordinates and gives it the current base's ROI
colours). Not reproduced: MATLAB's camera framing of a surface (camva 9) -- the figure fits the
surface tightly --, the colour bar MATLAB takes from the main window when the base has a base
overlay (a stale one: none here), and its print warning's text (its menus are Qt's here).
The masks see the NaN pixels outside a flat patch as black (the user's decision of 2026-11-30):
MATLAB's look for base pixels <= 0, which a flat whose outside is 0 has, but makeFlat's flats
are NaN outside, so MATLAB's 'Circular' and 'Remove black' find nothing to mask and the outside
prints in baseNaNsColor (black); here they give a clean disk or patch on the figure's colour.
``mask_nan=False`` -- or ``matlab=True`` -- gives MATLAB's. The image is upsampled as upSample's M-file computes it (reflected edges: Apple
Silicon MATLAB has no compiled upConv; ``upsample_edges='zero'``: the MEX's), and an upsampling
that would make an image of more than ``max_pixels`` pixels is refused before anything is
allocated (MATLAB tries, and needs GBs at upSampleFactor 4 on a 361 x 361 flat map).
"""

from __future__ import annotations

import math

import numpy as np

from ..io.matfile import MatStruct, is_empty
from .figure import Colorbar, FigureSpec, Image, Panel, Text, Trace

__all__ = ["mr_print", "print_params_info", "print_figure", "print_image", "PrintImage",
           "circular_mask", "remove_black_mask", "roi_perimeter_rgb", "roi_lines",
           "roi_labels", "print_colorbar", "surface_image", "render_surface", "visible_rois",
           "upsample_size_error", "FIGURE_NAME", "DIALOG_TITLE", "COLORBAR_LOCATIONS",
           "PRINT_WARNING", "SURFACE_PIXELS", "UPSAMPLE_MAX_PIXELS", "reset_print_warning"]

FIGURE_NAME = "Print figure"                # set(f,'Name','Print figure')
DIALOG_TITLE = "Print figure options"       # mrParamsDialog(paramsInfo,'Print figure options')
COLORBAR_LOCATIONS = ["SouthOutside", "NorthOutside", "EastOutside", "WestOutside", "None"]
MASK_TYPES = ["Circular", "Remove black", "None"]
BLACK_VALUE = 0.0                           # "value to consider to be black in image"
TITLE_SIZE = 16                             # set(H,'FontSize',16)
COLORBAR_TITLE_SIZE = 14
LABEL_SIZE = 10
DISK_RADIUS = 32                            # strel('disk',32) of the filled perimeter
#: the long side of a printed surface, in pixels (MATLAB renders the figure's axes)
SURFACE_PIXELS = 800
#: the largest upsampled image mrPrint makes (pixels): 4096 x 4096. Upsampling, its mask and the
#: smoothed outlines' canvas take about 120 bytes a pixel at their peak (measured on the left
#: flat map: 118-128) -- some 2 GB here --, so upSampleFactor 3 of a 361 x 361 flat map
#: (2888 x 2888, ~1 GB) is made and 4 (5776 x 5776, ~4 GB) is refused with a message
#: (``max_pixels=None``: no limit)
UPSAMPLE_MAX_PIXELS = 4096 * 4096
_BYTES_PER_PIXEL = 120
#: mrPrint's one-time warning (MATLAB's global mrPrintWarning), pointing at this port's menus
PRINT_WARNING = ("(mrPrint) If you are having trouble getting colors to print correctly, try "
                 "saving the figure as a PDF or SVG (File > Save As... in its window) and "
                 "printing that")
_warned = False


def reset_print_warning():
    """Show the print warning again at the next mrPrint (MATLAB: ``clear global
    mrPrintWarning``)."""
    global _warned
    _warned = False


def _vg(v, *a):
    from ..core.view import view_get
    return view_get(v, *a)


def _num(x, default=None):
    if x is None or is_empty(x):
        return default
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _str(x, default=""):
    if x is None or (not isinstance(x, str) and is_empty(x)):
        return default
    if isinstance(x, (list, tuple)):
        return str(x[0]) if x else default
    return str(x)


def _get(params, name, default=None):
    """``params.(name)`` of a dict or MatStruct, or ``default`` when it has no such field."""
    try:
        return params[name] if name in params else default
    except TypeError:
        return getattr(params, name, default)


def visible_rois(out) -> list:
    """``[(roiNum, roi), ...]``: refreshMLRDisplay's ``roi`` cell without its empty entries --
    mrPrint.m:32-38's validROIs, in ROI-number order -- with each ROI's number kept."""
    rois = [] if out is None else (out.get("roi") or [])
    return [(i + 1, r) for i, r in enumerate(rois) if r is not None]


# ==============================================================================================
# the dialog
# ==============================================================================================
def print_params_info(v, out, *, roi_smooth=1, roi_labels=1) -> list:
    """The rows of mrPrint's dialog (mrPrint.m:40-81) for the view ``v`` as refreshMLRDisplay
    drew it (``out``: render/display.py refresh_display): title, backgroundColor, colorbarLoc,
    colorbarTitle; maskType for a flat map; for a surface thresholdCurvature (on when the base's
    name has 'inf': an inflated surface), thresholdValue (the mean grey of the surface's grey
    vertices, to 0.01), thresholdMin, thresholdMax and, with ROIs, roiAlpha; otherwise, with
    ROIs, roiLineWidth, roiColor ('default' then color2RGB's names), roiOutOfBoundsMethod,
    roiLabels and, for a flat map, roiSmooth, whichROIisMask, filledPerimeter; and
    upSampleFactor. ``roi_smooth`` / ``roi_labels``: mrPrint's 'roiSmooth=1' / 'roiLabels=1'
    arguments, the defaults of those two checkboxes."""
    from ..core.colormaps import color_names
    from ..core.mlr import mlr
    from ..core.mlrutil import get_last_dir
    from ..core.mrinit import put_on_top_of_list
    base_type = int(_num(_vg(v, "baseType"), 0))
    rois = visible_rois(out)
    home = str(mlr.home_dir or "")
    info = [["title", "%s: %s" % (get_last_dir(home), _str(_vg(v, "description"))),
             "Title of figure"],
            ["backgroundColor", ["white", "black"], "type=popupmenu",
             "Background color, either white or black"],
            ["colorbarLoc", list(COLORBAR_LOCATIONS), "type=popupmenu",
             "Location of colorbar, select None if you do not want a colorbar"],
            ["colorbarTitle", _str(_vg(v, "overlayName")), "Title of the colorbar"]]
    if base_type == 1:
        info.append(["maskType", list(MASK_TYPES), "type=popupmenu",
                     "Masks out anatomy image. Circular finds the largest circular aperture to "
                     "view the anatomy through. Remove black keeps the patch the same shape, but "
                     "removes pixels at the edge that are black."])
    if base_type == 2:
        name = _str(_vg(v, "baseName"))
        info.append(["thresholdCurvature", 1 if "inf" in name.lower() else 0, "type=checkbox",
                     "Thresholds curvature so that the surface is two tones rather than has "
                     "smooth tones"])
        info.append(["thresholdValue", _threshold_value(out.img), "minmax=[0 1]",
                     "incdec=[-0.01 0.01]", "contingent=thresholdCurvature",
                     "Threshold point - all values below this will turn to the thresholdMin "
                     "value and all values above this will turn to thresholdMax if "
                     "thresholdCurvature is turned on."])
        info.append(["thresholdMin", 0.2, "minmax=[0 1]", "incdec=[-0.1 0.1]",
                     "contingent=thresholdCurvature",
                     "The color that all values less than thresholdValue will turn to if "
                     "thresholdCurvature is set."])
        info.append(["thresholdMax", 0.5, "minmax=[0 1]", "incdec=[-0.1 0.1]",
                     "contingent=thresholdCurvature",
                     "The color that all values greater than thresholdValue will turn to if "
                     "thresholdCurvature is set."])
        if rois:
            info.append(["roiAlpha", 0.4, "minmax=[0 1]", "incdec=[-0.1 0.1]",
                         "Sets the alpha of the ROIs"])
        return info
    if rois:
        info.append(["roiLineWidth", 1, "incdec=[-1 1]", "minmax=[0 inf]",
                     "Line width for drawing ROIs. Set to 0 if you don't want to display ROIs."])
        info.append(["roiColor", put_on_top_of_list("default", color_names()), "type=popupmenu",
                     "Color to use for drawing ROIs. Select default to use the color currently "
                     "being displayed."])
        info.append(["roiOutOfBoundsMethod", ["Remove", "Max radius"], "type=popupmenu",
                     "If there is an ROI that extends beyond the circular aperture, you can "
                     "either not draw the lines (Remove) or draw them at the edge of the circular "
                     "aperture (Max radius). This is only important if you are using a circular "
                     "aperture."])
        info.append(["roiLabels", int(roi_labels), "type=checkbox",
                     "Print ROI name at center coordinate of ROI"])
        if base_type == 1:
            info.append(["roiSmooth", int(roi_smooth), "type=checkbox",
                         "Smooth the ROI boundaries"])
            info.append(["whichROIisMask", 0, "incdec=[-1 1]", "minmax=[0 inf]",
                         "Which ROI to use as a mask. 0 does no masking"])
            info.append(["filledPerimeter", 1, "type=numeric", "round=1", "minmax=[0 1]",
                         "incdec=[-1 1]", "Fills the perimeter of the ROI when drawing",
                         "contingent=roiSmooth"])
    info.append(["upSampleFactor", 0, "type=numeric", "round=1", "incdec=[-1 1]",
                 "minmax=[1 inf]",
                 "How many to upsample image by. Each time the image is upsampled it increases "
                 "in dimension by a factor of 2. So, for example, setting this to 2 will "
                 "increase the image size by 4"])
    return info


def _grey_points(img) -> np.ndarray:
    """``find((img(1,:,1)==img(1,:,2))&(img(1,:,3)==img(1,:,2)))``: the vertices of a surface
    image (1 x nVtx x 3) coloured grey -- the curvature, where no overlay colours them."""
    rgb = np.asarray(img, dtype=float).reshape(-1, 3)
    return np.flatnonzero((rgb[:, 0] == rgb[:, 1]) & (rgb[:, 2] == rgb[:, 1]))


def _threshold_value(img) -> float:
    """mrPrint.m:56-59: ``round(mean(img(1,greyPoints,1))*100)/100`` (NaN without grey
    points)."""
    from ..mlab import mround
    rgb = np.asarray(img, dtype=float).reshape(-1, 3)
    g = _grey_points(img)
    if g.size == 0:
        return float("nan")
    return float(mround(np.mean(rgb[g, 0]) * 100) / 100)


# ==============================================================================================
# the command
# ==============================================================================================
def mr_print(v, *, use_default=False, roi_smooth=1, roi_labels=1, params=None, show=True,
             matlab=False, mask_nan=None, fig_color=None, surface_size=SURFACE_PIXELS,
             blur_toolbox="matlabPyrTools", upsample_edges="reflect1",
             max_pixels=UPSAMPLE_MAX_PIXELS):
    """``mrPrint(v, 'useDefault=0', 'roiSmooth=1', 'roiLabels=1')`` -- File > Print...
    (mrLoadRetGUI.m:1003): redraw the view, ask for the options (the dialog of
    :func:`print_params_info`, titled 'Print figure options'; ``use_default``: its defaults,
    no dialog -- mlrAnatDBPut's call), build the figure (:func:`print_figure`) and show it in
    the graph window (``show``; selectGraphWin: the current graph window is reused). Returns
    the FigureSpec, or None if the dialog was cancelled. ``params``: the dialog's values
    (a dict), no dialog -- as if the dialog had been answered with them: the rows they name
    take them before the others' defaults are worked out, so a row contingent on one of them
    follows it (``{"thresholdCurvature": 1}`` gives thresholdValue, thresholdMin and
    thresholdMax their defaults, as ticking the box does; MATLAB's mrParamsDefault gives a
    row contingent on a 0 default ``[]``). The first figure of a session ends with mrPrint's
    warning about colours in printouts (:data:`PRINT_WARNING`).

    ``matlab``: MATLAB's behaviour where this port fixes it (module docstring); ``mask_nan``:
    whether NaN base pixels count as black for the masks -- None (the default): yes, unless
    ``matlab`` (MATLAB's masks find nothing on makeFlat's flats, NaN outside the patch);
    ``fig_color``: the main window's colour, for
    the baseNaNsColor preference 'transparent' (refreshMLRDisplay's figure colour);
    ``surface_size``: the long side of a printed surface in pixels; ``blur_toolbox``: which
    MATLAB ``blur`` smooths the ROI outlines ('matlabPyrTools', which comes first on the
    owner's path, or 'mrTools'; io/flat.py); ``upsample_edges``: upSample's edges, 'reflect1'
    (the default: upConv's M-file, which Apple Silicon MATLAB runs) or 'zero' (the compiled
    upConv's; io/flat.py up_sample); ``max_pixels``: an upsampling that would make a larger
    image is refused with a warning (returns None) before anything is allocated
    (:data:`UPSAMPLE_MAX_PIXELS`; None: no limit)."""
    global _warned
    from ..core.mlr import mlr
    from ..core.paramsinfo import mr_params_default
    out = _display(v, fig_color, matlab=matlab)
    info = print_params_info(v, out, roi_smooth=roi_smooth, roi_labels=roi_labels)
    if params is not None:
        given = dict(params)
        values = mr_params_default(_info_with_values(info, given))
        values.rmfield("paramInfo")
        for k, val in given.items():
            values[k] = val
        params = values
    elif use_default:
        params = mr_params_default(info)
    else:
        params = mlr.ui.params_dialog(DIALOG_TITLE, info)
        if params is None:
            return None
    too_big = upsample_size_error(v, out, params, max_pixels)
    if too_big:
        mlr.warn(too_big)
        return None
    spec = print_figure(v, out, params, matlab=matlab, mask_nan=mask_nan,
                        surface_size=surface_size, blur_toolbox=blur_toolbox,
                        upsample_edges=upsample_edges, max_pixels=max_pixels)
    if show:
        mlr.ui.show_figure(spec)
    if not _warned:
        mlr.warn(PRINT_WARNING)
        _warned = True
    return spec


def _info_with_values(info, given) -> list:
    """The dialog's rows with the values ``given`` as the defaults of the rows they name (a
    popup's value put on top of its list): what the dialog shows once they are entered."""
    from ..core.mrinit import put_on_top_of_list
    out = []
    for row in info:
        row = list(row)
        if row and row[0] in given:
            val = given[row[0]]
            popup = isinstance(row[1], list) and any(
                isinstance(o, str) and o.replace(" ", "").lower() == "type=popupmenu"
                for o in row[2:])
            row[1] = put_on_top_of_list(val, row[1]) if popup else val
        out.append(row)
    return out


def upsample_size_error(v, out, params, max_pixels=UPSAMPLE_MAX_PIXELS):
    """The message refusing an upsampling whose image would have more than ``max_pixels``
    pixels -- mrPrint's image (``out.img``, a flat map or a volume slice) at upSampleFactor
    ``params['upSampleFactor']`` (each level doubles both sides) --, or None when it fits (also
    for a surface, which is not upsampled, and for ``max_pixels=None``). Checked before
    anything is allocated: upsampling the three colour planes and the mask and the smoothed
    outlines' canvas take about 120 bytes a pixel at their peak."""
    if max_pixels is None or out is None:
        return None
    if int(_num(_vg(v, "baseType"), 0)) == 2:
        return None
    usf = _get(params, "upSampleFactor")
    if usf is None or is_empty(usf):
        return None
    levels = _num(usf, 0.0)
    if not np.isfinite(levels) or levels < 1 or levels != math.trunc(levels):
        return None                                   # (print_image refuses these itself)
    img = out.get("img")
    if img is None or isinstance(img, list) or np.ndim(img) < 2:
        return None
    rows, cols = np.shape(img)[:2]
    f = 2.0 ** min(int(levels), 64)                   # (floats: the dialog allows any level)
    n = rows * f * cols * f
    if n <= max_pixels:
        return None
    return (f"(mrPrint) upSampleFactor {int(levels)} would make a {rows * f:.0f} x {cols * f:.0f} "
            f"image ({n / 1e6:.1f} million pixels, about {n * _BYTES_PER_PIXEL / 1e9:.1f} GB of "
            f"memory to compute it): more than the {max_pixels / 1e6:.1f} million pixels allowed. "
            f"Choose a smaller upSampleFactor (a script can pass max_pixels=None).")


def _display(v, fig_color, *, matlab=False):
    """refreshMLRDisplay's output for mrPrint: ``refresh_display(v)``; for the multi-axis
    display (whose ``img`` is a cell of images: MATLAB's mrPrint errors at its first numeric
    use, ``img(img<0) = 0``, mrPrint.m:216) the single-axis image of the current slice
    orientation (``matlab``: the error)."""
    from ..core.mlr import mlr
    from ..render.display import disp_base, refresh_display
    base_num = _vg(v, "currentBase")
    if is_empty(base_num):
        raise ValueError("(mrPrint) There is no base anatomy to print")
    out = refresh_display(v, fig_color)
    if isinstance(out.img, list):
        if matlab:
            raise TypeError("(mrPrint) Operator '<' is not supported for operands of type "
                            "'cell'. (MATLAB's mrPrint cannot print the multi-axis display, "
                            "mrPrint.m:216)")
        mlr.warn("(mrPrint) The multi-axis display: printing the single-axis image of the "
                 "current slice orientation")
        out = disp_base(v, int(_num(base_num)), fig_color=fig_color, drawn=True)
        out.colorbarCmap, out.colorbarRange = out.cmap, out.cbarRange
        out.altBases = []
    return out


# ==============================================================================================
# the figure
# ==============================================================================================
def _colors(params):
    """(background, foreground) RGB: white on black or black on white (mrPrint.m:151-156)."""
    if _str(_get(params, "backgroundColor"), "white").lower() == "white":
        return (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)
    return (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)


def print_figure(v, out, params, *, matlab=False, mask_nan=None, surface_size=SURFACE_PIXELS,
                 blur_toolbox="matlabPyrTools", upsample_edges="reflect1",
                 max_pixels=UPSAMPLE_MAX_PIXELS) -> FigureSpec:
    """The 'Print figure' (mrPrint.m:91-443) for the dialog's values ``params`` and the view's
    display ``out``: one panel holding the image -- axis equal, tight and off -- with the ROI
    lines and labels, the colour bar (:func:`print_colorbar`) and the title, 16 points, in the
    foreground colour, on the figure's background colour (``FigureSpec.bgcolor``). A surface
    is an image too (:func:`surface_image`). ``mask_nan``, ``upsample_edges``, ``max_pixels``:
    as :func:`print_image`."""
    base_type = int(_num(_vg(v, "baseType"), 0))
    bg, fg = _colors(params)
    colorbar = print_colorbar(out, params, fg, matlab=matlab)
    texts, traces = [], []
    if base_type == 2:
        rgb = surface_image(v, out, params, bg, matlab=matlab, size=surface_size)
    else:
        pim = print_image(v, out, params, matlab=matlab, mask_nan=mask_nan,
                          blur_toolbox=blur_toolbox, upsample_edges=upsample_edges,
                          max_pixels=max_pixels)
        rgb = pim.img
        width = _num(_get(params, "roiLineWidth"), 1.0)
        if pim.rois and width > 0:
            smooth = base_type == 1 and bool(_num(_get(params, "roiSmooth"), 0))
            traces = [] if smooth else roi_lines(pim, params)
            if _num(_get(params, "roiLabels"), 0):
                texts = roi_labels(v, pim, params, fg, bg, matlab=matlab)
    panel = Panel(0, 0, title=_str(_get(params, "title")), title_color=fg,
                  image=Image(np.asarray(rgb, dtype=float)), equal=True, axis_off=True,
                  traces=traces, texts=texts, colorbar=colorbar, tag="print")
    return FigureSpec(FIGURE_NAME, 1, 1, [panel], font_size=TITLE_SIZE, bgcolor=bg)


# ----------------------------------------------------------------------------------------------
# the colour bar
# ----------------------------------------------------------------------------------------------
def _num2str3(x) -> str:
    """``num2str(x, 3)`` of a real number: '%.3g' (MATLAB's num2str with a precision)."""
    x = float(x)
    if np.isnan(x):
        return "NaN"
    if np.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    s = "%.3g" % x
    return "0" if s == "-0" else s


def print_colorbar(out, params, fg, *, matlab=False):
    """The colour bar of the figure (mrPrint.m:94-104, :331-351), a
    :class:`~mrpytools.plot.figure.Colorbar` -- or None for colorbarLoc 'None'. MATLAB takes
    the colours from the main window's colour bar (the first overlay's, with a warning when
    several overlays are shown) and makes them the figure's colormap; the new bar spans 0 to 1
    (the CLim of an axes showing a true-colour image) and gets the main window's tick labels
    -- num2str(linspace(min, max, 5)', 3) -- and positions, linspace(0.5, 256.5, 5): the
    main window's bar is an image of the 256 colours. Here the five labels go to 0, 1/4, 1/2,
    3/4 and 1 of the bar, the place of those values (``matlab``: MATLAB's positions, of which
    only 0.5, the middle of the bar, is on it -- with the lowest value). Its title is
    colorbarTitle, 14 points; ticks, labels and title in the foreground colour. A base whose
    colour bar the main window hides (a base overlay) prints none, with a warning."""
    from ..core.mlr import mlr
    loc = _str(_get(params, "colorbarLoc"), "SouthOutside")
    if loc.lower() == "none":
        return None
    cmap = out.get("colorbarCmap") if out is not None else None
    if cmap is None or np.size(cmap) == 0:
        mlr.warn("(mrPrint) The main window shows no colorbar for this base: none printed")
        return None
    c = np.asarray(cmap, dtype=float)
    n_overlays = c.shape[2] if c.ndim == 3 else 1
    if n_overlays > 1:
        mlr.warn("(mrPrint) printing colorbar for multiple overlays is not implemented")
    if c.ndim == 3:
        c = c[:, :, 0]
    rng = np.asarray(out.get("colorbarRange"), dtype=float).reshape(-1, 2)
    n = c.shape[0]
    labels = [_num2str3(x) for x in np.linspace(rng[0, 0], rng[0, 1], 5)]
    if matlab:
        # the main window's XTick (YTick: [] for one overlay); several overlays: XTick [], so
        # the horizontal ticks set from it are none
        ticks = list(np.linspace(0.5, n + 0.5, 5)) if n_overlays == 1 else []
        labels = labels if n_overlays == 1 else []
    else:
        ticks = list(np.linspace(0.0, 1.0, 5))
    return Colorbar(location=loc.lower(), cmap=np.clip(c, 0.0, 1.0), limits=(0.0, 1.0),
                    ticks=ticks, ticklabels=labels, title=_str(_get(params, "colorbarTitle")),
                    title_size=COLORBAR_TITLE_SIZE, color=fg)


# ----------------------------------------------------------------------------------------------
# the image of a flat map or a volume slice
# ----------------------------------------------------------------------------------------------
class PrintImage(MatStruct):
    """What :func:`print_image` gives: ``img`` (rows x cols x 3, 0-1), ``mask``, the upsampling
    factor ``f`` (2^upSampleFactor), the circular aperture's ``circd``, ``xCenter``,
    ``yCenter`` (None without one, already scaled by f), ``maskType``, ``rois`` ([(roiNum,
    roi)]) and the ROI outline image ``roiMask`` (None without smoothing)."""


def remove_black_mask(base_im, *, mask_nan=False) -> np.ndarray:
    """maskType 'Remove black' (mrPrint.m:123-126): ``base.im <= 0`` -- the pixels at the edge
    of a flat patch that are black. NaN is not <= 0 (``mask_nan``: it counts too)."""
    im = np.asarray(base_im, dtype=float)
    with np.errstate(invalid="ignore"):
        black = im <= BLACK_VALUE
    return (black | np.isnan(im)) if mask_nan else black


def circular_mask(base_im, *, mask_nan=False):
    """maskType 'Circular' (mrPrint.m:127-149): the largest circle about the image's centre
    ``(size/2)`` through which no black pixel (``base.im <= 0``) shows -- its radius ``circd``
    found by stepping down from the farthest corner, 1 pixel at a time, as MATLAB's loop
    (which leaves circd at its last value when every step fails) -- and the mask of the pixels
    outside it. Returns ``(mask, circd, xCenter, yCenter)``. NaN pixels are not black
    (``mask_nan``: they are), so a patch that is NaN outside masks nothing."""
    im = np.asarray(base_im, dtype=float)
    rows, cols = im.shape
    x_center, y_center = cols / 2, rows / 2
    x = np.arange(1, cols + 1) - x_center
    y = np.arange(1, rows + 1) - y_center
    xx, yy = np.meshgrid(x, y)
    d = np.sqrt(xx ** 2 + yy ** 2)
    black = remove_black_mask(im, mask_nan=mask_nan)
    maxd, mind = float(d.max()), float(d.min())
    # for circd = maxd:-1:mind: the first circd with no black pixel at d <= circd
    dark = np.sort(d[black])                      # distances of the black pixels
    n_steps = int(math.floor((maxd - mind) + 1e-10)) + 1
    circd = maxd
    for k in range(n_steps):
        circd = maxd - k
        if dark.size == 0 or dark[0] > circd:     # ~any(base.im(d<=circd)<=blackValue)
            break
    return d > circd, circd, x_center, y_center


def _blur_function(toolbox):
    from ..io.flat import blur, blur_pyrtools
    t = str(toolbox).lower()
    if t == "matlabpyrtools":
        return blur_pyrtools
    if t == "mrtools":
        return blur
    raise ValueError(f"(mrPrint) blur_toolbox must be 'matlabPyrTools' or 'mrTools', not "
                     f"{toolbox!r}")


def _upsample_rgb(img, levels, edges="reflect1") -> np.ndarray:
    """upSample of each colour plane (mrPrint.m:163-165; io/flat.py up_sample's ``edges``)."""
    from ..io.flat import up_sample
    return np.stack([up_sample(img[:, :, k], levels, edges=edges) for k in range(img.shape[2])],
                    axis=2)


def _roi_number(which, n_rois):
    """``which`` as the number of one of ``n_rois`` ROIs (1 ... n_rois), or None: MATLAB's
    ``r == params.whichROIisMask`` matches no ROI for 0, a fraction, a negative number, NaN or
    a number past the last ROI."""
    if which is None or not np.isfinite(which) or which != math.trunc(which):
        return None
    return int(which) if 1 <= which <= n_rois else None


def print_image(v, out, params, *, matlab=False, mask_nan=None,
                blur_toolbox="matlabPyrTools", upsample_edges="reflect1",
                max_pixels=UPSAMPLE_MAX_PIXELS) -> PrintImage:
    """The image mrPrint draws for a flat map or a volume slice (mrPrint.m:115-216): the view's
    image (``out.img``) masked by maskType (flat maps only), upsampled 2^upSampleFactor times
    (each colour plane with upSample -- ``upsample_edges``: 'reflect1', upConv.m's, which Apple
    Silicon MATLAB runs, or 'zero', the compiled upConv's --, the mask with upBlur, then divided
    by its maximum and both clipped to 0-1), the smoothed ROI outlines painted in (flat maps
    with roiSmooth: :func:`roi_perimeter_rgb`), the base alone outside the whichROIisMask-th ROI,
    and the masked pixels set to the background colour. ``mask_nan``: the masks take NaN base
    pixels (a flat outside its patch) for black -- None: unless ``matlab``. An upsampled image
    of more than ``max_pixels`` pixels is refused (ValueError, :func:`upsample_size_error`)
    before anything is allocated."""
    from ..core.mlr import mlr
    if mask_nan is None:
        mask_nan = not matlab
    too_big = upsample_size_error(v, out, params, max_pixels)
    if too_big:
        raise ValueError(too_big)
    base_type = int(_num(_vg(v, "baseType"), 0))
    img = np.array(out.img, dtype=float)
    base_im = np.asarray(out.base.im, dtype=float)
    mask_type = _str(_get(params, "maskType"), "None") if base_type == 1 else "None"
    rois = visible_rois(out)
    res = PrintImage(maskType=mask_type, rois=rois, circd=None, xCenter=None, yCenter=None,
                     roiMask=None)
    if mask_type == "Remove black":
        mask = np.repeat(remove_black_mask(base_im, mask_nan=mask_nan)[:, :, None], 3, axis=2)
    elif mask_type == "Circular":
        m2, circd, xc, yc = circular_mask(base_im, mask_nan=mask_nan)
        mask = np.repeat(m2[:, :, None], 3, axis=2)
        res.circd, res.xCenter, res.yCenter = circd, xc, yc
    else:
        mask = np.zeros(img.shape)
    mask = mask.astype(float)
    bg, _ = _colors(params)
    white = bg[0] == 1.0
    usf = _get(params, "upSampleFactor")
    f = 1
    base_rgb = out.base.get("RGB")
    if usf is not None and not is_empty(usf):
        levels = _num(usf, 0.0)
        if not np.isfinite(levels) or levels < 0 or levels != math.trunc(levels):
            raise ValueError(f"(mrPrint) upSampleFactor is a whole number >= 0, got {usf!r}")
        levels = int(levels)
        f = 2 ** levels
        if f > 1:
            from ..io.flat import up_blur
            img = _upsample_rgb(img, levels, upsample_edges)
            umask = np.stack([up_blur(mask[:, :, k], levels) for k in range(3)], axis=2)
            top = float(np.max(umask)) if umask.size else 0.0
            if top != 0.0 or matlab:
                with np.errstate(invalid="ignore", divide="ignore"):
                    umask = umask / top           # MATLAB: 0/0 -> NaN, the image vanishes
            mask = umask
            with np.errstate(invalid="ignore"):
                mask[mask < 0] = 0
                mask[mask > 1] = 1
                img[img < 0] = 0
                img[img > 1] = 1
            if res.circd is not None:
                res.circd, res.xCenter, res.yCenter = (res.circd * f, res.xCenter * f,
                                                       res.yCenter * f)
    res.f = f
    smooth = bool(_num(_get(params, "roiSmooth"), 0))
    # whichROIisMask as given: getROIPerimeterRGB compares it with each ROI's number
    # (r == params.whichROIisMask), so 1.5 or -1 matches no ROI -- not truncated to one
    which = _num(_get(params, "whichROIisMask"), 0.0)
    which = 0.0 if which is None else which
    line_width = _num(_get(params, "roiLineWidth"), 1.0)
    filled = _num(_get(params, "filledPerimeter"), 1.0)
    roi_color = _str(_get(params, "roiColor"), "default")
    data_mask = None
    if base_type == 1 and rois and smooth:
        roi_rgb, roi_mask, data_mask = roi_perimeter_rgb(
            [r for _, r in rois], img.shape[:2], up_sample_factor=f, line_width=line_width,
            filled_perimeter=filled, which_roi_is_mask=which, roi_color=roi_color,
            blur_toolbox=blur_toolbox, matlab=matlab)
        # the outline image is transposed (rows: the image's columns): mrPrint.m:187-194
        nr, nc = img.shape[:2]
        sub = roi_mask.T[:nr, :nc]
        rgb_t = np.transpose(roi_rgb, (1, 0, 2))[:nr, :nc]
        img[:sub.shape[0], :sub.shape[1]][sub] = rgb_t[sub]
        res.roiMask = sub
    if which != 0:                       # isfield(params,'whichROIisMask') && whichROIisMask
        mask_roi = _roi_number(which, len(rois)) if base_type == 1 else None
        if f > 1 and base_rgb is not None and not matlab and mask_roi is not None:
            base_rgb = np.clip(_upsample_rgb(np.asarray(base_rgb, dtype=float),
                                             int(round(math.log2(f))), upsample_edges),
                               0.0, 1.0)                  # the base as the image (fix)
        img = _mask_by_roi(img, base_rgb, rois, which, data_mask, smooth, base_type,
                           f=f, line_width=line_width, blur_toolbox=blur_toolbox,
                           matlab=matlab, warn=mlr.warn)
    if mask_type != "None":
        img = (1 - mask) * img + mask if white else (1 - mask) * img
    with np.errstate(invalid="ignore"):
        img[img < 0] = 0
        img[img > 1] = 1
    res.img, res.mask = img, mask
    return res


def _mask_by_roi(img, base_rgb, rois, which, data_mask, smooth, base_type, *, f, line_width,
                 blur_toolbox, matlab, warn):
    """ROI-based masking (mrPrint.m:197-206): outside the whichROIisMask-th ROI (in ROI order;
    getROIPerimeterRGB's blurred voxels) only the base shows. MATLAB gets that ROI's pixels
    from getROIPerimeterRGB, run only with roiSmooth on a flat map, in its transposed and --
    with upsampling -- doubly upsampled canvas, and errors otherwise: dataMask undefined
    without roiSmooth; ``[]`` -- whose sizes do not agree with the image's -- when no ROI's
    number equals whichROIisMask (a number past the last ROI, a fraction, a negative number).
    Here the mask is made whenever it is asked for, at the image's size, and the base upsampled
    as the image; a whichROIisMask that is not the number of an ROI shown is ignored with a
    warning."""
    nr, nc = img.shape[:2]
    if data_mask is None:
        if matlab:
            if base_type == 1 and smooth and rois:        # getROIPerimeterRGB ran: dataMask []
                raise ValueError("(mrPrint) Arrays have incompatible sizes for this operation. "
                                 f"(whichROIisMask {which:g} is no ROI's number: dataMask is [])")
            raise NameError("(mrPrint) Unrecognized function or variable 'dataMask'.")
        mask_roi = _roi_number(which, len(rois))
        if base_type != 1 or mask_roi is None:
            warn(f"(mrPrint) whichROIisMask {which:g}: there is no ROI {which:g} to mask with "
                 f"({len(rois)} shown)" if base_type == 1 else
                 "(mrPrint) whichROIisMask: only flat maps have ROI masks")
            return img
        _, _, data_mask = roi_perimeter_rgb([r for _, r in rois], (nr, nc),
                                            up_sample_factor=f, line_width=line_width,
                                            which_roi_is_mask=mask_roi, outlines=False,
                                            blur_toolbox=blur_toolbox)
    dm = np.asarray(data_mask, dtype=float).T
    if matlab:
        if dm.shape != (nr, nc) or base_rgb is None or np.shape(base_rgb)[:2] != (nr, nc):
            raise ValueError("(mrPrint) Arrays have incompatible sizes for this operation. "
                             "(the ROI mask, the image and the base's RGB, mrPrint.m:199-205)")
    else:
        dm = dm[:nr, :nc]
        if dm.shape != (nr, nc):
            full = np.zeros((nr, nc))
            full[:dm.shape[0], :dm.shape[1]] = dm
            dm = full
    outside = 1 - np.repeat(dm[:, :, None], 3, axis=2)
    base = np.zeros(img.shape) if base_rgb is None else np.asarray(base_rgb, dtype=float)
    return (1 - outside) * img + outside * base


# ----------------------------------------------------------------------------------------------
# getROIPerimeterRGB: the smoothed ROI outlines
# ----------------------------------------------------------------------------------------------
def _median_with_zeros(values, extra_zeros) -> float:
    """MATLAB ``median`` of ``values`` together with ``extra_zeros`` more zeros (the part of
    getROIPerimeterRGB's canvas left out here: all zeros) -- as io/flat.py nanmedian takes
    the middle pair."""
    v = np.sort(np.ravel(np.asarray(values, dtype=float)))
    n_extra = int(extra_zeros)
    n = v.size + n_extra
    if n == 0:
        return float("nan")
    neg = int(np.searchsorted(v, 0.0, side="left"))      # values < 0 come first

    def at(i):                                            # element i of the merged sorted list
        if i < neg:
            return float(v[i])
        if i < neg + n_extra:
            return 0.0
        return float(v[i - n_extra])
    if n % 2:
        return at(n // 2)
    a, b = at(n // 2 - 1), at(n // 2)
    if np.sign(a) != np.sign(b) or math.isinf(a) or math.isinf(b):
        return (a + b) / 2
    return a + (b - a) / 2


def _square_width(line_width, matlab):
    """strel('square', roiLineWidth*2)'s W: MATLAB errors when it is not a whole number; here
    it is rounded."""
    w = 2 * float(line_width)
    if matlab:
        return w                                          # (strel_square raises as MATLAB)
    from ..mlab import mround
    return float(mround(w))


def roi_perimeter_rgb(rois, image_size, *, up_sample_factor=1, line_width=1.0,
                      filled_perimeter=1, which_roi_is_mask=0, roi_color="default",
                      blur_toolbox="matlabPyrTools", outlines=True, matlab=False, crop=True):
    """``[roiRGB, roiMask, dataMask] = getROIPerimeterRGB(v, roi, imageSize, params)``
    (mrPrint.m:458-595): the smoothed outlines of the ROIs (``rois``: refreshMLRDisplay's ROI
    structs, their pixels ``x`` (image rows) and ``y`` (columns)) on a canvas of
    ``imageSize(1:2) * upSampleFactor`` -- ``image_size`` the size of the (already upsampled)
    image, so MATLAB upsamples twice -- indexed (column, row): the canvas is the image
    transposed.

    Each ROI's pixels, scaled by the factor and spread over its f x f sub-pixels, rounded; those
    inside the canvas (``0 < x < cols`` and ``0 < y < rows`` of the canvas -- strictly) set;
    with a factor up to 2 blurred twice (blur(.,2)) and set wherever above the canvas' median
    -- a dilation by the blur's reach. The whichROIisMask-th ROI is ``dataMask``; each other
    is outlined: ``filledPerimeter`` -- closed with strel('disk', 32) (imdilate, imerode),
    holes filled, its perimeter (bwperim) dilated by strel('square', 2*roiLineWidth) -- or
    else grown by a disk of radius roiLineWidth (conv2 > 0.1) less the ROI. Colours ('default':
    each ROI's own, or color2RGB(roiColor)) add up in ``roiRGB``; ``roiMask`` is their union.

    Fixes (``matlab``: MATLAB's): the canvas is (columns, rows) * f, so that the transposed
    indexing reaches every pixel of a non-square image (MATLAB's rows * f by columns * f
    drops the image rows past its number of columns and the columns past its number of rows);
    a line width of 0 outlines nothing (MATLAB: with filledPerimeter 0 its filter
    exp(-([-0:0]./0).^2) is NaN, so nothing grows and the outline is minus the ROI -- black
    after clipping; with filledPerimeter 1 strel('square', 0)); a width whose double is not
    whole (1.25) makes round(2*width) (MATLAB: strel errors). Kept: the strict ``<`` bounds, so
    at factor 1 an ROI's pixels in the image's last row and column are left out. An upsampled
    canvas is computed only where the
    image reaches, plus a margin wider than every step's reach -- the outlines there are the
    full canvas' (the median counts the zeros left out) -- since MATLAB's twice-upsampled
    canvas holds 4 times the upsampled image's pixels at upSampleFactor 1 and 16 at 2
    (``crop=False``: the whole canvas, as MATLAB's).
    ``outlines=False``: only ``dataMask``. Returns ``(roiRGB, roiMask, dataMask)`` -- canvas x
    3 floats, canvas bools, canvas floats or None."""
    from ..core.colormaps import color2rgb, pref_color_names
    from ..mlab import mcolon, mround
    from ..render.imgproc import (bwperim, conv2_same, imdilate, imerode, imfill_holes,
                                  strel_disk_lines, strel_square)
    f = int(up_sample_factor)
    nr, nc = int(image_size[0]), int(image_size[1])
    full = (nr * f, nc * f) if matlab else (nc * f, nr * f)     # upSampImSize
    w = float(line_width)
    # what the image uses of the canvas (rows: its columns) and every ROI pixel's reach
    margin = 2 * (DISK_RADIUS + 2) + int(math.ceil(2 * abs(w))) + 32
    canvas = (min(full[0], nc + f + margin), min(full[1], nr + f + margin)) if crop else full
    roi_rgb = np.zeros(canvas + (3,)) if outlines else None
    roi_mask = np.zeros(canvas, dtype=bool) if outlines else None
    data_mask = None
    blur_fn = _blur_function(blur_toolbox)
    names = pref_color_names()
    disk = None
    for r, roi in enumerate(rois, start=1):
        if roi is None:
            continue
        if not outlines and r != which_roi_is_mask:
            continue
        x = np.asarray(roi.get("x") if roi.get("x") is not None else [], dtype=float) * f
        y = np.asarray(roi.get("y") if roi.get("y") is not None else [], dtype=float) * f
        sq = f * f
        hi_x = np.zeros(x.size * sq)
        hi_y = np.zeros(y.size * sq)
        for ii in range(1, f + 1):
            off_x = (ii - f - 0.5) + f / 2
            for jj in range(1, f + 1):
                off_y = (jj - f - 0.5) + f / 2
                hi_x[(ii - 1) * f + jj - 1::sq] = x + off_x
                hi_y[(ii - 1) * f + jj - 1::sq] = y + off_y
        hi_x = mround(hi_x)
        hi_y = mround(hi_y)
        good = (hi_x > 0) & (hi_y > 0) & (hi_x < full[1]) & (hi_y < full[0])
        bits = np.zeros(canvas)
        bits[hi_y[good].astype(np.int64) - 1, hi_x[good].astype(np.int64) - 1] = 1.0
        if f <= 2:
            bits = blur_fn(bits, 2)
            extra = full[0] * full[1] - canvas[0] * canvas[1]
            bits[bits < _median_with_zeros(bits, extra)] = 0
            bits[bits != 0] = 1
        if r == which_roi_is_mask:
            data_mask = bits
            continue
        if not outlines:
            continue
        if w == 0 and not matlab:
            continue                                  # "Set to 0 if you don't want ROIs"
        if filled_perimeter:
            if disk is None:
                disk = strel_disk_lines(DISK_RADIUS)
            t = imerode(imdilate(bits, disk), disk)
            t = imfill_holes(t)
            if t.all():                               # tmat - min(tmat(:))
                t = np.zeros_like(t)
            bits = imdilate(bwperim(t), strel_square(_square_width(w, matlab))).astype(float)
        else:
            k = np.ravel(mcolon(-w, 1.0, w))          # [-roiLineWidth:roiLineWidth]
            with np.errstate(invalid="ignore", divide="ignore"):
                e = np.exp(-(k / w) ** 2)
            filt = (np.outer(e, e) > .367).astype(float)
            bits = (conv2_same(bits, filt) > 0.1).astype(float) - bits
        if _str(roi_color, "default") == "default":
            color = np.ravel(np.asarray(roi.color, dtype=float))[:3]
        else:
            color = np.asarray(color2rgb(roi_color, names), dtype=float)
        roi_rgb += bits[:, :, None] * color
        roi_mask |= bits != 0
    return roi_rgb, roi_mask, data_mask


# ----------------------------------------------------------------------------------------------
# ROI lines and labels
# ----------------------------------------------------------------------------------------------
def _line_color(roi, params):
    from ..core.colormaps import color2rgb, pref_color_names
    name = _str(_get(params, "roiColor"), "default")
    if name == "default":
        return tuple(float(c) for c in np.ravel(np.asarray(roi.color, dtype=float))[:3])
    return tuple(float(c) for c in color2rgb(name, pref_color_names()))


def _scaled_lines(roi, f):
    lines = roi.get("lines")
    if lines is None or lines.get("x") is None or np.size(lines.x) == 0:
        return None
    return np.asarray(lines.x, dtype=float) * f, np.asarray(lines.y, dtype=float) * f


def roi_lines(pim: PrintImage, params) -> list:
    """The ROI lines (mrPrint.m:367-431): each ROI's outline segments (refreshMLRDisplay's
    ``lines``, 2 x n) scaled by the upsampling factor, in its colour ('default': the colour
    shown) and roiLineWidth, as one NaN-separated :class:`~mrpytools.plot.figure.Trace` per
    ROI. With a circular aperture the points beyond its radius are dropped (roiOutOfBoundsMethod
    'Remove': NaN) or moved onto its edge ('Max radius', along their angle about the centre,
    keeping the signs of their offsets)."""
    out = []
    f = getattr(pim, "f", 1) or 1
    width = _num(_get(params, "roiLineWidth"), 1.0)
    method = _str(_get(params, "roiOutOfBoundsMethod"), "Remove")
    for _, roi in pim.rois:
        xy = _scaled_lines(roi, f)
        if xy is None:
            continue
        lx, ly = xy
        if pim.maskType == "Circular" and pim.circd is not None:
            lx, ly = _clip_to_circle(lx, ly, pim.circd, pim.xCenter, pim.yCenter, method)
        x = np.vstack([lx, np.full((1, lx.shape[1]), np.nan)]).ravel(order="F")
        y = np.vstack([ly, np.full((1, ly.shape[1]), np.nan)]).ravel(order="F")
        out.append(Trace(x, y, "line", _line_color(roi, params), width=width))
    return out


def _clip_to_circle(lx, ly, circd, xc, yc, method):
    """mrPrint.m:394-422."""
    x = lx - xc
    y = ly - yc
    d = np.sqrt(x ** 2 + y ** 2)
    out = d > circd
    if method == "Max radius":
        with np.errstate(invalid="ignore", divide="ignore"):
            ang = np.arctan(y / x)
        ysign = (y > 0) * 2 - 1
        xsign = (x > 0) * 2 - 1
        x = x.copy()
        y = y.copy()
        x[out] = (circd * np.cos(ang))[out]
        y[out] = (circd * np.sin(ang))[out]
        return xsign * np.abs(x) + xc, ysign * np.abs(y) + yc
    x = x.copy()
    y = y.copy()
    x[out] = np.nan
    y[out] = np.nan
    return x + xc, y + yc


def roi_labels(v, pim: PrintImage, params, fg, bg, *, matlab=False) -> list:
    """The ROI labels (mrPrint.m:384-391, :433-441): each ROI's name at the median of its
    outline's points (scaled by the upsampling factor), centred, 10 points, in the
    foreground colour on the background colour, boxed in the ROI's line colour. MATLAB names
    the r-th outline (ROI order) with ``viewGet(v,'roiName',visibleROIs(r))`` -- the visible
    ROIs with the selected one last -- so with several ROIs the names can land on the wrong
    outlines; here each outline carries its own ROI's name (``matlab``: MATLAB's)."""
    out = []
    f = getattr(pim, "f", 1) or 1
    order = [int(r) for r in np.ravel(_vg(v, "visibleROIs"))] \
        if not is_empty(_vg(v, "visibleROIs")) else []
    for k, (num, roi) in enumerate(pim.rois):
        xy = _scaled_lines(roi, f)
        if xy is None:
            continue
        lx, ly = xy
        x = lx[~np.isnan(lx)]
        y = ly[~np.isnan(ly)]
        name_num = (order[k] if k < len(order) else num) if matlab else num
        out.append(Text(float(np.median(x)), float(np.median(y)),
                        _str(_vg(v, "roiName", name_num)), color=fg, halign="center",
                        valign="middle", edgecolor=_line_color(roi, params),
                        backgroundcolor=bg, fontsize=LABEL_SIZE))
    return out


# ----------------------------------------------------------------------------------------------
# surfaces
# ----------------------------------------------------------------------------------------------
def _view_angles(v):
    """setMLRViewAngle (GUI/setMLRViewAngle.m): ``view(360 - rotateSurface, -baseTilt)`` with
    the tilt nudged 0.1 off +-90 and ``camup`` [0 0 -1] when cos(tilt) < 0 -- as
    gui/multiaxis.py view_angles, kept here so that plot/ does not import gui/. Returns
    ``(azimuth, elevation, up_z)``."""
    rot = _num(_vg(v, "rotateSurface"), 0.0)
    tilt = _num(_vg(v, "baseTilt"), 0.0)
    if np.fmod(tilt, 180) in (-90.0, 90.0):
        tilt -= 0.1
    return 360.0 - rot, -tilt, (-1.0 if np.cos(tilt / 180 * np.pi) < 0 else 1.0)


def _threshold(rgb, params):
    """mrPrint.m:240-249: the grey vertices below thresholdValue become thresholdMin, the
    others thresholdMax (all three channels)."""
    rgb = np.array(rgb, dtype=float).reshape(-1, 3)
    g = _grey_points(rgb)
    t = _num(_get(params, "thresholdValue"), float("nan"))
    lo = g[rgb[g, 0] < t]
    hi = g[rgb[g, 0] >= t]
    rgb[lo, :] = _num(_get(params, "thresholdMin"), 0.2)
    rgb[hi, :] = _num(_get(params, "thresholdMax"), 0.5)
    return rgb


def surface_image(v, out, params, bgcolor, *, matlab=False, size=SURFACE_PIXELS) -> np.ndarray:
    """The surface figure's image (mrPrint.m:222-270): the current base and every surface base
    shown with it (baseMultiDisplay), each a patch of its vertex colours ('interp', no edges,
    opaque) -- thresholded to two tones with thresholdCurvature --, and each ROI a patch of its
    faces at roiAlpha, seen from setMLRViewAngle's camera with XDir reversed, drawn by
    :func:`render_surface` on the background colour. MATLAB draws the other bases at their
    own coordinates (viewGet 'baseSurface') with the current base's ROI colours; here at the
    main window's place (getBaseSurface: refresh_display's ``altBases``) with their own ROIs
    (``matlab``: MATLAB's, the ROI colours on bases with as many vertices)."""
    from ..core.view import view_get
    cur = int(_num(_vg(v, "curBase"), 1))
    img = np.array(out.img, dtype=float).reshape(-1, 3)
    with np.errstate(invalid="ignore"):
        img[img < 0] = 0
        img[img > 1] = 1
    rois = [r for _, r in visible_rois(out)]
    alpha = _num(_get(params, "roiAlpha"), 0.4)
    thresh = bool(_num(_get(params, "thresholdCurvature"), 0))
    alts = {int(a.baseNum): a for a in (out.get("altBases") or [])}
    meshes = []
    for b in range(1, int(_num(view_get(v, "numBase"), 0)) + 1):
        if int(_num(view_get(v, "baseType", b), 0)) < 2:
            continue
        if b != cur and b not in alts and not (matlab and _num(view_get(v, "baseMultiDisplay",
                                                                         b), 0)):
            continue
        if b == cur:
            colors, surf, broi = img, view_get(v, "baseSurface", b), rois
        else:
            alt = alts.get(b)
            if alt is None:
                continue
            colors = np.asarray(alt.img, dtype=float).reshape(-1, 3)
            if matlab:
                surf, broi = view_get(v, "baseSurface", b), rois
            else:
                surf = alt.surface
                broi = [r for r in (alt.get("roi") or []) if r is not None]
        if thresh:
            colors = _threshold(colors, params)
        vtcs = np.asarray(surf.vtcs, dtype=float)
        faces = np.asarray(surf.tris, dtype=np.int64).reshape(-1, 3) - 1
        patches = []
        for roi in broi:
            oi = roi.get("overlayImage")
            if oi is None:
                continue
            oi = np.asarray(oi, dtype=float)
            if oi.shape[0] != vtcs.shape[0]:
                continue                              # (MATLAB's patch refuses the size)
            patches.append((oi, alpha))
        meshes.append(dict(vertices=vtcs, faces=faces, colors=colors, patches=patches))
    az, el, up = _view_angles(v)
    return render_surface(meshes, az, el, up, size=size, bgcolor=bgcolor, xdir_reverse=True)


def render_surface(meshes, azimuth, elevation, up_z=1.0, *, size=SURFACE_PIXELS,
                   bgcolor=(1.0, 1.0, 1.0), xdir_reverse=True, margin=0.02,
                   chunk_pixels=400_000) -> np.ndarray:
    """MATLAB's unlit patches with interpolated vertex colours ('FaceColor','interp',
    'EdgeColor','none') seen with ``view(azimuth, elevation)`` and ``camup([0 0 up_z])``
    (orthographic, XDir reversed when ``xdir_reverse``), as an image: a z-buffer rasteriser.
    ``meshes``: dicts with ``vertices`` (n x 3), ``faces`` (m x 3, 0-based), ``colors`` (n x 3,
    0-1; a face with a NaN colour or vertex is not drawn) and ``patches``: [(colors, alpha)] --
    patches on the mesh's own faces (ROIs: n x 3 colours, NaN outside the patch; a face is in
    the patch when its three vertices are), blended over the surface where it is in front.
    Both sides of every face are drawn. The image fits the meshes' projection with a margin,
    ``size`` pixels on its long side; pixel centres sample the faces (top-left fill rule
    ignored: a pixel on a shared edge takes the nearer face). Returns rows x cols x 3."""
    s = np.array([-1.0 if xdir_reverse else 1.0, 1.0, 1.0])
    a, e = math.radians(float(azimuth)), math.radians(float(elevation))
    d = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
    up = np.array([0.0, 0.0, 1.0 if up_z >= 0 else -1.0])
    right = np.cross(up, d)
    nrm = np.linalg.norm(right)
    if nrm < 1e-9:      # looking along camup: viewmtx's first row, turned over with camup -z
        right = np.array([math.cos(a), math.sin(a), 0.0]) * (1.0 if up_z >= 0 else -1.0)
    else:
        right = right / nrm
    upv = np.cross(d, right)
    verts, faces, colors, owner = [], [], [], []
    offset = 0
    for k, m in enumerate(meshes):
        p = np.asarray(m["vertices"], dtype=float) * s
        verts.append(p)
        faces.append(np.asarray(m["faces"], dtype=np.int64).reshape(-1, 3) + offset)
        colors.append(np.asarray(m["colors"], dtype=float).reshape(-1, 3))
        owner.append(np.full(len(faces[-1]), k))
        offset += len(p)
    bg = np.asarray(bgcolor, dtype=float)
    if not verts or offset == 0:
        return np.tile(bg, (int(size), int(size), 1))
    P = np.vstack(verts)
    F = np.vstack(faces)
    C = np.vstack(colors)
    owner = np.concatenate(owner)
    xs, ys, zs = P @ right, P @ upv, P @ d
    ok = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(zs)
    if not ok.any():
        return np.tile(bg, (int(size), int(size), 1))
    x0, x1, y0, y1 = xs[ok].min(), xs[ok].max(), ys[ok].min(), ys[ok].max()
    span = max(x1 - x0, y1 - y0, 1e-12)
    pad = margin * size
    scale = (size - 2 * pad) / span
    W = int(math.ceil((x1 - x0) * scale + 2 * pad))
    H = int(math.ceil((y1 - y0) * scale + 2 * pad))
    W, H = max(W, 1), max(H, 1)
    col = (xs - x0) * scale + pad                     # continuous pixel coordinates
    row = (y1 - ys) * scale + pad
    good = ok[F].all(axis=1) & np.isfinite(C[F]).all(axis=(1, 2))
    F, owner = F[good], owner[good]
    zbuf = np.full(H * W, -np.inf)
    fid = np.full(H * W, -1, dtype=np.int64)
    wts = np.zeros((H * W, 2))
    c0 = np.floor(np.min(col[F], axis=1) - 0.5).astype(np.int64)
    c1 = np.ceil(np.max(col[F], axis=1) - 0.5).astype(np.int64)
    r0 = np.floor(np.min(row[F], axis=1) - 0.5).astype(np.int64)
    r1 = np.ceil(np.max(row[F], axis=1) - 0.5).astype(np.int64)
    c0, r0 = np.maximum(c0, 0), np.maximum(r0, 0)
    c1, r1 = np.minimum(c1, W - 1), np.minimum(r1, H - 1)
    nw = np.maximum(c1 - c0 + 1, 0)
    nh = np.maximum(r1 - r0 + 1, 0)
    counts = nw * nh
    starts = np.concatenate([[0], np.cumsum(counts)])
    i = 0
    nf = len(F)
    while i < nf:
        j = int(np.searchsorted(starts, starts[i] + chunk_pixels, side="right")) - 1
        j = min(max(j, i + 1), nf)
        idx = np.repeat(np.arange(i, j), counts[i:j])
        if idx.size:
            local = np.arange(idx.size) - (starts[idx] - starts[i])
            pc = c0[idx] + local % nw[idx]
            pr = r0[idx] + local // nw[idx]
            px, py = pc + 0.5, pr + 0.5
            fa, fb, fc = F[idx, 0], F[idx, 1], F[idx, 2]
            ax, ay, bx, by, cx, cy = col[fa], row[fa], col[fb], row[fb], col[fc], row[fc]
            area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            with np.errstate(invalid="ignore", divide="ignore"):
                wa = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area
                wb = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area
            wc = 1.0 - wa - wb
            tol = -1e-9
            inside = (np.abs(area) > 1e-12) & (wa >= tol) & (wb >= tol) & (wc >= tol)
            if inside.any():
                pix = (pr * W + pc)[inside]
                z = (wa * zs[fa] + wb * zs[fb] + wc * zs[fc])[inside]
                o = np.lexsort((-z, pix))
                pix, z = pix[o], z[o]
                first = np.ones(pix.size, dtype=bool)
                first[1:] = pix[1:] != pix[:-1]
                sel = o[first]
                pix, z = pix[first], z[first]
                nearer = z > zbuf[pix]
                pix, z, sel = pix[nearer], z[nearer], sel[nearer]
                zbuf[pix] = z
                fid[pix] = idx[inside][sel]
                wts[pix, 0] = wa[inside][sel]
                wts[pix, 1] = wb[inside][sel]
        i = j
    out = np.tile(bg, (H * W, 1))
    hit = np.flatnonzero(fid >= 0)
    if hit.size:
        f = fid[hit]
        w_a, w_b = wts[hit, 0:1], wts[hit, 1:2]
        w_c = 1.0 - w_a - w_b
        tri = F[f]
        rgb = w_a * C[tri[:, 0]] + w_b * C[tri[:, 1]] + w_c * C[tri[:, 2]]
        # the patches (ROIs) of each mesh, drawn over it in turn
        base_off = np.concatenate([[0], np.cumsum([len(v_) for v_ in verts])])
        for k, m in enumerate(meshes):
            mine = owner[f] == k
            for pcol, alpha in m.get("patches") or []:
                pc_all = np.full((offset, 3), np.nan)
                pc_all[base_off[k]:base_off[k + 1]] = np.asarray(pcol, dtype=float)
                in_patch = mine & np.isfinite(pc_all[tri][:, :, 0]).all(axis=1)
                if not in_patch.any():
                    continue
                t = tri[in_patch]
                pr_ = (w_a[in_patch] * pc_all[t[:, 0]] + w_b[in_patch] * pc_all[t[:, 1]]
                       + w_c[in_patch] * pc_all[t[:, 2]])
                a_ = float(alpha)
                rgb[in_patch] = a_ * pr_ + (1 - a_) * rgb[in_patch]
        out[hit] = np.clip(rgb, 0.0, 1.0)
    return out.reshape(H, W, 3)
