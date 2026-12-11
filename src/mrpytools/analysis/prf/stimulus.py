"""pRF stimulus images (pRFv2): ``helpers/pRFGetStimImageFromStimfile.m`` and pRFFit.m's
``getStim`` / ``checkStimForAverages``.

A pRF analysis needs, for every run, the stimulus as a movie of binary images in visual angle --
MATLAB's stim struct: ``x``, ``y`` (screenWidth x screenHeight degrees of every pixel, ndgrid),
``t`` (the time of every image, one per volume) and ``im`` (screenWidth x screenHeight x volumes,
1 where the stimulus was; single -- mglFrameGrab's class --, or double when the first volume is
blank or missing, as MATLAB's stim.im takes its first image's class). :func:`pRFGetStimImageFromStimfile` makes it from an mgl
stimfile written by mglRetinotopy (or one of the other retinotopy programs it accepts):

* when the stimfile holds a ``pRFStimImage`` (saved there by an earlier run with saveStimImage)
  and recomputeStimImage is off, that image is used as it is;
* otherwise the stimulus is drawn again, as MATLAB does with mgl -- here without mgl: the mask
  phase and blank traces (mgl's makeTraces, plot/editstimfile.py), the trials (getTaskParameters,
  analysis/stimvol.py) and, for every volume, mglRetinotopy's masks as the stimfile saved them
  (``stimulus.maskWedgeX/Y``, ``maskInnerX/Y``, ``maskOuterX/Y``, ``maskBarLeft/Right``,
  ``barCenter``) drawn by :class:`MglScreen`, a numpy rasteriser of the mgl calls
  createMaskImage makes (mglOpen at the stimfile's screen size / 10, mglVisualAngleCoordinates,
  mglClearScreen, mglFillOval, mglPolygon, mglQuad, mglFrameGrab), thresholded as MATLAB does
  (grey 0.5 is 0, anything else 1).

Then the transformations: xFlip (flipud of each x-by-y image: the x axis), the y flip MATLAB
makes *by default* -- fliplr of each image unless yFlip is set ("we actually flip here by default
since that seems to make everything right in the analysis") -- and timeShift (circshift along
time). saveStimImage writes the drawn image into the stimfile (:func:`saveStimImageToStimfile`).

**Coordinates** (fixed by default since 2026-12-08 -- the user's decision, "Fix by default" --;
docs/differences.md, "pRF analysis (v2)"): MATLAB's pRFGetStimImageFromStimfile.m labels the
pixels ``[stim.x stim.y] = ndgrid(-imageWidth/2:imageWidth/(screenWidth-1):imageWidth/2, ...)``:
the first and the last pixel AT the edges of the stimfile's imageWidth x imageHeight. mgl draws
the masks, in degrees, on a screen of screenWidth pixels across the device width
mglVisualAngleCoordinates gives it (pixel k covers ``[-w/2 + k*w/N, -w/2 + (k+1)*w/N]``, its
centre ``(k + 1/2 - N/2)*w/N``), so MATLAB's labels are the drawn pixels' centres stretched by
``N/(N-1) * imageWidth/w`` -- and every position and size fitted on them with them. Where the
experiment ran with mgl's default visual-angle settings (and its screen keeps its proportions
at a tenth of its pixels, the reader's screen), w is imageWidth and the stretch N/(N-1): 192/191
in x and 108/107 in y on 192 x 108 images (0.5 and 0.9 %). The user's 7T session's display had
other settings (calibration proportion 0.36, no square pixels: imageWidth x imageHeight 28.636 x
16.228 deg) while its images were drawn with mgl's defaults (28.557 x 16.063 deg, 0.148732 deg a
pixel): there MATLAB's labels are the drawn centres times 1.0080 in x and 1.0197 in y. By default
the reader returns x / y at the drawn pixels' centres (:func:`to_pixel_centres` across
:func:`device_size` -- the extent its :class:`MglScreen` draws with, from the stimfile's display,
mgl's defaults or ``visual_angle`` --; the struct marked :data:`COORDINATES_FIELD` =
:data:`PIXEL_CENTRES`), for a drawn image and for a saved one alike; ``matlab=True``,
:data:`MATLAB_STIM_COORDINATES` or ``pixel_centres=False`` give MATLAB's grid. A stimfile's
pRFStimImage holds MATLAB's grid -- MATLAB saved it so, the port before 2026-12-08 too, and the
port still saves it so (:func:`saveStimImageToStimfile` puts a struct at the centres back on
MATLAB's grid of the stimfile's imageWidth x imageHeight, :func:`to_matlab_grid`) --: loaded, it
is moved to the drawn centres by default (the 7T session's saved images were drawn with mgl's
defaults: docs/differences.md) and kept with ``matlab=True``, so that a drawn and a loaded image
give the same coordinates and MATLAB reads every stimfile as before. What depends on the grid
follows it: pRFFit's stimX / stimY, stimExtents (the outermost pixel centres), the x / y
constraints taken from them, the prefit grid (fractions of stimWidth / stimHeight),
pRF_elliptical's floor of one stimulus pixel (models.stimulus_pixel: w/N); an analysis keeps its
stimulus in d.stim (pRFPlot draws its RFs on d.stimX), a continued analysis is fitted on its own
grid (driver.py) and saveAnalysis' Merge refuses to join fits on two grids (merge.py). The flips
do not move the coordinates (the centres are symmetric about 0, as MATLAB's grid is).

:func:`get_stim` is pRFFit.m's getStim: the stimfiles of a scan (one per run of a concatenation,
the averaged scans' of an average), their stim images, :func:`check_stim_for_averages` (a
concatenation keeps one stim per run; an average keeps the first scan's after checking that the
scans' images agree, within stimImageDiffTolerance percent of the volumes, else asking), cached
for the next call as MATLAB's global ``gpRFFitStimImage``.

How the drawing matches MATLAB's images (docs/differences.md, "pRF analysis (v2)", "Stimulus images"): the
saved pRFStimImage of the 7T session's eight runs were made with mgl 2 (OpenGL): the 270-degree
wedge masks are filled as GL_POLYGON (a triangle fan from the first vertex: the stimfiles hold
the old single-polygon wedge mask), the stimulus disk is gluDisk's 60-sided polygon, pixel
centres on a mask's edge are covered, vertices land on OpenGL's 1/256-pixel grid, and the
visual-angle mapping is mglVisualAngleCoordinates with mgl's defaults (calibration proportion 0.5,
square pixels). Drawn so, 99.96 to 99.99 percent of the pixels equal the saved images; the rest
are single lines of pixels whose centres lie within a few hundredths of a pixel of an edge
(:data:`SAVED_IMAGE_AGREEMENT`). ``renderer='metal'`` draws as mgl 3 (Metal) would -- what
MATLAB's recomputeStimImage does with today's mgl, whose mglPolygon fills a polygon as a triangle
strip and so draws the old 270-degree wedge mask wrongly (validation/prf_check.m records it).

Fixed by default (``matlab=True`` reproduces MATLAB where it does not stop with an error):
the crashes -- a bar stimfile without ``stimulus.backgroundType`` / ``myscreen.backgroundColor``
(older mglRetinotopy, as the 7T session's: MATLAB's redraw stops), a stimfile with the two-
semicircle wedge mask of today's mglRetinotopy (cell + number), a missing volume's blank image
transposed into an image of another shape, checkStimfile reading task 2 of a one-task stimfile,
blank trials of wedges and rings ('Blank trials not yet coded here' and keyboard: drawn blank
from the stimfile's blank trace here), the shiftList / reverseList and concatenation-of-
concatenations stops of checkStimForAverages --, the hard-coded task 2 (taskNum as checkStimfile
found it), the disk drawn at the screen centre when the masks are offset (xOffset / yOffset),
and the stim cache that ignores which session it was made for. barsTask / barsFix frames, whose
dots MATLAB draws at random, are drawn as the bar's aperture. A concatenation whose stimfiles do
not pair with its runs as MATLAB's pRF can use them -- a run without a stimfile (MATLAB gives the
later runs later runs' stimuli and stops at the last), a run whose scan is linked to two, an
average one of whose scans is (MATLAB stops at them) -- is refused before any image is made,
naming the runs; a run that is an average of scans with one stimfile each is used as MATLAB uses
it (:func:`check_stim_for_averages`).
"""

from __future__ import annotations

import os
import tempfile
import zlib

import numpy as np

from ... import mlab
from ...core import memo
from ...core.mlr import mlr
from ...core.mlrutil import get_last_dir, setext
from ...io.matfile import MatFileError, MatStruct, is_empty, loadmat

__all__ = ["pRFGetStimImageFromStimfile", "get_stim_image_from_stimfile", "get_stim",
           "check_stim_for_averages", "getStimfile", "checkStimfile", "create_mask_image",
           "saveStimImageToStimfile", "write_stim_image", "MglScreen",
           "visual_angle_coordinates", "clear_stim_cache", "stim_cache", "PRF_TASK_NAMES",
           "SAVED_IMAGE_AGREEMENT", "StimError", "cell_array", "stim_image_bytes",
           "window_read_only", "READ_ONLY_SAVE_MESSAGE", "MATLAB_STIM_COORDINATES",
           "COORDINATES_FIELD", "PIXEL_CENTRES", "MATLAB_GRID", "centre_axis", "edge_axis",
           "device_size", "image_size", "stim_coordinates", "to_pixel_centres",
           "to_matlab_grid", "use_pixel_centres"]

#: checkStimfile's list of tasks pRFFit can analyse (pRFGetStimImageFromStimfile.m:562)
PRF_TASK_NAMES = ("mglRetinotopy.m", "gruRetinotopy.m", "offsetRetinotopy.m", "mglDoublebars.m",
                  "mglMetalRetinotopy.m")

#: How the drawn images compare with the 7T session's saved pRFStimImage (Raw scans 1-8, read
#: only; tests/test_prf_stimulus.py measures it): pixels that differ, of all pixels of the run --
#: under the part of each stimfile's name after its date (``<date>_stim04.mat``: ``'stim04'``).
SAVED_IMAGE_AGREEMENT = {
    "stim04": 252, "stim05": 252,          # wedges, 168 x 192 x 108 pixels
    "stim06": 1118, "stim07": 1066,        # rings
    "stim09": 1200, "stim10": 1200,        # bars, 143 x 192 x 108 pixels
    "stim11": 1200, "stim12": 1200,
}

#: MATLAB's global gpRFFitStimImage (pRFFit.m getStim): the last stim cell made, under its key
#: (scan, group, flips, time shift and -- not MATLAB's -- the session's folder). A registered
#: memo cache (core/memo.py): closing the session or deleting a view empties it.
stim_cache = memo.register("analysis.prf.stimulus.stim_cache", limit=1)

#: What saveStimImage says when the session is open read-only (the GUI's --read-only): said
#: before the stimulus is drawn, which then goes on without saving
READ_ONLY_SAVE_MESSAGE = ("(pRFGetStimImageFromStimfile:saveStimImageToStimfile) The session is "
                          "open read-only: saveStimImage refused, the stim image is not saved "
                          "back to the stimfile")

#: True: stim.x / stim.y as MATLAB's pRFGetStimImageFromStimfile.m makes them, ``ndgrid(
#: -imageWidth/2:imageWidth/(screenWidth-1):imageWidth/2, ...)`` -- the first and the last pixel
#: AT the edges of imageWidth x imageHeight, which stretches every position and size fitted on
#: them by N/(N-1) * imageWidth/deviceWidth against where the stimulus was drawn (N the image's
#: pixels along the axis: 192/191 = 1.0052 in x, 108/107 = 1.0093 in y on 192 x 108 images
#: where the drawing's width is imageWidth; 1.0080 and 1.0197 on the user's 7T session, whose
#: display's settings were not the drawing's: module docstring, "Coordinates"). False (default;
#: the user's decision of 2026-12-08, "Fix by default"): at the centres of the drawn pixels --
#: :func:`to_pixel_centres`. ``matlab=True`` (the reader's, get_stim's, a driver's) gives
#: MATLAB's too; a driver continuing an analysis follows the analysis' own grid (driver.py).
MATLAB_STIM_COORDINATES = False

#: The field the port's stim structs carry when their x / y are at the pixel centres
#: (:func:`to_pixel_centres`; its value :data:`PIXEL_CENTRES`). MATLAB's structs have no such field:
#: a struct without it has MATLAB's grid (:func:`stim_coordinates`). Kept in a pRF analysis' d.stim
#: (which MATLAB reads as it reads its own: it uses x, y, t, im). The port never writes it into a
#: stimfile's pRFStimImage, which it saves with MATLAB's grid (:func:`saveStimImageToStimfile`);
#: a pRFStimImage that carries it (written so by another program) is taken at its word.
COORDINATES_FIELD = "coordinates"
PIXEL_CENTRES = "pixel centres"
#: what :func:`stim_coordinates` calls MATLAB's grid
MATLAB_GRID = "matlab"


class StimError(RuntimeError):
    """A stimfile MATLAB's code stops at (an error or a keyboard): the message is MATLAB's."""


def clear_stim_cache():
    """``clear global gpRFFitStimImage``."""
    stim_cache.clear()


def window_read_only(v=None) -> bool:
    """Whether the session is open read-only -- core/mlr.py ``mlr.read_only``, which the GUI's
    ``--read-only`` sets for the whole process -- or the window showing view ``v`` (else the
    asking window) was opened so (gui/mainwindow.py MainWindow.read_only, which agrees with it).
    False for a writable session without such a window (scripts, tests)."""
    if mlr.read_only:
        return True
    ui = mlr.ui
    win = None
    if v is not None:
        window_of = getattr(ui, "window_of", None)
        if window_of is not None:
            try:
                win = window_of(v)
            except Exception:  # noqa: BLE001  (a view number that is no window's)
                win = None
    if win is None:
        win = getattr(ui, "window", None)
    return bool(getattr(win, "read_only", False))


def cell_array(x) -> list:
    """mrUtilities' cellArray(var): a list (a lone value becomes a one-element list)."""
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    return [x]


def _num(x, default=None):
    if x is None or is_empty(x):
        return default
    a = np.ravel(np.asarray(x, dtype=float))
    return float(a[0]) if a.size else default


def _vec(x) -> np.ndarray:
    if x is None or is_empty(x):
        return np.zeros(0)
    return np.ravel(np.asarray(x, dtype=float), order="F")


def _field(s, name, default=None):
    if s is None:
        return default
    if isinstance(s, dict):
        return s.get(name, default)
    try:
        return s[name] if name in s else default
    except TypeError:
        return getattr(s, name, default)


def _cell(x) -> list:
    """A MATLAB cell's elements in linear order (a non-cell as a one-element list)."""
    return mlab.as_cell_items(x)


def stim_image_bytes(stim) -> int:
    """Bytes the images of a stim struct (or a list of them) hold."""
    return int(sum(np.asarray(_field(s, "im")).nbytes for s in cell_array(stim)
                   if _field(s, "im") is not None))


# ==============================================================================================
# the coordinates of the pixels: MATLAB's grid, or the centres of the drawn pixels
# ==============================================================================================
def _ndgrid_axes(x, y):
    """``(xa, ya)``, the axes of the ndgrid ``x``, ``y`` (x varying along axis 0 and constant
    along axis 1, y the other way round: pRFGetStimImageFromStimfile's), or None."""
    X = np.asarray(x, dtype=float)
    Y = np.asarray(y, dtype=float)
    if X.ndim != 2 or X.shape != Y.shape or X.size == 0:
        return None
    if not (np.array_equal(X, np.broadcast_to(X[:, :1], X.shape))
            and np.array_equal(Y, np.broadcast_to(Y[:1, :], Y.shape))):
        return None
    return X[:, 0].copy(), Y[0, :].copy()


def _uniform(a) -> bool:
    """Whether the axis ``a`` is finite, increasing and uniform to rounding (MATLAB's colon)."""
    a = np.asarray(a, dtype=float)
    if a.size < 2 or not np.all(np.isfinite(a)):
        return False
    step = (a[-1] - a[0]) / (a.size - 1)
    if not step > 0:
        return False
    return bool(np.all(np.abs(np.diff(a) - step) <= 1e-9 * step))


def centre_axis(n, width) -> np.ndarray:
    """The centres of ``n`` pixels across ``width`` degrees centred at 0 -- pixel k (0-based)
    covers ``[-w/2 + k*w/n, -w/2 + (k+1)*w/n]`` --: ``(k + 1/2 - n/2) * (w/n)``, MglScreen's own
    pixel centres (mglVisualAngleCoordinates: the device's width w across the screen's n pixels,
    0 at its centre). The steps ``k + 1/2 - n/2`` are exact: symmetric about 0 bit for bit."""
    n = int(n)
    return (np.arange(n) + 0.5 - n / 2) * (float(width) / n)


def edge_axis(n, width) -> np.ndarray:
    """MATLAB's grid along one axis of an image of ``n`` pixels and width ``width``:
    ``-w/2:w/(n-1):w/2`` (MATLAB's colon, mlab.mcolon -- pRFGetStimImageFromStimfile.m's ndgrid,
    the first and the last pixel AT the image's edges)."""
    n = int(n)
    w = float(width)
    if n < 2:
        return np.full(n, -w / 2)
    out = mlab.mcolon(-w / 2, w / (n - 1), w / 2).ravel()
    return out if out.size == n else -w / 2 + np.arange(n) * (w / (n - 1))


def device_size(myscreen, n_x, n_y, visual_angle=None):
    """``(deviceWidth, deviceHeight)``, degrees: the drawing screen's extent -- what
    mglVisualAngleCoordinates(myscreen.displayDistance, myscreen.displaySize) gives for a screen
    of ``n_x`` x ``n_y`` pixels (the reader's: the stimfile's screen / 10), with mgl's defaults
    or ``visual_angle`` (:func:`visual_angle_coordinates`' keywords) --, the same numbers the
    reader's :class:`MglScreen` draws with; None when ``myscreen`` lacks the display's distance
    or size."""
    if myscreen is None:
        return None
    dist = _num(_field(myscreen, "displayDistance"))
    size = _vec(_field(myscreen, "displaySize"))
    if dist is None or size.size < 2:
        return None
    return visual_angle_coordinates(dist, size, int(n_x), int(n_y), **(visual_angle or {}))


def image_size(myscreen):
    """``(imageWidth, imageHeight)`` of a stimfile's myscreen -- what MATLAB's grid spans --, or
    None."""
    if myscreen is None:
        return None
    w, h = _num(_field(myscreen, "imageWidth")), _num(_field(myscreen, "imageHeight"))
    return None if w is None or h is None else (w, h)


def stim_coordinates(stim) -> str:
    """Which coordinates a stim struct's x / y hold: :data:`PIXEL_CENTRES` when its
    :data:`COORDINATES_FIELD` says so (the port's default since 2026-12-08), else
    :data:`MATLAB_GRID` -- MATLAB's (every struct MATLAB makes, every stimfile's pRFStimImage the
    port saves, the port's before 2026-12-08 and with ``matlab=True``)."""
    value = _field(stim, COORDINATES_FIELD)
    return PIXEL_CENTRES if isinstance(value, str) and value == PIXEL_CENTRES else MATLAB_GRID


def _with_axes(stim, xa, ya, field):
    """A shallow copy of ``stim`` with x, y the ndgrid of ``xa``, ``ya`` (None: x, y kept) and
    :data:`COORDINATES_FIELD` ``field`` (None: removed)."""
    out = stim.copy(deep=False) if isinstance(stim, MatStruct) else MatStruct(dict(stim))
    if xa is not None:
        out.x, out.y = np.meshgrid(xa, ya, indexing="ij")
    if field is None:
        if COORDINATES_FIELD in out:
            out.rmfield(COORDINATES_FIELD)
    else:
        out[COORDINATES_FIELD] = field
    return out


def to_pixel_centres(stim, device=None, *, disp=None):
    """The stim struct ``stim`` with its x and y at the centres of the drawn pixels (a shallow
    copy, :data:`COORDINATES_FIELD` = :data:`PIXEL_CENTRES`): along each axis :func:`centre_axis`
    of the image's pixels across the drawing screen's extent ``device`` = (deviceWidth,
    deviceHeight) -- :func:`device_size`, the degrees mgl drew the masks in: pixel k covers
    ``[-w/2 + k*w/N, -w/2 + (k+1)*w/N]`` --, where MATLAB's ndgrid labels the same pixels
    ``-imageWidth/2:imageWidth/(N-1):imageWidth/2``: MATLAB's values are the centres times
    ``N/(N-1) * imageWidth/deviceWidth`` -- N/(N-1) where the stimfile's imageWidth is the drawing's
    width (the experiment ran with mgl's default visual-angle settings and the screen keeps its
    proportions at a tenth of its pixels), more where it is not (the user's 7T session: the
    display's calibration proportion 0.36 without square pixels gave imageWidth 28.636 x 16.228
    deg, mgl's defaults draw 28.557 x 16.063). ``device`` None (a stimulus without a stimfile's
    display): the grid's own extent, MATLAB's ``x(end) - x(1)``, taken as the width (the N/(N-1)
    alone). A struct that holds pixel centres already comes back as it is; a grid that is not an
    ndgrid of increasing, uniform axes (no image pRFGetStimImageFromStimfile made) as it is too,
    with a message."""
    if stim_coordinates(stim) == PIXEL_CENTRES:
        return stim
    axes = _ndgrid_axes(_field(stim, "x"), _field(stim, "y"))
    if axes is None or not (_uniform(axes[0]) and _uniform(axes[1])):
        (disp or mlr.disp)("(pRFGetStimImageFromStimfile) The stimulus' x / y are not the grid "
                           "pRFGetStimImageFromStimfile makes: kept as they are (not moved to "
                           "the pixels' centres)")
        return stim
    xa, ya = axes
    if device is None:
        device = (xa[-1] - xa[0], ya[-1] - ya[0])
    return _with_axes(stim, centre_axis(xa.size, device[0]), centre_axis(ya.size, device[1]),
                      PIXEL_CENTRES)


def to_matlab_grid(stim, image=None):
    """The stim struct ``stim`` with MATLAB's grid (a shallow copy without
    :data:`COORDINATES_FIELD`): :func:`edge_axis` of its pixels across ``image`` =
    (imageWidth, imageHeight) (:func:`image_size` of the stimfile's myscreen) -- bit for bit what
    MATLAB makes there; ``image`` None: the width taken as N times the centres' spacing (what
    :func:`to_pixel_centres` without a device undoes, to rounding). A struct with MATLAB's grid
    already comes back as it is."""
    if stim_coordinates(stim) != PIXEL_CENTRES:
        return stim
    axes = _ndgrid_axes(_field(stim, "x"), _field(stim, "y"))
    if axes is None or axes[0].size < 2 or axes[1].size < 2:
        return _with_axes(stim, None, None, None)
    xa, ya = axes
    if image is None:
        image = (xa.size * (xa[-1] - xa[0]) / (xa.size - 1),
                 ya.size * (ya[-1] - ya[0]) / (ya.size - 1))
    return _with_axes(stim, edge_axis(xa.size, image[0]), edge_axis(ya.size, image[1]), None)


def use_pixel_centres(matlab=False, pixel_centres=None) -> bool:
    """Whether the reader puts stim.x / stim.y at the pixel centres: ``pixel_centres`` when
    given (a driver continuing an analysis: its grid), else not with ``matlab`` or
    :data:`MATLAB_STIM_COORDINATES`, else yes (the default)."""
    if pixel_centres is not None:
        return bool(pixel_centres)
    return not (bool(matlab) or bool(MATLAB_STIM_COORDINATES))


# ==============================================================================================
# the mgl screen
# ==============================================================================================
def visual_angle_coordinates(physical_distance, physical_size, screen_width, screen_height, *,
                             calib_proportion=None, square_pixels=None, scale=None):
    """mgl's mglVisualAngleCoordinates(physicalDistance, physicalSize) for a screen of
    ``screen_width`` x ``screen_height`` pixels: ``(deviceWidth, deviceHeight)`` in degrees.

    MATLAB reads three mgl parameters that the session may have set (initScreen sets them from
    the display's screen parameters while an experiment runs): visualAngleCalibProportion
    (``calib_proportion``, 0.5 when unset), visualAngleSquarePixels (``square_pixels``, true when
    unset: x and y get the mean of their degrees per pixel) and visualAngleScale (``scale``,
    [1 1])."""
    p = 0.5 if calib_proportion is None else float(calib_proportion)
    sc = (1.0, 1.0) if scale is None or len(scale) != 2 else (float(scale[0]), float(scale[1]))
    size = np.ravel(np.asarray(physical_size, dtype=float))
    dist = float(physical_distance)
    height = sc[1] * (1 / p) * np.arctan(p * size[1] / dist) / np.pi * 180
    width = sc[0] * (1 / p) * np.arctan(p * size[0] / dist) / np.pi * 180
    if square_pixels is None or square_pixels:
        xpix2deg = width / screen_width
        ypix2deg = height / screen_height
        if xpix2deg != ypix2deg:
            pix2deg = (xpix2deg + ypix2deg) / 2
            height = pix2deg * screen_height
            width = pix2deg * screen_width
    return float(width), float(height)


class MglScreen:
    """mglOpen(0, width, height) and the mgl drawing calls pRFGetStimImageFromStimfile makes, as
    a rasteriser of pixel centres (no OpenGL, no window).

    A pixel is row ``j`` (from the top) and column ``i``; its centre in the device's coordinates
    (degrees, origin at the screen's centre, y up) is ``((i + 0.5 - W/2) * deviceWidth / W,
    (H/2 - j - 0.5) * deviceHeight / H)``. :meth:`frame_grab` returns the H x W image of the
    first colour channel, rows from the top, as mglFrameGrab gives it (MATLAB transposes it into
    the x-by-y stim image).

    ``renderer``: 'opengl' (mgl 2, which made the 7T session's saved images): a polygon is
    GL_POLYGON -- a fan of triangles from its first vertex --, a quad two triangles, mglFillOval
    gluDisk's 60-sided polygon; vertices on a 1/256-pixel grid, pixel centres on an edge covered.
    'metal' (mgl 3): mglPolygon's triangle strip (its vertices zipped from the front and the back,
    which is right for a convex polygon only), mglFillOval an exact ellipse (mglMetalArcs),
    D3D's top-left rule for centres on an edge."""

    #: gluDisk's slices in mgl 2's mglFillOval.c
    DISK_SLICES = 60

    def __init__(self, width, height, renderer="opengl"):
        if renderer not in ("opengl", "metal"):
            raise ValueError(f"(MglScreen) renderer must be 'opengl' or 'metal', not {renderer!r}")
        self.width, self.height = int(width), int(height)
        self.renderer = renderer
        self.device_width, self.device_height = float(self.width), float(self.height)
        self.image = np.zeros((self.height, self.width), dtype=np.float64)
        self._snap = 256.0 if renderer == "opengl" else None

    # -- coordinates --------------------------------------------------------------------------
    def visual_angle_coordinates(self, physical_distance, physical_size, **kw):
        """mglVisualAngleCoordinates (see :func:`visual_angle_coordinates` for ``kw``)."""
        self.device_width, self.device_height = visual_angle_coordinates(
            physical_distance, physical_size, self.width, self.height, **kw)

    @property
    def xpix2deg(self) -> float:
        return self.device_width / self.width

    @property
    def ypix2deg(self) -> float:
        return self.device_height / self.height

    def _window(self, x, y):
        u = self.width / 2 + np.asarray(x, dtype=float) / self.xpix2deg
        v = self.height / 2 - np.asarray(y, dtype=float) / self.ypix2deg
        if self._snap is not None:
            u = np.round(u * self._snap) / self._snap
            v = np.round(v * self._snap) / self._snap
        return np.atleast_1d(u), np.atleast_1d(v)

    # -- drawing ------------------------------------------------------------------------------
    @staticmethod
    def _gray(color) -> float:
        c = np.ravel(np.asarray(color, dtype=float))
        return float(c[0]) if c.size else 1.0

    def clear(self, color=0.0):
        """mglClearScreen(color)."""
        self.image[:] = self._gray(color)

    def _triangle(self, u, v, value):
        area = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0])
        if area == 0 or not np.all(np.isfinite(u)) or not np.all(np.isfinite(v)):
            return
        if area < 0:
            u, v = u[[0, 2, 1]], v[[0, 2, 1]]
        i0 = max(int(np.floor(u.min() - 0.5)), 0)
        i1 = min(int(np.ceil(u.max() - 0.5)), self.width - 1)
        j0 = max(int(np.floor(v.min() - 0.5)), 0)
        j1 = min(int(np.ceil(v.max() - 0.5)), self.height - 1)
        if i1 < i0 or j1 < j0:
            return
        cu, cv = np.meshgrid(np.arange(i0, i1 + 1) + 0.5, np.arange(j0, j1 + 1) + 0.5)
        inside = np.ones(cu.shape, dtype=bool)
        for k in range(3):
            ua, va, ub, vb = u[k], v[k], u[(k + 1) % 3], v[(k + 1) % 3]
            e = (ub - ua) * (cv - va) - (vb - va) * (cu - ua)
            if self.renderer == "opengl":
                inside &= e >= 0
            else:                       # D3D/Metal top-left rule (y down, clockwise on screen)
                top_left = (vb - va) < 0 or ((vb - va) == 0 and (ub - ua) > 0)
                inside &= (e > 0) | ((e == 0) & top_left)
        block = self.image[j0:j1 + 1, i0:i1 + 1]
        block[inside] = value

    def polygon(self, x, y, color=1.0):
        """mglPolygon(x, y, color)."""
        x = np.ravel(np.asarray(x, dtype=float))
        y = np.ravel(np.asarray(y, dtype=float))
        if x.size != y.size or x.size < 3:
            return
        value = self._gray(color)
        u, v = self._window(x, y)
        if self.renderer == "opengl":
            for k in range(1, x.size - 1):
                self._triangle(u[[0, k, k + 1]], v[[0, k, k + 1]], value)
            return
        n = x.size
        n_half = (n + 1) // 2
        front = list(range(n_half))
        back = list(range(n - 1, n_half - 1, -1))
        order = []
        for k in range(n_half):
            order.append(front[k])
            if k < len(back):
                order.append(back[k])
        order = order[:n]
        for k in range(n - 2):
            idx = [order[k], order[k + 1], order[k + 2]]
            self._triangle(u[idx], v[idx], value)

    def quad(self, x, y, colors):
        """mglQuad(x, y, colors): 4 x N corner coordinates, a colour per quad (3 x N or N)."""
        x = np.asarray(x, dtype=float).reshape(4, -1, order="F") if np.size(x) % 4 == 0 \
            else np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).reshape(4, -1, order="F") if np.size(y) % 4 == 0 \
            else np.asarray(y, dtype=float)
        c = np.asarray(colors, dtype=float)
        for q in range(x.shape[1]):
            if c.ndim == 2 and c.shape[1] == x.shape[1]:
                value = float(c[0, q])
            else:
                value = float(np.ravel(c)[min(q, c.size - 1)])
            u, v = self._window(x[:, q], y[:, q])
            self._triangle(u[[0, 1, 2]], v[[0, 1, 2]], value)
            self._triangle(u[[0, 2, 3]], v[[0, 2, 3]], value)

    def fill_oval(self, x, y, size, color=1.0):
        """mglFillOval(x, y, [width height], color)."""
        value = self._gray(color)
        size = np.ravel(np.asarray(size, dtype=float))
        for cx, cy in zip(np.ravel(np.asarray(x, dtype=float)),
                          np.ravel(np.asarray(y, dtype=float))):
            if self.renderer == "metal":
                xc = (np.arange(self.width) + 0.5 - self.width / 2) * self.xpix2deg
                yc = (self.height / 2 - np.arange(self.height) - 0.5) * self.ypix2deg
                inside = (((xc[None, :] - cx) / (size[0] / 2)) ** 2
                          + ((yc[:, None] - cy) / (size[1] / 2)) ** 2) <= 1
                self.image[inside] = value
                continue
            a = 2 * np.pi * np.arange(self.DISK_SLICES) / self.DISK_SLICES
            xs = np.r_[cx, cx + size[0] / 2 * np.sin(a), cx + size[0] / 2 * np.sin(a[0])]
            ys = np.r_[cy, cy + size[1] / 2 * np.cos(a), cy + size[1] / 2 * np.cos(a[0])]
            u, v = self._window(xs, ys)
            for k in range(1, xs.size - 1):
                self._triangle(u[[0, k, k + 1]], v[[0, k, k + 1]], value)

    def frame_grab(self) -> np.ndarray:
        """mglFrameGrab's first channel: H x W, rows from the top (single)."""
        return self.image.astype(np.float32)


# ==============================================================================================
# getStimfile / checkStimfile
# ==============================================================================================
def _loaded(path) -> MatStruct:
    d = loadmat(path)
    s = MatStruct()
    for k, val in d.items():
        s[k] = val
    return s


def getStimfile(stimfile, *, disp=None):
    """getStimfile: the stimfile as a struct with ``myscreen``, ``task``, ``stimulus`` (or a
    ``pRFStimImage``), or None after MATLAB's message. ``stimfile`` is a file name, a loaded
    stimfile (viewGet 'stimfile''s structs, which carry ``filename``), a myscreen with ``task``
    and ``stimulus`` fields, or a list of these (an average's): a list back, None in the place
    of one that could not be read (MATLAB stops at the first)."""
    disp = disp or mlr.disp
    if isinstance(stimfile, (list, tuple)):
        out = []
        for one in stimfile:
            s = getStimfile(one, disp=disp)
            out.append(s)
            if s is None:
                return out
        return out
    s = MatStruct()
    if isinstance(stimfile, (str, os.PathLike)):
        path = setext(os.fspath(stimfile), "mat")
        if not os.path.isfile(path):
            disp(f"(pRFGetStimImageFromStimfile) Could not open stimfile: {path}")
            return None
        s = _loaded(path)
    elif isinstance(stimfile, (MatStruct, dict)):
        if "imageWidth" in stimfile:
            ms = MatStruct()
            for k in (list(stimfile.keys())):
                if k not in ("task", "stimulus"):
                    ms[k] = stimfile[k]
            if "task" in stimfile:
                s.task = stimfile["task"]
            if "stimulus" in stimfile:
                s.stimulus = stimfile["stimulus"]
            s.myscreen = ms
        elif "myscreen" in stimfile or "pRFStimImage" in stimfile:
            for k in ("myscreen", "task", "stimulus", "pRFStimImage"):
                if k in stimfile:
                    s[k] = stimfile[k]
    if "pRFStimImage" not in s:
        for name in ("myscreen", "task", "stimulus"):
            if name not in s:
                stimfile_name = ""
                if "myscreen" in s and "stimfile" in s.myscreen:
                    stimfile_name = get_last_dir(str(s.myscreen.stimfile))
                disp(f"(pRFGetStimImageFromStimfile) !!! Missing variable: {name} in stimfile "
                     f"{stimfile_name} !!!")
                return None
    return s


def _task_phase(task, i):
    """``task{i}{1}`` of a stimfile's task cell (None when there is no task i)."""
    tasks = _cell(task)
    if i > len(tasks) or tasks[i - 1] is None:
        return None
    phases = _cell(tasks[i - 1])
    return phases[0] if phases else None


def _find_task(s):
    """The number of the stimfile's task made by one of :data:`PRF_TASK_NAMES` (the last of
    tasks 1 and 2 that is), or None."""
    found = None
    for i_task in (1, 2):
        phase = _task_phase(s.task, i_task) if "task" in s else None
        fname = phase.get("taskFilename") if phase is not None else None
        if isinstance(fname, str) and fname in PRF_TASK_NAMES:
            found = i_task
    return found


def _trace_names(myscreen) -> list:
    return [("" if n is None else str(n)) for n in _cell(myscreen.get("traceNames"))]


def checkStimfile(s, *, disp=None, matlab=False):
    """checkStimfile: ``(tf, s, taskNum)`` -- whether the stimfile (or each stimfile of an
    average) can be redrawn: made by one of :data:`PRF_TASK_NAMES`, with the randVars, parameter,
    maskPhase and blank traces and the 'blank' variable of a recent mglRetinotopy; a stimfile
    with a pRFStimImage passes as it is. ``s`` is the last stimfile. (MATLAB reads task 2's name
    before it checks that there is a task 2, and errors for a one-task stimfile -- a barsTask
    run's: ``matlab=True``.)"""
    from ...analysis.stimvol import get_task_parameters, get_var_from_parameters
    disp = disp or mlr.disp
    items = s if isinstance(s, list) else [s]
    task_num = None
    bar_angle = None
    direction = None
    for thiss in items:
        if thiss is None or is_empty(thiss):
            disp("(pRFGetStimImageFromStimfile) Missing stimfile")
            return False, s, task_num
        if "pRFStimImage" in thiss:
            continue
        ms = thiss.myscreen
        dispstr = "%s: vols=%s" % (ms.get("stimfile", ""), mlab.sprintf_i(_num(ms.get("volnum"), 0)))
        task_num = None
        n_tasks = len(_cell(thiss.task))
        for i_task in (1, 2):
            if i_task > n_tasks:
                if matlab:
                    raise StimError("Index exceeds the number of array elements. Index must "
                                    f"not exceed {n_tasks}.")
                continue
            phase = _task_phase(thiss.task, i_task)
            fname = phase.get("taskFilename") if phase is not None else None
            if isinstance(fname, str) and fname in PRF_TASK_NAMES:
                task_num = i_task
        if task_num is None:
            disp(f"(pRFGetStimImageFromStimfile:checkStimfile) Stimfile: {dispstr}")
            disp("(pRFGetStimImageFromStimfile:checkStimfile) The stimfile does not appear to "
                 "have been created by mglRetinotopy")
            return False, s, task_num
        phase = _task_phase(thiss.task, task_num)
        missing = ""
        names = _trace_names(ms)
        if "randVars" not in phase:
            missing = "randVars"
        if "parameter" not in phase:
            missing = "parameter"
        if "maskPhase" not in names:
            missing = "maskPhase"
        # (MATLAB tests task{iTask} -- the loop's last value, 2 -- here, not task{taskNum})
        last = _task_phase(thiss.task, min(2, n_tasks))
        if "blank" not in names and last is not None \
                and last.get("taskFilename") == "mglRetinotopy.m":
            missing = "blank"
        if missing:
            disp(f"(pRFGetStimImageFromStimfile:checkStimfile) Stimfile: {dispstr}")
            disp("(pRFGetStimImageFromStimfile:checkStimfile) The stimfile does not appear to "
                 "have been created by the latest version of mglRetinotopy which contains the "
                 f"field {missing} necessary for reconstructing the stimulus. Consider running a "
                 "dummy run with a newer version of mglRetinotpy with the same parameters (see "
                 "mglSimulateRun to simulate backticks) and then use that stimfile instead of "
                 "this one.")
            return False, s, task_num
        e = get_task_parameters(ms, phase)
        varnames = ["blank"]
        if phase.get("taskFilename") == "mglDoubleBars.m":
            varnames = []
        for name in varnames:
            varval = get_var_from_parameters(name, e)[0]
            if varval is None or is_empty(varval):
                disp(f"(pRFGetStimImageFromStimfile:checkStimfile) Stimfile: {dispstr}")
                disp("(pRFGetStimImageFromStimfile:checkStimfile) The stimfile does not appear "
                     "to have been created by the latest version of mglRetinotopy which contains "
                     f"the variable {name} necessary for reconstructing the stimulus. Consider "
                     "running a dummy run with a newer version of mglRetinotpy with the same "
                     "parameters (see mglSimulateRun to simulate backticks) and then use that "
                     "stimfile instead of this one")
                return False, s, task_num
        stype = _num(thiss.stimulus.get("stimulusType"), 1)
        if phase.get("taskFilename") != "mglDoubleBars.m" and stype in (3, 4):
            varval = get_var_from_parameters("barAngle", e)[0]
            if bar_angle is not None and not np.array_equal(_vec(varval), _vec(bar_angle)):
                disp("(pRFGetStimImageFromStimfile:checkStimfile) !!! Stimfile  does not match "
                     "previous one !!! The barAngles are different! Have you averaged together "
                     "scans with different stimulus conditions?")
            bar_angle = varval
        elif phase.get("taskFilename") == "mglDoubleBars.m":
            varval = get_var_from_parameters("conditionNum", e)[0]
            cond = np.asarray(thiss.stimulus.conditions, dtype=float)
            bar_angle = cond[np.asarray(_vec(varval), dtype=int) - 1, 2:4]
        else:
            this_dir = _num(thiss.stimulus.get("direction"))
            if direction is not None and this_dir != direction:
                disp("(pRFGetStimImageFromStimfile:checkStimfile) !!! Stimfile  does not match "
                     "previous one !!! The directions are different! Have you averaged together "
                     "scans with different stimulus conditions?")
            direction = this_dir
    return True, items[-1], task_num


# ==============================================================================================
# createMaskImage
# ==============================================================================================
class _Replay:
    """What pRFGetStimImageFromStimfile.m:76-92 pulls out of the stimfile to redraw it: the time
    of every screen refresh, the volume, mask-phase and blank traces, and per trial its first
    volume and tick, blank, bar angle and element angle."""

    def __init__(self, s, task_num, *, verbose=True, disp=None, matlab=False):
        from ...analysis.stimvol import get_task_parameters
        from ...plot.editstimfile import file_tick_times, make_traces
        disp = disp or mlr.disp
        ms0 = s.myscreen
        ticks = None if matlab else file_tick_times(ms0)
        ms = make_traces(ms0, verbose=verbose, disp=disp, tick_times=ticks)
        phase = _task_phase(s.task, task_num)
        e = get_task_parameters(ms, _cell(s.task)[task_num - 1])
        e = e[0] if isinstance(e, list) else e
        traces = np.asarray(ms.traces, dtype=float)
        self.myscreen = ms
        self.stimulus = s.stimulus
        self.time = _vec(ms.time)
        self.vol = traces[0]
        self.mask_phase = traces[int(_num(phase.maskPhaseTrace)) - 1]
        self.blank_trace = traces[int(_num(phase.blankTrace)) - 1] \
            if "blankTrace" in phase and _num(phase.blankTrace, 0) >= 1 \
            and int(_num(phase.blankTrace)) <= traces.shape[0] else None
        self.trial_vol = _vec(e.trialVolume)
        self.trial_ticknum = _vec(e.trialTicknum)
        self.blank = _vec(e.randVars.get("blank")) if "randVars" in e else np.zeros(0)
        stype = _num(s.stimulus.get("stimulusType"), 1)
        bars = (3, 4) if matlab else (3, 4, 5)
        self.bar_angle = self.element_angle = None
        if stype in bars:
            self.bar_angle = _vec(e.parameter.get("barAngle"))
            self.element_angle = _vec(e.randVars.get("elementAngle"))
        first = np.flatnonzero(self.vol)
        self.first = int(first[0]) if first.size else None
        self.cumvol = np.cumsum(self.vol)


def create_mask_image(rep, t, screen, *, disp=None, matlab=False):
    """createMaskImage(s, t): the H x W image (rows from the top) of the stimulus at ``t``
    seconds after the first volume, or None when the stimfile has no information for that time
    (after MATLAB's message). ``rep`` is a :class:`_Replay`, ``screen`` an :class:`MglScreen`."""
    disp = disp or mlr.disp
    if rep.first is None:
        disp("(pRFGetStimImageFromStimfile) Timepoint %0.1fs does not exist in stimfile. This "
             "might have happened if you have linked the wrong stimfile with the scan - in which "
             "case, setStimfile to change stimfile linking" % t)
        return None
    this_time = rep.time[rep.first] + t
    hits = np.flatnonzero(this_time <= rep.time)
    if hits.size == 0:
        disp("(pRFGetStimImageFromStimfile) Timepoint %0.1fs does not exist in stimfile. This "
             "might have happened if you have linked the wrong stimfile with the scan - in which "
             "case, setStimfile to change stimfile linking" % t)
        return None
    tp = int(hits[0])                                   # 0-based tick index
    this_vol = rep.cumvol[tp]
    trials = np.flatnonzero(rep.trial_vol <= this_vol)
    if trials.size == 0:
        first_trial = rep.trial_vol[0] if rep.trial_vol.size else float("nan")
        disp("(pRFGetStimImageFromStimfile) Trial for volume %s not found. The first trial "
             "starts at volume %s. Consider discarding the scan associated with stimfile %s"
             % (mlab.sprintf_i(this_vol), mlab.sprintf_i(first_trial),
                get_last_dir(str(rep.myscreen.get("stimfile", "")))))
        return None
    trial = int(trials[-1])                             # 0-based
    tp = max(tp, int(rep.trial_ticknum[trial]) - 1)
    if rep.trial_ticknum.size > trial + 1:
        tp = min(tp, int(rep.trial_ticknum[trial + 1]) - 1)
    stimulus = rep.stimulus
    stype = _num(stimulus.get("stimulusType"), 1)
    x_off = _num(stimulus.get("xOffset"), 0.0)
    y_off = _num(stimulus.get("yOffset"), 0.0)
    rot = None
    if rep.bar_angle is not None:
        bar_angle = float(rep.bar_angle[trial])
        co, si = np.cos(np.pi * bar_angle / 180), np.sin(np.pi * bar_angle / 180)
        rot = np.array([[co, si], [-si, co]])
        blank = bar_angle == -1
        screen.clear(1)
    else:
        blank = bool(rep.blank[trial]) if rep.blank.size > trial else False
        if blank:
            disp("(pRFGetStimImageFromStimfile) Blank trials not yet coded here")
            if matlab:
                raise StimError("(pRFGetStimImageFromStimfile) Blank trials not yet coded here "
                                "(MATLAB stops in the debugger: keyboard)")
            # the blank trace says which half of the trial was blank (mglRetinotopy writes
            # stimulus.blank there at every segment)
            blank = rep.blank_trace is not None and bool(rep.blank_trace[tp])
        screen.clear(0.5)
        max_r = _num(stimulus.maxRadius)
        cx, cy = (0.0, 0.0) if matlab else (x_off, y_off)
        screen.fill_oval(cx, cy, [max_r * 2, max_r * 2], [1, 1, 1])
    current_mask = int(rep.mask_phase[tp])
    if current_mask == 0:
        blank = True
    if not blank:
        _update_retinotopy_stimulus2(stimulus, rep.myscreen, screen, current_mask, rot,
                                     matlab=matlab)
    else:
        screen.clear(0.5)
    g = screen.frame_grab()
    mask = np.where((g > 0.51) | (g < 0.49), np.float32(1), np.float32(0))
    if blank:
        # (maskImage = zeros(size(maskImage)): a double image, where mglFrameGrab's is single)
        mask = np.zeros(mask.shape, dtype=np.float64)
    return mask


def _bar_masks(stimulus, current_mask, rot, x_off, y_off):
    bc = np.asarray(stimulus.barCenter, dtype=float)
    left = np.asarray(stimulus.maskBarLeft, dtype=float)
    right = np.asarray(stimulus.maskBarRight, dtype=float)
    center = np.tile(bc[current_mask - 1, :], (left.shape[0], 1))
    ml = rot @ (center + left).T
    mr = rot @ (center + right).T
    return (ml[0] + x_off, ml[1] + y_off), (mr[0] + x_off, mr[1] + y_off)


def _update_retinotopy_stimulus2(stimulus, myscreen, screen, current_mask, rot, *, matlab=False):
    """updateRetinotopyStimulus2: the masks of one frame (the element pattern is not drawn)."""
    stype = _num(stimulus.get("stimulusType"), 1)
    x_off = _num(stimulus.get("xOffset"), 0.0)
    y_off = _num(stimulus.get("yOffset"), 0.0)
    if stype in (3, 4, 5):
        if stype == 3:
            if "backgroundType" not in stimulus and matlab:
                raise StimError('Unrecognized field name "backgroundType".')
            if "backgroundColor" in myscreen:
                color = myscreen.backgroundColor
            elif matlab:
                raise StimError('Unrecognized field name "backgroundColor".')
            else:
                color = myscreen.get("gray", 0.5)
        else:
            if matlab:
                raise StimError("(pRFGetStimImageFromStimfile) barsTask / barsFix frames: MATLAB "
                                "draws the bars' random dots, which cannot be drawn again")
            color = myscreen.get("gray", 0.5)
            if rot is None:
                rot = np.eye(2)
        (lx, ly), (rx, ry) = _bar_masks(stimulus, current_mask, rot, x_off, y_off)
        screen.polygon(lx, ly, color)
        screen.polygon(rx, ry, color)
        return
    if stype == 1:
        wx = _cell(stimulus.maskWedgeX)[current_mask - 1]
        wy = _cell(stimulus.maskWedgeY)[current_mask - 1]
        if isinstance(wx, np.ndarray) and wx.dtype == object:
            # today's mglRetinotopy: two semicircles {topX, bottomX}
            if matlab:
                raise StimError("Operator '+' is not supported for operands of type 'cell'.")
            for px, py in zip(_cell(wx), _cell(wy)):
                screen.polygon(_vec(px) + x_off, _vec(py) + y_off, 0.5)
            return
        screen.polygon(_vec(wx) + x_off, _vec(wy) + y_off, 0.5)
        screen.polygon(_vec(wx) + x_off, _vec(wy) + y_off, 0.5)
        return
    ix = _cell(stimulus.maskInnerX)[current_mask - 1]
    iy = _cell(stimulus.maskInnerY)[current_mask - 1]
    screen.polygon(_vec(ix) + x_off, _vec(iy) + y_off, 0.5)
    ox = np.asarray(_cell(stimulus.maskOuterX)[current_mask - 1], dtype=float)
    oy = np.asarray(_cell(stimulus.maskOuterY)[current_mask - 1], dtype=float)
    oc = np.asarray(_cell(stimulus.maskOuterC)[current_mask - 1], dtype=float)
    screen.quad(ox + x_off, oy + y_off, oc)


# ==============================================================================================
# pRFGetStimImageFromStimfile
# ==============================================================================================
def _ask_continue(question) -> bool:
    return mlr.ui.ask_question(question, ["Yes", "No"], "No") == "Yes"


def pRFGetStimImageFromStimfile(stimfile, timePoints=None, screenWidth=None, screenHeight=None,
                                volTrigRatio=None, xFlip=0, yFlip=0, timeShift=0, verbose=1,
                                saveStimImage=0, recomputeStimImage=0, *, matlab=False,
                                renderer="opengl", visual_angle=None, disp=None, ask=None,
                                progress=None, read_only=None, warn=None, pixel_centres=None):
    """``stim = pRFGetStimImageFromStimfile(stimfile, ...)`` with MATLAB's keywords: the stim
    struct (MatStruct with ``t``, ``x``, ``y``, ``im``), a list of them for a list of stimfiles
    (a concatenation's), or None.

    ``stimfile``: a stimfile's name, a loaded stimfile, a myscreen with task and stimulus, or a
    list of these. ``volTrigRatio`` for a list of stimfiles is a cell (list) with one value per
    stimfile, as MATLAB indexes it (a number there stops MATLAB -- 'Brace indexing is not
    supported' --: a :class:`StimError` here). Not MATLAB's: ``matlab`` (reproduce MATLAB's
    errors and data errors, module docstring), ``renderer`` ('opengl' / 'metal',
    :class:`MglScreen`), ``visual_angle`` (a dict of :func:`visual_angle_coordinates`' keywords:
    the mgl parameters of the MATLAB session that draws), ``disp`` / ``ask`` / ``warn``
    (MATLAB's messages and askuser; ``mlr`` by default), ``progress`` (``progress(fraction,
    text)``, MATLAB's disppercent), ``read_only`` (refuse saveStimImage -- said before the
    drawing, which goes on without saving --; default: whether the asking window is read-only,
    :func:`window_read_only`) and ``pixel_centres`` (x / y at the centres of the drawn pixels,
    :func:`to_pixel_centres` -- the image drawn or loaded, after the flips --, else MATLAB's grid;
    None: :func:`use_pixel_centres`, the centres unless ``matlab`` or
    :data:`MATLAB_STIM_COORDINATES`). A drawn image is saved (saveStimImage) with MATLAB's grid,
    as MATLAB saves it."""
    disp = disp or mlr.disp
    ask = ask or _ask_continue
    kw = dict(timePoints=timePoints, screenWidth=screenWidth, screenHeight=screenHeight,
              xFlip=xFlip, yFlip=yFlip, timeShift=timeShift, verbose=verbose,
              saveStimImage=saveStimImage, recomputeStimImage=recomputeStimImage, matlab=matlab,
              renderer=renderer, visual_angle=visual_angle, disp=disp, ask=ask,
              progress=progress, read_only=read_only, warn=warn, pixel_centres=pixel_centres)
    if isinstance(stimfile, (list, tuple)) and (len(stimfile) > 1 or (
            len(stimfile) == 1 and isinstance(stimfile[0], (list, tuple))
            and len(stimfile[0]) > 1)):
        out = []
        vtr = _vol_trig_ratio_cell(volTrigRatio, len(stimfile))
        for i, one in enumerate(stimfile):
            this_vtr = None if vtr is None else vtr[i]
            stim = pRFGetStimImageFromStimfile(one, volTrigRatio=this_vtr, **kw)
            if stim is None:
                return None
            out.append(stim)
        return out
    if isinstance(volTrigRatio, (list, tuple)):
        if len(volTrigRatio) > 1:
            disp("(pRFGetStimImageFromStimfile) volTrigRatio should not be of length greater "
                 "than one (length=%i) using only the first value of %s"
                 % (len(volTrigRatio), mlab.sprintf_i(_num(volTrigRatio[0], 0))))
        volTrigRatio = volTrigRatio[0] if volTrigRatio else None
    s = getStimfile(stimfile, disp=disp)
    if s is None or (isinstance(s, list) and (not s or s[-1] is None)):
        return None
    tf, s, task_num = checkStimfile(s, disp=disp, matlab=matlab)
    if matlab:
        task_num = 2                       # (pRFGetStimImageFromStimfile.m:70)
    elif task_num is None and tf:
        # a stimfile with a pRFStimImage skips checkStimfile's tests (and its task search)
        task_num = _find_task(s) or 2
    if not tf:
        return None
    if "pRFStimImage" not in s or recomputeStimImage:
        if saveStimImage and (read_only if read_only is not None else window_read_only()):
            # (the drawing goes on -- it is only looked at --, the stimfile is not written)
            (warn or mlr.warn)(READ_ONLY_SAVE_MESSAGE)
            saveStimImage = 0
        stim = _draw(s, task_num, timePoints, screenWidth, screenHeight, volTrigRatio, verbose,
                     matlab=matlab, renderer=renderer, visual_angle=visual_angle, disp=disp,
                     ask=ask, progress=progress)
        if stim is None:
            return None
        if saveStimImage:
            saveStimImageToStimfile(stim, stimfile, disp=disp, read_only=read_only)
    else:
        disp("(pRFGetStimImageFromStimfile) Loaded stim image from stimfile.")
        # (a stimfile's pRFStimImage holds MATLAB's grid -- MATLAB's, the port's before
        # 2026-12-08 and since, which saves MATLAB's grid -- unless its COORDINATES_FIELD says
        # otherwise: written so by another program, it is taken at its word)
        stim = s.pRFStimImage.copy(deep=False)
    stim = _transform(stim, xFlip, yFlip, timeShift, disp=disp)
    # (the coordinates: the drawn pixels' centres across the drawing screen's degrees -- the
    # extent the reader's MglScreen draws with, from the stimfile's display --, or MATLAB's grid
    # across imageWidth x imageHeight)
    ms = s.get("myscreen") if isinstance(s, MatStruct) else None
    im = np.asarray(stim.im)
    n_x, n_y = (int(im.shape[0]), int(im.shape[1])) if im.ndim >= 2 else (0, 0)
    if use_pixel_centres(matlab, pixel_centres):
        return to_pixel_centres(stim, device_size(ms, n_x, n_y, visual_angle), disp=disp)
    return to_matlab_grid(stim, image_size(ms))


#: snake_case name of :func:`pRFGetStimImageFromStimfile`
get_stim_image_from_stimfile = pRFGetStimImageFromStimfile


def _is_cell(x) -> bool:
    return isinstance(x, (list, tuple)) or (isinstance(x, np.ndarray) and x.dtype == object)


def _vol_trig_ratio_cell(vol_trig_ratio, n):
    """The volTrigRatio of each of ``n`` stimfiles (MATLAB's ``volTrigRatio{i}``), or None when
    there is none. MATLAB brace-indexes it: a number (not a cell) or a cell shorter than the
    stimfiles stops it -- a :class:`StimError` that says so."""
    if vol_trig_ratio is None:
        return None
    if _is_cell(vol_trig_ratio):
        items = cell_array(vol_trig_ratio)
        if not items:
            return None
        if len(items) < n:
            raise StimError("(pRFGetStimImageFromStimfile) volTrigRatio has %i values for %i "
                            "stimfiles (MATLAB: Index exceeds the number of array elements. "
                            "Index must not exceed %i.)" % (len(items), n, len(items)))
        return items
    if is_empty(vol_trig_ratio):
        return None
    raise StimError("(pRFGetStimImageFromStimfile) volTrigRatio for %i stimfiles must be a cell "
                    "array with one value per stimfile, not %s (MATLAB: Brace indexing is not "
                    "supported for variables of this type.)"
                    % (n, mlab.num2str(_vec(vol_trig_ratio))))


def _transform(stim, x_flip, y_flip, time_shift, *, disp):
    """The flips and the time shift (pRFGetStimImageFromStimfile.m:186-204), on a copy."""
    im = np.asarray(stim.im)
    out = stim.copy(deep=False)
    if x_flip:
        disp("(pRFGetStimImageFromStimfile) X flipping stimulus image")
        im = im[::-1, :, ...]
    if y_flip:
        disp("(pRFGetStimImageFromStimfile) Y flipping stimulus image")
    else:
        im = im[:, ::-1, ...]
    if time_shift:
        disp("(pRFGetStimImageFromStimfile) Time shifting stimulus image by %s"
             % mlab.sprintf_i(time_shift))
        if im.ndim == 3:
            im = np.roll(im, int(time_shift), axis=2)
    # Fortran order, as MATLAB's: pRFFit's models take each run as a pixels x frames view
    out.im = np.asfortranarray(im) if (x_flip or not y_flip or time_shift) else im
    return out


def _draw(s, task_num, time_points, screen_width, screen_height, vol_trig_ratio, verbose, *,
          matlab, renderer, visual_angle, disp, ask, progress):
    """The redrawing branch (pRFGetStimImageFromStimfile.m:74-178)."""
    rep = _Replay(s, task_num, verbose=verbose, disp=disp, matlab=matlab)
    ms = rep.myscreen
    stim = MatStruct()
    if time_points is None:
        v = np.flatnonzero(rep.vol)
        tp = rep.time[v] - rep.time[v[0]] if v.size else np.zeros(0)
        if vol_trig_ratio is not None and not is_empty(vol_trig_ratio):
            ratio = int(_num(vol_trig_ratio))
            frame_period = float(np.median(np.diff(tp))) if tp.size > 1 else float("nan")
            acc = []
            for x in tp:
                acc.append(x)
                for j in range(1, ratio):
                    acc.append(x + frame_period * j / ratio)
            tp = np.asarray(acc, dtype=float)
        tp = tp + _num(ms.frametime)
    else:
        tp = _vec(time_points)
    stim.t = tp.reshape(1, -1)
    sw0, sh0 = _num(ms.screenWidth), _num(ms.screenHeight)
    if screen_width is not None and screen_height is not None:
        pass
    elif screen_width is None and screen_height is None:
        screen_width = int(mlab.mround(sw0 / 10))
        screen_height = int(mlab.mround(sh0 / 10))
    elif screen_width is None:
        screen_width = int(mlab.mround(screen_height * sw0 / sh0))
    else:
        screen_height = int(mlab.mround(screen_width * sh0 / sw0))
    screen_width, screen_height = int(screen_width), int(screen_height)
    screen = MglScreen(screen_width, screen_height, renderer)
    screen.visual_angle_coordinates(_num(ms.displayDistance), _vec(ms.displaySize),
                                    **(visual_angle or {}))
    iw, ih = _num(ms.imageWidth), _num(ms.imageHeight)
    xg = mlab.mcolon(-iw / 2, iw / (screen_width - 1), iw / 2).ravel()
    yg = mlab.mcolon(-ih / 2, ih / (screen_height - 1), ih / 2).ravel()
    stim.x, stim.y = np.meshgrid(xg, yg, indexing="ij")
    n = tp.size
    # MATLAB's stim.im(1:w,1:h,iImage) = im' makes stim.im at the first image, of its class --
    # single (mglFrameGrab's) or double (a blank or missing first volume's zeros) -- and casts
    # every later image to it: allocated at the first image here
    im = None
    if verbose:
        disp("(pRFGetStimImageFromStimfile) Computing stimulus images")
    warn_missing = True
    cache: dict = {}
    for k in range(n):
        frame = _frame(rep, tp[k], screen, cache, disp=disp, matlab=matlab)
        if frame is None:
            if warn_missing and (1 - (k + 1) / n) > 0.05:
                question = ("Your stimfile is missing information for volume %i of %i. This "
                            "might be because you have linked the wrong stimfile or that the stim "
                            "program ended before the scan or that there is some other problem "
                            "with the stimfile. It would be a good idea to try to fix this cause "
                            "this may now be generating the wrong stimulus. Continue anyway?"
                            % (k + 1, n))
                if ask(question):
                    warn_missing = False
                else:
                    return None
            disp("(pRFGetStimImageFromStimfile) !!! Missing stimulus info for volume %i of %i. "
                 "Setting to blank image. !!!" % (k + 1, n))
            if matlab and screen_width != screen_height:
                raise StimError("Unable to perform assignment because the size of the left side "
                                f"is {screen_width}-by-{screen_height} and the size of the right "
                                f"side is {screen_height}-by-{screen_width}.")
            frame = np.zeros((screen_height, screen_width), dtype=np.float64)   # (zeros: double)
        if im is None:
            im = np.zeros((screen_width, screen_height, n), dtype=frame.dtype, order="F")
        im[:, :, k] = frame.T
        if progress is not None:
            progress((k + 1) / n, "(pRFGetStimImageFromStimfile) Computing stimulus images")
    stim.im = im if im is not None else np.zeros((screen_width, screen_height, 0),
                                                  dtype=np.float64, order="F")
    return stim


def _frame(rep, t, screen, cache, *, disp, matlab):
    """One volume's image; the same drawing state is drawn once (frames repeat within a step)."""
    key = _frame_key(rep, t)
    if key is not None and key in cache:
        return cache[key]
    frame = create_mask_image(rep, t, screen, disp=disp, matlab=matlab)
    if key is not None and frame is not None:
        cache[key] = frame
    return frame


def _frame_key(rep, t):
    """What decides a frame's image (trial, mask, blank), or None when the frame is unusual."""
    if rep.first is None:
        return None
    hits = np.flatnonzero(rep.time[rep.first] + t <= rep.time)
    if hits.size == 0:
        return None
    tp = int(hits[0])
    trials = np.flatnonzero(rep.trial_vol <= rep.cumvol[tp])
    if trials.size == 0:
        return None
    trial = int(trials[-1])
    tp = max(tp, int(rep.trial_ticknum[trial]) - 1)
    if rep.trial_ticknum.size > trial + 1:
        tp = min(tp, int(rep.trial_ticknum[trial + 1]) - 1)
    mask = int(rep.mask_phase[tp])
    blank_trial = bool(rep.blank[trial]) if rep.blank.size > trial else False
    if blank_trial:
        return None                      # (said once per frame, as MATLAB says it)
    angle = float(rep.bar_angle[trial]) if rep.bar_angle is not None else None
    return (mask, angle)


# ==============================================================================================
# saveStimImage
# ==============================================================================================
def _window_read_only() -> bool:
    return window_read_only()


def saveStimImageToStimfile(stim, stimfile, *, disp=None, read_only=None):
    """saveStimImageToStimfile: write ``stim`` into every stimfile that names its file (a loaded
    stimfile's ``filename``) as the variable ``pRFStimImage``. MATLAB loads the file and saves
    it again whole (``save(filename,'-struct','s')``); here only that variable is added or
    replaced and every other byte of the file is kept (:func:`write_stim_image`; through a
    symbolic link the file it points to is written, as MATLAB's save does). Refused --
    nothing written, MATLAB's 'Unable to save' message -- when ``read_only`` (or the asking
    window is read-only), the file cannot be written, or it cannot be edited so (a MAT file
    this package cannot rewrite: a v7.3 (HDF5) or big-endian file, which MATLAB would save again
    as v7): the analysis goes on. Returns the paths written. The image is written with MATLAB's
    grid -- a stim struct whose x / y are at the pixel centres (:func:`to_pixel_centres`) is put
    back on it first (:func:`to_matlab_grid`) --, so that a stimfile holds what MATLAB would have
    saved there and every reader of it, MATLAB's or the port's, gets the same coordinates."""
    disp = disp or mlr.disp
    written = []
    for one in cell_array(stimfile):
        name = _field(one, "filename") if isinstance(one, (MatStruct, dict)) else None
        # (MATLAB's grid across the stimfile's imageWidth x imageHeight)
        stim_out = to_matlab_grid(stim, image_size(_field(one, "myscreen")) if isinstance(
            one, (MatStruct, dict)) else None)
        if not name:
            disp("(pRFGetStimImageFromStimfile:saveStimImageToStimfile) Missing filename in "
                 "stimfile structure, could not save stimImage back to stimfile")
            continue
        refuse = read_only if read_only is not None else _window_read_only()
        real = os.path.realpath(name)
        if refuse or not os.path.isfile(real) or not os.access(real, os.W_OK):
            why = "the session is open read-only" if refuse else "the file cannot be written"
            disp("(pRFGetStimImageFromStimfile:saveStimImageToStimfile) Could not load stimfile "
                 f"{name}. Unable to save stim image back to stimfile ({why})")
            continue
        try:
            write_stim_image(name, stim_out)
        except (MatFileError, OSError) as e:
            disp("(pRFGetStimImageFromStimfile:saveStimImageToStimfile) Could not load stimfile "
                 f"{name}. Unable to save stim image back to stimfile ({e})")
            continue
        disp("(pRFGetStimImageFromStimfile:saveStimImageToStimfile) Saved stimImage to "
             f"{name}.")
        written.append(name)
    return written


def write_stim_image(path, stim, *, var_name="pRFStimImage"):
    """Add (or replace) the variable ``var_name`` = ``stim`` in the MAT file ``path``, keeping
    every other variable's bytes: the new variable compressed (MATLAB's -v7), before the
    subsystem element if the file has one; written to a temporary file next to it, read back and
    compared (the new variable as given, every other one as before), then moved into place --
    onto the file a symbolic link ``path`` points to (the link stays). Raises
    :class:`~mrpytools.io.matfile.MatFileError` for a file it cannot rewrite so (v7.3, big-endian)
    -- nothing is written then. A stimfile inside the folder of a session open read-only -- as
    written, or the file its link points to, where the temporary file would go -- is refused
    first (ReadOnlySessionError: io/writeguard.py)."""
    from ...io.matfile import _read_header, _Reader, _Writer, mat_diff
    from ...io.matsplice import top_level_elements
    from ...io.writeguard import check_write
    import struct as _struct
    path = os.fspath(path)
    real = os.path.realpath(path)
    name = f"saveStimImage: {os.path.basename(path)}"
    check_write(path, what=name)            # (inside() resolves the link too)
    check_write(real, what=name)            # (the real target: the temporary file goes there)
    buf, endian, _ = _read_header(real)
    if endian != "<":
        raise MatFileError("a big-endian MAT file cannot be edited in place")
    reader = _Reader(buf, endian)
    elements = top_level_elements(buf, reader)
    raw = _Writer().matrix(stim, var_name)
    z = zlib.compress(raw, 6)
    element = _struct.pack("<II", 15, len(z)) + z
    pieces, inserted = [], False
    subsys_old = reader.subsys_offset()
    new_subsys = 0
    pos_out = 128
    for start, nxt, mdtype, name in elements:
        if name == var_name:
            continue
        if name is None and not inserted:              # the subsystem element: insert before it
            pieces.append(element)
            pos_out += len(element)
            inserted = True
        if name is None:
            new_subsys = pos_out
        pieces.append(bytes(buf[start:nxt]))
        pos_out += nxt - start
    if not inserted:
        pieces.append(element)
    header = bytes(buf[:116])
    raw_sub = bytes(buf[116:124])
    if subsys_old and raw_sub not in (b"\x00" * 8, b" " * 8):
        raw_sub = _struct.pack("<Q", new_subsys)
    out = header + raw_sub + bytes(buf[124:128]) + b"".join(pieces)
    d = os.path.dirname(real)
    mode = os.stat(real).st_mode & 0o7777
    fd, tmp = tempfile.mkstemp(prefix=".mrpy_", suffix=".mat", dir=d)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(out)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        before = loadmat(real)
        after = loadmat(tmp)
        for name, value in before.items():
            if name == var_name:
                continue
            diff = mat_diff(value, after.get(name), name)
            if diff:
                raise MatFileError(f"(saveStimImage) the rewritten stimfile changed {diff[0]}")
        diff = mat_diff(stim, after.get(var_name), var_name)
        if diff:
            raise MatFileError(f"(saveStimImage) {var_name} reads back differently: {diff[0]}")
        os.replace(tmp, real)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


# ==============================================================================================
# pRFFit.m: getStim and checkStimForAverages
# ==============================================================================================
def _fp(fit_params, name, default=None):
    v = _field(fit_params, name, None)
    return default if v is None or (isinstance(v, np.ndarray) and v.size == 0) else v


def _ask_mismatch(question):
    """askuser('Do you wish to continue',1): 1 (Yes), 0 (No) or inf (Yes to all)."""
    a = mlr.ui.ask_question(question, ["Yes", "No", "Yes to all"], "Yes")
    return {"Yes": 1, "Yes to all": float("inf")}.get(a, 0)


def check_stim_for_averages(v, scanNum, groupNum, stim, concatInfo, stimImageDiffTolerance, *,
                            disp=None, ask=None, matlab=False):
    """checkStimForAverages: ``(stim, ignoreMismatchStimfiles)``.

    A single stim struct comes back as it is. For a concatenation (``concatInfo.isConcat``)
    each run's stim is checked as its original scan's (a concatenation of concatenations is
    refused) and the list is kept, one stim per run. For an average of scans the original
    scans' images are compared: frames that differ in more than ``stimImageDiffTolerance``
    percent of the volumes ask whether to continue (MATLAB's askuser with 'Yes to all'); the
    first scan's stim is kept. A non-zero shiftList / reverseList of the average, which MATLAB
    stops at (keyboard), raises :class:`StimError`."""
    from ...core.view import view_get
    disp = disp or mlr.disp
    ask = ask or _ask_mismatch
    ignore = False
    if not isinstance(stim, list):
        return stim, ignore
    p = view_get(v, "params", scanNum, groupNum)
    pp = _field(p, "params")
    if pp is not None and "shiftList" in pp and np.any(_vec(pp.shiftList) != 0):
        msg = ("(pRFFit) Component scan %s:%i has a shiftList that is non-zero (%s). pRFFit "
               "does not handle non-zero shifts in averages."
               % (view_get(v, "groupName", groupNum), scanNum, mlab.num2str(_vec(pp.shiftList))))
        disp(msg)
        raise StimError(msg)
    if pp is not None and "reverseList" in pp and np.any(_vec(pp.reverseList) != 0):
        msg = ("(pRFFit) Component scan %s:%i has a reverseList that is non-zero (%s). pRFFit "
               "does not handle time-reversed time series in averages."
               % (view_get(v, "groupName", groupNum), scanNum,
                  mlab.num2str(_vec(pp.get("shiftList")))))
        disp(msg)
        raise StimError(msg)
    if concatInfo is not None and not is_empty(concatInfo) and \
            bool(_num(_field(concatInfo, "isConcat"), 0)):
        orig = view_get(v, "originalScanNum", scanNum, groupNum)
        osn, ogn = (orig if isinstance(orig, tuple) else (orig, None))
        osn, ogn = _vec(osn).astype(int), _vec(ogn).astype(int)
        out = list(stim)
        for i in range(len(out)):
            ci = view_get(v, "concatInfo", int(osn[i]), int(ogn[i]))
            if ci is not None and not is_empty(ci):
                disp("(pRFFit:checkStimForAverages) Detected concatenation of concatenations. "
                     "pRFFit not implemented yet to handle this")
                return None, ignore
            out[i], ignore = check_stim_for_averages(v, int(osn[i]), int(ogn[i]), out[i], ci,
                                                     stimImageDiffTolerance, disp=disp, ask=ask,
                                                     matlab=matlab)
            if np.isinf(float(ignore)):
                stimImageDiffTolerance = float("inf")
            if out[i] is None:
                return None, ignore
        return out, ignore
    orig = view_get(v, "originalScanNum", scanNum, groupNum)
    osn, ogn = (orig if isinstance(orig, tuple) else (orig, None))
    osn = _vec(osn).astype(int)
    ogn = _vec(ogn).astype(int)
    if osn.size == 0:
        return stim, ignore
    for i in range(len(stim)):
        ci = view_get(v, "concatInfo", int(osn[i]), int(ogn[i]))
        if ci is not None and not is_empty(ci):
            disp("(pRFFit:checkStimForAverages) Detected average of a concatenations. pRFFit not "
                 "implemented yet to handle this")
            return None, ignore
        oo = view_get(v, "originalScanNum", int(osn[i]), int(ogn[i]))
        oo = oo[0] if isinstance(oo, tuple) else oo
        if _vec(oo).size > 1:
            disp("(pRFFit:checkStimForAverages) Detected average of an average. pRFFit not "
                 "implemented yet to handle this")
            return None, ignore
    first = np.asarray(stim[0].im)
    for i in range(len(stim)):
        this = np.asarray(stim[i].im)
        if first.shape == this.shape and np.array_equal(first, this, equal_nan=True):
            continue
        disp("=" * 70)
        disp("(pRFFit:checkStimForAverages) !!! Average for %s:%i component scan %i does not "
             "match stimulus for other scans. If you wish to continue then this will use the "
             "stimfile associated with the first scan in the average !!!"
             % (view_get(v, "groupName", groupNum), scanNum, int(osn[i])))
        nvol = first.shape[2] if first.ndim == 3 else 1
        diff_vols = []
        for vol in range(nvol):
            a = first[:, :, vol]
            b = this[:, :, vol] if this.ndim == 3 and vol < this.shape[2] else None
            if b is None or a.shape != b.shape or not np.array_equal(a, b, equal_nan=True):
                diff_vols.append(vol + 1)
        disp("(pRFFit) Stimulus files are different at %i of %i vols (%0.1f%%): %s"
             % (len(diff_vols), nvol, 100 * len(diff_vols) / nvol,
                mlab.num2str(np.asarray(diff_vols, dtype=float))))
        if 100 * (len(diff_vols) / nvol) < float(stimImageDiffTolerance):
            disp("(pRFFit) This could be for minor timing inconsistencies, so igorning. Set "
                 "stimImageDiffTolerance lower if you want to stop the code when this happens")
        else:
            ignore = ask("Do you wish to continue")
            if not ignore:
                return None, ignore
        disp("=" * 70)
    return stim[0], ignore


def _stim_key(v, scanNum, groupNum, fit_params, matlab, centres):
    """getStim's cache key: MATLAB's (scan, group, flips, time shift) -- and, not MATLAB's, the
    coordinates (``centres``: :func:`use_pixel_centres`) and, unless ``matlab``, the session's
    folder and the stimfiles the images are read from (:func:`_stimfiles_identity`): MATLAB's
    gpRFFitStimImage keys on the scan alone, so after a link was changed in the open window (Edit >
    Scan > Set Stimfiles..., Link Stimfile) or a stimfile replaced, the next fit used the old
    images until mrLoadRet restarted (found writing tutorial 7, 2026-12-08)."""
    from ...core.view import view_get
    key = (int(scanNum), int(groupNum), _num(_fp(fit_params, "xFlipStimulus", 0), 0),
           _num(_fp(fit_params, "yFlipStimulus", 0), 0),
           _num(_fp(fit_params, "timeShiftStimulus", 0), 0), bool(centres))
    if not matlab:
        key = key + (os.path.realpath(view_get(v, "homeDir") or ""),
                     _stimfiles_identity(v, scanNum, groupNum))
    return key


def _stimfiles_identity(v, scanNum, groupNum) -> tuple:
    """The stimfiles a scan's stimulus images are drawn from (viewGet stimFileName: the original
    runs' for a concatenation or an average), each as (real path, size, modification time) --
    (path, None, None) for one that cannot be read; () when none can be named."""
    from ...core.view import view_get
    try:
        names = view_get(v, "stimFileName", scanNum, groupNum)
    except Exception:  # noqa: BLE001  (no key part: the images are drawn and the error said there)
        return ()
    flat = []

    def walk(x):
        if isinstance(x, str):
            if x:
                flat.append(x)
        elif isinstance(x, (list, tuple)):
            for e in x:
                walk(e)
        elif isinstance(x, np.ndarray) and x.dtype == object:
            for e in x.ravel(order="F"):
                walk(e)
    walk(names)
    out = []
    for p in flat:
        try:
            st = os.stat(p)
            out.append((os.path.realpath(p), st.st_size, st.st_mtime_ns))
        except OSError:
            out.append((p, None, None))
    return tuple(out)


def _run_is_average(v, scan, group) -> bool:
    """Whether a run's scan is an average of scans: its originalScanNum has several entries --
    what checkStimForAverages asks of it (pRFFit.m:955-966)."""
    from ...core.view import view_get
    oo = view_get(v, "originalScanNum", scan, group)
    oo = oo[0] if isinstance(oo, tuple) else oo
    return oo is not None and np.size(oo) > 1


def _check_stimfiles_per_run(v, scanNum, group_num, stimfile):
    """Not in MATLAB: a concatenation's stimfiles (viewGet 'stimfile''s list) must pair with its
    runs as MATLAB's pRF can use them -- one entry per run, holding one stimfile, or one for each
    scan averaged when the run's scan is an average of scans: checkStimForAverages compares
    those images and keeps the first (pRFFit.m:935-1006, :func:`check_stim_for_averages`), the
    same here. Refused (:class:`StimError`, naming the runs): another number of entries than of
    runs -- viewGet leaves out a run whose original scan has no stimfile, so MATLAB pairs each
    later run with a later run's stimulus (checkStimForAverages pairs stim{i} with
    originalScanNum(i)) and stops at the run after the last entry (pRFFit.m:128, 'Index
    exceeds') --, a run whose scan is not an average with several stimfiles (linked to two:
    MATLAB stops at it), and an average one of whose scans has several (MATLAB stops at it:
    analysis/stimvol.py ``stim_image_problems``). ``matlab=True`` skips the check (MATLAB's
    path)."""
    from ...core.view import view_get
    from ..stimvol import _concat_links, stim_image_problems, stimfile_runs_message
    if stimfile is None or (isinstance(stimfile, list) and not stimfile):
        return                                   # ('No stimfile linked': getStim's own message)
    ci = view_get(v, "concatInfo", scanNum, group_num)
    if ci is None or is_empty(ci) or "runTransition" not in ci:
        return
    n_runs = int(np.atleast_2d(np.asarray(ci.runTransition, dtype=float)).shape[0])
    entries = cell_array(stimfile)
    orig = view_get(v, "originalScanNum", scanNum, group_num)
    osn, ogn = orig if isinstance(orig, tuple) else (orig, None)
    osn = [] if osn is None else [int(round(float(x))) for x in np.ravel(osn)]
    ogn = [] if ogn is None else [int(round(float(x))) for x in np.ravel(ogn)]
    averages = [i < len(osn) and i < len(ogn) and _run_is_average(v, osn[i], ogn[i])
                for i in range(n_runs)]
    if not stim_image_problems(entries, n_runs, averages):
        return
    raise StimError(stimfile_runs_message(entries, n_runs, _concat_links(scanNum, group_num, n_runs),
                                          prefix="(pRFFit)", kind="images"))


def get_stim(v, scanNum, fitParams, *, matlab=False, renderer="opengl", progress=None,
             group_num=None, pixel_centres=None):
    """pRFFit.m's ``stim = getStim(v,scanNum,fitParams)``: the scan's stim cell -- a list of stim
    structs, one per run of a concatenation (one for a scan or an average) -- or None.

    ``fitParams`` (a MatStruct or dict) gives xFlipStimulus, yFlipStimulus, timeShiftStimulus,
    verbose, saveStimImage, recomputeStimImage, stimImageDiffTolerance and concatInfo (pRFFit's
    ``fitParams.concatInfo``: None or a struct with ``isConcat``). The result is kept for the next
    call with the same scan, group, flips and time shift (MATLAB's global ``gpRFFitStimImage``,
    :data:`stim_cache`, a registered memo cache: closing the session empties it) unless
    recomputeStimImage; the key also holds the session's folder (MATLAB reuses another session's
    images for the same scan and group numbers: ``matlab``). saveStimImage is refused (before the
    drawing) when the view's window is read-only (:func:`window_read_only`).
    ``group_num`` (not MATLAB's): the scan's group -- MATLAB's getStim reads the view's current
    group, which pRF.m sets first; the driver, which changes nothing in the view before it
    installs, names it. ``pixel_centres`` (not MATLAB's): the images' x / y at the centres of the
    drawn pixels (:func:`to_pixel_centres`), else MATLAB's grid; None: :func:`use_pixel_centres`
    (the centres unless ``matlab`` or :data:`MATLAB_STIM_COORDINATES`) -- part of the cache's
    key."""
    from ...core.view import view_get
    if group_num is None:
        group_num = int(view_get(v, "curGroup"))
    group_num = int(group_num)
    stimfile = view_get(v, "stimfile", scanNum, group_num)
    if not matlab:
        _check_stimfiles_per_run(v, scanNum, group_num, stimfile)
    vol_trig_ratio = view_get(v, "auxParam", "volTrigRatio", scanNum, group_num)
    recompute = bool(_num(_fp(fitParams, "recomputeStimImage", 0), 0))
    centres = use_pixel_centres(matlab, pixel_centres)
    key = _stim_key(v, scanNum, group_num, fitParams, matlab, centres)
    cached = None if recompute else stim_cache.get(key)
    if cached is None:
        mlr.disp("(pRFFit) Computing stim image")
        if stimfile is None or (isinstance(stimfile, list) and not stimfile):
            mlr.disp(f"(pRFFit) No stimfile linked to scan {scanNum}")
            return None
        stim = pRFGetStimImageFromStimfile(
            stimfile, volTrigRatio=vol_trig_ratio,
            xFlip=_num(_fp(fitParams, "xFlipStimulus", 0), 0),
            yFlip=_num(_fp(fitParams, "yFlipStimulus", 0), 0),
            timeShift=_num(_fp(fitParams, "timeShiftStimulus", 0), 0),
            verbose=_num(_fp(fitParams, "verbose", 1), 1),
            saveStimImage=_num(_fp(fitParams, "saveStimImage", 0), 0),
            recomputeStimImage=_num(_fp(fitParams, "recomputeStimImage", 0), 0),
            matlab=matlab, renderer=renderer, progress=progress,
            read_only=window_read_only(v), pixel_centres=centres)
        stim, _ = check_stim_for_averages(
            v, scanNum, group_num, stim, _fp(fitParams, "concatInfo", None),
            _num(_fp(fitParams, "stimImageDiffTolerance", 5), 5), matlab=matlab)
        if stim is None:
            return None
        stim = cell_array(stim)
        stim_cache.clear()                      # (one stim cell, as MATLAB's global)
        stim_cache.put(key, stim)
        return stim
    mlr.disp("(pRFFit) Using precomputed stim image")
    return cached
