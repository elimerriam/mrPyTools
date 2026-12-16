"""``selectCropRegion`` (mrUtilities/ImageProcessing/selectCropRegion.m): choosing a crop region
of a 3-D volume by clicking on its slices -- motion compensation's 'Set crop region'.

MATLAB's function waits for the user (``waitforbuttonpress`` / ``ginput``) in four steps, each a
figure of the same window: a montage of every slice along the volume's smallest dimension, a click on
the first slice, a click on the last slice, a click on one image to crop on, two clicks on that
image for the corners of the region, then a montage of the cropped volume and the question 'Does
this look OK?' (Yes ends, No starts again, Cancel gives the whole volume). Here the same steps are
a state machine on a :class:`~mrpytools.plot.figure.FigureSpec` (notes/05, 'A plot is a
FigureSpec'): :class:`CropSelector` holds MATLAB's local variables, ``spec()`` builds the figure
of the step, and a click on it moves on; the result goes to ``on_done(crop)`` -- a 2 x 3 array of
1-based voxel numbers ``[[y0 x0 z0], [y1 x1 z1]]`` in the volume's own dimensions (MATLAB's
cropRegion), or None when the window was closed. Everything is Qt-free; ``mlr.ui.show_figure``
draws it. Differences from MATLAB (docs/differences.md, 'Motion Compensation and Average Time
Series: the dialogs'): the questdlg is three buttons in the figure; the montage's tiles are
decimated when the volume is large (a 256-slice volume would be 65536 pixels wide); the first
corner and the rectangle are drawn; the layout assumes a screen of :data:`SCREEN_SIZE`.
"""

from __future__ import annotations

import math

import numpy as np

from .. import mlab
from ..core.mlr import mlr
from .figure import FigureSpec, Image, Panel, Text, Trace

__all__ = ["CropSelector", "select_crop_region", "get_array_dimensions", "slice_image", "crop_region",
           "montage_geometry", "WINDOW_NAME", "SCREEN_SIZE"]

#: the named window the steps are shown in (MATLAB's single figure, one per call)
WINDOW_NAME = "selectCropRegion"
#: MATLAB asks getMonitorPositions for the screen's size; the aspect ratio of the montage's tiles
#: grid follows it (a Qt-free module does not ask the screen)
SCREEN_SIZE = (1440.0, 900.0)
#: the widest the montage image is made, in pixels (tiles are decimated beyond it)
MAX_MONTAGE_PIXELS = 2400
#: the gap between tiles, as a share of a tile (MATLAB's 0.02 of the figure between subplots)
GAP_SHARE = 0.02

GREEN = (0.0, 1.0, 0.0)             # MATLAB's 'g'
_BRIGHT = None


def get_array_dimensions(n, max_ratio=0.75):
    """``[i, j] = getArrayDimensions(n, maxRatio)`` (mrUtilities/Plot): a number of rows and
    columns for ``n`` elements with a ratio rows / columns approaching but less than ``max_ratio``."""
    n = int(n)
    for i in range(1, n + 1):
        if i / math.ceil(n / i) > max_ratio:
            i = max(1, i - 1)
            return i, int(math.ceil(n / i))
    return n, 1                       # (MATLAB: the loop variable ends at n, j = 1)


def _brightened_gray():
    """``colormap(gray); brighten(0.6)``: mlab.brighten(gray(256), 0.6) (= gray(256) .^ 0.4)."""
    global _BRIGHT
    if _BRIGHT is None:
        _BRIGHT = mlab.brighten(mlab.gray(256), 0.6)
    return _BRIGHT


def slice_image(volume, slice_dim, k):
    """Slice ``k`` (0-based) of ``volume`` along ``slice_dim`` (0, 1 or 2) as the 2-D image
    selectCropRegion shows: ``squeeze(volume(k,:,:))``, ``squeeze(volume(:,k,:))`` or
    ``volume(:,:,k)`` -- rows and columns in the order of the remaining dimensions."""
    if slice_dim == 0:
        return volume[k, :, :]
    if slice_dim == 1:
        return volume[:, k, :]
    return volume[:, :, k]


def _scaled(img):
    """imagesc's scaling to the colormap: the image's finite minimum and maximum to 0 and 1 (NaN
    stays NaN; a constant image is all 0)."""
    img = np.asarray(img, dtype=float)
    finite = np.isfinite(img)
    if not finite.any():
        return np.full(img.shape, np.nan)
    lo, hi = float(img[finite].min()), float(img[finite].max())
    out = np.where(finite, (np.where(finite, img, lo) - lo) / (hi - lo) if hi > lo else 0.0, np.nan)
    return np.clip(out, 0.0, 1.0)


def montage_geometry(n_images, tile_rows, tile_cols, *, screen=SCREEN_SIZE,
                     max_pixels=MAX_MONTAGE_PIXELS):
    """How ``n_images`` images of ``tile_rows`` x ``tile_cols`` pixels are laid out in a montage:
    ``dict(m, n, stride, th, tw, gap, cell_h, cell_w)`` -- ``m`` rows and ``n`` columns of tiles
    (getArrayDimensions with MATLAB's ratio from the screen), tiles decimated by ``stride`` to
    ``th`` x ``tw`` display pixels, ``gap`` pixels between them."""
    ratio = screen[1] / tile_rows * tile_cols / screen[0]
    m, n = get_array_dimensions(n_images, ratio)
    stride = 1
    while True:
        th, tw = -(-tile_rows // stride), -(-tile_cols // stride)
        gap_h, gap_w = max(1, int(round(GAP_SHARE * th))), max(1, int(round(GAP_SHARE * tw)))
        if max(m * (th + gap_h), n * (tw + gap_w)) <= max_pixels:
            break
        stride += 1
    return dict(m=m, n=n, stride=stride, th=th, tw=tw, gap_h=gap_h, gap_w=gap_w,
                cell_h=th + gap_h, cell_w=tw + gap_w)


def crop_region(dims, slice_dim, first, last, xs, ys):
    """selectCropRegion's cropRegion from the corners clicked on the slice image: ``xs`` and ``ys``
    (the two clicks' column and row coordinates) are rounded, sorted and clamped to the image, and
    put in the volume's dimension order -- ``[[y0 x0 first], [y1 x1 last]]`` for ``slice_dim`` 2,
    ``[[y0 first x0], [y1 last x1]]`` for 1, ``[[first y0 x0], [last y1 x1]]`` for 0. ``dims`` is the
    volume's size, ``first`` / ``last`` 1-based slice numbers. Returns a 2 x 3 float array."""
    x = np.sort(np.floor(np.asarray(xs, dtype=float) + 0.5))
    y = np.sort(np.floor(np.asarray(ys, dtype=float) + 0.5))
    # (the image's columns / rows are the volume's dimensions c / r)
    r, c = {0: (1, 2), 1: (0, 2), 2: (0, 1)}[slice_dim]
    x = np.maximum(1.0, np.minimum(x, dims[c]))
    y = np.maximum(1.0, np.minimum(y, dims[r]))
    out = np.zeros((2, 3))
    out[:, slice_dim] = [first, last]
    out[:, r] = y
    out[:, c] = x
    return out


class CropSelector:
    """``cropRegion = selectCropRegion(volume)`` as a state machine -- the module docstring.

    ``volume``: a 3-D array; ``on_done(crop)`` is called once: with the 2 x 3 crop region (MATLAB's
    cropRegion: Yes to 'Does this look OK?', or the whole volume ``[[1 1 1], size]`` for Cancel, as
    MATLAB returns) -- or None if the window was closed first (nothing chosen). ``stage`` is
    'first' | 'last' | 'image' | 'corners' | 'confirm' | 'done'. :meth:`start` shows the figure
    (``handle``); :meth:`spec` is the figure of the current step; :meth:`click` is its click
    handler (the window calls it through the handle; tests call either)."""

    def __init__(self, volume, *, on_done=None, screen=SCREEN_SIZE, max_pixels=MAX_MONTAGE_PIXELS):
        vol = np.asarray(volume)
        if vol.ndim != 3:
            raise ValueError(f"selectCropRegion needs a 3-D volume, got {vol.ndim} dimensions")
        self.volume = vol
        self.dims = tuple(int(d) for d in vol.shape)
        # the slice dimension is the smallest one (the first of equals, as min() finds it)
        self.slice_dim = int(np.argmin(self.dims))
        self.n_images = self.dims[self.slice_dim]
        rest = [d for k, d in enumerate(self.dims) if k != self.slice_dim]
        self.a_size = (rest[0], rest[1])              # rows, columns of a slice image
        self.on_done = on_done
        self.screen, self.max_pixels = screen, max_pixels
        self.handle = None
        self.result = None
        self.finished = False
        self._reset()

    # -- MATLAB's variables ---------------------------------------------------------------------
    def _reset(self):
        self.stage = "first"
        self.first = self.last = self.slice_num = 0
        self.corners = []
        self.crop = None
        self._spec = None

    def _geometry(self, rows, cols, n):
        return montage_geometry(n, rows, cols, screen=self.screen, max_pixels=self.max_pixels)

    # -- the figures ----------------------------------------------------------------------------
    @property
    def instruction(self):
        """The figure's name at the current step (MATLAB's set(hFigure,'name',...))."""
        return {"first": "Click on the first slice.", "last": "Click on the last slice.",
                "image": "Click on an image to crop.", "corners": "Crop the image.",
                "confirm": "Confirm crop", "done": "Crop done"}[self.stage]

    def _montage(self, volume, labels):
        """The panel of every slice of ``volume`` (tiles scaled one by one, as one imagesc each),
        ``labels`` [(slice number (1-based), [text lines])] written green in the middle of a tile.
        Returns (panel, geometry)."""
        sd = self.slice_dim
        n = volume.shape[sd]
        rest = [d for k, d in enumerate(volume.shape) if k != sd]
        geo = self._geometry(rest[0], rest[1], n)
        s, th, tw, cell_h, cell_w = geo["stride"], geo["th"], geo["tw"], geo["cell_h"], geo["cell_w"]
        img = np.full((geo["m"] * cell_h, geo["n"] * cell_w), np.nan)
        for k in range(n):
            tile = _scaled(slice_image(volume, sd, k)[::s, ::s])
            r, c = divmod(k, geo["n"])
            img[r * cell_h:r * cell_h + tile.shape[0], c * cell_w:c * cell_w + tile.shape[1]] = tile
        texts = []
        for num, lines in labels:
            r, c = divmod(num - 1, geo["n"])
            cy, cx = r * cell_h + (th + 1) / 2.0, c * cell_w + (tw + 1) / 2.0
            for i, line in enumerate(lines):          # (MATLAB's two-line cell, centred)
                dy = (i - (len(lines) - 1) / 2.0) * max(2.0, 0.12 * th)
                texts.append(Text(cx, cy + dy, line, color=GREEN, halign="center", valign="middle"))
        panel = Panel(0, 0, image=Image(img, cmap=_brightened_gray(), clim=(0.0, 1.0)), equal=True,
                      axis_off=True, texts=texts, tag="montage")
        return panel, geo

    def _labels(self):
        """The green texts as ``[(tile, lines)]`` in drawing order."""
        if self.stage in ("last",):
            return [(self.first, ["First", "slice"])]
        if self.stage in ("image", "corners", "confirm") and self.first:
            if self.first == self.last:
                # MATLAB (selectCropRegion.m:85-87): the first text is changed to 'Last slice' and a
                # new 'First slice' written at the same place: two texts over each other
                return [(self.first, ["Last", "slice"]), (self.first, ["First", "slice"])]
            return [(self.first, ["First", "slice"]), (self.last, ["Last", "slice"])]
        return []

    def spec(self):
        """The figure of the current step."""
        st = self.stage
        if st in ("first", "last", "image"):
            panel, geo = self._montage(self.volume, self._labels() if st != "first" else [])
            self._geo = geo
            panels, nrows, ncols = [panel], 1, 1
        elif st == "corners":
            img = _scaled(slice_image(self.volume, self.slice_dim, self.slice_num - 1))
            traces = []
            if self.corners:
                xs, ys = zip(*self.corners)
                traces.append(Trace(np.array(xs), np.array(ys), "circles", (1.0, 0.0, 0.0)))
            if len(self.corners) == 2:
                (x0, y0), (x1, y1) = self.corners
                traces.append(Trace(np.array([x0, x1, x1, x0, x0]), np.array([y0, y0, y1, y1, y0]),
                                    "line", (1.0, 0.0, 0.0)))
            panels = [Panel(0, 0, image=Image(img, cmap=_brightened_gray(), clim=(0.0, 1.0)),
                            equal=True, axis_off=True, traces=traces, tag="slice")]
            nrows = ncols = 1
        elif st == "confirm":
            crop = self.crop.astype(int)
            tmp = self.volume[crop[0, 0] - 1:crop[1, 0], crop[0, 1] - 1:crop[1, 1],
                              crop[0, 2] - 1:crop[1, 2]]
            panel, geo = self._montage(tmp, [])
            self._geo = geo
            panel.title = "Does this look OK?"
            nrows, ncols = 12, 3
            panel.rowspan, panel.colspan = 11, 3
            panels = [panel]
            for col, (tag, text) in enumerate((("yes", "Yes"), ("no", "No"), ("cancel", "Cancel"))):
                panels.append(Panel(11, col, axis_off=True, xlim=(0.0, 1.0), ylim=(0.0, 1.0), tag=tag,
                                    texts=[Text(0.5, 0.5, text, halign="center", valign="middle",
                                                edgecolor=(0.0, 0.0, 0.0),
                                                backgroundcolor=(0.9, 0.9, 0.9))]))
        else:
            panels, nrows, ncols = [], 1, 1
        self._spec = FigureSpec(self.instruction, nrows, ncols, panels, on_click=self.click)
        return self._spec

    # -- the clicks -----------------------------------------------------------------------------
    def tile_at(self, x, y):
        """The 1-based slice number of the montage tile under a click at display coordinates
        (``x`` column, ``y`` row, pixel centres at integers), or None over a gap or beyond the last
        tile (MATLAB: a click outside every image has no tag, and the wait goes on)."""
        geo = self._geo
        px, py = int(math.floor(x + 0.5)), int(math.floor(y + 0.5))
        if px < 1 or py < 1:
            return None
        c, ix = divmod(px - 1, geo["cell_w"])
        r, iy = divmod(py - 1, geo["cell_h"])
        if ix >= geo["tw"] or iy >= geo["th"] or c >= geo["n"] or r >= geo["m"]:
            return None
        num = r * geo["n"] + c + 1
        n_tiles = (self.n_images if self.stage != "confirm"
                   else int(self.crop[1, self.slice_dim] - self.crop[0, self.slice_dim] + 1))
        return num if num <= n_tiles else None

    def click(self, panel_index, x, y, modifiers=()):
        """The figure's click handler: the next step's spec, or None for a click that does
        nothing (a gap, or the wrong panel)."""
        if self.finished or self._spec is None or not 0 <= panel_index < len(self._spec.panels):
            return None
        tag = self._spec.panels[panel_index].tag
        st = self.stage
        if st in ("first", "last", "image") and tag == "montage":
            tile = self.tile_at(x, y)
            if tile is None:
                return None
            if st == "first":
                self.first, self.stage = tile, "last"
            elif st == "last":
                if tile > self.first:
                    self.last = tile
                else:                                   # (the second click is before the first)
                    self.last, self.first = self.first, tile
                self.stage = "image"
            else:
                self.slice_num, self.stage = tile, "corners"
                self.corners = []
            return self.spec()
        if st == "corners" and tag == "slice":
            self.corners.append((float(x), float(y)))
            if len(self.corners) == 2:
                xs, ys = zip(*self.corners)
                self.crop = crop_region(self.dims, self.slice_dim, self.first, self.last, xs, ys)
                self.stage = "confirm"
            return self.spec()
        if st == "confirm" and tag in ("yes", "no", "cancel"):
            if tag == "yes":
                self._finish(self.crop)
                return None
            if tag == "no":
                mlr.disp("Repeating crop")
                self._reset()
                return self.spec()
            mlr.disp("Crop aborted")
            self._finish(np.array([[1.0, 1.0, 1.0], [float(d) for d in self.dims]]))
            return None
        return None

    # -- the ends -------------------------------------------------------------------------------
    def _finish(self, crop):
        if self.finished:
            return
        self.finished = True
        self.stage = "done"
        self.result = None if crop is None else np.array(crop, dtype=float)
        handle, self.handle = self.handle, None
        if handle is not None and not handle.closed:
            handle.close()                       # (its on_close finds the selector finished)
        if self.on_done is not None:
            self.on_done(self.result)

    def start(self):
        """Show the first step in the named window; returns the figure's handle. Closing the window
        ends the selection with no result."""
        self.handle = mlr.ui.show_figure(self.spec(), name=WINDOW_NAME)
        self.handle.on_close(lambda: self._finish(None))
        return self.handle

    def close(self):
        """End the selection without a result (the dialog it belongs to ended)."""
        self._finish(None)


def select_crop_region(volume, on_done=None, **kwargs):
    """``cropRegion = selectCropRegion(volume)`` without the wait: shows the first step and
    returns the :class:`CropSelector`; the region goes to ``on_done`` when the user is done."""
    if volume is None or np.size(volume) == 0:
        mlr.warn("(selectCropRegion) The source volume is empty")
        if on_done is not None:
            on_done(None)
        return None
    sel = CropSelector(volume, on_done=on_done, **kwargs)
    sel.start()
    return sel
