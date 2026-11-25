"""Plots > Display EPI Images (``Plot/mlrDisplayEPI.m``): a modeless dialog that browses the EPI
images of the view's group -- or of a volume or a NIfTI file -- one slice and frame at a time,
or every slice, every frame or every scan at once as a montage, with movies over scans, slices
or frames and a preview of the scan2scan warping that averageTSeries / concatTSeries apply.

:func:`mlr_display_epi` is ``mlrDisplayEPI(v, groupNum)`` / ``mlrDisplayEPI(data)`` /
``mlrDisplayEPI(filename)``; :class:`EpiDisplay` holds what MATLAB keeps in the global
``gMLRDisplayEPI`` and has its callbacks: :meth:`EpiDisplay.dialog_callback`
(mlrDisplayEPICallback with mlrDisplayEPIdeselectAll's rules between the display-all boxes),
:meth:`~EpiDisplay.animate` (mlrDisplayEPIAnimate), :meth:`~EpiDisplay.show_header`
(mlrDisplayEPINiftiHeader) and :meth:`~EpiDisplay.close` (mlrDisplayEPIClose).
:meth:`EpiDisplay.compose` is mlrDisplayEPIDispImage without the drawing -- the numbers on the
screen: the image read (only the slices and frames shown, never the whole series), clipped where
MATLAB's 100-bin histogram has more than 1/1000 of the pixels (:func:`epi_clip`), scaled to
0-255 and shown with ``image`` and gray(256), several slices, frames or scans as a montage
(:func:`montage`). Composed images are kept in a cache bounded by count (mrCache's 1000) and by
memory (:data:`CACHE_BYTES`).

The figure is the named window 'mlrDisplayEPI' (mlrSmartfig); a movie redraws it with
``drawnow`` (FigureHandle.update), which lets the dialog's buttons stop it, and stops when the
window or the dialog closes.
"""

from __future__ import annotations

import collections
import math
import os
import time

import numpy as np

from ..core.mlr import mlr
from ..core.prefs import get_pref
from ..core.view import View, view_get, view_set
from ..io.matfile import is_empty
from .figure import FigureSpec, Image, Panel

__all__ = ["mlr_display_epi", "display_epi_command", "EpiDisplay", "ImageCache", "hist_counts",
           "epi_clip", "montage", "matlab_squeeze", "nifti_header_text", "epi_title",
           "MAX_FRAMES_AT_ONCE", "CACHE_ENTRIES", "CACHE_BYTES", "WINDOW"]

#: mlrDisplayEPI's maxFramesAtOnce: 'displayAllFrames' is offered only when every scan has
#: fewer frames.
MAX_FRAMES_AT_ONCE = 500
#: mrCache('init', 1000): composed images kept ...
CACHE_ENTRIES = 1000
#: ... and at most this many bytes of them (MATLAB's cache has no memory bound; a montage of
#: all 168 frames of a 7T slice is 19 MB).
CACHE_BYTES = 256 * 2 ** 20
#: The named window (mlrSmartfig('mlrDisplayEPI')).
WINDOW = "mlrDisplayEPI"
#: mlrDisplayEPIAnimate's pause(.02) between frames.
FRAME_PAUSE = 0.02

_SWAP_XY = np.array([[0.0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
_OPEN_DISPLAY = None            # the display shown (MATLAB's single global gMLRDisplayEPI)


# ==============================================================================================
# MATLAB pieces
# ==============================================================================================
def hist_counts(y, nbins=100):
    """MATLAB's ``[cnt, centers] = hist(y, nbins)``: ``nbins`` equal bins between the finite
    minimum and maximum (a constant y gets bins of width 1 around it), counted the way hist.m
    does -- on the edges shifted up by ``eps(edge)``, so a value on an interior edge falls into
    the bin below ("( ] instead of [ )"), the minimum into the first bin and the maximum into the
    last; NaNs are not counted."""
    y = np.ravel(np.asarray(y, dtype=float), order="F")
    vals = y[~np.isnan(y)]
    miny, maxy = (vals.min(), vals.max()) if vals.size else (np.nan, np.nan)
    if miny == maxy:
        miny = miny - math.floor(nbins / 2) - 0.5
        maxy = maxy + math.ceil(nbins / 2) - 0.5
    with np.errstate(invalid="ignore", over="ignore"):
        binwidth = (maxy - miny) / nbins
        xx = miny + binwidth * np.arange(nbins + 1, dtype=float)
        xx[-1] = maxy
        centers = xx[:-1] + binwidth / 2
        edges = xx + np.spacing(np.abs(xx))          # bins = xx + eps(xx)
    if vals.size == 0 or not np.all(np.isfinite(edges)):
        return np.zeros(nbins, dtype=np.int64), centers
    k = np.clip(np.searchsorted(edges, vals, side="right"), 1, nbins)
    return np.bincount(k - 1, minlength=nbins), centers


def epi_clip(img):
    """mlrDisplayEPIDispImage's 'sensible clipping value' and conversion: the centres of the
    first and last of hist's 100 bins holding more than numel/1000 of the values (0 and 0 if
    none), the image clipped to them and -- if they differ -- scaled to 0-255. NaNs stay NaN.
    Returns ``(image, clip_min, clip_max)``."""
    img = np.asarray(img, dtype=float)
    thresh = img.size / 1000
    cnt, val = hist_counts(img, 100)
    good = np.flatnonzero(cnt > thresh)
    if good.size == 0:
        lo = hi = 0.0
    else:
        lo, hi = float(val[good.min()]), float(val[good.max()])
    out = img.copy()
    with np.errstate(invalid="ignore"):
        out[out < lo] = lo
        out[out > hi] = hi
    if hi - lo > 0:
        out = 255 * (out - lo) / (hi - lo)
    return out, lo, hi


def montage(img):
    """mlrDisplayEPIDispImage's 'giant image with all the slices': the planes of a rows x cols x
    n image tiled into a ceil(sqrt(n)) x ceil(sqrt(n)) grid, row by row; the tiles left over are
    0. A 2-D image is returned as it is."""
    img = np.asarray(img, dtype=float)
    if img.ndim < 3 or img.shape[2] <= 1:
        return img.reshape(img.shape[0], -1) if img.ndim >= 2 else img
    n = img.shape[2]
    nrows = int(math.ceil(math.sqrt(n)))
    ncols = nrows
    height, width = img.shape[0], img.shape[1]
    out = np.zeros((height * nrows, width * ncols))
    k = 0
    for i in range(nrows):
        for j in range(ncols):
            if k >= n:
                break
            out[i * height:(i + 1) * height, j * width:(j + 1) * width] = img[:, :, k]
            k += 1
    return out


def matlab_squeeze(a):
    """MATLAB's ``squeeze``: the dimensions of length 1 removed from an array of more than two
    dimensions, the result at least 2-D (a lone column stays a column)."""
    a = np.asarray(a)
    if a.ndim <= 2:
        return a
    shape = [d for d in a.shape if d != 1]
    if len(shape) == 0:
        shape = [1, 1]
    elif len(shape) == 1:
        shape = [shape[0], 1]
    return a.reshape(shape, order="F")


def _fmt_i(x) -> str:
    """MATLAB's ``sprintf('%i', x)``: an integer as it is, any other value in %e notation."""
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return "%d" % int(x) if x == int(x) else "%e" % x


def nifti_header_text(hdr) -> str:
    """mlrDisplayEPINiftiHeader: the dimensions, the voxel sizes (with MATLAB's ``%i``, so a
    voxel size of 2.5 reads 2.500000e+00), the qform and sform matrices and their codes, line by
    line as MATLAB's disp prints them."""
    dim = np.ravel(np.asarray(hdr.dim, dtype=float))
    pixdim = np.ravel(np.asarray(hdr.pixdim, dtype=float))
    n = int(dim[0])
    lines = ["dim:" + "".join("%s " % _fmt_i(dim[i + 1]) for i in range(n)),
             "pixdim:" + "".join("%s " % _fmt_i(pixdim[i + 1]) for i in range(n))]
    for name in ("qform", "sform"):
        m = np.asarray(hdr[name + "44"], dtype=float).reshape(4, 4)
        lines.append("++++++++++++++++++++++++++ %s ++++++++++++++++++++++++++" % name)
        lines += ["%f\t%f\t%f\t%f" % tuple(m[r]) for r in range(4)]
        lines.append("%sCode: %s" % (name, _fmt_i(np.ravel(hdr[name + "_code"])[0])))
    return "\n".join(lines)


def epi_title(scan, slice_num, n_slices, frame, n_frames, all_slices) -> str:
    """The figure's title: 'Scan: <s> slice <z>/<n> frame <f>/<n>' (slice '1:<n>' with all
    slices shown)."""
    if all_slices:
        return "Scan: %i slice 1:%i frame %i/%i" % (scan, n_slices, frame, n_frames)
    return "Scan: %i slice %i/%i frame %i/%i" % (scan, slice_num, n_slices, frame, n_frames)


class ImageCache:
    """mrCache('init', n) for composed images, also bounded in memory: ``find(key)`` returns the
    image stored under ``key`` (and makes it the most recently used) or None; ``add(key, img)``
    stores it, dropping the least recently used images while there are ``n`` of them or more
    than ``max_bytes`` together (an image larger than ``max_bytes`` is not kept). The images are
    made read-only."""

    def __init__(self, n=CACHE_ENTRIES, max_bytes=CACHE_BYTES):
        self.n = int(n)
        self.max_bytes = int(max_bytes)
        self._items = collections.OrderedDict()
        self.nbytes = 0

    def __len__(self):
        return len(self._items)

    def __contains__(self, key):
        return key in self._items

    def find(self, key):
        if key not in self._items:
            return None
        self._items.move_to_end(key)
        return self._items[key]

    def add(self, key, img):
        if key in self._items:
            self.nbytes -= self._items.pop(key).nbytes
        size = int(np.asarray(img).nbytes)
        if self.n < 1 or size > self.max_bytes:
            return
        while self._items and (len(self._items) >= self.n or self.nbytes + size > self.max_bytes):
            _, old = self._items.popitem(last=False)
            self.nbytes -= old.nbytes
        img = np.asarray(img)
        img.flags.writeable = False
        self._items[key] = img
        self.nbytes += size

    def clear(self):
        self._items.clear()
        self.nbytes = 0


# ==============================================================================================
# where the images come from
# ==============================================================================================
class _Source:
    """What mlrDisplayEPI reads from: the scans' numbers of slices and frames, the dialog's
    title and rows, and :meth:`read` (x, y, the slices and frames asked for)."""
    passed_volume = True
    descriptions: list = []
    needs_warping = False
    hdr = None
    title = "Displaying passed in volume"
    current_scan = 1
    current_slice = 1

    def read(self, scan, slices, frames):
        raise NotImplementedError


def _as4(a):
    a = np.asarray(a)
    while a.ndim < 4:
        a = a[..., None]
    return a


class _ArraySource(_Source):
    """A passed-in volume (x, y, z, t), indexed where the images are needed."""

    def __init__(self, data):
        self.data = np.asarray(data)
        if self.data.ndim < 2 or self.data.ndim > 4:
            raise ValueError(f"(mlrDisplayEPI) a volume is 2-, 3- or 4-D, got shape "
                             f"{self.data.shape}")
        d = _as4(self.data)
        self.n_scans = 1
        self.n_slices = [int(d.shape[2])]
        self.n_frames = [int(d.shape[3])]

    def read(self, scan, slices, frames):
        d = _as4(self.data)
        return np.asarray(d[:, :, slices[0] - 1:slices[1], frames[0] - 1:frames[1]],
                          dtype=float)


class _FileSource(_ArraySource):
    """A NIfTI file: its header, and its slices and frames read when needed (MATLAB reads the
    whole file with mlrImageReadNifti)."""

    def __init__(self, path):
        from ..io.nifti import read_header
        self.path = path
        self.hdr = read_header(path)
        dim = np.ravel(np.asarray(self.hdr.dim, dtype=float)).astype(int)
        nd = int(dim[0])
        size = [int(dim[i + 1]) if i < nd else 1 for i in range(4)]
        size = [s if s > 0 else 1 for s in size]
        self.shape = tuple(size)
        self.n_scans = 1
        self.n_slices = [size[2]]
        self.n_frames = [size[3]]

    def read(self, scan, slices, frames):
        from ..io.nifti import read_nifti
        data, _ = read_nifti(self.path, [None, None, list(slices), list(frames)], "double",
                             hdr=self.hdr)
        n = (self.shape[0], self.shape[1], slices[1] - slices[0] + 1, frames[1] - frames[0] + 1)
        return np.asarray(data, dtype=float).reshape(n, order="F")


class _ViewSource(_Source):
    """The scans of a view's group (fixed when the display opens: MATLAB keeps a copy of the
    view), read with loadTSeries' checks, only the slices and frames shown."""
    passed_volume = False

    def __init__(self, v, group_num):
        self.v = v
        self.group_num = int(group_num)
        g = self.group_num
        self.n_scans = int(view_get(v, "nScans", g) or 0)
        self.n_slices = [int(view_get(v, "nSlices", s, g)) for s in range(1, self.n_scans + 1)]
        self.n_frames = [int(view_get(v, "nFrames", s, g)) for s in range(1, self.n_scans + 1)]
        self.descriptions = [view_get(v, "description", s, g) for s in range(1, self.n_scans + 1)]
        self.needs_warping = any(
            not np.array_equal(np.asarray(view_get(v, "scan2scan", 1, g, s, g), dtype=float),
                               np.eye(4)) for s in range(1, self.n_scans + 1))
        cur = view_get(v, "currentScan")
        self.current_scan = 1 if is_empty(cur) else int(cur)
        cs = view_get(v, "curSlice")
        self.current_slice = 1 if is_empty(cs) else int(cs)
        self.title = "EPI images for %s" % view_get(v, "groupName", g)
        self.precision = get_pref("defaultPrecision") or "double"

    def _read(self, scan, slices, frames):
        from ..io.tseries import read_tseries
        g = self.group_num
        return read_tseries(view_get(self.v, "tseriesPathStr", scan, g), slices, frames,
                            precision=self.precision,
                            nslices=view_get(self.v, "nSlices", scan, g),
                            nframes=view_get(self.v, "nFrames", scan, g))

    def read(self, scan, slices, frames):
        dims = np.ravel(view_get(self.v, "dims", scan, self.group_num)).astype(int)
        data = self._read(scan, list(slices), list(frames))
        n = (int(dims[0]), int(dims[1]), slices[1] - slices[0] + 1, frames[1] - frames[0] + 1)
        return np.asarray(data, dtype=float).reshape(n, order="F")

    def read_volume(self, scan, frame):
        """loadTSeries(v, scan, [], frame): every slice of one frame."""
        dims = np.ravel(view_get(self.v, "dims", scan, self.group_num)).astype(int)
        data = self._read(scan, None, int(frame))
        return np.asarray(data, dtype=float).reshape(tuple(int(x) for x in dims[:3]), order="F")

    def scan2scan(self, from_scan, to_scan):
        g = self.group_num
        return np.asarray(view_get(self.v, "scan2scan", from_scan, g, to_scan, g), dtype=float)

    def scan_dims(self, scan):
        return np.ravel(np.asarray(view_get(self.v, "scanDims", scan, self.group_num),
                                   dtype=float))


# ==============================================================================================
# the display
# ==============================================================================================
# mlrDisplayEPIdeselectAll: the callbackArg of each parameter that has one
_DESELECT = (("scanNum", "scan"), ("displayAllScans", "allExceptScan"), ("sliceNum", "slice"),
             ("displayAllSlices", "allExceptSlice"), ("frameNum", "frame"),
             ("displayAllFrames", "allExceptFrame"))


def _same(a, b) -> bool:
    try:
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    except Exception:  # noqa: BLE001
        return a == b


def deselect(what, params) -> dict:
    """mlrDisplayEPIdeselectAll's rules: a new slice untick 'displayAllSlices'; ticking (or
    unticking) one display-all box unticks the other two; a new frame or scan unticks its own
    box. Returns the new params (the boxes that do not exist are left alone)."""
    p = dict(params)

    def off(name, always=False):
        if always or name in p:
            p[name] = 0
    if what == "slice":
        off("displayAllSlices", True)
    elif what == "allExceptSlice":
        off("displayAllFrames")
        off("displayAllScans")
    elif what == "frame":
        off("displayAllFrames")
    elif what == "allExceptFrame":
        off("displayAllScans")
        off("displayAllSlices", True)
    elif what == "scan":
        off("displayAllScans")
    elif what == "allExceptScan":
        off("displayAllFrames")
        off("displayAllSlices", True)
    return p


def _grow_assign(img, k, plane, nscans):
    """``epiImage(:,:,k) = plane`` with MATLAB's growth (missing planes are 0)."""
    if img.ndim == 2:
        img = img[:, :, None]
    if img.shape[2] < k:
        img = np.concatenate([img, np.zeros(img.shape[:2] + (k - img.shape[2],))], axis=2)
    img = img.copy()
    img[:, :, k - 1] = plane
    return img


class EpiDisplay:
    """mlrDisplayEPI's state (the global gMLRDisplayEPI) and callbacks, for one display.

    ``params`` holds the dialog's values as last applied; :meth:`show` opens the dialog and
    draws the first image. Tests and scripts drive it with :meth:`dialog_callback` (what an
    edit in the dialog does), :meth:`animate`, :meth:`compose` (the image and title for given
    params) and :meth:`close`; ``handle`` is the figure's handle (core/ui.py FigureHandle)."""

    def __init__(self, source, *, view=None, delete_view_at_end=False, cache_entries=CACHE_ENTRIES,
                 cache_bytes=CACHE_BYTES):
        self.src = source
        self.view = view
        self.delete_view_at_end = bool(delete_view_at_end)
        self.cache = ImageCache(cache_entries, cache_bytes)
        self.interp_method = get_pref("interpMethod") or "nearest"
        self.animating = False
        self.stop_animating = False
        self.handle = None
        self.dialog = None
        self.closed = False
        self.pause = time.sleep           # mlrDisplayEPIAnimate's pause(.02) (tests replace it)
        self.params = self.defaults()

    # -- the dialog ---------------------------------------------------------------------------
    @property
    def max_frames(self) -> int:
        return max(self.src.n_frames)

    @property
    def max_slices(self) -> int:
        return max(self.src.n_slices)

    @property
    def offers_all_frames(self) -> bool:
        """``all(nFrames < maxFramesAtOnce)``: the displayAllFrames box is offered."""
        return all(n < MAX_FRAMES_AT_ONCE for n in self.src.n_frames)

    def params_info(self) -> list:
        """mlrDisplayEPI's paramsInfo (the parameters' own deselect callbacks are applied by
        :meth:`dialog_callback`; scanDescription follows scanNum there too)."""
        src = self.src
        info = []
        if not src.passed_volume:
            info += [["scanNum", float(src.current_scan), "minmax=[1 %i]" % src.n_scans,
                      "incdec=[-1 1]", "round=1", "Choose scan to view"],
                     ["scanDescription", self._description(src.current_scan), "editable=0",
                      "type=string", "Description for scan"],
                     ["scanNumMovie", 0, "type=pushbutton", "buttonString=Animate over scans",
                      "callback", self.animate, "passParams=1", "callbackArg", "scanNum",
                      "Press to animate over scans"],
                     ["displayAllScans", 0, "type=checkbox",
                      "Click to display all scans at once"]]
        else:
            info.append(["scanNum", 1.0, "editable=0"])
        info += [["sliceNum", float(src.current_slice), "minmax=[1 %i]" % self.max_slices,
                  "incdec=[-1 1]", "round=1", "Choose slice number to view"],
                 ["sliceNumMovie", 0, "type=pushbutton", "buttonString=Animate over slices",
                  "callback", self.animate, "passParams=1", "callbackArg", "sliceNum",
                  "Press to animate over slices"],
                 ["displayAllSlices", 0, "type=checkbox", "Click to display all slices at once"],
                 ["frameNum", 1.0, "minmax=[1 %i]" % self.max_frames, "incdec=[-1 1]",
                  "round=1", "Choose frame to view"],
                 ["frameNumMovie", 0, "type=pushbutton", "buttonString=Animate over frames",
                  "callback", self.animate, "passParams=1", "callbackArg", "frameNum",
                  "Press to animate over frames"]]
        if self.offers_all_frames:
            info.append(["displayAllFrames", 0, "type=checkbox",
                         "Click to display all frames at once"])
        if src.needs_warping:
            info += [["warp", 0, "type=checkbox",
                      "Apply warping implied by scan2scan transform to each image. This allows "
                      "you to preview what will happen when you apply warping in "
                      "averageTSeries or concatTSeries"],
                     ["warpBaseScan", 1.0, "minmax=[1 %i]" % src.n_scans, "incdec=[-1 1]",
                      "Choose which scan you want to warp the images to", "contingent=warp"]]
        if src.hdr is not None:
            info.append(["displayNifitHdr", 0, "type=pushbutton",
                         "buttonString=Display nifti header", "callback", self.show_header])
        return info

    def defaults(self) -> dict:
        """The dialog's values when it opens (what mrParamsDialog returns to mlrDisplayEPI)."""
        out = {}
        for row in self.params_info():
            name, value = row[0], row[1]
            if "type=pushbutton" in row or "type=checkbox" in row:
                out[name] = 0
            else:
                out[name] = value
        return out

    def _description(self, scan):
        d = self.src.descriptions
        return str(d[int(scan) - 1]) if 1 <= int(scan) <= len(d) else ""

    def _set_dialog(self, params):
        """mrParamsSet: show ``params`` in the dialog (no callback)."""
        d = self.dialog
        if d is None:
            return
        try:
            d.set_values(params)
        except RuntimeError:             # (the dialog's Qt object is gone)
            self.dialog = None

    # -- showing ------------------------------------------------------------------------------
    def show(self):
        """Open the dialog (modeless, mlrDisplayEPICallback after each edit, OK =
        mlrDisplayEPIClose) and draw the first image. A display already open is closed first:
        MATLAB keeps one (the global gMLRDisplayEPI; a second call takes over the first's
        dialog). Returns self."""
        global _OPEN_DISPLAY
        previous, _OPEN_DISPLAY = _OPEN_DISPLAY, self
        if previous is not None and previous is not self:
            previous.close()
        self.dialog = mlr.ui.params_dialog(self.src.title, self.params_info(), self.params,
                                           callback=self.dialog_callback,
                                           ok_callback=lambda p=None: self.close(),
                                           cancel_callback=self.close)
        try:
            self.draw(self.params)
        except Exception:
            self.close()                 # (e.g. the scan's file is missing: no dialog left open)
            raise
        return self

    def dialog_callback(self, params):
        """An edit in the dialog: mlrDisplayEPICallback -- a running movie stops -- after the
        edited parameter's mlrDisplayEPIdeselectAll (the display-all boxes it unticks are
        unticked in the dialog too), then the image is drawn. (MATLAB first draws once with the
        boxes as edited -- with two ticked, the whole series -- and then again after unticking;
        only the second drawing is made here.)"""
        if self.closed:
            return None
        if self.animating:
            self.stop_animating = True
        edited = [what for name, what in _DESELECT
                  if name in params and not _same(params[name], self.params.get(name))]
        new = dict(params)
        for what in edited:
            new = deselect(what, new)
        if not self.src.passed_volume and not _same(new.get("scanNum"),
                                                    self.params.get("scanNum")):
            new["scanDescription"] = self._description(new["scanNum"])   # group=scanNum
        if any(not _same(new.get(k), params.get(k)) for k in new):
            self._set_dialog(new)
        self.params = new
        self.draw(new)
        return None

    def animate(self, kind, params=None):
        """mlrDisplayEPIAnimate (the Animate buttons): step ``kind`` -- 'scanNum', 'sliceNum'
        or 'frameNum' -- through its values from the current one, round and round, drawing each
        with drawnow and pausing 20 ms, until the button is pressed again, another edit is
        made, or the window or the dialog closes. A press while a movie runs stops it."""
        if self.animating:
            self.stop_animating = True
            return None
        if self.closed:
            return None
        self.animating, self.stop_animating = True, False
        p = dict(self.params if params is None else params)
        try:
            scan = int(p["scanNum"])
            if kind == "scanNum":
                n = self.src.n_scans
                if "displayAllScans" in p:
                    p["displayAllScans"] = 0
                    self._set_dialog(p)
            elif kind == "sliceNum":
                p["displayAllSlices"] = 0
                self._set_dialog(p)
                n = self.src.n_slices[scan - 1]
            elif kind == "frameNum":
                if "displayAllFrames" in p:
                    p["displayAllFrames"] = 0
                    self._set_dialog(p)
                n = self.src.n_frames[scan - 1]
            else:
                raise ValueError(f"(mlrDisplayEPI) cannot animate over {kind!r}")
            i = int(p[kind])
            while not self.stop_animating:
                p[kind] = float(i)
                if kind == "scanNum" and not self.src.passed_volume:
                    p["scanDescription"] = self._description(i)
                self._set_dialog(p)
                self.params = dict(p)
                if not self.draw(p, drawnow=True, reopen=False):
                    break                # the window (or the dialog) closed
                if self.stop_animating:
                    break
                self.pause(FRAME_PAUSE)
                i = (i % n) + 1
        finally:
            self.animating = False
        return None

    def show_header(self, *args):
        """mlrDisplayEPINiftiHeader (the 'Display nifti header' button of a file's display):
        the header's dimensions, voxel sizes, qform and sform in a text window. Returns the
        text."""
        if self.src.hdr is None:
            return None
        text = nifti_header_text(self.src.hdr)
        mlr.ui.text_window(text, title="Nifti header: %s" % os.path.basename(
            getattr(self.src, "path", "") or ""))
        return text

    def _figure_closed(self):
        """The window went (closed by the user, or replaced): a movie stops. The dialog stays;
        its next edit opens the window again (MATLAB's ``figure(fignum)``)."""
        self.handle = None
        self.stop_animating = True

    def close(self, *args):
        """mlrDisplayEPIClose (the dialog's OK; also its Cancel and close box): a movie stops,
        a view the display opened itself is deleted, the cache is emptied, the window and the
        dialog close."""
        if self.closed:
            return
        self.closed = True
        self.stop_animating = True
        global _OPEN_DISPLAY
        if _OPEN_DISPLAY is self:
            _OPEN_DISPLAY = None
        if self.delete_view_at_end and self.view is not None:
            from ..core.view import delete_view
            n = self.view.view_num
            if 1 <= n <= len(mlr.views) and mlr.views[n - 1] is self.view:   # (still open)
                delete_view(self.view)
        self.view = None
        self.cache.clear()
        h, self.handle = self.handle, None
        if h is not None:
            h.close()
        d, self.dialog = self.dialog, None
        if d is not None:
            try:
                d.close()
            except RuntimeError:
                pass

    # -- the image (mlrDisplayEPIDispImage) ---------------------------------------------------
    def compose(self, params):
        """mlrDisplayEPIDispImage's numbers for ``params``: ``(image, title)`` -- the 0-255
        image shown with ``image`` and gray(256) (a montage for several slices, frames or
        scans) and the title. Uses and fills the cache."""
        p = dict(params)
        warp = bool(p.get("warp", 0))
        scan = int(p["scanNum"])
        n_frames = self.src.n_frames[scan - 1]
        n_slices = self.src.n_slices[scan - 1]
        frame = min(int(p["frameNum"]), n_frames)
        slice_num = min(int(p["sliceNum"]), n_slices)
        all_slices = bool(p.get("displayAllSlices", 0))
        slices = (1, n_slices) if all_slices else (slice_num, slice_num)
        all_frames = bool(p.get("displayAllFrames", 0)) if "displayAllFrames" in p else False
        frames = (1, n_frames) if all_frames else (frame, frame)
        all_scans = bool(p.get("displayAllScans", 0)) if "displayAllScans" in p else None
        key = (scan, slices, frames, int(p["warpBaseScan"]) if warp else None, all_scans)
        img = self.cache.find(key)
        if img is None:
            img = self._load(scan, slices, frames, frame, all_slices, warp, bool(all_scans),
                             int(p.get("warpBaseScan", 1)))
            img, _, _ = epi_clip(img)
            self.cache.add(key, img)
        if img.ndim == 3 and img.shape[2] > 1:
            img = montage(img)
        elif img.ndim == 3:
            img = img[:, :, 0]
        return img, epi_title(scan, slice_num, n_slices, frame, n_frames, all_slices)

    def _load(self, scan, slices, frames, frame, all_slices, warp, all_scans, warp_base):
        src = self.src
        if src.passed_volume:
            return matlab_squeeze(src.read(scan, slices, frames))
        if warp:
            m = src.scan2scan(warp_base, scan)
            if not np.array_equal(m, np.eye(4)):
                dims = src.scan_dims(warp_base)
                if all_slices:
                    slices = (slices[0], int(dims[2]))
                vol = src.read_volume(scan, frame)
                M = _SWAP_XY @ m @ _SWAP_XY           # warpAffine3 works in yx, not xy
                for r in range(4):
                    mlr.disp("[%0.2f %0.2f %0.2f %0.2f]" % tuple(M[r]))
                mlr.disp("Warping scan %i to match scan %i with transformation using %s"
                         % (scan, warp_base, self.interp_method))
                from ..analysis.registration import warp_affine3
                vol = warp_affine3(vol, M, np.nan, 0, self.interp_method,
                                   tuple(int(x) for x in dims[:3]))
                return vol[:, :, slices[0] - 1:slices[1]]
            return matlab_squeeze(src.read(scan, slices, frames))
        if all_scans:
            return self._all_scans(slices[0], frames[0])
        return matlab_squeeze(src.read(scan, slices, frames))

    def _all_scans(self, slice_num, frame):
        """displayAllScans: slice ``slice_num`` of frame ``frame`` of every scan that has them,
        as planes (scans of other sizes padded with NaN, as MATLAB does)."""
        src = self.src
        n = src.n_scans
        img = None
        for s in range(1, n + 1):
            if not (src.n_slices[s - 1] >= slice_num and src.n_frames[s - 1] >= frame):
                continue
            this = matlab_squeeze(src.read(s, (slice_num, slice_num), (frame, frame)))
            size = img.shape if img is not None else (0, 0)
            if s == 1:
                img = this
            elif any(a > b for a, b in zip(this.shape[:2], size[:2])):
                big = np.full(this.shape[:2] + (n,), np.nan)
                old = img if img is not None else np.zeros((0, 0))
                old = old[:, :, None] if old.ndim == 2 else old
                k = min(old.shape[2], s - 1)
                big[:size[0], :size[1], :k] = old[:size[0], :size[1], :k]
                big[:, :, s - 1] = this
                img = big
            elif any(a < b for a, b in zip(this.shape[:2], size[:2])):
                # (MATLAB writes epiImage(...,scnaNum) here: an undefined variable)
                img = _grow_assign(img, s, np.nan, n)
                img[:this.shape[0], :this.shape[1], s - 1] = this
            else:
                img = _grow_assign(img, s, this, n)
        return np.zeros((1, 1)) if img is None else img

    def figure_spec(self, params) -> FigureSpec:
        """The figure for ``params``: the image (``image`` with gray(256), ``axis equal; axis
        tight; axis off``) and its title."""
        img, title = self.compose(params)
        return FigureSpec(self.src.title, 1, 1, [
            Panel(0, 0, title=title, image=Image(img, cmap="gray", direct=True), equal=True,
                  axis_off=True, tag="epi")])

    def draw(self, params, *, drawnow=False, reopen=True) -> bool:
        """Draw the image for ``params`` in the window (``figure(gMLRDisplayEPI.fignum)``: a
        window closed meanwhile is opened again unless ``reopen`` is False). Returns False when
        nothing could be drawn (closed)."""
        if self.closed:
            return False
        spec = self.figure_spec(params)
        if self.handle is None or self.handle.closed:
            if not reopen:
                return False
            self.handle = mlr.ui.show_figure(spec, name=WINDOW)
            self.handle.on_close(self._figure_closed)
            return True
        return self.handle.update(spec, drawnow=drawnow)


# ==============================================================================================
# the function and the menu item
# ==============================================================================================
def _open_file(name):
    """``setext(v,'hdr')`` and mlrIsFile, as MATLAB -- and the name itself when that is a file
    (MATLAB's setext turns 'x.nii' into 'x.hdr' and gives up)."""
    base, ext = os.path.splitext(name)
    for candidate in (base + ".hdr", name, base + ".nii"):
        if os.path.isfile(candidate):
            return candidate
    return None


def mlr_display_epi(v=None, group_num=None, *, show=True, cache_entries=CACHE_ENTRIES,
                    cache_bytes=CACHE_BYTES):
    """``mlrDisplayEPI(v, groupNum)``, ``mlrDisplayEPI(data)`` or ``mlrDisplayEPI(filename)``:
    the EPI images of the view's group (``group_num``: the view is switched to it first, as
    MATLAB's viewSet does; no view: one is opened on the current session and deleted when the
    display closes), of a volume (x, y, z, t array) or of a NIfTI file, in a modeless dialog and
    the 'mlrDisplayEPI' window. Returns the :class:`EpiDisplay` (shown unless ``show=False``),
    or None after MATLAB's message when the argument is not usable."""
    delete_at_end = False
    if v is not None and not isinstance(v, View):
        if isinstance(v, (str, os.PathLike)):
            name = os.fspath(v)
            path = _open_file(name)
            if path is None:
                mlr.disp("(mlrDisplayEPI) Could not open file %s"
                         % (os.path.splitext(name)[0] + ".hdr"))
                return None
            source = _FileSource(path)
        elif isinstance(v, np.ndarray) and v.dtype.kind in "biuf":
            source = _ArraySource(v)
        else:
            mlr.disp("(mlrDisplayEPI) First argument must be a valid view, filename, or data")
            return None
        display = EpiDisplay(source, cache_entries=cache_entries, cache_bytes=cache_bytes)
    else:
        if v is None:
            from ..core.view import new_view
            v = new_view()
            if v is None:
                return None
            delete_at_end = True
        if group_num is not None and not is_empty(group_num):
            view_set(v, "curGroup", group_num)
        source = _ViewSource(v, view_get(v, "currentGroup"))
        if source.n_scans == 0:
            mlr.disp("(mlrDisplayEPI) No scans in group %s" % view_get(v, "groupName"))
            if delete_at_end:
                from ..core.view import delete_view
                delete_view(v)
            return None
        display = EpiDisplay(source, view=v, delete_view_at_end=delete_at_end,
                             cache_entries=cache_entries, cache_bytes=cache_bytes)
    return display.show() if show else display


def display_epi_command(v):
    """Plots > Display EPI Images (plotsDisplayEPIImages_Callback, mrLoadRetGUI.m:2624):
    mlrDisplayEPI(view)."""
    return mlr_display_epi(v)
