"""Edit > Scan > View in mlrVol (mrLoadRetGUI.m:2790 scanViewInMlrVolMenuItem_Callback ->
``mlrVol(v)``; mrUtilities/File/mlrImage/mlrVol.m): mrTools' volume viewer.

``mlrVol(v)`` shows the current scan's time series -- or ``mlrVol(filename)``, ``mlrVol(data)``,
``mlrVol(data, h)`` any image -- in three orthogonal views (sagittal, coronal, axial, chosen
from the qform and each shown in the neurological convention, as MATLAB's: the sagittal view
with the nose to the right, the coronal and axial views with the left hemisphere on the left;
the axes labelled 'left <- X -> right' ...; ``imageOrientation=1``: the array's own order, axes
X, Y, Z), each
slice clipped where fewer than ``clipPercent`` per cent of its voxels lie (a 1000-bin
histogram), scaled to 256 grey levels. A click moves the cursor (the three slices through the
voxel clicked), the mouse over a view shows the voxel's coordinates and value, the coordinate
fields step or type a coordinate -- the frame ('Volume') too --, their buttons animate over an
axis, and the extra coordinate fields show (and set) the voxel in another space: the image's
talairach, 'canonical magnet' or qform coordinates. The Controls dialog transforms the volume
(swap, flip, shift, rotate, crop -- mlrImageXform), reorients it (mlrImageOrient), sets the
clip, shows and edits the header and saves the volume. With two images, ``mlrVol(file1,
file2)``, the second is shown under the first and as a hot overlay on it, interpolated through
the alignment of their sforms (or qforms), which the Controls adjust by hand and save; a
scatter plot shows how the two volumes' values correlate.

The port follows the figure/dialog design of the other interactive plots (notes/05): the
three views are a :class:`~mrpytools.plot.figure.FigureSpec` (a row per volume) with click and
move handlers; MATLAB's uicontrols under the views -- the coordinate fields with their < >
buttons, the axis buttons that animate, the value, the extra coordinates, Controls and Close --
are a modeless dialog beside it ('mlrVol coordinates'); MATLAB's 'mlrVol Controls' dialog is
another modeless dialog. :class:`MlrVol` holds MATLAB's ``gVol{sysNum}`` with a method per
callback; all of it is Qt-free and works without a GUI (tests drive the methods).

The image is never held whole: each volume's data are frames (:class:`Frames`), read from the
file when shown (a 4-D series one frame at a time) and transformed frame by frame
(io/mlrimage.py :func:`~mrpytools.io.mlrimage.xform_plan`) -- MATLAB loads and transforms the
whole series as doubles (10 GB for the 7T concatenation).

MATLAB errors fixed (``matlab=True`` reproduces each; docs/differences.md, "View in mlrVol"):
the extra coordinates follow the header as it is transformed or edited (MATLAB keeps the
xforms of the header loaded, so after a flip or swap they give another voxel's coordinates);
'Canonical magnet' is the sform's coordinates, and not offered without an sform (MATLAB applies
the canonical volume's vol2mag to the image's voxels); shiftY and shiftZ shift Y and Z (MATLAB's
call shiftX with shiftX's value: nothing happens); every press of a transform button transforms
(MATLAB's first press after the Controls open reads the button's initial value 0 and does
nothing); a coordinate typed out of range restores that field (MATLAB writes the last
coordinate into the X field); the overlay slices are cached under the primary volume's
coordinate (MATLAB stores them under the second volume's, so going back to a voxel can show the
slices of another, and after a cache hit gives the second volume the first's coordinate); the
complex display applies to every volume; and mlrImageXform's errors (io/mlrimage.py
``xform_plan``). Not MATLAB's either way: a transformation stops an animation (MATLAB's loop
goes on with its own copy of the coordinate); Save volume / Save alignment never write over a
file an open display reads, and replace a file only once the new one is complete (MATLAB holds
the data in memory and writes in place).
"""

from __future__ import annotations

import collections
import itertools
import math
import os
import shutil
import tempfile
import time

import numpy as np

from .. import mlab
from ..core.mlr import mlr
from ..core.prefs import get_pref, set_pref
from ..core.xforms import shift_origin_xform
from ..io import mlrimage as mi
from ..io.matfile import MatStruct, is_empty
from .figure import BLACK, FigureSpec, Image, Panel, Trace

__all__ = ["mlr_vol", "view_in_mlrvol_command", "MlrVol", "Frames", "ArrayFrames",
           "NiftiFrames", "OpFrames", "ComplexFrames", "clip_image", "index_image",
           "matlab_squeeze", "apply_origin_xform", "get_vol2vol", "VIEW_LABELS",
           "COORD_NAMES", "CLIP_PERCENT", "COMPLEX_MODES", "open_displays"]

#: the views' names (dispVolume's viewLabel)
VIEW_LABELS = ("Sagittal", "Coronal", "Axial")
#: the coordinate fields' names (loadVolume's names; further dimensions are 'dim <i>')
COORD_NAMES = ("X", "Y", "Z", "Volume", "Receiver")
#: initSystem's clipPercent
CLIP_PERCENT = 0.2
#: dispComplex's choices
COMPLEX_MODES = ("magnitude", "phase", "fft2 magnitude", "fft2 phase", "fft3 magnitude",
                 "fft3 phase")
#: frames each volume keeps (the frame shown and one more)
FRAMES_KEPT = 2

_SYS_NUMS = itertools.count(1)          # MATLAB's sysNum: length(gVol)+1, never reused
_OPEN: dict = {}                        # sysNum -> the open display (MATLAB's global gVol)
_ONE_TIME_WARNINGS: set = set()         # oneTimeWarning's 'already shown' (per session)


def open_displays() -> list:
    """The mlrVol displays open now (MATLAB's non-empty ``gVol`` entries)."""
    return [d for d in _OPEN.values() if not d.closed]


# ==============================================================================================
# MATLAB pieces
# ==============================================================================================
def matlab_squeeze(a):
    """``squeeze(x)`` of what MATLAB's indexing gives: the trailing singleton dimensions dropped
    first (``data(x,:,:)`` of an nx x ny x 1 image is 1 x ny, a row), then the singleton
    dimensions of an array of more than two."""
    a = np.asarray(a)
    a = mlab.drop_trailing_singletons(a)
    if a.ndim <= 2:
        return a
    shape = [d for d in a.shape if d != 1]
    if not shape:
        shape = [1, 1]
    elif len(shape) == 1:
        shape = [shape[0], 1]
    return a.reshape(shape, order="F")


def _nanmin(a):
    a = np.asarray(a, dtype=float)
    f = a[~np.isnan(a)]
    return float(f.min()) if f.size else np.nan


def _nanmax(a):
    a = np.asarray(a, dtype=float)
    f = a[~np.isnan(a)]
    return float(f.max()) if f.size else np.nan


def clip_image(img, clip_percent):
    """mlrVol's clipImage: the image clipped to the centres of the first and last bins of its
    1000-bin histogram (MATLAB's hist) beyond which fewer than ``clip_percent`` per cent of the
    values lie (the minimum / maximum when there is none); unchanged unless the top exceeds the
    bottom. NaNs stay."""
    img = np.asarray(img, dtype=float)
    thresh = img.size * (float(clip_percent) / 100)
    cnt, val = mlab.hist(img, 1000)
    num = np.cumsum(cnt)
    k = np.flatnonzero(num < thresh)
    clip_min = float(val[k[-1]]) if k.size else _nanmin(img)
    num = np.cumsum(cnt[::-1])
    rval = val[::-1]
    k = np.flatnonzero(num < thresh)
    clip_max = float(rval[k[-1]]) if k.size else _nanmax(img)
    if clip_max > clip_min:
        img = img.copy()
        with np.errstate(invalid="ignore"):
            img[img < clip_min] = clip_min
            img[img > clip_max] = clip_max
    return img


def index_image(img, clip_percent):
    """prepareImageForDisplay's numbers: ``img`` clipped (:func:`clip_image`, unless
    ``clip_percent`` is 0), then ``ceil(256*(img-min)/(max-min))`` -- the colormap row (of
    gray(256)) each pixel is shown with, 0 for the minimum (shown as row 1), NaN where the image
    is NaN; a constant image other than 0 is all 256 (white), a constant 0 image all NaN."""
    s = np.asarray(img, dtype=float)
    if clip_percent:
        s = clip_image(s, clip_percent)
    mn, mx = _nanmin(s), _nanmax(s)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.ceil(256 * (s - mn) / (mx - mn))
    if mn == mx and mn != 0:              # isequal(min,max) && ~isequal(min,0)
        k = np.full(s.shape, 256.0)
    return k


def apply_origin_xform(xform):
    """mlrVol's applyOriginXform: ``inv(shiftOriginXform) * xform * shiftOriginXform`` -- a
    transform between 0-based voxel coordinates made one between MATLAB's 1-based indices."""
    s = shift_origin_xform()
    return np.linalg.inv(s) @ np.asarray(xform, dtype=float) @ s


def _minv(m):
    """MATLAB's ``inv``: for a singular matrix the warning and Inf (core/viewget_base_roi.py)."""
    try:
        return np.linalg.inv(np.asarray(m, dtype=float))
    except np.linalg.LinAlgError:
        mlr.disp("Warning: Matrix is singular to working precision.")
        return np.full((4, 4), np.inf)


def _isequal(a, b) -> bool:
    """MATLAB's ``isequal`` of two numeric vectors: same length, every element equal (NaN is
    not equal to NaN)."""
    a, b = np.ravel(np.asarray(a, dtype=float)), np.ravel(np.asarray(b, dtype=float))
    return a.shape == b.shape and bool(np.all(a == b))


def _number_text(x) -> str:
    """What a uicontrol shows for a number given as its String ('%g': core/panels.py)."""
    from ..core.panels import uicontrol_number_text
    return uicontrol_number_text(np.real(np.asarray(x)))


def _gray_rgb8(k):
    """ind2rgb8(k, gray(256)) (subimage's conversion): row ``floor(k)`` of gray(256) clamped to
    1 ... 256 -- NaN as row 1 -- as uint8 grey levels (row r is r-1)."""
    k = np.asarray(k, dtype=float)
    r = np.floor(np.nan_to_num(k, nan=1.0))
    return (np.clip(r, 1, 256) - 1).astype(np.uint8)


def _cmap_rgb8(k, cmap):
    """ind2rgb8(k, cmap): the rows of ``cmap`` (N x 3, 0-1) as uint8 (``uint8(255*c)``: rounded
    half away from zero), ``k`` clamped to 1 ... N, NaN as row 1."""
    k = np.asarray(k, dtype=float)
    r = np.clip(np.floor(np.nan_to_num(k, nan=1.0)), 1, cmap.shape[0]).astype(np.intp) - 1
    lut = np.asarray(mlab.mround(255 * np.clip(cmap, 0, 1))).astype(np.uint8)
    return lut[r]


def get_smooth_color(color_num, total_colors=256):
    """mrTools' getSmoothColor(colorNum, totalColors) with its default gray colormap: row
    ``colorNum`` of gray(ceil(totalColors*1.2)) (skipRange 0.8)."""
    n = int(math.ceil(total_colors * ((1 - 0.8) + 1)))
    colors = mlab.gray(n)
    if 1 <= color_num <= total_colors:
        return tuple(float(c) for c in colors[int(color_num) - 1])
    return (0.5, 0.5, 0.5)


# ==============================================================================================
# the data: frames read and transformed when shown
# ==============================================================================================
def _pad5(shape) -> list:
    s = [int(x) for x in shape]
    return s + [1] * (5 - len(s)) if len(s) < 5 else s


class Frames:
    """mlrVol's ``vol.data``, frame by frame: ``shape`` is the image's MATLAB size (trailing
    singleton dimensions dropped, at least two entries) and :meth:`frame` gives frame
    ``(t, r)`` -- ``data(:,:,:,t,r)`` -- as an x x y x z float64 array (complex128 for complex
    data), read-only. The last :data:`FRAMES_KEPT` frames are kept. Subclasses read
    (:meth:`_read`)."""

    is_complex = False

    def __init__(self, shape):
        self.shape = mi._msize(shape)
        self._kept = collections.OrderedDict()

    @property
    def shape5(self) -> list:
        return _pad5(self.shape)

    def frame(self, t=1, r=1) -> np.ndarray:
        key = (int(t), int(r))
        f = self._kept.get(key)
        if f is not None:
            self._kept.move_to_end(key)
            return f
        s5 = self.shape5
        if not (1 <= key[0] <= s5[3] and 1 <= key[1] <= s5[4]):
            raise IndexError(f"(mlrVol) frame {key} of an image of size {self.shape}")
        f = np.asarray(self._read(*key))
        f = f.reshape(tuple(s5[:3]), order="F") if f.shape != tuple(s5[:3]) else f
        if not f.flags.writeable or f.base is not None:
            f = f.copy()
        f.flags.writeable = False
        self._kept[key] = f
        while len(self._kept) > FRAMES_KEPT:
            self._kept.popitem(last=False)
        return f

    def value(self, coord):
        """``data(c1, c2, c3, c4, c5)``, 1-based."""
        c = [int(x) for x in coord[:5]] + [1] * max(0, 5 - len(coord))
        return self.frame(c[3], c[4])[c[0] - 1, c[1] - 1, c[2] - 1]

    def frames(self):
        """Every frame (t, r) in MATLAB's order (t fastest)."""
        s5 = self.shape5
        for r in range(1, s5[4] + 1):
            for t in range(1, s5[3] + 1):
                yield self.frame(t, r)

    def n_frames(self) -> int:
        s5 = self.shape5
        return s5[3] * s5[4]

    def frame_by_number(self, k):
        """Frame k = 1, 2, ... in MATLAB's order (what image_save asks for)."""
        s5 = self.shape5
        k = int(k) - 1
        return self.frame(k % s5[3] + 1, k // s5[3] + 1)

    def forget(self):
        self._kept.clear()

    def _read(self, t, r):
        raise NotImplementedError


class ArrayFrames(Frames):
    """An image held in memory (mlrVol(data) / mlrVol(data, h)): up to five dimensions, as
    double (MATLAB's mlrImageParseArgs converts it)."""

    def __init__(self, data):
        a = np.asarray(data)
        if a.ndim > 5:
            raise ValueError(f"(mlrVol) an image of up to five dimensions, got {a.ndim}")
        self.data = a
        self.is_complex = a.dtype.kind == "c"
        super().__init__(mi.matlab_size(a))

    def _read(self, t, r):
        a = self.data
        a5 = a.reshape(tuple(self.shape5), order="F")
        f = a5[:, :, :, t - 1, r - 1]
        return np.array(f, dtype=np.complex128 if self.is_complex else np.float64)


class NiftiFrames(Frames):
    """A NIfTI file read one frame at a time (cbiReadNifti's values: scaled, as doubles)."""

    def __init__(self, path, hdr=None):
        from ..io import nifti
        self.path = os.fspath(path)
        self.hdr = nifti.read_header(self.path) if hdr is None else hdr
        self.is_complex = int(np.ravel(self.hdr.datatype)[0]) in (32, 1792, 2048)
        super().__init__(mi.nifti_frame_shape(self.hdr))

    def _read(self, t, r):
        from ..io import nifti
        sub = [None, None, None, None]
        if len(self.shape) > 3:
            sub[3] = int(t)
        data, _ = nifti.read_nifti(self.path, sub, "double", hdr=self.hdr)
        return np.asarray(data)


class OpFrames(Frames):
    """``base`` taken through mlrImageXform's / mlrImageOrient's frame operations (io/mlrimage.py
    :class:`~mrpytools.io.mlrimage.FrameOp`). Operations added to an OpFrames go into one chain
    on the frames read (:meth:`then`), so that only the source and the result keep frames."""

    def __init__(self, base, ops, shape):
        self.base = base
        self.ops = list(ops)
        self.is_complex = base.is_complex
        super().__init__(shape)

    @staticmethod
    def then(frames, ops, shape):
        """``frames`` taken further through ``ops`` (a new OpFrames on the same source)."""
        if isinstance(frames, OpFrames):
            return OpFrames(frames.base, frames.ops + list(ops), shape)
        return OpFrames(frames, ops, shape)

    def _read(self, t, r):
        return mi.apply_frame_ops(self.base.frame(t, r), self.ops)


class ComplexFrames(Frames):
    """dispComplex's views of complex data: 'magnitude' (``abs``), 'phase' (``angle``),
    'fft2 magnitude' / 'fft2 phase' (each slice ``fftshift(fft2(slice))``), 'fft3 magnitude' /
    'fft3 phase' (each frame ``fftshift(fftn(volume))``)."""

    def __init__(self, base, mode="magnitude"):
        if mode not in COMPLEX_MODES:
            raise ValueError(f"(mlrVol) dispComplex is one of {COMPLEX_MODES}, got {mode!r}")
        self.base, self.mode = base, mode
        super().__init__(base.shape)

    def _read(self, t, r):
        c = np.asarray(self.base.frame(t, r))
        part = np.angle if self.mode.endswith("phase") else np.abs
        if self.mode.startswith("fft2"):
            out = np.empty(c.shape, dtype=float)
            for k in range(c.shape[2]):
                out[:, :, k] = part(np.fft.fftshift(np.fft.fft2(c[:, :, k])))
            return out
        if self.mode.startswith("fft3"):
            return part(np.fft.fftshift(np.fft.fftn(c)))
        return part(c)


# ==============================================================================================
# one volume (an element of gVol{sysNum}.vols)
# ==============================================================================================
class AltXforms:
    """``vol.altXforms``: the other coordinate spaces the extra fields show -- ``names``,
    ``short_names`` (the fields' titles: 'Tal X' ...), ``xforms`` (1-based voxel -> that space)
    and ``current`` (1-based, or None)."""

    def __init__(self):
        self.names, self.short_names, self.xforms = [], [], []
        self.current = None
        self.n = 0              # MATLAB's altXforms.n (loadVolume's quirk: only a count's sign)

    def add(self, name, short, xform):
        self.names.append(name)
        self.short_names.append(short)
        self.xforms.append(np.asarray(xform, dtype=float))
        self.n += 1

    def index(self, name):
        return self.names.index(name) + 1 if name in self.names else None


class Vol:
    """One volume of the display (MATLAB's ``gVol{sysNum}.vols(n)``)."""

    def __init__(self):
        self.volnum = 1
        self.data = None                  # Frames: vol.data (abs of complex data)
        self.complex_data = None          # Frames of vol.complexData, or None
        self.h = None                     # its mlrImage header
        self.subplot_num = (1, 2, 3)
        self.axis_dir_labels = None
        self.axis_mapping = [1, 2, 3]
        self.axis_dir = [1, 1, 1]
        self.view_dim = [1, 2, 3]
        self.x_dim = [2, 1, 1]
        self.y_dim = [3, 3, 2]
        self.transpose = [0, 0, 0]
        self.disp_axis_labels = ["X", "Y", "Z"]
        self.coord = [1, 1, 1, 1, 1]
        self.cur_coord = [np.nan, np.nan, np.nan]
        self.alt = AltXforms()
        self.tethered = 0
        self.cache = None                 # mrCache of interpolated slices (tethered volumes)
        self.cache_n = 0
        self.xform = None                 # tethered: this volume's voxels -> the first's
        self.name = ""
        self.disp_slice = [None, None, None]
        self.overlay_mask = [None, None, None]
        self.alpha_data = [None, None, None]
        self.overlay_index = [None, None, None]
        self.slices_key = None            # the coordinate (and frame) disp_slice was made for
        self.temp_dir = None              # a .nii.gz decompressed for reading

    @property
    def n_dim(self) -> int:
        return int(mi.as_floats(self.h.nDim)[0])

    @property
    def dim(self) -> list:
        return [int(round(x)) for x in mi.as_floats(self.h.dim)]


def get_vol2vol(vol1, vol2, force_qform=False, *, disp=None):
    """mlrVol's getVol2vol: the transform from ``vol1``'s voxels (0-based) to ``vol2``'s --
    ``inv(vol2.qform)*vol1.qform`` with ``force_qform``, else through the sforms when both have
    one, else the qforms, else (both with three voxel sizes) the volumes' centres in register
    scaled by their voxel sizes, else the identity. ``disp`` gets the verbose lines."""
    h1, h2 = vol1.h, vol2.h

    def say(title, m):
        if disp is not None:
            disp(mi.disp_header(title))
            disp(mi.mlrnum2str(m, compact=False))
            disp(mi.disp_header())
    if force_qform:
        m = _minv(h2.qform) @ np.asarray(h1.qform, dtype=float)
        say("Aliging using qform", m)
        return m
    if not is_empty(h1.sform) and not is_empty(h2.sform):
        m = _minv(h2.sform) @ np.asarray(h1.sform, dtype=float)
        say("Aliging using sform", m)
        return m
    if not is_empty(h1.qform) and not is_empty(h2.qform):
        m = _minv(h2.qform) @ np.asarray(h1.qform, dtype=float)
        say("Aliging using qform", m)
        return m
    p1, p2 = np.asarray(mi.as_floats(h1.pixdim)), np.asarray(mi.as_floats(h2.pixdim))
    if np.sum(~np.isnan(p1)) >= 3 and np.sum(~np.isnan(p2)) >= 3:
        return _centres_in_register(vol1, vol2)
    return np.eye(4)


def _centres_in_register(vol_from, vol_to):
    """``inv(voxelSize_to*shiftToCenter_to) * voxelSize_from*shiftToCenter_from`` (getVol2vol's
    and setToIdentity's identity alignment: the centres of the volumes in register)."""
    def centre(vol):
        s = np.eye(4)
        s[:3, 3] = -((np.asarray(vol.dim[:3], dtype=float) / 2) - 0.5)
        return s

    def size(vol):
        return np.diag(list(mi.as_floats(vol.h.pixdim)[:3]) + [1.0])
    return _minv(size(vol_to) @ centre(vol_to)) @ (size(vol_from) @ centre(vol_from))


# ==============================================================================================
# the display (gVol{sysNum})
# ==============================================================================================
class MlrVol:
    """One mlrVol display: MATLAB's ``gVol{sysNum}`` and its callbacks.

    Made by :func:`mlr_vol`. ``vols`` the volumes (:class:`Vol`), ``handle`` the figure's
    (core/ui.py FigureHandle), ``coord_dialog`` / ``controls_dialog`` the two dialogs (None
    without a GUI). Tests and scripts call the callbacks: :meth:`click` (mouseDownHandler),
    :meth:`move` (mouseMoveHandler), :meth:`set_coordinate` / :meth:`set_extra_coordinate`
    (textHandler), :meth:`incdec` (incdecHandler), :meth:`animate` (buttonHandler),
    :meth:`display_controls`,
    the Controls' :meth:`adjust_vol`, :meth:`set_clip_percent`, :meth:`orient_vol`,
    :meth:`save_vol`, :meth:`disp_vol_header`, :meth:`edit_vol_header`, :meth:`change_alt_coord`,
    :meth:`disp_complex`, the alignment's :meth:`adjust_alignment` and the rest, and
    :meth:`close`."""

    window_prefix = "mlrVol"

    def __init__(self, *, imageOrientation=0, verbose=1, toggleOverlay=1,  # noqa: N803
                 showControls=None, matlab=False):
        self.sys_num = next(_SYS_NUMS)
        self.n = 0
        self.vols: list = []
        self.image_orientation = int(_num(imageOrientation))
        self.verbose = int(_num(verbose))
        self.matlab = bool(matlab)
        self.controls_up = False
        self.animating = 0
        interp = get_pref("interpMethod")
        self.interp_method = _ported_interp(
            (interp[0] if isinstance(interp, (list, tuple)) else interp) or "nearest")
        alpha = get_pref("mlrVolOverlayAlpha")
        self.overlay_alpha = float(0.8 if alpha is None or is_empty(alpha) else _num(alpha))
        if showControls is None or is_empty(showControls):
            self.display_controls_at_start = bool(get_pref("mlrVolDisplayControls"))
        else:
            self.display_controls_at_start = bool(_num(showControls))
        self.overlay_toggle_state = int(_num(toggleOverlay))
        self.display_interpolated = False
        self.clip_percent = CLIP_PERCENT
        self.alignment_steps = None       # MATLAB's {} until a second volume loads
        self.original_alignment = None
        self.disp_complex_mode = "magnitude"
        self.refresh_view = [1, 1, 1]
        self.apply_to_header = 1          # the Controls' applyToHeader box (MATLAB: no shift key)
        self.disp_all_steps = 0           # the alignment Controls' box (MATLAB: the shift key)
        self.handle = None
        self.coord_dialog = None
        self.controls_dialog = None
        self.correlation_handle = None
        self.closed = False
        self._panels = []
        self._coord_shown = {}            # the coordinate dialog's values as last shown
        self._controls_shown = {}         # the Controls' values as last shown
        self._coord_generation = 0
        self._controls_generation = 0
        self._button_values = {}          # MATLAB's pushbutton values (matlab=True only)
        self.pause = None                 # called between the frames of an animation (tests)
        self.max_animation_steps = None   # (tests) stop an animation after this many steps
        self.last_messages = []           # the text of the last header/steps display

    # -- messages ------------------------------------------------------------------------------
    def _disp(self, text):
        mlr.disp(text)

    @property
    def vol(self) -> Vol:
        return self.vols[0]

    # ==========================================================================================
    # loading (initSystem, loadVolume, updateVolAxisInfo)
    # ==========================================================================================
    def load_volume(self, image_arg) -> bool:
        """loadVolume(filename, sysNum): read the image's header and make its data readable
        frame by frame, set up its axes, coordinate and extra coordinate spaces; a second
        volume is tethered to the first (its alignment from the headers, getVol2vol). Returns
        False when the image cannot be loaded (MATLAB's message)."""
        t0 = time.monotonic()
        name = mi.arg_filename(image_arg)
        if self.verbose:
            self._disp(mi.disp_header("Loading image: %s" % name))
        loaded = _load_image(image_arg, verbose=self.verbose)
        if loaded is None:
            return False
        data, h, temp_dir = loaded
        if int(mi.as_floats(h.nDim)[0]) == 2:
            if self.n >= 1:
                self._disp("(mlrVol:loadVolume) !!! Can not align 2D image: %s !!!" % name)
                return False
            h = h.copy(deep=False)
            h.nDim = 3.0
            dim = mi.as_floats(h.dim) + [1.0]
            h.dim = mi.as_row(dim[:3])
            pix = mi.as_floats(h.pixdim)
            pix = (pix + [1.0] * 3)[:3]
            pix[2] = 1.0
            h.pixdim = mi.as_row(pix)
        self.n += 1
        n = self.n
        vol = Vol()
        vol.volnum = n
        vol.temp_dir = temp_dir
        if data.is_complex:
            self.disp_complex_mode = "magnitude"
            vol.complex_data = data
            vol.data = ComplexFrames(data, "magnitude")
        else:
            vol.data = data
        vol.h = h
        vol.subplot_num = tuple(k + (n - 1) * 3 for k in (1, 2, 3))
        self._update_vol_axis_info(vol, h)
        coord = [int(mlab.mround(x / 2)) for x in mi.as_floats(h.dim)]
        coord += [1] * max(0, 5 - len(coord))
        vol.cur_coord = [np.nan, np.nan, np.nan]
        if self.verbose:
            self._disp(mi.header_disp_text(h, self.verbose))
        vol.alt = self._alt_xforms(h)
        if n == 1:
            if vol.alt.n > 0:
                vol.alt.current = 1
        if n > 1:
            vol.tethered = 1
            vol.cache_n = 2 * max(vol.dim[:3])
            vol.cache = collections.OrderedDict()
            vol.xform = get_vol2vol(vol, self.vols[0],
                                    disp=self._disp if self.verbose else None)
            self.alignment_steps = []
            self.original_alignment = vol.xform.copy()
            first = self.vols[0]
            first.alt.add("Aligned volume", "Vol", apply_origin_xform(_minv(vol.xform)))
            first.alt.n = vol.alt.n + 1   # MATLAB quirk (loadVolume): the second volume's count
            first.alt.current = first.alt.index("Aligned volume")
        else:
            vol.tethered = 0
            vol.cache = None
            vol.xform = None
        vol.coord = []
        from ..core.mlrutil import get_last_dir
        vol.name = get_last_dir(str(h.filename or ""))
        self.vols.append(vol)
        self.set_vol_coord(n, coord)
        if self.verbose:
            self._disp(mi.disp_header("%s loaded (%s)" % (name, _elapsed(time.monotonic() - t0))))
        return True

    def _alt_xforms(self, h) -> AltXforms:
        """loadVolume's altXforms: 'Talairach' (with vol2tal, vol2mag and an sform:
        ``vol2tal*inv(vol2mag)*sform*shiftOriginXform``), 'Canonical magnet' (with vol2mag and an
        sform: the sform's coordinates, ``sform*shiftOriginXform``; without an sform the image's
        canonical coordinates are not known and there is no entry -- MATLAB, and matlab=True:
        ``vol2mag*shiftOriginXform`` with or without one, mlrVol.m:1941-1946), 'Qform'
        (``qform*shiftOriginXform``); both of the last two titled 'Mag'."""
        alt = AltXforms()
        s = shift_origin_xform()
        if not is_empty(h.vol2tal) and not is_empty(h.vol2mag) and not is_empty(h.sform):
            alt.add("Talairach", "Tal", np.asarray(h.vol2tal, float) @ _minv(h.vol2mag)
                    @ np.asarray(h.sform, float) @ s)
        if not is_empty(h.vol2mag):
            if self.matlab:
                alt.add("Canonical magnet", "Mag", np.asarray(h.vol2mag, float) @ s)
            elif not is_empty(h.sform):
                alt.add("Canonical magnet", "Mag", np.asarray(h.sform, float) @ s)
        if not is_empty(h.qform):
            alt.add("Qform", "Mag", np.asarray(h.qform, float) @ s)
        return alt

    def _refresh_alt_xforms(self, vol):
        """The extra coordinate spaces again from the header as it is now, the one shown kept
        by name (MATLAB keeps those of the header loaded: matlab=True). The coordinate dialog
        is rebuilt when the list changes."""
        if self.matlab:
            return
        old = vol.alt
        current = old.names[old.current - 1] if old.current else None
        new = self._alt_xforms(vol.h)
        for name, short, x in zip(old.names, old.short_names, old.xforms):
            if name == "Aligned volume":
                new.add(name, short, x)
        new.current = new.index(current) if current in new.names else (1 if new.names else None)
        changed = new.names != old.names or new.short_names != old.short_names
        vol.alt = new
        if changed:
            self._rebuild_coord_dialog()

    def _update_vol_axis_info(self, vol, h):
        """updateVolAxisInfo: which image axis each view shows (from the qform's directions,
        unless imageOrientation), the transposes and flips that put each view in the
        neurological convention (sagittal nose right, coronal and axial left on the left:
        updateVolAxisInfo's 'left is left, right is right', mlrVol.m:2083-2086), the axis
        labels."""
        if not is_empty(h.qform) and not self.image_orientation:
            labels = mi.get_axis_labels(h.qform)
            vol.axis_dir_labels = [list(d) for d in labels.dirLabels]
            vol.axis_mapping = [int(x) for x in np.ravel(labels.mapping)]
            vol.axis_dir = [int(x) for x in np.ravel(labels.dir)]
            vol.view_dim = [int(x) for x in np.ravel(labels.reverseMapping)]
        else:
            vol.axis_dir_labels = None
            vol.axis_mapping = [1, 2, 3]
            vol.axis_dir = [1, 1, 1]
            vol.view_dim = [1, 2, 3]
        desired = ((2, 3), (1, 3), (1, 2))
        vol.x_dim, vol.y_dim, vol.transpose = [0, 0, 0], [0, 0, 0], [0, 0, 0]
        for v in range(3):
            other = [d for d in (1, 2, 3) if d != vol.view_dim[v]]
            vol.x_dim[v], vol.y_dim[v] = other[0], other[1]
            vol.transpose[v] = 1 if vol.axis_mapping[other[0] - 1] == desired[v][0] else 0
        vol.disp_axis_labels = []
        for k, name in enumerate("XYZ"):
            if vol.axis_dir_labels is None:
                vol.disp_axis_labels.append(name)
            elif vol.axis_dir[k] == -1:
                vol.disp_axis_labels.append("%s <- %s -> %s" % (vol.axis_dir_labels[k][1], name,
                                                               vol.axis_dir_labels[k][0]))
            else:
                vol.disp_axis_labels.append("%s <- %s -> %s" % (vol.axis_dir_labels[k][0], name,
                                                               vol.axis_dir_labels[k][1]))

    def set_vol_coord(self, i_vol, coord):
        """setVolCoord: the volume's coordinate, clamped to 1 ... dim and rounded."""
        vol = self.vols[i_vol - 1]
        c = [float(x) for x in coord]
        c = [1.0 if x < 1 else x for x in c]
        dim = mi.as_floats(vol.h.dim)
        for k in range(min(len(dim), len(c))):
            if c[k] > dim[k]:
                c[k] = dim[k]
        vol.coord = [float(mlab.mround(x)) if not math.isnan(x) else x for x in c]

    # ==========================================================================================
    # the views (refreshDisplay, dispVolume, prepareImageForDisplay, getMatchingSlice,
    # setTetheredCoord)
    # ==========================================================================================
    def _slice(self, vol, view, coord=None):
        """``squeeze(vol.data(viewIndexes{view,:}, coord(4), coord(5)))``: the slice of the view
        through the coordinate (MATLAB's squeeze of its indexing)."""
        c = vol.coord if coord is None else coord
        frame = vol.data.frame(int(c[3]), int(c[4]))
        vd = vol.view_dim[view]
        k = int(c[vd - 1]) - 1
        idx = [slice(None)] * 3
        idx[vd - 1] = slice(k, k + 1)
        return matlab_squeeze(frame[tuple(idx)])

    def prepare_image(self, disp_slice, vol, view):
        """prepareImageForDisplay(dispSlice, vol, view): :func:`index_image` with the display's
        clip, transposed and flipped by ``vol``'s axis info; returns ``(image, xlabel,
        ylabel)`` (image None for an empty slice)."""
        if disp_slice is None or np.size(disp_slice) == 0:
            return None, "", ""
        k = index_image(disp_slice, self.clip_percent)
        xd, yd = vol.x_dim[view], vol.y_dim[view]
        if vol.transpose[view]:
            k = k.T
            xl, yl = vol.disp_axis_labels[xd - 1], vol.disp_axis_labels[yd - 1]
            if vol.axis_dir[xd - 1] == -1:
                k = k[:, ::-1]
            if vol.axis_dir[yd - 1] == 1:
                k = k[::-1, :]
        else:
            xl, yl = vol.disp_axis_labels[yd - 1], vol.disp_axis_labels[xd - 1]
            if vol.axis_dir[xd - 1] == 1:
                k = k[::-1, :]
            if vol.axis_dir[yd - 1] == -1:
                k = k[:, ::-1]
        return np.ascontiguousarray(k), xl, yl

    def refresh_display(self, *, drawnow=False) -> bool:
        """refreshDisplay: each volume's views (a tethered volume's slices interpolated first),
        the extra coordinates, then the figure drawn. Returns False when the display is
        closed."""
        if self.closed:
            return False
        base = [None] * (3 * self.n)
        for i, vol in enumerate(self.vols):
            if vol.tethered:
                self._set_tethered_coord(i + 1, vol.tethered)
            for view in range(3):
                base[3 * i + view] = self._disp_view(vol, view)
            vol.cur_coord = list(vol.coord)
        self._base_panels = base
        self._compose_panels()
        self._update_extra_coords()
        return self.draw(drawnow=drawnow)

    def _compose_panels(self):
        """The panels shown: each volume's views, with the overlays of the volumes tethered to
        it drawn over them (their alpha as it is now: overlayAlpha and toggleOverlay change only
        that, as MATLAB sets only the overlays' AlphaData)."""
        panels = list(getattr(self, "_base_panels", []) or [])
        for vol in self.vols:
            if vol.tethered:
                for view in range(3):
                    k = 3 * (vol.tethered - 1) + view
                    if k < len(panels):
                        panels[k] = self._with_overlay(panels[k], vol, view)
        self._panels = panels

    def _disp_view(self, vol, view) -> Panel:
        """dispVolume for one view: the panel (subimage with gray(256), axis image, no tick
        labels, the axis labels, the title '<name>: <view> (<cols>x<rows>)')."""
        if vol.tethered:
            ref = self.vols[vol.tethered - 1]
            over, oxl, oyl = self.prepare_image(vol.disp_slice[view], ref, view)
            vol.overlay_index[view] = over
            if self.display_interpolated:
                img, xl, yl = over, oxl, oyl
            else:
                s = self._matching_slice(vol, view)
                img, xl, yl = self.prepare_image(s, vol, view)
            mask = None if over is None else ~np.isnan(over)
            vol.overlay_mask[view] = mask
            if mask is not None:
                a = np.zeros(over.shape)
                if self.overlay_toggle_state:
                    a[mask] = self.overlay_alpha
                vol.alpha_data[view] = a
            else:
                vol.alpha_data[view] = None
        else:
            img, xl, yl = self.prepare_image(self._slice(vol, view), vol, view)
        rows, cols = (0, 0) if img is None else img.shape[:2]
        title = "%s: %s (%ix%i)" % (vol.name, VIEW_LABELS[view], cols, rows)
        row, col = (vol.subplot_num[view] - 1) // 3, (vol.subplot_num[view] - 1) % 3
        if img is None:
            return Panel(row, col, title=title, axis_off=True, tag=f"vol{vol.volnum}view{view + 1}")
        return _image_panel(row, col, Image(img, cmap="gray", direct=True), title, xl, yl,
                            f"vol{vol.volnum}view{view + 1}")

    def _with_overlay(self, panel, vol, view) -> Panel:
        """The panel of the volume ``vol`` is tethered to, with ``vol``'s overlay drawn over it
        (subimage with hot(256), its AlphaData -- the overlay alpha where the interpolated slice
        is not NaN, 0 elsewhere or with the overlay toggled off): the two colours blended."""
        over, a = vol.overlay_index[view], vol.alpha_data[view]
        if panel is None or panel.image is None or over is None or a is None:
            return panel
        base = _gray_rgb8(panel.image.data).astype(float) / 255
        base = np.repeat(base[:, :, None], 3, axis=2)
        top = _cmap_rgb8(over, mlab.hot(256)).astype(float) / 255
        if top.shape[:2] != base.shape[:2]:
            return panel
        rgb = base * (1 - a[:, :, None]) + top * a[:, :, None]
        import dataclasses
        out = dataclasses.replace(panel, image=Image(rgb))
        out.overlay = (over, a)           # (for tests: what MATLAB's overlay image holds)
        return out

    def _matching_slice(self, vol, view):
        """getMatchingSlice: the tethered volume's own slice through the voxel that matches the
        first volume's coordinate (its coordinate moved there, frame 1); None when that voxel is
        outside it."""
        ref = self.vols[vol.tethered - 1]
        c = list(ref.coord[:3]) + [1.0]
        c = np.asarray(mlab.mround(apply_origin_xform(_minv(vol.xform)) @ np.asarray(c, float)),
                       dtype=float)[:3]
        coord = list(c) + [1.0, 1.0]
        if np.any(c < 1) or np.any(c > np.asarray(vol.dim[:3], dtype=float)) \
                or np.any(np.isnan(c)):
            return None
        self.set_vol_coord(vol.volnum, coord)
        return self._slice(vol, view)

    def _set_tethered_coord(self, i_vol, i_ref):
        """setTetheredCoord: the tethered volume's three slices interpolated (interp3 with the
        interpMethod preference, NaN outside) on the slice grids of the volume it is tethered
        to, through ``applyOriginXform(inv(vol.xform))``; kept in a cache (mrCache, 2*max dim
        entries) under the first volume's coordinate and this volume's frame -- MATLAB stores
        them under this volume's own coordinate and, after a cache hit, gives this volume the
        first volume's coordinate (matlab=True)."""
        vol, ref = self.vols[i_vol - 1], self.vols[i_ref - 1]
        coord = list(ref.coord)
        own = list(vol.coord)
        look = mi.mlrnum2str(coord)
        key_look = look if self.matlab else (look, _frame_key(own))
        if self.matlab:
            # MATLAB's 'already updated' test compares this volume's coordinate (the voxel
            # matched at the last redraw) with the first volume's: equal numbers skip the
            # interpolation, the slices of the last coordinate stay
            if _isequal(vol.cur_coord, coord):
                return
        elif vol.slices_key == key_look:
            return
        cached = vol.cache.get(key_look) if vol.cache is not None else None
        hit = cached is not None
        if hit:
            if not self.matlab:           # (MATLAB's 'find' drops the cache it updates)
                vol.cache.move_to_end(key_look)
            vol.disp_slice = list(cached)
        else:
            m = apply_origin_xform(_minv(vol.xform))
            frame = vol.data.frame(int(own[3]), int(own[4]))
            from ..render.imgproc import interp3, interp3_prepare
            # 'cubic' / 'spline': the volume's edge samples or slopes made once for the 3 slices
            frame = interp3_prepare(frame, self.interp_method)
            slices = []
            for view in range(3):
                grids = []
                for j in range(3):
                    if j + 1 != ref.view_dim[view]:
                        grids.append(np.arange(1, ref.dim[j] + 1, dtype=float))
                    else:
                        grids.append(np.array([float(coord[j])]))
                x, y, z = np.meshgrid(*grids, indexing="ij")
                shape = x.shape
                pts = np.vstack([x.ravel(order="F"), y.ravel(order="F"), z.ravel(order="F"),
                                 np.ones(x.size)])
                q = m @ pts
                qx = q[0].reshape(shape, order="F")
                qy = q[1].reshape(shape, order="F")
                qz = q[2].reshape(shape, order="F")
                vals = interp3(frame, qy, qx, qz, self.interp_method, np.nan)
                slices.append(matlab_squeeze(vals))
            vol.disp_slice = slices
            key_add = mi.mlrnum2str(own) if self.matlab else key_look
            vol.cache[key_add] = list(slices)
            vol.cache.move_to_end(key_add)
            while len(vol.cache) > max(1, vol.cache_n):
                vol.cache.popitem(last=False)
        vol.slices_key = key_look
        # MATLAB's 'set the coordinate so that we update correctly' (mlrVol.m:788) assigns
        # ``coord``, which only the interpolation branch reassigns to this volume's own
        # coordinate (:779): after a cache hit this volume takes the first volume's coordinate,
        # frame included (matlab=True); here it keeps its own
        vol.coord = list(coord) if (self.matlab and hit) else own

    # ==========================================================================================
    # the figure and the coordinate dialog
    # ==========================================================================================
    def window_title(self) -> str:
        name = self.vols[0].name if self.vols else ""
        return f"{self.window_prefix}: {name}" if name else self.window_prefix

    def dialog_title(self, title) -> str:
        """A dialog's title with the image's file name ('mlrVol Controls: <file>'), so that the
        dialogs of two displays can be told apart (MATLAB has one parameter dialog at a time)."""
        name = self.vols[0].name if self.vols else ""
        return f"{title}: {name}" if name else title

    def spec(self) -> FigureSpec:
        """The figure: a row of three views per volume, with the click and move handlers."""
        return FigureSpec(self.window_title(), max(1, self.n), 3, list(self._panels),
                          on_click=self._on_click, on_move=self._on_move)

    def draw(self, *, drawnow=False) -> bool:
        """Show the figure (a window closed by the user closes the display: MATLAB's
        CloseRequestFcn is closeHandler). Returns False when closed."""
        if self.closed:
            return False
        spec = self.spec()
        if self.handle is None:
            self.handle = mlr.ui.show_figure(spec, name=f"{self.window_prefix} {self.sys_num}")
            self.handle.on_close(self._figure_closed)
            return True
        return self.handle.update(spec, drawnow=drawnow)

    def _figure_closed(self):
        self.handle = None
        if not self.closed:
            self.close()

    def _on_click(self, panel_index, x, y, modifiers):
        return self.click(panel_index, x, y)

    def _on_move(self, panel_index, x, y):
        self.move(panel_index, x, y)
        return None

    def get_mouse_coord(self, view_num, x, y):
        """getMouseCoord: the voxel under (x, y) -- the data coordinates of the first volume's
        view ``view_num`` (1-3; x the column, y the row of the image shown) -- undoing
        prepareImageForDisplay's transpose and flips; the view's own slice and the frame from
        the volume's coordinate. None outside the image."""
        if not 1 <= int(view_num) <= 3 or not self.vols:
            return None
        vol = self.vols[0]
        v = int(view_num) - 1
        row, col = float(mlab.mround(y)), float(mlab.mround(x))
        px, py = (col, row) if vol.transpose[v] else (row, col)
        xd, yd = vol.x_dim[v], vol.y_dim[v]
        dim = vol.dim
        if px < 1 or px > dim[xd - 1] or py < 1 or py > dim[yd - 1]:
            return None
        coord = [0.0, 0.0, 0.0]
        tr = vol.transpose[v]
        if (vol.axis_dir[xd - 1] == 1 and tr) or (vol.axis_dir[xd - 1] == -1 and not tr):
            coord[xd - 1] = px
        else:
            coord[xd - 1] = dim[xd - 1] - px + 1
        if (vol.axis_dir[yd - 1] == -1 and tr) or (vol.axis_dir[yd - 1] == 1 and not tr):
            coord[yd - 1] = py
        else:
            coord[yd - 1] = dim[yd - 1] - py + 1
        coord[vol.view_dim[v] - 1] = vol.coord[vol.view_dim[v] - 1]
        return coord + list(vol.coord[3:5])

    def click(self, panel_index, x, y):
        """mouseDownHandler: a click on one of the first volume's views moves the coordinate
        there (any animation stops). Returns the new figure, or None."""
        if self.closed or not self.vols:
            return None
        self.animating = 0
        coord = self.get_mouse_coord(int(panel_index) + 1, x, y) if panel_index < 3 else None
        if coord is None:
            return None
        self.set_vol_coord(1, coord)
        self._show_coordinate(self.vol.coord, with_value=False)
        self.refresh_display()
        return self.spec()

    def move(self, panel_index, x, y):
        """mouseMoveHandler: the coordinate fields, the extra coordinates and the value show the
        voxel under the mouse -- or, off the image, the coordinate's. Returns the readout
        (coordinate, value text)."""
        if self.closed or not self.vols:
            return None
        coord = self.get_mouse_coord(int(panel_index) + 1, x, y) if panel_index < 3 else None
        shown = coord if coord is not None else list(self.vol.coord)
        return self._show_coordinate(shown, with_value=True, first_three=True)

    def _value_text(self, coord) -> str:
        return _number_text(self.vol.data.value([int(c) for c in coord[:5]]))

    def _extra_values(self, coord):
        """updateExtraCoords: the extra space's coordinates of ``coord`` (sprintf('%0.1f'),
        as numbers), or None without one."""
        vol = self.vol
        if vol.alt.n <= 0 or not vol.alt.current:
            return None
        x = vol.alt.xforms[vol.alt.current - 1]
        c = x @ np.array([coord[0], coord[1], coord[2], 1.0])
        return [float(mi._sprintf_f(c[i], 1)) if np.isfinite(c[i]) else float(c[i])
                for i in range(3)]

    def _show_coordinate(self, coord, *, with_value=True, first_three=False):
        """What the figure's uicontrols show for ``coord``: the coordinate fields (the first
        three only for a mouse move, as mouseMoveHandler), the value, the extra coordinates."""
        vol = self.vol
        values = {}
        n = min(vol.n_dim, 3) if first_three else vol.n_dim
        for i in range(n):
            values[_coord_name(i)] = float(coord[i])
        text = None
        if with_value:
            text = self._value_text(coord)
            values["Value"] = text
        extra = self._extra_values(coord)
        if extra is not None:
            short = vol.alt.short_names[vol.alt.current - 1]
            for i, a in enumerate("XYZ"):
                values[f"{short} {a}"] = extra[i]
        self._set_coord_dialog(values)
        return list(coord), text

    def _update_extra_coords(self):
        """updateExtraCoords after a redraw: the extra fields of the coordinate."""
        extra = self._extra_values(self.vol.coord) if self.vols else None
        if extra is None:
            return
        short = self.vol.alt.short_names[self.vol.alt.current - 1]
        self._set_coord_dialog({f"{short} {a}": extra[i] for i, a in enumerate("XYZ")})

    # -- the coordinate dialog: MATLAB's uicontrols under the views ----------------------------
    def coord_params_info(self) -> list:
        """The figure's uicontrols as dialog rows: a field per coordinate with its < > buttons
        (makeTextboxIncDec), the voxel's value (shown once the mouse has been over a view or a
        coordinate typed, as MATLAB's), the extra coordinates when the image has another space
        (makeExtraCoordControls: '<Tal|Mag|Vol> X' ...), the axis buttons that animate, Controls
        and Close."""
        vol = self.vol
        rows = []
        for i in range(vol.n_dim):
            name = _coord_name(i)
            rows.append([name, float(vol.coord[i]), "incdec=[-1 1]", "round=1",
                         f"The {name} coordinate of the voxel shown (1 to {vol.dim[i]}); the "
                         "mouse over a view shows the voxel under it"])
        rows.append(["Value", str(self._coord_shown.get("Value", "")), "type=string",
                     "editable=0", "The value of the voxel (of the one under the mouse)"])
        extra = self._extra_values(vol.coord)
        if extra is not None:
            short = vol.alt.short_names[vol.alt.current - 1]
            space = vol.alt.names[vol.alt.current - 1]
            for i, a in enumerate("XYZ"):
                rows.append([f"{short} {a}", float(extra[i]), "incdec=[-1 1]",
                             f"The {a} coordinate in {space} coordinates (mm); type one to go to "
                             "the voxel nearest it (Controls: altCoord chooses the space)"])
        for i in range(vol.n_dim):
            name = _coord_name(i)
            rows.append([f"animate{name.replace(' ', '')}", 0, "type=pushbutton",
                         f"buttonString=Animate {name}", "callback", self.animate,
                         "callbackArg", i + 1,
                         f"Step through {name} round and round (MATLAB's '{name}' button); "
                         "press again, click a view or edit a field to stop"])
        rows.append(["controls", 0, "type=pushbutton", "buttonString=Controls", "callback",
                     self.display_controls, "Open the mlrVol Controls dialog"])
        rows.append(["close", 0, "type=pushbutton", "buttonString=Close", "callback",
                     self.close, "Close the viewer (and its dialogs)"])
        return rows

    def open_coord_dialog(self, replace=None):
        """Open (or rebuild in place) the coordinate dialog. Its OK, Cancel and close button
        close the viewer, as MATLAB's Close button (the controls belong to the figure)."""
        if self.closed:
            return None
        from ..core.paramsinfo import defaults_of, parse_params_info
        self._coord_generation += 1
        gen = self._coord_generation
        info = self.coord_params_info()
        values = defaults_of(parse_params_info(info))
        self._coord_shown = dict(values)
        self.coord_dialog = mlr.ui.params_dialog(
            self.dialog_title("mlrVol coordinates"), info, values,
            callback=lambda p, g=gen: self._coord_callback(g, p),
            ok_callback=lambda p=None, g=gen: self._coord_end(g),
            cancel_callback=lambda g=gen: self._coord_end(g), replace=replace)
        return self.coord_dialog

    def _rebuild_coord_dialog(self):
        if self.coord_dialog is not None and not self.closed:
            self.open_coord_dialog(replace=self.coord_dialog)

    def _coord_end(self, gen):
        if gen == self._coord_generation and not self.closed:
            self.coord_dialog = None
            self.close()

    def _set_coord_dialog(self, values):
        """mrParamsSet / set(h,'String',...) on the coordinate dialog (no callback)."""
        self._coord_shown.update(values)
        d = self.coord_dialog
        if d is None:
            return
        try:
            d.set_values(values)
        except RuntimeError:             # (the dialog's Qt object is gone)
            self.coord_dialog = None

    def _coord_callback(self, gen, values):
        """An edit in the coordinate dialog: textHandler (a coordinate field, or an extra one:
        setCoordToExtra first) -- or, for a field's arrow button (the dialog's ``stepping``),
        incdecHandler. The fields not edited count as the coordinate's -- what MATLAB's fields
        hold when the mouse is not over a view."""
        if gen != self._coord_generation or self.closed:
            return None
        vol = self.vol
        edited = [k for k, v in values.items()
                  if k != "Value" and not _same(v, self._coord_shown.get(k))]
        before = dict(self._coord_shown)
        self._coord_shown.update(values)
        step = getattr(self.coord_dialog, "stepping", None)
        names = [_coord_name(i) for i in range(vol.n_dim)]
        short = vol.alt.short_names[vol.alt.current - 1] if vol.alt.current else None
        extras = [f"{short} {a}" for a in "XYZ"] if short is not None else []
        for k in edited:
            arrow = step is not None and step[0] == k and _is_number(before.get(k))
            if k in names:
                if arrow:
                    return self.incdec(names.index(k) + 1, step[1], shown=before[k])
                return self.set_coordinate(names.index(k) + 1, values[k])
            if k in extras:
                if arrow:
                    return self.incdec(-(extras.index(k) + 1), step[1], shown=before[k])
                return self.set_extra_coordinate(extras.index(k) + 1, values[k])
        return None

    def incdec(self, axis, step, *, shown=None):
        """incdecHandler (a coordinate field's < > buttons): ``axis`` 1-based, negative for the
        extra field -``axis``; the number the field shows (``shown``; default what the dialog
        shows) plus ``step``. A coordinate field: within the volume the coordinate moves there
        (textHandler); outside it nothing happens and the field keeps its number -- MATLAB
        checks the range before it sets the field and never calls textHandler then
        (mlrVol.m:189-218). An extra field: set, then textHandler(-1) (setCoordToExtra), always.
        Returns the new figure, or None."""
        if self.closed or not self.vols:
            return None
        self.animating = 0
        vol = self.vol
        axis = int(axis)
        if axis > 0:
            name = _coord_name(axis - 1)
            old = self._coord_shown.get(name) if shown is None else shown
            old = float(vol.coord[axis - 1]) if not _is_number(old) else float(old)
            val = old + float(step)
            if 1 <= val <= vol.dim[axis - 1]:
                return self.set_coordinate(axis, val)
            self._set_coord_dialog({name: old})       # (the dialog shows the step: put it back)
            return None
        extra = self._extra_values(vol.coord)
        if extra is None:
            return None
        i = -axis - 1
        short = vol.alt.short_names[vol.alt.current - 1]
        old = self._coord_shown.get(f"{short} {'XYZ'[i]}") if shown is None else shown
        old = float(extra[i]) if not _is_number(old) else float(old)
        return self.set_extra_coordinate(i + 1, old + float(step))

    def set_coordinate(self, axis, value):
        """textHandler for coordinate field ``axis`` (1-based; its < > buttons are
        :meth:`incdec`): the field set to ``value`` and the others to the coordinate, rounded;
        within the volume the coordinate moves there (the value shown, the views redrawn), out
        of it the field goes back. Returns the new figure, or None."""
        boxes = [float(c) for c in self.vol.coord[:self.vol.n_dim]]
        boxes[int(axis) - 1] = float(value)
        return self._text_handler(boxes)

    def set_extra_coordinate(self, axis, value):
        """textHandler(-1) for extra field ``axis`` (1-3): setCoordToExtra -- the voxel nearest
        the extra coordinates (``round(inv(xform)*coord)``) when it is in the volume -- then the
        coordinate moves there; the extra fields show the coordinate's again."""
        vol = self.vol
        extra = self._extra_values(vol.coord)
        if extra is None:
            return None
        extra[int(axis) - 1] = float(value)
        xform = vol.alt.xforms[vol.alt.current - 1]
        c = np.asarray(mlab.mround(_minv(xform) @ np.array(extra + [1.0])), dtype=float)
        boxes = [float(x) for x in vol.coord[:vol.n_dim]]
        dim = vol.dim
        if np.all(c[:3] > 0) and np.all(c[:3] <= np.asarray(dim[:3], dtype=float)):
            boxes[:3] = [float(x) for x in c[:3]]
        return self._text_handler(boxes)

    def _text_handler(self, boxes):
        self.animating = 0
        vol = self.vol
        n_dim = vol.n_dim
        coord = [float(mlab.mround(b)) for b in boxes[:n_dim]]
        dim = vol.dim
        if any(not (1 <= c <= dim[i]) for i, c in enumerate(coord)):
            if self.matlab:              # MATLAB sets the X field to each coordinate in turn
                self._set_coord_dialog({_coord_name(0): float(vol.coord[n_dim - 1])})
            else:
                self._set_coord_dialog({_coord_name(i): float(vol.coord[i])
                                        for i in range(n_dim)})
            self._update_extra_coords()
            return None
        coord += [1.0] * (5 - len(coord))
        self.set_vol_coord(1, coord)
        self._set_coord_dialog({**{_coord_name(i): float(vol.coord[i]) for i in range(n_dim)},
                                "Value": self._value_text(vol.coord)})
        self.refresh_display()
        return self.spec()

    # -- animation (buttonHandler) -------------------------------------------------------------
    def animate(self, axis):
        """buttonHandler: step coordinate ``axis`` (1-based) round and round -- forward, or
        backward along a spatial axis that runs the other way (axisDir -1), so that the views
        move the same way on the screen -- redrawing each step with drawnow, until the button is
        pressed again, another axis's button (which takes over), a click, an edit, a
        transformation of the volume, or the window closes. Each step starts from the volume's
        coordinate as it is (MATLAB's loop keeps its own copy of the coordinate and of the
        volume: after a transformation in the Controls its cursor jumps back, and a crop leaves
        the copy's coordinate outside the volume -- an IndexError here). No pause between frames
        (MATLAB's loop has none; ``pause`` is a hook)."""
        if self.closed or not self.vols:
            return None
        axis = int(axis)
        if self.animating == axis:
            self.animating = 0
            return None
        if self.animating:
            self.animating = axis         # MATLAB starts a nested loop: the same effect
            return None
        vol = self.vol
        self.animating = axis
        steps = 0
        try:
            while self.animating and not self.closed:
                k = self.animating
                dim = vol.dim
                coord = [float(c) for c in vol.coord]
                if k > len(dim):
                    break
                if k > 3 or vol.axis_dir[k - 1] == 1:
                    coord[k - 1] += 1
                    if coord[k - 1] > dim[k - 1]:
                        coord[k - 1] = 1.0
                else:
                    coord[k - 1] -= 1
                    if coord[k - 1] < 1:
                        coord[k - 1] = float(dim[k - 1])
                self.set_vol_coord(1, coord)
                coord = [float(c) for c in vol.coord]
                values = {_coord_name(i): float(coord[i]) for i in range(vol.n_dim)}
                values["Value"] = self._value_text(coord)
                self._set_coord_dialog(values)
                if not self.refresh_display(drawnow=True):
                    break
                steps += 1
                if self.max_animation_steps is not None and steps >= self.max_animation_steps:
                    break
                if self.pause is not None:
                    self.pause()
        finally:
            self.animating = 0
        return None

    # ==========================================================================================
    # the Controls (displayControls and its callbacks)
    # ==========================================================================================
    def controls_params_info(self) -> list:
        """displayControls' paramsInfo -- the transforms, clip and header of one volume, or the
        alignment controls of two -- plus altCoord (with extra coordinate spaces) and
        dispComplex (complex data). Two rows are the port's: 'applyToHeader' (MATLAB applies a
        transformation to the image only while the shift key is held) and 'dispAllSteps' (the
        same for 'Display alignment steps'). The two Save buttons report their failures
        themselves (``reported``): a write refused in a session open read-only -- a file inside
        its folder -- is a warning in the status bar, another error the error dialog titled
        mlrVol, instead of an exception into Qt."""

        def reported(fn):
            """A Save button's callback: ``fn()``; an error goes to report_error (a declined one,
            ReadOnlySessionError, as a warning) instead of into Qt (plot/editstimfile.py's
            _button). Called by the dialog with no argument."""
            def press(*args):
                if self.closed:
                    return None
                try:
                    return fn()
                except Exception as e:  # noqa: BLE001  (MATLAB's callbacks print their errors)
                    from ..core.ui import report_error
                    report_error(e, title="mlrVol")
                    return None
            return press

        info = []
        if self.n > 1:
            v1, v2 = self.vols[0], self.vols[1]
            info += [
                ["toggleOverlay", 0, "type=pushbutton", "callback", self.toggle_overlay,
                 "buttonString=Toggle overlay", "Toggle display the overlay"],
                ["overlayAlpha", float(self.overlay_alpha), "incdec=[-0.2 0.2]", "minmax=[0 1]",
                 "Change the alpha of the overlay to make it more or less transparent"],
                ["displayInterpolated", int(self.display_interpolated), "type=checkbox",
                 "Display image interpolated to match the primary volume"],
                ["dispCorrelation", 0, "type=pushbutton", "callback", self.disp_correlation,
                 "buttonString=Display correlation",
                 "Display correlation between aligned volume images"],
                ["initFromHeader", 0, "type=pushbutton", "callback", self.adjust_alignment,
                 "callbackArg", "initFromHeader", "passParams=1",
                 "buttonString=Init from header",
                 "Reinit the alignment using the qform/sform info from the headers"]]
            if not is_empty(v1.h.sform) and not is_empty(v2.h.sform):
                info.append(["initFromHeaderUsingQform", 0, "type=pushbutton", "callback",
                             self.adjust_alignment, "callbackArg", "initFromHeaderUsingQform",
                             "passParams=1", "buttonString=Init from header using qform",
                             "Reinit the alignment using the original qform (rather than "
                             "through the sform) info from the headers"])
            info.append(["setToIdentity", 0, "type=pushbutton", "callback", self.adjust_alignment,
                         "callbackArg", "setToIdentity", "passParams=1",
                         "buttonString=Set to identity", "Set the alignment to identity"])
            for name, text in _BUTTON_TEXT:
                info.append([name, 0, "type=pushbutton", "callback", self.adjust_alignment,
                             "callbackArg", name, "passParams=1", f"buttonString={text}",
                             f"{text} in the alignment"])
            for name, text in (("shiftX", "Shift X axis in alignment in units of mm"),
                               ("shiftY", "Shift Y axis in alignment in units of mm"),
                               ("shiftZ", "Shift Z axis in alignment in units of mm"),
                               ("shiftSlice", "Shift alignment by number of slices. For example, "
                                "you can shift your xform so that the xform starts at a "
                                "different slice number - this is in units of slices"),
                               ("rotateXY", "Rotate in XY plane in units of degrees"),
                               ("rotateXZ", "Rotate in XZ plane in units of degrees"),
                               ("rotateYZ", "Rotate in YZ plane in units of degrees")):
                info.append([name, 0.0, "incdec=[-1 1]", text])
            info += [
                ["vol2vol", np.asarray(v2.xform, dtype=float),
                 "Directly set the alignment transform - this gets composited with the shift and "
                 "rotate paramters above"],
                ["dispHeader", 0, "type=pushbutton", "callback", self.disp_vol_header,
                 "callbackArg", [1, 2], "buttonString=Display header",
                 f"Display the header for {v2.h.filename}"],
                ["saveAlignment", 0, "type=pushbutton", "callback",
                 reported(self.save_alignment),
                 "buttonString=Save alignment", f"Save the alignment to {v2.h.filename}"],
                ["dispAllSteps", int(self.disp_all_steps), "type=checkbox",
                 "Display alignment steps lists every command rather than a summary (MATLAB: "
                 "hold down shift while clicking)"],
                ["dispAlignSteps", 0, "type=pushbutton", "callback", self.disp_alignment,
                 "buttonString=Display alignment steps",
                 "Displays the alignment steps used from the menu above to arrive at the current "
                 "alignment"]]
        else:
            v1 = self.vols[0]
            dim = v1.dim
            info += [
                ["save", 0, "type=pushbutton", "callback", reported(self.save_vol),
                 "buttonString=Save volume", "Save the volume"],
                ["orient", 0, "type=pushbutton", "callback", self.orient_vol,
                 "buttonString=Convert to LPI",
                 "Change the volume data to a canonical orientation. Note that this may not change "
                 "the view in the viewer if the xform information is correct - but the axis labels "
                 "may change"],
                ["clipPercent", float(self.clip_percent), "minmax=[0 100]", "incdec=[-0.1 0.1]",
                 "Change the percent of voxels with low and high values that will be clipped in "
                 "the display. This helps to set the image contrast so that everything is visible "
                 "even if there are a few stray voxels with large or small values. Note that the "
                 "mouse over will still correctly display the unclipped value"],
                ["applyToHeader", int(self.apply_to_header), "type=checkbox",
                 "Apply the transformations below to the header's xforms too (MATLAB: hold down "
                 "shift while clicking to apply one to the image only): the axis labels then "
                 "follow, and the view need not change"]]
            for name, text in _BUTTON_TEXT:
                info.append([name, 0, "type=pushbutton", "callback", self.adjust_vol,
                             "callbackArg", name, "passParams=1", f"buttonString={text}",
                             f"{text} of volume"])
            for name, text in (("shiftX", "Shift X axis of volume in units of voxels"),
                               ("shiftY", "Shift Y axis of volume in units of voxels"),
                               ("shiftZ", "Shift Z axis of volume in units of voxels"),
                               ("rotateXY", "Rotate in XY plane in units of degrees"),
                               ("rotateXZ", "Rotate in XZ plane in units of degrees"),
                               ("rotateYZ", "Rotate in YZ plane in units of degrees")):
                info.append([name, 0.0, "incdec=[-1 1]", text])
            for name, k, default in (("xMin", 0, 1.0), ("xMax", 0, np.inf), ("yMin", 1, 1.0),
                                     ("yMax", 1, np.inf), ("zMin", 2, 1.0), ("zMax", 2, np.inf)):
                info.append([name, default, "incdec=[-1 1]", "minmax=[1 %d]" % dim[k], "round=1",
                             f"Crop the image in the {'xyz'[k]} dimension"])
            info += [
                ["dispVolHeader", 0, "type=pushbutton", "callback", self.disp_vol_header,
                 "callbackArg", 1, "buttonString=Display header", "Display the header for the "
                 "volume"],
                ["editVolHeader", 0, "type=pushbutton", "callback", self.edit_vol_header,
                 "callbackArg", 1, "buttonString=Edit header", "Edit the header for the volume"]]
        alt = self.vols[0].alt
        if alt.n and alt.names:
            current = alt.names[(alt.current or 1) - 1]
            info.append(["altCoord", [current] + [x for x in alt.names if x != current]])
        if any(v.complex_data is not None for v in self.vols):
            mode = self.disp_complex_mode
            info.append(["dispComplex", [mode] + [m for m in COMPLEX_MODES if m != mode],
                         "Change how complex data is displayed"])
        return info

    def display_controls(self):
        """displayControls: the modeless 'mlrVol Controls' dialog (opened again in place when it
        is open). Its OK is controlsCallback (the controls do not come up with the next mlrVol);
        Cancel or its close button leave the preference that brings them up. Each dialog starts
        with its push buttons' values at 0, as each mrParamsDialog's (matlab=True: the first
        press of a transform button after the Controls open does nothing again)."""
        if self.closed:
            return None
        from ..core.paramsinfo import defaults_of, parse_params_info
        self.controls_up = True
        self._controls_generation += 1
        self._button_values = {}
        gen = self._controls_generation
        info = self.controls_params_info()
        values = defaults_of(parse_params_info(info))
        self._controls_shown = dict(values)
        old = self.controls_dialog
        self.controls_dialog = mlr.ui.params_dialog(
            self.dialog_title("mlrVol Controls"), info, values,
            callback=lambda p, g=gen: self._controls_callback(g, p),
            ok_callback=lambda p=None, g=gen: self._controls_ok(g),
            cancel_callback=lambda g=gen: self._controls_cancel(g), replace=old)
        return self.controls_dialog

    def _controls_ok(self, gen):
        if gen == self._controls_generation:
            self.controls_up = False      # controlsCallback
            self.controls_dialog = None

    def _controls_cancel(self, gen):
        if gen == self._controls_generation:
            self.controls_dialog = None

    def _set_controls(self, values):
        """mrParamsSet on the Controls dialog."""
        self._controls_shown.update(values)
        d = self.controls_dialog
        if d is None:
            return
        try:
            d.set_values(values)
        except RuntimeError:
            self.controls_dialog = None

    def _controls_callback(self, gen, values):
        """An edit in the Controls: the edited field's callback (setClipPercent, adjustVol,
        overlayAlpha, displayInterpolated, adjustAlignment, changeAltCoord, dispComplex)."""
        if gen != self._controls_generation or self.closed:
            return None
        edited = [k for k, v in values.items() if not _same(v, self._controls_shown.get(k))]
        self._controls_shown.update(values)
        for k in edited:
            if k == "clipPercent":
                self.set_clip_percent(values)
            elif k == "applyToHeader":
                self.apply_to_header = int(bool(values[k]))
            elif k == "dispAllSteps":
                self.disp_all_steps = int(bool(values[k]))
            elif k == "altCoord":
                self.change_alt_coord(values)
            elif k == "dispComplex":
                self.disp_complex(values)
            elif k == "overlayAlpha":
                self.set_overlay_alpha(values)
            elif k == "displayInterpolated":
                self.set_display_interpolated(values)
            elif self.n > 1 and k in ("shiftX", "shiftY", "shiftZ", "shiftSlice", "rotateXY",
                                      "rotateXZ", "rotateYZ", "vol2vol"):
                self.adjust_alignment(k, values)
            elif self.n == 1 and k in ("shiftX", "shiftY", "shiftZ", "rotateXY", "rotateXZ",
                                       "rotateYZ", "xMin", "xMax", "yMin", "yMax", "zMin", "zMax"):
                # MATLAB quirk (mlrVol.m:1001-1002): shiftY and shiftZ call adjustVol with
                # 'shiftX' (matlab=True): nothing moves
                command = "shiftX" if self.matlab and k in ("shiftY", "shiftZ") else k
                self.adjust_vol(command, values)
        return None

    def set_clip_percent(self, params):
        """setClipPercent: the clip (per cent of voxels at each end) of every view; redrawn."""
        self.clip_percent = float(params["clipPercent"])
        for vol in self.vols:
            vol.cur_coord = [np.nan] * len(vol.cur_coord)
        self.refresh_display()
        return self.clip_percent

    def adjust_vol(self, command, params=None):
        """adjustVol: one mlrImageXform command -- swapXY ... flipZ (the buttons), shiftX ...
        rotateYZ, xMin ... zMax (the fields) -- applied to the volume frame by frame and, with
        applyToHeader, to its header (the axis labels follow, the extra coordinates too); the
        coordinate moved by mlrImageXform's xform, the views redrawn, the field set back to 0
        (xMax, yMax, zMax to Inf). The first press of a button transforms (MATLAB's reads the
        button's initial value 0 and does nothing: matlab=True)."""
        if self.closed:
            return None
        self.animating = 0                # (a transformation stops an animation)
        params = dict(params or {})
        if command in _BUTTONS:
            value = self._button_values.get(command, 0) if self.matlab else 1
        else:
            value = params.get(command, 0)
        apply = int(bool(params.get("applyToHeader", self.apply_to_header)))
        if not apply:
            self._disp("(mlrVol:adjustVol) Only applying %s to image data not header" % command)
        elif not self.image_orientation:
            _one_time_warning(
                "mlrVolAdjustDims",
                "(mlrVol:adjustDims) Note that when you apply a transformation, the same "
                "transformation gets applied to the header xform and mlrVol will adjust the display "
                "to compensate (so for example if you swap XY it will swap the labels of the axis, "
                "but not necessarily what is being displayed). If instead you want to swap the "
                "data but NOT the header xform, then untick applyToHeader in the Controls (MATLAB: "
                "hold down the shift key as you make the adjustments)")
        vol = self.vol
        try:
            plan = mi.xform_plan(vol.h, vol.data.shape, applyToHeader=apply,
                                 interpMethod=self.interp_method, matlab=self.matlab,
                                 **{command: value})
        finally:
            if self.matlab and command in _BUTTONS:
                self._button_values[command] = 1      # the callback's retval, kept by the button
        for m in plan.messages:
            self._disp(m)
        if plan.ops:
            vol.data = OpFrames.then(vol.data, plan.ops, plan.shape)
        vol.h = plan.h
        self._update_vol_axis_info(vol, vol.h)
        c = plan.xform @ np.array([float(x) for x in vol.coord[:3]] + [1.0])
        coord = [float(x) for x in c[:3]] + [float(x) for x in vol.coord[3:]]
        self.set_vol_coord(1, coord)
        self._refresh_alt_xforms(vol)
        vol.cur_coord = [np.nan] * len(vol.cur_coord)
        self.refresh_display()
        reset = {command: np.inf if command in ("xMax", "yMax", "zMax") else 0}
        if command not in _BUTTONS:
            self._set_controls(reset)
        self._show_coordinate(vol.coord, with_value=False)
        return plan

    def orient_vol(self, *args):
        """orientVol ('Convert to LPI'): asks the orientation wanted (the current one shown),
        then mlrImageOrient -- the volume flipped and permuted frame by frame, its header to
        match; the coordinate keeps its numbers (as MATLAB's). Nothing without a qform."""
        if self.closed:
            return None
        self.animating = 0                # (a transformation stops an animation)
        vol = self.vol
        labels = mi.get_axis_labels(vol.h.qform)
        if labels is None:
            return None
        info = [["currentOrientation", labels.orient, "editable=0",
                 "This is the orientation that the volume is in"],
                ["desiredOrientation", "LPI",
                 "Set this to whatever orientation you want as specified by the three letter "
                 "string which can be composed of L for left or R for right and A for anterior or P "
                 "for Posterior and S for superior and I for inferior."]]
        params = mlr.ui.params_dialog("Choose desired orientation", info)
        if params is None:
            return None
        ops, h, xform = mi.orient_plan(str(params["desiredOrientation"]), vol.h, vol.data.shape)
        if ops:
            vol.data = OpFrames.then(vol.data, ops, [int(x) for x in mi.as_floats(h.dim)])
        vol.h = h
        self._update_vol_axis_info(vol, vol.h)
        self.set_vol_coord(1, vol.coord)
        self._refresh_alt_xforms(vol)
        vol.cur_coord = [np.nan] * len(vol.cur_coord)
        self.refresh_display()
        return xform

    @staticmethod
    def _volume_files(vol) -> list:
        """The files of a volume that a save must not replace, as ``(file, image)`` pairs: those
        its frames are read from (a NIfTI pair counts both; a .nii.gz's decompressed copy) and
        the associated header ``<name>.mat`` beside the image file shown (mlrImageHeaderLoad
        reads the base from it) -- ``image`` the image file it belongs to."""
        from ..io.nifti import nifti_paths
        out = []
        todo = [vol.data, vol.complex_data]
        while todo:
            f = todo.pop()
            if f is None:
                continue
            if isinstance(f, NiftiFrames):
                _, hdr_name, img_name = nifti_paths(f.path)
                out += [(hdr_name, f.path), (img_name, f.path), (f.path, f.path)]
            todo.append(getattr(f, "base", None))
        names = [p for p, _ in out]
        if vol.h is not None and vol.h.get("filename"):
            names.append(str(vol.h.filename))
        for p in names:
            mat = mi.setext(p, "mat")
            if os.path.isfile(mat):
                out.append((mat, p))
        return out

    def _refuses(self, path, vol, h, *, own=None) -> bool:
        """True (after a warning) when saving the header ``h`` to ``path`` would replace a file
        that an open mlrVol display shows -- one its frames are read from, or the .mat holding
        an image's header: the files image_save writes (io/mlrimage.py save_targets: the pair,
        the .nii or .nii.gz, the .mat when ``h`` has a base) that exist are compared with the
        files of every volume of every open display by identity (device and inode: a case
        variant of the name on a case-insensitive disk, a hard link, a symbolic link are the
        same file). The port reads frames from the file while the display is open (MATLAB holds
        the data in memory and writes over the file). ``own``: a volume whose own files may be
        replaced (Save alignment's second volume, read again afterwards)."""
        targets = mi.save_targets(path, with_mat=not is_empty(h.get("base")))
        if not targets:
            return False                  # (image_save refuses the name itself)
        shown = {}
        for d in [self] + [x for x in open_displays() if x is not self]:
            for v in d.vols:
                if d is self and v is own:
                    continue
                for p, image in self._volume_files(v):
                    key = _file_key(p)
                    if key is not None and key not in shown:
                        shown[key] = (p, image, d)
        for t in targets:
            key = _file_key(t)
            if key is None or key not in shown:
                continue
            p, image, d = shown[key]
            where = "this mlrVol display" if d is self else \
                "another mlrVol display (%s)" % d.window_title()
            if p != image:
                mlr.warn("(mlrVol) Not saved: %s is the header file (.mat) of %s, shown in %s "
                         "-- choose another name or folder" % (t, image, where))
            else:
                mlr.warn("(mlrVol) Not saved: %s is the file shown (%s, in %s): mlrVol reads it "
                         "frame by frame and cannot write over it -- choose another name"
                         % (t, p, where))
            return True
        return False

    def save_vol(self, *args, path=None):
        """saveVol ('Save volume'): asks for a file (uiputfile, starting at the volume's file)
        and writes the volume as it is now with its header (mlrImageSave: NIfTI, frame by frame;
        the header's base, if any, as <name>.mat). Returns the file written, or None. No file
        an open display shows -- nor its .mat -- is written over (:meth:`_refuses`: the port
        reads it while writing); the files are replaced only once complete
        (io/mlrimage.py image_save)."""
        if self.closed:
            return None
        vol = self.vol
        if path is None:
            path = mlr.ui.put_file("Save volume", start_path=str(vol.h.filename or "") or None,
                                   filterspec=_SAVE_FILTERS)
        if not path or self._refuses(path, vol, vol.h):
            return None
        return mi.image_save(path, None, vol.h, shape=vol.data.shape,
                             frames=vol.data.frame_by_number)

    def disp_vol_header(self, vol_nums=1):
        """dispVolHeader ('Display header'): mlrImageHeaderDisp of each volume -- a tethered
        volume's sform shown as the first volume's qform times the alignment -- in a text window
        (MATLAB prints it in the command window). Returns the text."""
        if self.closed:
            return None
        nums = [int(x) for x in np.ravel(vol_nums)]
        texts = []
        for k in nums:
            vol = self.vols[k - 1]
            h = vol.h
            if k > 1:
                q = self.vols[0].h.qform
                if is_empty(q):
                    if self.matlab:
                        from ..core.viewget_analysis import MatlabError
                        raise MatlabError("Inner matrix dimensions must agree: the first volume "
                                          "has no qform (mlrVol.m:1094)")
                else:
                    h = h.copy(deep=False)
                    h.sform = np.asarray(q, dtype=float) @ np.asarray(vol.xform, dtype=float)
            texts.append(mi.header_disp_text(h))
        text = "\n".join(texts)
        self.last_messages = text.split("\n")
        mlr.ui.text_window(text, title="mlrVol header: %s" % (self.vols[nums[0] - 1].name or
                                                             "passed in data"))
        return text

    def edit_vol_header(self, vol_num=1):
        """editVolHeader ('Edit header'): mlrImageHeaderEdit's dialog, then the axis labels, the
        extra coordinates and the views follow the edited header. (MATLAB closes the Controls
        first, its dialog being the only one: here they stay open.)"""
        if self.closed:
            return None
        self.animating = 0                # (the axes may change: an animation stops)
        k = int(np.ravel(vol_num)[0])
        vol = self.vols[k - 1]
        vol.h = mi.header_edit(vol.h)
        first = self.vols[0]
        self._update_vol_axis_info(first, first.h)
        self.set_vol_coord(1, first.coord)
        self._refresh_alt_xforms(first)
        first.cur_coord = [np.nan] * len(first.cur_coord)
        self.refresh_display()
        return vol.h

    def change_alt_coord(self, params):
        """changeAltCoord: the extra coordinate fields show the space chosen (their titles
        change: the coordinate dialog is rebuilt in place)."""
        alt = self.vols[0].alt
        name = params["altCoord"]
        if name not in alt.names:
            return None
        alt.current = alt.names.index(name) + 1
        self._rebuild_coord_dialog()
        self._update_extra_coords()
        return None

    def disp_complex(self, params):
        """dispComplex: complex data shown as magnitude, phase, or the magnitude or phase of
        each slice's 2-D FFT or each frame's 3-D FFT (fftshift-ed) -- recomputed from the
        complex data as loaded. MATLAB's loop covers only the last volume (``for iVol =
        gVol{sysNum}.n``; matlab=True)."""
        mode = params["dispComplex"]
        vols = [self.vols[self.n - 1]] if self.matlab else self.vols
        for vol in vols:
            if vol.complex_data is None:
                continue
            vol.data = ComplexFrames(vol.complex_data, mode)
            if vol.cache is not None:
                vol.cache = collections.OrderedDict()
            vol.cur_coord[:3] = [np.nan] * 3
            vol.slices_key = None
        self.disp_complex_mode = mode
        self.refresh_display()
        return None

    # ==========================================================================================
    # two volumes: the alignment (adjustAlignment, overlayAlpha, toggleOverlay,
    # displayInterpolated, dispCorrelation, saveAlignment, dispAlignment)
    # ==========================================================================================
    def adjust_alignment(self, command, params=None):
        """adjustAlignment: change the alignment of the tethered volume(s) -- swapXY ... flipZ
        (``xformLeft*xform``; a flip's translation is the first volume's dim, as MATLAB's),
        shiftX/Y/Z (mm) and rotateXY/XZ/YZ (degrees) about the centre of the second volume and
        shiftSlice (slices) (``xform*xformRight``), initFromHeader (getVol2vol), its qform form,
        setToIdentity (the centres in register), vol2vol (the matrix typed) -- the step recorded,
        the fields set back to 0, the cache emptied, 'Aligned volume' updated, the views redrawn.
        (MATLAB's first line, ``alignmentSteps(end+1).name = ...`` on the cell ``{}`` loadVolume
        makes, works: an empty field takes the struct -- mlrvol_check section G, R2025b.)"""
        if self.closed or self.n < 2:
            return None
        params = dict(params or {})
        value = params.get(command, 0)
        if self.alignment_steps is None:
            self.alignment_steps = []
        self.alignment_steps.append((command, value))
        left, right = np.eye(4), np.eye(4)
        change, replace, xform = False, False, None
        v1, v2 = self.vols[0], self.vols[1]
        if command == "swapXY":
            left, change = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]]), True
        elif command == "swapXZ":
            left, change = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1.]]), True
        elif command == "swapYZ":
            left, change = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]]), True
        elif command in ("flipX", "flipY", "flipZ"):
            k = "XYZ".index(command[-1])
            left = np.eye(4)
            left[k, k] = -1
            left[k, 3] = np.nan            # the first volume's dim, below
            change = True
        elif command == "shiftSlice":
            right = np.eye(4)
            right[2, 3] = float(params.get("shiftSlice", 0))
            self._set_controls({"shiftSlice": 0.0})
            change = True
        elif command in ("shiftX", "shiftY", "shiftZ", "rotateXY", "rotateXZ", "rotateYZ"):
            p = {k: float(params.get(k, 0)) for k in ("shiftX", "shiftY", "shiftZ", "rotateXY",
                                                      "rotateXZ", "rotateYZ")}
            vox = np.diag(list(mi.as_floats(v2.h.pixdim)[:3]) + [1.0])
            d = v2.dim
            to_centre = mi.make_rot_matrix_3d(0, 0, 0, [-(d[0] - 1) / 2, -(d[1] - 1) / 2,
                                                        -(d[2] - 1) / 2])
            rot = mi.make_rot_matrix_3d(-p["rotateXZ"], -p["rotateYZ"], -p["rotateXY"],
                                        [p["shiftX"], p["shiftY"], p["shiftZ"]], True)
            right = _minv(to_centre) @ _minv(vox) @ rot @ vox @ to_centre
            self._set_controls({k: 0.0 for k in p})
            change = True
        elif command == "initFromHeader":
            xform, replace = get_vol2vol(v2, v1, disp=self._disp if self.verbose else None), True
        elif command == "initFromHeaderUsingQform":
            xform, replace = get_vol2vol(v2, v1, True,
                                         disp=self._disp if self.verbose else None), True
        elif command == "vol2vol":
            xform, replace = np.asarray(params.get("vol2vol"), dtype=float), True
        elif command == "setToIdentity":
            p1 = np.asarray(mi.as_floats(v1.h.pixdim))
            p2 = np.asarray(mi.as_floats(v2.h.pixdim))
            if np.sum(~np.isnan(p1)) >= 3 and np.sum(~np.isnan(p2)) >= 3:
                xform = _centres_in_register(v2, v1)
            else:
                xform = np.eye(4)
            replace = True
        else:
            raise ValueError(f"(mlrVol:adjustAlignment) unknown command {command!r}")
        last = None
        for vol in self.vols[1:]:
            if self.verbose:
                self._disp(mi.disp_header())
            if vol.tethered:
                if change:
                    lft = left.copy()
                    rows, cols = np.nonzero(np.isnan(lft))
                    for r, c in zip(rows, cols):
                        lft[r, c] = v1.dim[r]
                    vol.xform = lft @ vol.xform @ right
                elif replace:
                    vol.xform = np.asarray(xform, dtype=float).copy()
                if self.verbose:
                    self._disp("(mlrVol) xform\n%s" % mi.mlrnum2str(vol.xform, compact=False,
                                                                   sigfigs=-1))
                vol.cache = collections.OrderedDict()
                self._set_controls({"vol2vol": np.asarray(vol.xform, dtype=float)})
            vol.cur_coord[:3] = [np.nan] * 3
            vol.slices_key = None
            last = vol
        k = v1.alt.index("Aligned volume")
        if k is not None and last is not None:
            v1.alt.xforms[k - 1] = apply_origin_xform(_minv(last.xform))
        v1.cur_coord = [np.nan] * len(v1.cur_coord)
        self.refresh_display()
        return v2.xform

    def set_overlay_alpha(self, params):
        """overlayAlpha: the overlay's alpha -- set at once on every overlay pixel that has data,
        also on an overlay toggled off (as MATLAB's; the next redraw follows the toggle)."""
        self.overlay_alpha = float(params["overlayAlpha"])
        for vol in self.vols:
            if vol.tethered:
                for view in range(3):
                    a, m = vol.alpha_data[view], vol.overlay_mask[view]
                    if a is not None and m is not None:
                        a = a.copy()
                        a[m] = self.overlay_alpha
                        vol.alpha_data[view] = a
        self._compose_panels()
        self.draw()
        return None

    def toggle_overlay(self, *args):
        """toggleOverlay: each overlay view off when its first pixel with data is shown, else
        on at the overlay alpha (toggleState follows the last view, as MATLAB's)."""
        for vol in self.vols:
            if vol.tethered:
                for view in range(3):
                    a, m = vol.alpha_data[view], vol.overlay_mask[view]
                    if a is None or m is None:
                        continue
                    a = a.copy()
                    first = np.flatnonzero(m.ravel(order="F"))
                    if first.size and a.ravel(order="F")[first[0]] == 0:
                        self.overlay_toggle_state = 1
                        a[m] = self.overlay_alpha
                    else:
                        a[m] = 0
                        self.overlay_toggle_state = 0
                    vol.alpha_data[view] = a
        self._compose_panels()
        self.draw()
        return None

    def set_display_interpolated(self, params):
        """displayInterpolated: the second row shows the second volume interpolated to the first
        volume's slices (or its own slices through the matching voxel)."""
        self.display_interpolated = bool(params["displayInterpolated"])
        for vol in self.vols:
            vol.cur_coord[:3] = [np.nan] * 3
            vol.slices_key = None
        if self.n > 1:
            self.vols[1].coord[:3] = [np.nan] * 3
        self.refresh_display()
        return None

    def disp_correlation(self, *args):
        """dispCorrelation: a figure of the first volume's voxel values against the second's
        (interpolated) in the three views (grey dots, darker for the first view), the title
        each view's slope (pinv) and r^2 (regstats: the squared correlation), a diagonal line.
        Returns the figure spec."""
        if self.n < 2:
            return None
        v1, v2 = self.vols[0], self.vols[1]
        title = ""
        traces = []
        allx, ally = [], []
        for view in range(3):
            s1 = np.asarray(self._slice(v1, view), dtype=float).ravel(order="F")
            s2 = np.asarray(v2.disp_slice[view], dtype=float).ravel(order="F")
            ok = ~np.isnan(s1) & ~np.isnan(s2)
            x, y = s1[ok], s2[ok]
            slope = float(np.dot(x, y) / np.dot(x, x)) if np.dot(x, x) else np.nan
            r2 = _rsquare(x, y)
            title = "%s m=%s r^2:%s" % (title, mi._sprintf_f(slope, 2), mi._sprintf_f(r2, 3))
            traces.append(Trace(x, y, "points", get_smooth_color(view + 1, 3), symbol="."))
            allx.append(x)
            ally.append(y)
        xs = np.concatenate(allx) if allx else np.zeros(0)
        ys = np.concatenate(ally) if ally else np.zeros(0)
        if xs.size and ys.size:
            lo = max(float(xs.min()), float(ys.min()))
            hi = min(float(xs.max()), float(ys.max()))
            traces.append(Trace(np.array([lo, hi]), np.array([lo, hi]), "line", BLACK))
        spec = FigureSpec(f"{self.window_prefix} {self.sys_num}: correlation", 1, 1, [
            Panel(0, 0, title=title.replace("r^2", "r²"), traces=traces,
                  xlabel="%s voxel values" % v1.h.filename,
                  ylabel="%s voxel values" % v2.h.filename)])
        spec.matlab_title = title        # (the text MATLAB's title holds; it shows r^2 as r²)
        h = self.correlation_handle
        if h is None or h.closed:
            self.correlation_handle = mlr.ui.show_figure(
                spec, name=f"{self.window_prefix} {self.sys_num} correlation")
        else:
            h.update(spec)
        return spec

    def save_alignment(self, *args, path=None, params=None):
        """saveAlignment: asks for a file (starting at the second volume's), then the sform to
        save -- the first volume's qform (or a qform from its voxel sizes, or the identity) times
        the alignment -- whether to save it as qform and / or sform, and writes the second volume
        with it (mlrImageSave). Returns the file written, or None. The second volume's own file
        -- where the dialog starts, as MATLAB's -- may be written over when its frames are read
        straight from it (no load-time transformation, not complex): the file is replaced once
        complete and the display reads it again (its header shown unchanged, as MATLAB's
        display keeps its own); no other file an open display shows is written over
        (:meth:`_refuses`)."""
        if self.n < 2:
            return None
        v1, v2 = self.vols[0], self.vols[1]
        if path is None:
            path = mlr.ui.put_file("Save volume", start_path=str(v2.h.filename or "") or None,
                                   filterspec=_SAVE_FILTERS)
        own = v2 if type(v2.data) is NiftiFrames and v2.complex_data is None else None
        if not path or self._refuses(path, v2, v2.h, own=own):
            return None
        targets = mi.save_targets(path, with_mat=not is_empty(v2.h.get("base"))) or []
        own_keys = {_file_key(p) for p, _ in self._volume_files(v2)} - {None} if own else set()
        rereads = any(_file_key(t) in own_keys for t in targets)
        q = v1.h.qform
        if is_empty(q):
            self._disp("(mlrVol:saveAlignment) !!! %s does not have qform set !!!" % v1.h.filename)
            pix = mi.as_floats(v1.h.pixdim)
            if not any(np.isnan(pix[:3])):
                self._disp("(mlrVol:saveAlignment) Using pixdim to create qform")
                q = np.diag(list(pix[:3]) + [1.0])
            else:
                self._disp("(mlrVol:saveAlignment) Using identity for qform")
                q = np.eye(4)
        sform = np.asarray(q, dtype=float) @ np.asarray(v2.xform, dtype=float)
        info = [["filename", os.path.basename(os.fspath(path)), "editable=0"],
                ["saveAsQform", int(is_empty(v2.h.qform)), "type=checkbox",
                 "Save alignment as qform - usually you do not want to do this since the qform "
                 "should hold the information about the alignment set by the magnet. But in cases "
                 "where you don't have this information set, you may want to set the qform"],
                ["saveAsSform", 1, "type=checkbox", "Save alignment as qform - usually you do "
                 "not want to do this since the qform should hold the information about the "
                 "alignment set by the magnet. But in cases where you don't have this information "
                 "set, you may want to set the qform"],
                ["sform", sform, "The sform that will be save"]]
        if params is None:
            params = mlr.ui.params_dialog("Save alignment", info)
        if params is None:
            return None
        h = v2.h.copy(deep=False)
        if params.get("saveAsQform"):
            h.qform = np.asarray(params["sform"], dtype=float)
        if params.get("saveAsSform"):
            h.sform = np.asarray(params["sform"], dtype=float)
        out = mi.image_save(path, None, h, shape=v2.data.shape, frames=v2.data.frame_by_number)
        if out is not None and rereads and not self.closed:
            # the file the frames were read from was replaced: read it again (its new header:
            # the datatype's scaling may differ) and recompute the overlay slices
            v2.data = NiftiFrames(v2.data.path)
            v2.cache = collections.OrderedDict()
            v2.slices_key = None
            v2.cur_coord[:3] = [np.nan] * 3
            self.refresh_display()
        return out

    def disp_alignment(self, *args):
        """dispAlignment: the manual alignment steps -- a summary from the last starting point
        (initFromHeader, setToIdentity, vol2vol): swaps and flips that undo each other dropped,
        successive shifts and rotations added up -- or, with dispAllSteps (MATLAB: the shift
        key), every step. In a text window (MATLAB prints them). Returns the lines."""
        steps = self.alignment_steps or []
        if not steps:
            lines = ["(mlrVol:dispAlignment) No manual alignment steps have been applied"]
            self._disp(lines[0])
            return lines
        lines = alignment_text(steps, all_steps=bool(self.disp_all_steps))
        self.last_messages = lines
        mlr.ui.text_window("\n".join(lines), title="mlrVol alignment steps")
        return lines

    # ==========================================================================================
    # closing (closeHandler)
    # ==========================================================================================
    def close(self, *args, save_prefs=True):
        """closeHandler: stop an animation, close the correlation figure, the figure and the
        dialogs; remember whether the Controls were up (preference mlrVolDisplayControls) and the
        overlay alpha (mlrVolOverlayAlpha), as MATLAB does at every close (not with
        ``save_prefs=False``: a script's close, as validation/mlrvol_check.m deletes MATLAB's
        figures)."""
        if self.closed:
            return
        self.animating = 0
        self.closed = True
        _OPEN.pop(self.sys_num, None)
        for attr in ("correlation_handle", "handle"):
            h = getattr(self, attr)
            setattr(self, attr, None)
            if h is not None and not h.closed:
                h.close()
        for name, value in (("mlrVolDisplayControls", bool(self.controls_up)),
                            ("mlrVolOverlayAlpha", float(self.overlay_alpha))):
            if not save_prefs:
                break
            try:
                set_pref(name, value, save=True)
            except Exception as e:  # noqa: BLE001  (a preference that cannot be saved)
                mlr.warn("(mlrVol) Could not save the preference %s: %s" % (name, e))
        for attr in ("controls_dialog", "coord_dialog"):
            d = getattr(self, attr)
            setattr(self, attr, None)
            if d is not None:
                try:
                    d.close()
                except RuntimeError:
                    pass
        for vol in self.vols:
            if vol.data is not None:
                vol.data.forget()
            if vol.temp_dir:
                shutil.rmtree(vol.temp_dir, ignore_errors=True)
                vol.temp_dir = None


# ==============================================================================================
# helpers
# ==============================================================================================
def _file_key(path):
    """The identity of an existing file -- os.stat's (device, inode), through symbolic links:
    equal for two names of one file (a case variant on a case-insensitive disk, a hard link) --
    or None when there is no such file."""
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return (st.st_dev, st.st_ino)


_BUTTON_TEXT = (("swapXY", "Swap XY"), ("swapXZ", "Swap XZ"), ("swapYZ", "Swap YZ"),
                ("flipX", "Flip X"), ("flipY", "Flip Y"), ("flipZ", "Flip Z"))
_BUTTONS = tuple(name for name, _ in _BUTTON_TEXT)
#: saveVol's uiputfile filter {'*.hdr;*.img;*.nii','Nifti format'} as a Qt filter (a name typed
#: without an extension gets .hdr, as uiputfile gives it the filter's first; MATLAB's second
#: filter, BSI stimulate format, is not offered: not ported)
_SAVE_FILTERS = "Nifti format (*.hdr *.img *.nii)"


def _num(x):
    """A number from a getArgs-style value ('1', 1, [1], True)."""
    if isinstance(x, str):
        try:
            return float(x)
        except ValueError:
            return x
    if isinstance(x, (list, tuple, np.ndarray)):
        a = np.ravel(np.asarray(x, dtype=float))
        return float(a[0]) if a.size else 0.0
    return x


def _coord_name(i) -> str:
    return COORD_NAMES[i] if i < len(COORD_NAMES) else f"dim {i + 1}"


def _ported_interp(method) -> str:
    """An interpolation method interp3 has here ('nearest', 'linear', 'cubic', 'spline': the
    interpMethod preference's four choices); anything else (a preference file edited by hand to
    'pchip' or 'makima', which MATLAB's interp3 has) is not ported: 'linear' instead, with a
    message -- the shifts, rotations and the alignment overlay would raise an error (and a second
    volume could not even be shown)."""
    m = str(method)
    if m.lower().lstrip("*") in ("nearest", "linear", "cubic", "spline"):
        return m
    mlr.disp("(mlrVol) The interpolation method %r is not ported (only 'nearest', 'linear', "
             "'cubic' and 'spline'): using 'linear'" % m)
    return "linear"


def _frame_key(coord) -> tuple:
    c = list(coord) + [1, 1, 1, 1, 1]
    return (float(c[3]), float(c[4]))


def _elapsed(seconds) -> str:
    """mlrDispElapsedTime's text (seconds below a minute)."""
    if seconds < 60:
        return "%0.2f secs" % seconds
    return "%i min %0.2f secs" % (seconds // 60, seconds % 60)


def _is_number(x) -> bool:
    """A finite or infinite real number (a field's value), not None, text or NaN."""
    try:
        return isinstance(x, (int, float, np.integer, np.floating)) and \
            not isinstance(x, bool) and not math.isnan(float(x))
    except (TypeError, ValueError):
        return False


def _same(a, b) -> bool:
    try:
        return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))
    except Exception:  # noqa: BLE001
        try:
            return bool(np.array_equal(np.asarray(a), np.asarray(b)))
        except Exception:  # noqa: BLE001
            return a == b


def _image_panel(row, col, image, title, xlabel, ylabel, tag) -> Panel:
    """A view: subimage, ``axis image``, the tick labels off, the axis labels and the title."""
    import dataclasses
    kw = dict(title=title, image=image, xlabel=xlabel, ylabel=ylabel, equal=True, xticks=[],
              tag=tag)
    if "yticks" in {f.name for f in dataclasses.fields(Panel)}:
        kw["yticks"] = []                # (MATLAB: set(a,'YTickLabel',''))
    return Panel(row, col, **kw)


def _rsquare(x, y) -> float:
    """regstats(x, y, 'linear', 'rsquare'): the R^2 of x regressed on y with an intercept --
    the squared correlation of x and y."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size < 2:
        return np.nan
    xc, yc = x - x.mean(), y - y.mean()
    den = np.dot(xc, xc) * np.dot(yc, yc)
    return float(np.dot(xc, yc) ** 2 / den) if den else np.nan


def _one_time_warning(key, text):
    """oneTimeWarning: the text the first time in the session only -- a warning (mrWarnDlg)
    when the verbose preference is 'Yes', else printed (disp)."""
    if key in _ONE_TIME_WARNINGS:
        return
    _ONE_TIME_WARNINGS.add(key)
    verbose = get_pref("verbose")
    verbose = verbose[0] if isinstance(verbose, (list, tuple)) else verbose
    if str(verbose) == "Yes":
        mlr.warn(text)
    else:
        mlr.disp(text)


def _alignment_command_text(name, value) -> str:
    """dispAlignmentCommand."""
    if not name:
        return ""
    if name in _BUTTONS or name in ("initFromHeader", "setToIdentity", "initFromHeaderUsingQform"):
        return str(name)
    if name == "vol2vol":
        return "%s\n%s" % (name, mi.mlrnum2str(np.asarray(value, dtype=float), compact=False))
    return "%s %s" % (name, mi.mlrnum2str(np.ravel(np.asarray(value, dtype=float)),
                                          compact=True))


def alignment_text(steps, all_steps=False) -> list:
    """dispAlignment's lines for the steps ``[(name, value), ...]``: every step (``all_steps``),
    or the summary from the last starting point."""
    lines = []
    start, start_num = "initFromHeader", 0
    if all_steps:
        lines.append(mi.disp_header("Displaying all alignment steps"))
    for i, (name, value) in enumerate(steps, 1):
        text = _alignment_command_text(name, value)
        if name in ("initFromHeader", "setToIdentity"):
            start, start_num = name, i
            if all_steps:
                lines.append(mi.disp_header(start))
        elif name == "vol2vol":
            start, start_num = name, i
            if all_steps:
                lines.append(mi.disp_header("Set vol2vol"))
                lines.append("%i: %s" % (i, text))
        elif all_steps:
            lines.append("%i: %s" % (i, text))
    if all_steps:
        return lines
    lines.append(mi.disp_header("Displaying summary of alignment steps"))
    lines.append(start)
    last, last_val = "", ""
    for name, value in steps[start_num:]:
        if name in _BUTTONS:
            if last == name:
                last = ""
            else:
                lines.append(_alignment_command_text(last, last_val))
                last = name
        elif name in ("shiftX", "shiftY", "shiftZ"):
            if last != "shift":
                lines.append(_alignment_command_text(last, last_val))
                last_val = [0.0, 0.0, 0.0]
            last_val = list(last_val)
            last_val["XYZ".index(name[-1])] += float(value)
            last = "shift"
        elif name == "shiftSlice":
            if last != "shiftSlice":
                lines.append(_alignment_command_text(last, last_val))
                last_val = 0.0
            last_val = float(last_val) + float(value)
            last = "shiftSlice"
        elif name in ("rotateXY", "rotateXZ", "rotateYZ"):
            if last == name:
                last_val = float(last_val) + float(value)
            else:
                lines.append(_alignment_command_text(last, last_val))
                last_val = float(value)
            last = name
    lines.append(_alignment_command_text(last, last_val))
    return lines


# ==============================================================================================
# the images given (mlrImageParseArgs) and their loading
# ==============================================================================================
_ALT_ARGS = ("orient", "xMin", "xMax", "yMin", "yMax", "zMin", "zMax", "swapXY", "swapXZ",
             "swapYZ", "flipX", "flipY", "flipZ", "shiftX", "shiftY", "shiftZ", "rotateXY",
             "rotateXZ", "rotateYZ", "interpMethod", "applyToHeader", "applyToData", "rescale")
_LOAD_ARGS = ("kspace", "movepro", "movepss", "receiverNum")


def _arg_value(text):
    v = text.split("=", 1)[1] if "=" in text else text
    try:
        return float(v)
    except ValueError:
        return v


def parse_image_args(args):
    """mlrImageParseArgs(args) -> ``(image_args, options)``: the images -- a file name (with its
    own load and alt arguments: 'orient=LPI', 'swapXY=1' ...), a view's time series (the scan
    and group of the 'scanNum' / 'groupNum' arguments after it, else the current ones), an
    array with the header after it, a struct with ``filename`` or ``data`` -- and the other
    'name=value' arguments (everything after the first, as MATLAB's) as a dict. A name without
    an extension gets the niftiFileExtension preference; 'canonical' / 'volume' ask for a file
    in the volumeDirectory preference, '.' / 'dialog' / 'ask' in the current folder."""
    from ..core.view import View, view_get
    images, options = [], {}
    args = list(args)
    i, n = 0, len(args)

    def take_options(rest):
        k = 0
        while k < len(rest):
            a = rest[k]
            if isinstance(a, str) and "=" in a:
                key, val = a.split("=", 1)
                options[key] = _arg_value(a)
                k += 1
            elif isinstance(a, str) and k + 1 < len(rest):
                options[a] = rest[k + 1]
                k += 2
            else:
                k += 1
    while i < n:
        a = args[i]
        if isinstance(a, str) and "=" in a:
            take_options(args[i:])
            break
        if isinstance(a, (str, os.PathLike)):
            a = os.fspath(a)
            ext = mi.getext(a)
            if not ext:
                pref = get_pref("niftiFileExtension")
                pref = pref[0] if isinstance(pref, (list, tuple)) else pref
                with_ext = mi.setext(a, pref or ".img")
                if os.path.isfile(with_ext):
                    images.append(with_ext)
                    i += 1
                elif os.path.isfile(a) or (a != "." and os.path.isdir(a)):
                    mlr.disp("(mlrImageParseArgs) Unknown filetype for %s (missing extension)" % a)
                    i += 1
                elif a.lower() in ("canonical", "volume", "volumedirectory", "volumedir", "voldir"):
                    start = get_pref("volumeDirectory") or None
                    f = mlr.ui.get_file("Choose a volume", start_path=start,
                                        filterspec=_SAVE_FILTERS)
                    if not f:
                        return [], options
                    images.append(f)
                    i += 1
                elif a == "." or a.lower() in ("dialog", "ask"):
                    f = mlr.ui.get_file("Choose a volume", start_path=os.getcwd(),
                                        filterspec=_SAVE_FILTERS)
                    if not f:
                        return [], options
                    images.append(f)
                    i += 1
                else:
                    take_options(args[i:])
                    break
            else:
                image = {"filename": a, "altArgs": {}, "loadArgs": {}}
                i += 1
                start = None
                while start != i:
                    start = i
                    while i < n and isinstance(args[i], str) and \
                            args[i].split("=", 1)[0] in _LOAD_ARGS + _ALT_ARGS:
                        key = args[i].split("=", 1)[0]
                        target = image["loadArgs"] if key in _LOAD_ARGS else image["altArgs"]
                        if "=" in args[i]:
                            target[key] = _arg_value(args[i])
                            i += 1
                        else:
                            target[key] = args[i + 1] if i + 1 < n else None
                            i += 2
                images.append(image)
        elif isinstance(a, View):
            j = i + 1
            sub = {}
            while j < n and isinstance(args[j], str) and \
                    ("scannum" in args[j].lower() or "groupnum" in args[j].lower()):
                if "=" in args[j]:
                    key, _ = args[j].split("=", 1)
                    sub[key.lower()] = _arg_value(args[j])
                    j += 1
                else:
                    sub[args[j].lower()] = args[j + 1] if j + 1 < n else None
                    j += 2
            scan, group = sub.get("scannum"), sub.get("groupnum")
            name = view_get(a, "tseriesPathStr", scan, group)
            if not name:
                mlr.disp("(mlrImageParseArgs) Could not find tSeries in view")
            else:
                images.append(name)
            i = j
        elif isinstance(a, (dict, MatStruct)):
            if "filename" in a or "data" in a:
                images.append(a)
            elif "d" in a:
                b = dict(a.items()) if isinstance(a, MatStruct) else dict(a)
                b["data"] = b.pop("d")
                images.append(b)
            elif isinstance(a, MatStruct) and mi.is_header(a, fill=False):
                images.append(a)
            i += 1
        elif isinstance(a, np.ndarray) or np.isscalar(a):
            image = {"data": np.asarray(a)}
            i += 1
            if i < n and isinstance(args[i], (dict, MatStruct)):
                image["h"] = args[i]
                i += 1
            images.append(image)
        else:
            i += 1
    return images, options


def _is_image(arg) -> bool:
    """mlrImageIsImage of an image argument."""
    if isinstance(arg, (dict, MatStruct)):
        if "data" in arg:
            return np.size(arg["data"]) > 0
        if "filename" in arg:
            arg = arg["filename"]
        else:
            return False
    try:
        return bool(mi.is_image(arg))
    except (NotImplementedError, OSError, ValueError):
        return False


def _load_image(arg, verbose=1):
    """mlrImageLoad(arg): ``(frames, header, temp_dir)`` -- a NIfTI file's frames read when
    shown (MATLAB reads the whole file), a .nii.gz decompressed into a temporary folder for
    that, data passed in or a .mat file held -- with the file's own load and alt arguments
    applied ('orient', then mlrImageXform's); None when it cannot be loaded."""
    temp_dir = None
    alt = {}
    if isinstance(arg, (dict, MatStruct)) and "data" in arg and "filename" not in arg:
        hdr = arg.get("h") if isinstance(arg, dict) else (arg.h if "h" in arg else None)
        data, h = mi.image_load(np.asarray(arg["data"]), h=hdr)
        if data is None or h is None or np.size(data) == 0:
            return None
        return ArrayFrames(data), h, None
    if isinstance(arg, (dict, MatStruct)):
        alt = dict(arg.get("altArgs") or {})
        arg = arg["filename"]
    path = os.fspath(arg)
    header = mi.header_load(path)
    if header is None:
        return None
    ext = mi.getext(path).lower()
    if ext in ("img", "hdr", "nii"):
        frames = NiftiFrames(path, header.hdr if isinstance(header.get("hdr"), MatStruct)
                             else None)
    elif ext == "gz":
        if mi.getext(mi.stripext(path)) != "nii":
            mlr.disp("(mlrImageLoad) File %s does not appear to be a compressed nifti file "
                     "(which should have extensions like: filename.nii.gz)" % path)
            return None
        temp_dir = tempfile.mkdtemp(prefix="mrpytools_mlrvol_")
        out = os.path.join(temp_dir, os.path.basename(mi.stripext(path)))
        import gzip
        with gzip.open(path, "rb") as fi, open(out, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        frames = NiftiFrames(out)
    else:
        data, h = mi.image_load(path)
        if data is None:
            return None
        frames = ArrayFrames(data)
        header = h
    if any(s == 0 for s in frames.shape):
        return None
    h = mi.loaded_header(header, frames.shape) if ext in ("img", "hdr", "nii", "gz") else header
    if alt:
        orient = alt.pop("orient", None)
        if orient:
            ops, h, _ = mi.orient_plan(str(orient), h, frames.shape)
            if ops:
                frames = OpFrames.then(frames, ops, [int(x) for x in mi.as_floats(h.dim)])
        commands = {k: v for k, v in alt.items()
                    if k in _ALT_ARGS and k not in ("rescale", "orient")}
        if commands:
            # mlrImageLoad's own default interpMethod is 'linear' (mlrImageLoad.m:39, passed to
            # mlrImageXform at :195), not the interpMethod preference mlrImageXform falls back on
            commands["interpMethod"] = _ported_interp(commands.get("interpMethod") or "linear")
            plan = mi.xform_plan(h, frames.shape, verbose=0, **commands)
            if plan.ops:
                frames = OpFrames.then(frames, plan.ops, plan.shape)
            h = plan.h
    return frames, h, temp_dir


def mlr_vol(*args, imageOrientation=None, verbose=None, toggleOverlay=None,  # noqa: N803
            showControls=None, matlab=False, show=True, **kwargs):
    """``mlrVol(...)``: the volume viewer. The images: file names, a view (its current scan's
    time series; 'scanNum=..', 'groupNum=..' after it), arrays (each with its header after it),
    structs with ``filename`` or ``data`` -- mlrImageParseArgs, :func:`parse_image_args`. One
    image is shown on its own; with two, the second is aligned to the first (a second row and
    an overlay; the alignment Controls). Options (keywords, or 'name=value' strings as MATLAB's):
    ``imageOrientation`` (1: the array's own axes, not the qform's orientation), ``verbose``
    (default 1: the header of each image loaded is printed), ``toggleOverlay`` (default 1),
    ``showControls`` (open the Controls; default the mlrVolDisplayControls preference),
    ``matlab`` (reproduce MATLAB's errors: module docstring). Returns the :class:`MlrVol`
    (shown unless ``show=False``), or None when no image could be loaded (nothing opens, as
    MATLAB)."""
    images, options = parse_image_args(args)
    options.update(kwargs)
    opts = {"imageOrientation": 0, "verbose": 1, "toggleOverlay": 1, "showControls": None}
    for k in list(opts):
        if k in options:
            opts[k] = options[k]
    for k, v in (("imageOrientation", imageOrientation), ("verbose", verbose),
                 ("toggleOverlay", toggleOverlay), ("showControls", showControls)):
        if v is not None:
            opts[k] = v
    if not any(_is_image(a) for a in images):
        return None
    display = MlrVol(matlab=matlab, **opts)
    try:
        for a in images:
            display.load_volume(a)
    except Exception:
        display.close()
        raise
    if display.n == 0:
        display.closed = True
        return None
    _OPEN[display.sys_num] = display
    if not show:
        return display
    try:
        display.refresh_display()
        display.open_coord_dialog()
        if display.display_controls_at_start:
            display.display_controls()
    except Exception:
        display.close()
        raise
    return display


def view_in_mlrvol_command(v):
    """Edit > Scan > View in mlrVol (mrLoadRetGUI.m:2790 scanViewInMlrVolMenuItem_Callback):
    ``mlrVol(v)`` -- the current scan's time series in the viewer. Returns the display, or the
    text of MATLAB's message when nothing could be shown (no scan, or its file is missing)."""
    from ..core.view import view_get
    if not view_get(v, "tseriesPathStr"):
        return "(mlrImageParseArgs) Could not find tSeries in view"
    display = mlr_vol(v)
    if display is None:
        return "(mlrVol) Could not load %s" % view_get(v, "tseriesPathStr")
    return display
