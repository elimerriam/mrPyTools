"""mrAlign's image: refreshAlignDisplay (mrTools/mrAlign/refreshAlignDisplay.m) as an RGB array.

MATLAB's refreshAlignDisplay(handles) draws into mrAlignGUI's axes: a slice of the destination
volume ("base", gray(256)) under the source volume ("inplanes", ``hot(272)(17:end)``) resampled
into that slice through ``ALIGN.guiXform * ALIGN.xform``, mixed by the transparency slider, then
transposed and flipped as the two toggle buttons say, and shown with ``image(img); axis off;
axis image`` -- row 1 at the top, square pixels, no axes. Here :func:`refresh_align_display`
returns that ``img`` (rows x cols x 3 floats in [0, 1], MATLAB's double RGB) and draws nothing:
the window (gui/alignwindow.py) shows it that way -- :func:`to_rgb8` gives the bytes a texture
takes. It only reads the state (:class:`~mrpytools.align.state.AlignState`): the volume and
inplanes, ``composed_xform``, ``slice_orientation``, ``coords``, the clips and colormaps, and
what the controls hold (``gui.alpha``, ``gui.overlay``, ``gui.transpose``, ``gui.flip``).

Line by line as MATLAB, including its own ``rescale2rgb`` (the subfunction of
refreshAlignDisplay.m, not mrUtilities' rescale2rgb: no gamma, 255 steps, and the clamp
``max(1, min(indices, N))`` taken in that order -- MATLAB's ``min`` ignores NaN, so a NaN pixel
gets the colormap's *last* colour: a NaN in the volume shows white) and ``transformInplanes``
(``inv(shiftOriginXform) * inv(xform) * shiftOriginXform`` rounded to 1e-7, the slice's voxel
grid through it, ``interp3(inplanes, yi, xi, zi, 'linear', nan)`` -- render/imgproc.py interp3,
MATLAB's rule at the edges: a point on the last voxel is inside, beyond it NaN). The overlay's
alpha is ``alpha * ~isnan(overlay)``: where the inplanes do not reach, the base shows.

Not MATLAB's (docs/differences.md, 'mrAlign: the image, the Talairach tool, Check Alignment'): a
slice number outside the volume is taken to the nearest slice (MATLAB: an index error, the
display stops redrawing); the base and the overlay always have the slice's shape (MATLAB's
``squeeze`` turns the slice of a volume with a dimension of size 1 into a row that no longer
lines up with the overlay -- such a volume already fails elsewhere in mrAlign); an integer volume
is scaled as doubles (MATLAB's integer arithmetic saturates; cbiReadNifti returns doubles unless
the defaultPrecision preference says otherwise). A single-precision volume or inplanes are scaled
in single precision, as MATLAB computes ``single - double``.

Validated against MATLAB R2025b: validation/mraligndisplay_check.m part A, 17 states, every pixel
to 1e-12 (tests/test_align_display_reference.py).

Speed: one slice of a 256^3 volume, base and overlay, takes ~10 ms (one 256 x 256 grid of
points interpolated; nothing is cached).
"""

from __future__ import annotations

import numpy as np

from .. import mlab
from ..core.xforms import shift_origin_xform
from ..io.matfile import is_empty
from ..render.imgproc import interp3

__all__ = ["refresh_align_display", "rescale2rgb", "transform_inplanes", "volume_slice",
           "to_rgb8", "display_xform"]


def _volume3(v) -> np.ndarray:
    """A volume as a 3-D array (MATLAB drops trailing singleton dimensions; size(v, 3) is 1)."""
    a = np.asarray(v)
    if a.ndim == 2:
        a = a[:, :, None]
    elif a.ndim == 1:
        a = a[:, None, None]
    elif a.ndim > 3:
        a = a.reshape(a.shape[:3] + (-1,), order="F")[:, :, :, 0]
    return a


def _float_type(a):
    """The type MATLAB computes in: single stays single, everything else double."""
    return np.float32 if np.asarray(a).dtype == np.float32 else np.float64


def rescale2rgb(image, cmap, clip) -> np.ndarray:
    """refreshAlignDisplay.m's subfunction ``rescale2rgb(image, cmap, [clipMin clipMax])``:
    clip, ``indices = round(255*(image-clipMin)/(clipMax-clipMin)) + 1``, ``max(1,
    min(indices, size(cmap,1)))`` -- NaN takes the last row, as MATLAB's ``min`` ignores it (so
    does a constant image, clipMin = clipMax: 0/0) -- and the colormap's rows. Returns
    ``image.shape + (3,)`` doubles."""
    dt = _float_type(image)
    img = np.asarray(image).astype(dt, copy=False)
    cmap = np.asarray(cmap, dtype=float)
    clip = np.ravel(np.asarray(clip, dtype=float))
    if clip.size < 2:
        raise ValueError(f"(refreshAlignDisplay) a clip range is [min max], got {clip!r}")
    cmin, cmax = dt(clip[0]), dt(clip[1])
    x = img.copy()
    x[x < cmin] = cmin                        # (NaN compares false: it stays)
    x[x > cmax] = cmax                        # (after the first: MATLAB's two statements)
    with np.errstate(invalid="ignore", divide="ignore"):
        idx = mlab.mround(dt(255) * (x - cmin) / (cmax - cmin)) + 1
    n = cmap.shape[0]
    idx = np.where(np.isnan(idx), float(n), idx)          # min(NaN, n) is n in MATLAB
    idx = np.maximum(1.0, np.minimum(idx, float(n))).astype(np.intp)
    return cmap[idx - 1]


def display_xform(xform) -> np.ndarray:
    """transformInplanes' matrix: ``inv(shiftOriginXform) * inv(xform) * shiftOriginXform`` --
    1-based volume voxels to 1-based inplane voxels -- rounded to 1e-7 ``to avoid missing
    voxels when the transforms of source and destination should be identical'' (MATLAB's
    comment).

    A singular ``xform`` (a degenerate sform): MATLAB's inv prints "Warning: Matrix is singular
    to working precision." and returns Inf everywhere, so this matrix is all NaN (Inf * 0), every
    point of the slice falls outside the inplanes (interp3: NaN) and only the destination shows;
    here the same warning (``mlr.disp``, at every redraw, as MATLAB's) and the same matrix
    (numpy's inv raises instead)."""
    shift = shift_origin_xform()
    try:
        inv = np.linalg.inv(np.asarray(xform, dtype=float))
    except np.linalg.LinAlgError:
        from ..core.mlr import mlr
        mlr.disp("Warning: Matrix is singular to working precision.")
        inv = np.full((4, 4), np.inf)
    with np.errstate(invalid="ignore", over="ignore"):
        m = np.linalg.inv(shift) @ inv @ shift
        return 1e-7 * mlab.mround(1e7 * m)


def _slice_grid(vol_size, slice_orientation, slice_num):
    """transformInplanes' meshgrid: the 1-based (x, y, z) volume coordinates of every pixel of
    the slice, as arrays of the slice's shape (rows, cols)."""
    n1, n2, n3 = (int(v) for v in vol_size[:3])
    s = float(slice_num)
    if slice_orientation == 1:          # x = slice; [z,y] = meshgrid(1:n3, 1:n2)
        y, z = np.meshgrid(np.arange(1, n2 + 1, dtype=float), np.arange(1, n3 + 1, dtype=float),
                           indexing="ij")
        x = np.full(y.shape, s)
    elif slice_orientation == 2:        # y = slice; [z,x] = meshgrid(1:n3, 1:n1)
        x, z = np.meshgrid(np.arange(1, n1 + 1, dtype=float), np.arange(1, n3 + 1, dtype=float),
                           indexing="ij")
        y = np.full(x.shape, s)
    elif slice_orientation == 3:        # z = slice; [y,x] = meshgrid(1:n2, 1:n1)
        x, y = np.meshgrid(np.arange(1, n1 + 1, dtype=float), np.arange(1, n2 + 1, dtype=float),
                           indexing="ij")
        z = np.full(x.shape, s)
    else:
        raise ValueError(f"(refreshAlignDisplay) sliceOrientation is 1, 2 or 3, got "
                         f"{slice_orientation!r}")
    return x, y, z


def transform_inplanes(inplanes, vol_size, xform, slice_orientation, slice_num) -> np.ndarray:
    """refreshAlignDisplay.m's ``transformInplanes(inplanes, volSize, xform, sliceOrientation,
    slice)``: the inplanes resampled (trilinear, NaN outside) into slice ``slice_num``
    (1-based) of the volume along dimension ``slice_orientation`` (1-3); ``xform`` maps 0-based
    inplane voxels to 0-based volume voxels (``ALIGN.guiXform * ALIGN.xform``). The slice's
    shape: (n2, n3), (n1, n3) or (n1, n2). Single-precision inplanes give single values, as
    MATLAB's interp3."""
    m = display_xform(xform)
    x, y, z = _slice_grid(vol_size, int(slice_orientation), slice_num)
    # coordsXform = xform * [x; y; z; 1] (each row a dot product, the terms in MATLAB's order)
    xi = m[0, 0] * x + m[0, 1] * y + m[0, 2] * z + m[0, 3]
    yi = m[1, 0] * x + m[1, 1] * y + m[1, 2] * z + m[1, 3]
    zi = m[2, 0] * x + m[2, 1] * y + m[2, 2] * z + m[2, 3]
    vol = _volume3(inplanes)
    out = interp3(vol, yi, xi, zi, "linear", np.nan)   # (x and y swapped: interp3's x = column)
    if vol.dtype == np.float32:
        out = out.astype(np.float32)
    return out


def volume_slice(volume, slice_orientation, slice_num) -> np.ndarray:
    """The base image: ``squeeze(ALIGN.volume(sliceNum,:,:))`` (orientation 1),
    ``(:,sliceNum,:)`` (2) or ``(:,:,sliceNum)`` (3), as a 2-D array of the slice's shape."""
    vol = _volume3(volume)
    k = int(slice_num) - 1
    if slice_orientation == 1:
        return vol[k, :, :]
    if slice_orientation == 2:
        return vol[:, k, :]
    if slice_orientation == 3:
        return vol[:, :, k]
    raise ValueError(f"(refreshAlignDisplay) sliceOrientation is 1, 2 or 3, got "
                     f"{slice_orientation!r}")


def _present(a) -> bool:
    return a is not None and not is_empty(a)


def refresh_align_display(state):
    """refreshAlignDisplay(handles) without the drawing: the image mrAlign shows, rows x cols x 3
    doubles in [0, 1] (``img``), or None while no volume is loaded (MATLAB returns at once).
    Show it with row 1 at the top and square pixels (MATLAB's ``image(img); axis off; axis
    image``).

    The base is the volume's slice ``coords(sliceOrientation)`` through ``rescale2rgb`` with
    ``base_cmap`` and ``volume_clip``. With inplanes loaded they are resampled into it
    (:func:`transform_inplanes`) and coloured with ``overlay_cmap`` and ``inplanes_clip``; with
    the Overlay toggle on they are mixed in, ``(1-a)*base + a*overlay`` with ``a = alpha *
    ~isnan(overlay)`` (the transparency slider); with it off only the base shows. Then the
    Transpose toggle swaps rows and columns, and the Flip toggle turns the image upside down
    (``flipdim(img, 1)``), in that order."""
    if not _present(state.volume):
        return None
    vol = _volume3(state.volume)
    if vol.dtype.kind not in "f":
        vol = vol.astype(np.float64)
    so = int(state.slice_orientation)
    if so not in (1, 2, 3):
        raise ValueError(f"(refreshAlignDisplay) sliceOrientation is 1, 2 or 3, got {so!r}")
    vol_size = vol.shape                     # ALIGN.volSize = size(ALIGN.volume)
    n = vol_size[so - 1]
    slice_num = int(np.clip(int(mlab.mround(float(np.ravel(state.coords)[so - 1]))), 1, n))
    alpha = float(state.gui.alpha)
    base = volume_slice(vol, so, slice_num)
    base_rgb = rescale2rgb(base, state.base_cmap, state.volume_clip)
    overlay = overlay_rgb = None
    if _present(state.inplanes):
        inplanes = state.inplanes
        if np.asarray(inplanes).dtype.kind not in "f":
            inplanes = np.asarray(inplanes, dtype=np.float64)
        overlay = transform_inplanes(inplanes, vol_size, state.composed_xform, so, slice_num)
        overlay_rgb = rescale2rgb(overlay, state.overlay_cmap, state.inplanes_clip)
    if bool(state.gui.overlay) and overlay_rgb is not None:
        a = alpha * (~np.isnan(overlay))
        a = a[:, :, None]
        img = (1 - a) * base_rgb + a * overlay_rgb
    else:
        img = base_rgb
    if bool(state.gui.transpose):
        img = np.transpose(img, (1, 0, 2))
    if bool(state.gui.flip):
        img = img[::-1, :, :]
    return np.ascontiguousarray(img, dtype=np.float64)


def to_rgb8(img) -> np.ndarray:
    """The image as a window draws it: rows x cols x 3 uint8, each colour ``round(255*c)``
    (plot/figure.py image_rgb8's rule for true colour)."""
    a = np.asarray(img, dtype=float)
    return np.round(255 * np.clip(np.nan_to_num(a, nan=0.0), 0.0, 1.0)).astype(np.uint8)
