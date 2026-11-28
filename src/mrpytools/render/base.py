"""Base anatomy for one displayed slice: getBaseSlice and the base RGB of refreshMLRDisplay.

``base`` structs mirror MATLAB's (``refreshMLRDisplay.m:248-296``)::

    im                 2-D image (rows x cols); for surfaces 1 x nVtx
    coords             rows x cols x 3 x nDepths   (1-based base coordinates of each pixel)
    coordsHomogeneous  4 x nPixels x nDepths       (pixels in MATLAB column-major order)
    dims               [rows cols]
    cmap, clip, RGB    gray(256), base clip, rows x cols x 3

Shapes always keep the depth axis (MATLAB drops a trailing singleton depth).
"""

from __future__ import annotations

import numpy as np

from ..core import memo
from ..io.matfile import MatStruct, is_empty
from .imgproc import conv2_same, gaussian_kernel_2d, matlab_gray, mr_im_rotate, rescale2rgb

__all__ = ["get_base_slice", "compute_base", "base_nans_color"]


def _matlab_squeeze(a: np.ndarray) -> np.ndarray:
    """MATLAB ``squeeze``: arrays that are 2-D in MATLAB (after dropping trailing singletons)
    are unchanged; otherwise all singleton dimensions go (a vector becomes a column)."""
    shape = list(a.shape)
    while len(shape) > 2 and shape[-1] == 1:
        shape.pop()
    if len(shape) <= 2:
        return a.reshape(shape, order="F")
    rest = [s for s in shape if s != 1]
    if len(rest) == 0:
        rest = [1, 1]
    elif len(rest) == 1:
        rest = [rest[0], 1]
    return a.reshape(rest, order="F")


def _clamped_slice(vol_size, slice_num, slice_index: int) -> float:
    """getBaseSlice's "validate sliceNum against base dimensions" (getBaseSlice.m:26-38): the
    slice number capped at the base's size along ``slice_index`` (only from above, as MATLAB).
    A surface (1 x nVtx data, baseSliceIndex 1) or a flat therefore always gets slice 1, whatever
    the current slice of the base drawn with it. No base size: unchanged."""
    slice_num = float(slice_num)
    if not is_empty(vol_size):
        vs = [int(x) for x in np.ravel(vol_size)]
        slice_num = float(min(slice_num, vs[0] if slice_index == 1 else vs[1] if slice_index == 2
                              else vs[2]))
    return slice_num


def get_base_slice(v, slice_num, slice_index: int, rotate: float, base_num: int, base_type: int):
    """[baseIm baseCoords baseCoordsHomogeneous] = getBaseSlice(view,sliceNum,sliceIndex,rotate,
    baseNum,baseType). Returns (im, coords (r,c,3,nd), coords_h (4,npix,nd)); Nones if no base."""
    from ..core.view import view_get
    vol_size = view_get(v, "baseDims", base_num)
    base_data = view_get(v, "baseData", base_num)
    crop_type = "loose" if base_type == 0 else "crop"
    slice_num = _clamped_slice(vol_size, slice_num, slice_index)
    coords = coords_h = im = None

    if not is_empty(vol_size):
        vs = [int(x) for x in np.ravel(vol_size)]
        if slice_index == 1:
            x = slice_num * np.ones((vs[1], vs[2]))
            z, y = np.meshgrid(np.arange(1, vs[2] + 1, dtype=float), np.arange(1, vs[1] + 1, dtype=float))
        elif slice_index == 2:
            y = slice_num * np.ones((vs[0], vs[2]))
            z, x = np.meshgrid(np.arange(1, vs[2] + 1, dtype=float), np.arange(1, vs[0] + 1, dtype=float))
        else:
            z = slice_num * np.ones((vs[0], vs[1]))
            y, x = np.meshgrid(np.arange(1, vs[1] + 1, dtype=float), np.arange(1, vs[0] + 1, dtype=float))
        x, y, z = (a[:, :, None] for a in (x, y, z))
        cm = view_get(v, "baseCoordMap", base_num)
        if not is_empty(cm):
            c = np.asarray(cm.coords, dtype=float)
            c = c.reshape(c.shape + (1,) * (5 - c.ndim), order="F")
            x, y, z = (c[:, :, 0, k, :] for k in range(3))     # permute(...,[1 2 5 3 4])
        if rotate != 0:
            nx, ny, nz = [], [], []
            for d in range(x.shape[2]):
                nx.append(mr_im_rotate(x[:, :, d], rotate, "nearest", crop_type))
                ny.append(mr_im_rotate(y[:, :, d], rotate, "nearest", crop_type))
                nz.append(mr_im_rotate(z[:, :, d], rotate, "nearest", crop_type))
            x, y, z = (np.stack(a, axis=2) for a in (nx, ny, nz))
        rows, cols, nd = x.shape
        npix = rows * cols
        h = np.vstack([x.reshape(1, -1, order="F"), y.reshape(1, -1, order="F"),
                       z.reshape(1, -1, order="F"), np.ones((1, npix * nd))])
        coords_h = h.reshape(4, npix, nd, order="F")
        coords = h[:3].reshape(3, rows, cols, nd, order="F").transpose(1, 2, 0, 3)

    if not is_empty(base_data):
        d = np.asarray(base_data)
        d = d.reshape(d.shape + (1,) * (3 - d.ndim)) if d.ndim < 3 else d
        s = int(slice_num) - 1
        if slice_index == 1:
            im = _matlab_squeeze(d[s:s + 1, :, :])
        elif slice_index == 2:
            im = _matlab_squeeze(d[:, s:s + 1, :])
        else:
            im = _matlab_squeeze(d[:, :, s:s + 1])
        im = np.asarray(im, dtype=float)
        if rotate != 0:
            mask = mr_im_rotate(np.ones(im.shape), rotate, "bilinear", crop_type)
            im = mr_im_rotate(im, rotate, "bilinear", crop_type)
            im[mask == 0] = np.nan            # baseIm(~mask) = NaN
    return im, coords, coords_h


def base_nans_color(fig_color=None) -> np.ndarray:
    """backgroundColor for NaN base pixels from pref baseNaNsColor ('transparent' = figure colour,
    black without a figure)."""
    from ..core.prefs import get_pref
    name = str(get_pref("baseNaNsColor") or "black").lower()
    if name == "white":
        return np.array([1.0, 1.0, 1.0])
    if name == "transparent" and fig_color is not None:
        return np.asarray(fig_color, dtype=float).ravel()[:3]
    return np.array([0.0, 0.0, 0.0])


_BASE_CACHE = memo.register("render.base.compute_base", limit=4)   # the arrays are large; 4:
# what one redraw uses -- the current base (or the multi-axis display's three slices) and the
# multiDisplay bases drawn with it (render/multibase.py) -- least recently used first out


def compute_base(v, base_num: int, slice_num, slice_index: int, rotate: float,
                 fig_color=None) -> MatStruct:
    """The cache-miss branch of dispBase (``refreshMLRDisplay.m:250-290``): base slice, coords
    and RGB (gray(256), base clip, gamma; NaN colour; soft edge for flats).

    Memoised on everything it reads, so that changing an *overlay* -- dragging a clip slider,
    switching overlays, editing the colormap -- does not redo the base. That matters for flats
    and surfaces, where the coordinates of every cortical depth are rotated and reassembled
    (~175 ms on the example session); a volume slice is ~1 ms, and changing slices misses the
    cache anyway. The slice in the key is the one getBaseSlice uses, capped at the base's size
    (:func:`_clamped_slice`): a multiDisplay surface drawn with a volume is called with the
    volume's current slice (dispBase's ``viewGet(v,'curslice')``) but always shows all of
    itself, so stepping through the volume's slices must not recompute it.

    Up to four bases are kept (least recently used first out, core/memo.py): what one redraw
    uses -- the current base, or the three slices of the multi-axis display, and the
    multiDisplay bases drawn with it. They are large: one entry of a surface is ~91 MB for the
    example session's 139,799-vertex hemisphere (``coords`` 1 x nVtx x 3 x 11 depths and
    ``coordsHomogeneous`` 4 x nVtx x 11, in doubles), ~80 MB for a flat, and it also keeps alive
    the 37 MB depth-coordinate array of viewGet 'baseCoordMap' whose id is in its key (an array
    the depth-coords memo would otherwise drop when it evicts it). Callers must treat the result
    as read-only, which ``disp_base`` does.

    The entry holds the base data *and* the coordinate array whose ids are in the key: before
    2026-11-24 it held only the data, so once the depth-coords memo had dropped an old coords
    array, a new one allocated at the same address could have matched a stale entry.
    """
    from ..core.prefs import get_pref
    from ..core.view import view_get
    base_type = int(view_get(v, "baseType", base_num))
    gamma = float(np.ravel(view_get(v, "baseGamma", base_num))[0])
    base_data = view_get(v, "baseData", base_num)
    clip = view_get(v, "baseClip", base_num)
    cm = view_get(v, "baseCoordMap", base_num)
    coords = cm.coords if (not is_empty(cm) and "coords" in cm) else None
    slice_key = _clamped_slice(view_get(v, "baseDims", base_num), slice_num, int(slice_index))
    key = (int(base_num), base_type, slice_key, int(slice_index), float(rotate), gamma,
           id(base_data), np.shape(base_data), id(coords),
           np.asarray(clip, dtype=float).tobytes() if not is_empty(clip) else b"",
           str(get_pref("baseNaNsColor")),
           None if fig_color is None else np.asarray(fig_color, dtype=float).tobytes())
    hit = _BASE_CACHE.get(key)
    if hit is not None and hit[0] is base_data and hit[1] is coords:
        return hit[2]
    base = _compute_base_uncached(v, base_num, slice_num, slice_index, rotate, fig_color,
                                  base_type, gamma, clip)
    _BASE_CACHE.put(key, (base_data, coords, base))
    return base


def _compute_base_uncached(v, base_num, slice_num, slice_index, rotate, fig_color,
                           base_type, gamma, clip) -> MatStruct:
    base = MatStruct()
    base.im, base.coords, base.coordsHomogeneous = get_base_slice(
        v, slice_num, slice_index, rotate, base_num, base_type)
    base.dims = np.array([[base.im.shape[0], base.im.shape[1]]], dtype=float) if base.im is not None else None
    if base.im is not None:
        base.cmap = matlab_gray(256)
        base.clip = np.asarray(clip, dtype=float)
        rgb = rescale2rgb(base.im, base.cmap, base.clip, gamma)
        bg = base_nans_color(fig_color)
        if base_type == 1:
            # smooth transition between the figure background and the flat map
            alpha = np.zeros(base.im.shape)
            alpha[np.isnan(base.im)] = 1
            alpha = conv2_same(alpha, np.ones((4, 4)))
            alpha = conv2_same(1 - (alpha > 0).astype(float), gaussian_kernel_2d(3))
            alpha = alpha[:, :, None]
            rgb = rgb * alpha + (1 - alpha) * bg.reshape(1, 1, 3)
            rgb = np.minimum(1, np.maximum(0, rgb))
            base.gyrusSulcusBoundary = None   # edge(im>0.5)&edge(im<0.5): computed when displayed
        else:
            rgb[np.isnan(base.im)] = bg
        base.RGB = rgb
    else:
        base.RGB = None
    return base
