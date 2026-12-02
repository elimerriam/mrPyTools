"""``GUI/getBaseSpaceOverlay.m`` and ``GUI/getNewSpaceOverlay.m``: an overlay resampled into
another space -- a base anatomy's (a volume, or a flat map at every cortical depth) or, given
the transform, any other grid (importOverlay's 'useSform').

The arithmetic is MATLAB's: the transform rounded to 1e-7, base (or new) coordinates mapped
slice by slice, a slice skipped (left NaN) when none of its points lands inside the overlay,
``interp3(overlay, c2, c1, c3, interpMethod, NaN)`` (render/imgproc.py: MATLAB's 'nearest', 'linear',
'cubic' and 'spline'; a 'spline' of an overlay that holds a NaN or an Inf is 'linear', said once
per overlay when it is prepared -- the port's rule, render/interpn.py). For a volume base the coordinate grid of
each slice is made when it is needed instead
of MATLAB's whole meshgrid (three base-sized double arrays: ~550 MB for the example session's
0.7 mm anatomy); the numbers are the same.
"""

from __future__ import annotations

import numpy as np

from ..core.mlr import mlr
from ..io.matfile import is_empty
from ..mlab import drop_trailing_singletons, mround
from .imgproc import interp3, interp3_prepare, mr_im_rotate

__all__ = ["get_new_space_overlay", "get_base_space_overlay", "interp_method_or_default",
           "flat_depths"]

_EPSILON = 1e-7


def interp_method_or_default(interp_method=None) -> str:
    """getNewSpaceOverlay's ``interpMethod``: the argument, else mrGetPref('interpMethod'), else
    'linear'."""
    if is_empty(interp_method):
        from ..core.prefs import get_pref
        interp_method = get_pref("interpMethod")
        if isinstance(interp_method, (list, tuple)):
            interp_method = interp_method[0] if interp_method else None
    if is_empty(interp_method):
        interp_method = "linear"
    return str(interp_method)


def _check_method(method):
    m = method.lower().lstrip("*")
    if m not in ("nearest", "linear", "trilinear", "cubic", "spline"):
        raise NotImplementedError(
            f"(getNewSpaceOverlay) interpolation method '{method}' is not ported (interp3's "
            "'nearest', 'linear', 'cubic' and 'spline' are): choose one of those -- for exports, in "
            "the interpMethod preference (Edit > Preferences)")


def _as4(data) -> np.ndarray:
    a = np.asarray(data)
    if a.ndim > 4:
        raise ValueError(f"(getNewSpaceOverlay) overlay data with {a.ndim} dimensions")
    return a.reshape(a.shape + (1,) * (4 - a.ndim))


def _resample(data4, xform, slice_shape, n_slices, coords_of, method, progress):
    """getNewSpaceOverlay's loop: ``coords_of(k)`` gives the new coordinates (x, y, z: arrays of
    ``slice_shape``) of slice k (0-based)."""
    _check_method(method)
    r, c = int(slice_shape[0]), int(slice_shape[1])
    n_overlays = data4.shape[3]
    out = np.full((r, c, int(n_slices), n_overlays), np.nan)
    # round xform to the 7th decimal to avoid missing voxels due to round-off error when the
    # transformation should be a simple translation or the identity
    xform = mround(np.asarray(xform, dtype=float) / _EPSILON) * _EPSILON
    scan_dims = np.array(data4.shape[:3], dtype=float)[:, None]
    npix = r * c
    smooth = method.lower().lstrip("*") in ("cubic", "spline")
    prepared = [None] * n_overlays
    # 'cubic' and 'spline' prepare a whole overlay volume once (its edge samples / slopes: up to
    # 8 times the data), so they go overlay by overlay, keeping one prepared at a time
    order = [(i, k) for i in range(n_overlays) for k in range(int(n_slices))] if smooth else \
            [(i, k) for k in range(int(n_slices)) for i in range(n_overlays)]
    total = max(1, len(order))
    cached_k, oc = None, None
    for step, (i, k) in enumerate(order):
        if k != cached_k:
            x, y, z = coords_of(k)
            h = np.vstack([np.reshape(x, (1, npix), order="F"), np.reshape(y, (1, npix), order="F"),
                           np.reshape(z, (1, npix), order="F"), np.ones((1, npix))])
            oc = xform @ h
            cached_k = k
        in_scan = (oc[:3] >= 0) & (oc[:3] <= scan_dims)
        if np.any(np.all(in_scan, axis=0)):            # this slice has data: interpolate it
            if prepared[i] is None:
                prepared = [None] * n_overlays if smooth else prepared   # one prepared at a time
                prepared[i] = interp3_prepare(data4[:, :, :, i], method)
            vals = interp3(prepared[i], oc[1], oc[0], oc[2], method, np.nan)
            out[:, :, k, i] = np.reshape(vals, (r, c), order="F")
        if progress is not None:
            if smooth:
                progress((step + 1) / total)
            elif i == n_overlays - 1:
                progress((k + 1) / max(1, int(n_slices)))
    return drop_trailing_singletons(out)


def get_new_space_overlay(overlay_data, xform, new_x, new_y, new_z, interp_method=None, *,
                          progress=None):
    """``newOverlayData = getNewSpaceOverlay(overlayData, xform, newXCoords, newYCoords,
    newZCoords, interpMethod)``: the overlay (x, y, z[, n]) sampled at ``xform`` times the new
    coordinates (1-based, arrays of one shape r x c [x s]). NaN outside the overlay and in new
    slices none of whose points falls inside it. ``interp_method`` default as MATLAB
    (:func:`interp_method_or_default`). ``progress(fraction)`` is called after each slice;
    without it a progress bar 'Resampling overlay to new space' is shown (mrWaitBar)."""
    method = interp_method_or_default(interp_method)
    x = np.asarray(new_x, dtype=float)
    y = np.asarray(new_y, dtype=float)
    z = np.asarray(new_z, dtype=float)
    x3 = x.reshape(x.shape + (1,) * (3 - x.ndim))
    y3 = y.reshape(x3.shape)
    z3 = z.reshape(x3.shape)
    data4 = _as4(overlay_data)

    def coords_of(k):
        return x3[:, :, k], y3[:, :, k], z3[:, :, k]
    if progress is not None:
        return _resample(data4, xform, x3.shape[:2], x3.shape[2], coords_of, method, progress)
    with mlr.ui.progress("Resampling overlay to new space") as bar:
        return _resample(data4, xform, x3.shape[:2], x3.shape[2], coords_of, method,
                         lambda f: bar.update(f))


def _nanmean_nested(a) -> float:
    """``nanmean(nanmean(nanmean(a)))`` of a 3-D array: the NaN-ignoring mean along dimension 1,
    then 2, then 3 (a mean of means, as MATLAB nests it; NaN where all are NaN)."""
    from ..mlab import nanmean
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return float("nan")
    for axis in range(a.ndim):
        a = np.expand_dims(nanmean(a, axis=axis), axis)
    return float(np.ravel(a)[0])


def _dilate_box(mask, radius=2) -> np.ndarray:
    """``convn(mask, ones(5,5,5), 'same') > 0`` for a logical 3-D mask: any true voxel within
    ``radius`` along each dimension (zero padding)."""
    out = np.asarray(mask, dtype=bool)
    for axis in range(out.ndim):
        n = out.shape[axis]
        pad = [(0, 0)] * out.ndim
        pad[axis] = (radius, radius)
        p = np.pad(out, pad)
        acc = np.zeros_like(out)
        for s in range(2 * radius + 1):
            idx = [slice(None)] * out.ndim
            idx[axis] = slice(s, s + n)
            acc |= p[tuple(idx)]
        out = acc
    return out


def flat_depths(depth_bins) -> np.ndarray:
    """getBaseSpaceOverlay's cortical depths, ``0:1/(depthBins-1):1`` with MATLAB's colon
    (mlab.mcolon: bit for bit, e.g. 0.30000000000000004 where 3/10 is 0.3; one bin: 1/0 = Inf,
    ``0:Inf:1`` = 0). Returns (1, depthBins)."""
    from ..mlab import mcolon
    n = int(depth_bins)
    return mcolon(0, 1 / (n - 1) if n != 1 else np.inf, 1)


def _flat_coords(v, base_num, depth_bins, rotate_angle):
    """getBaseSpaceOverlay's flat-map coordinates: (X, Y, Z) rows x cols x depthBins (rotated
    with the view's rotation) and the unrotated X (for the voxel-size mask)."""
    from ..core.prefs import get_pref
    from ..core.view import view_get
    slice_index = view_get(v, "baseSliceIndex", base_num)
    if depth_bins is None:
        depth_bins = int(float(np.ravel(get_pref("corticalDepthBins"))[0]))
    if rotate_angle is None:
        rotate_angle = float(view_get(v, "rotate") or 0)
    cm = view_get(v, "baseCoordMap", base_num, flat_depths(depth_bins))
    if is_empty(cm) or "coords" not in cm or is_empty(cm.coords):
        raise RuntimeError("(getBaseSpaceOverlay) The flat map has no coordMap: cannot resample "
                           "into its space")
    if slice_index is not None and int(slice_index) != 3:
        mlr.warn(f"(getBaseSpaceOverlay) Trying to display a flat/surface with the sliceIndex "
                 f"set to {int(slice_index)} instead of 3. This is probably because there is "
                 "something wrong with the Nifti Qforms at your site. Your overlays will not "
                 "display correctly on this volume.")
    c = np.asarray(cm.coords, dtype=float)
    c = c.reshape(c.shape + (1,) * (5 - c.ndim), order="F")
    x0, y0, z0 = (c[:, :, 0, k, :] for k in range(3))        # permute(...,[1 2 5 3 4])
    if rotate_angle:
        x, y, z = (np.stack([mr_im_rotate(a[:, :, d], rotate_angle, "bilinear", "crop")
                             for d in range(a.shape[2])], axis=2) for a in (x0, y0, z0))
    else:
        x, y, z = x0, y0, z0
    return x, y, z, x0


def flat_voxel_size(base_voxel_size, x, y, z, x0) -> list:
    """getBaseSpaceOverlay's (and mlrExportROI's) estimate of a flat map's voxel size: the
    base's voxel size times the mean distance between neighbouring flat voxels along each
    dimension (rows, columns, depths), with voxels near the edge of the unrotated flat (within 2
    of a coordinate 0) left out."""
    mask = _dilate_box(np.asarray(x0) == 0, 2)
    xn, yn, zn = (np.where(mask, np.nan, np.asarray(a, dtype=float)) for a in (x, y, z))
    vox = [float(s) for s in np.ravel(base_voxel_size)]
    for k in range(3):
        d = np.sqrt(np.diff(xn, axis=k) ** 2 + np.diff(yn, axis=k) ** 2
                    + np.diff(zn, axis=k) ** 2)
        vox[k] = vox[k] * _nanmean_nested(d)
    return vox


def get_base_space_overlay(v, overlay_data, scan_num=None, base_num=None, interp_method=None,
                           depth_bins=None, rotate_angle=None, *, return_coords=False):
    """``[newOverlayData, baseVoxelSize, baseCoords] = getBaseSpaceOverlay(thisView, overlayData,
    scanNum, baseNum, interpMethod, depthBins, rotateAngle)``.

    Returns ``(new_data, base_voxel_size)`` -- with ``return_coords`` also ``base_coords``
    (rows x cols x slices x 3, None when no resampling was needed). A volume base: the overlay
    at every base voxel (unchanged when base2scan is the identity, as MATLAB says). A flat map:
    rows x cols x depthBins (mrGetPref('corticalDepthBins')) at the flat's coordinates rotated
    as displayed, with the voxel size estimated from them. A surface: MATLAB's warning, and
    ``new_data`` None (MATLAB then fails)."""
    from ..core.view import view_get
    if scan_num is None:
        scan_num = view_get(v, "curscan")
    if base_num is None:
        base_num = view_get(v, "curbase")
    method = interp_method_or_default(interp_method)
    basedims = [int(d) for d in np.ravel(view_get(v, "basedims", base_num))]
    basedims += [1] * (3 - len(basedims))
    base2scan = np.asarray(view_get(v, "base2scan", scan_num, None, base_num), dtype=float)
    base_type = int(view_get(v, "baseType", base_num))
    vox = [float(s) for s in np.ravel(view_get(v, "basevoxelsize", base_num))]

    def done(data, coords=None):
        return (data, vox, coords) if return_coords else (data, vox)

    # MATLAB quirk kept: the test reads the type of the *current* base
    if np.all(np.abs(base2scan - np.eye(4)) < 1e-6) and int(view_get(v, "basetype")) == 0:
        mlr.disp("(getBaseSpaceOverlay) Overlay already in the base space, skipping resampling...")
        return done(overlay_data)
    data4 = _as4(overlay_data)
    if base_type == 0:
        rows = np.repeat(np.arange(1, basedims[0] + 1, dtype=float)[:, None], basedims[1], axis=1)
        cols = np.repeat(np.arange(1, basedims[1] + 1, dtype=float)[None, :], basedims[0], axis=0)

        def coords_of(k):
            return rows, cols, np.full(rows.shape, float(k + 1))
        with mlr.ui.progress("Resampling overlay to new space") as bar:
            new = _resample(data4, base2scan, (basedims[0], basedims[1]), basedims[2], coords_of,
                            method, lambda f: bar.update(f))
        coords = None
        if return_coords:
            k = np.arange(1, basedims[2] + 1, dtype=float)
            coords = np.stack(np.broadcast_arrays(rows[:, :, None], cols[:, :, None],
                                                  k[None, None, :]), axis=3)
        return done(new, coords)
    if base_type == 1:
        x, y, z, x0 = _flat_coords(v, base_num, depth_bins, rotate_angle)
        vox = flat_voxel_size(vox, x, y, z, x0)
        new = get_new_space_overlay(overlay_data, base2scan, x, y, z, method)
        return done(new, np.stack([x, y, z], axis=3) if return_coords else None)
    mlr.warn("(getBaseSpaceOverlay) This function is not implemented for surfaces")
    return done(None)
