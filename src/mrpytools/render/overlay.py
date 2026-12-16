"""Overlays for one displayed slice: computeOverlay, maskOverlay (getOverlayBox, corAnalInterp)
and addBaseOverlays, ported from ``mrLoadRet/GUI``.

``overlays`` structs mirror MATLAB's::

    coords      rows x cols x 1 x 3   scan coordinates of each pixel (rounded with 'nearest';
                                      mean over depth bins for flats/surfaces)
    overlayIm   rows x cols x n       resampled values of the displayed overlays
    alphaMaps   rows x cols x 3 x n
    RGB         rows x cols x 3 x n
    cmap        256 x 3 x n
    colorRange  n x 2
    alphaMap    rows x cols x 3

Agreed fixes (docs/differences.md): the alpha-overlay setRangeToMax branch uses the alpha
overlay's clip (MATLAB's ``clip(1)`` / ``clip(2)`` there name no variable: MATLAB calls
mrUtilities/ImageProcessing/clip.m, which returns 1 and 2 -- see compute_overlay);
setRangeToMaxAcrossSlices[AndScans] use the overlay's own colour range row (MATLAB indexes
``colorRange(1)``/``(2)`` linearly).
"""

from __future__ import annotations

import warnings

import numpy as np

from ..core import memo
from ..io.matfile import MatStruct, is_empty
from ..mlab import mround
from .basespace import flat_depths
from .imgproc import interp2, interp3, rescale2rgb

__all__ = ["compute_overlay", "mask_overlay", "get_overlay_box", "add_base_overlays"]


def _vg(v, *a):
    from ..core.view import view_get
    return view_get(v, *a)


def _pref(name):
    from ..core.prefs import get_pref
    return get_pref(name)


def _ints(x) -> list[int]:
    if is_empty(x):
        return []
    return [int(round(float(t))) for t in np.ravel(np.asarray(x, dtype=float), order="F")]


def _re(x):
    """MATLAB compares the real part of complex numbers."""
    return np.real(x) if np.iscomplexobj(x) else x


def _matlab_ndims(a) -> int:
    s = list(np.shape(a))
    while len(s) > 2 and s[-1] == 1:
        s.pop()
    return max(2, len(s))


def _depth_selection(v, base_num, n_bins_present):
    bins = int(_pref("corticalDepthBins"))
    # refreshMLRDisplay.m:303-304: corticalDepths = 0:1/(corticalDepthBins-1):1, MATLAB's colon
    # (until 2026-12-16 k/(bins-1), which can differ by an ulp; the +-eps selection mostly hides it)
    depths = flat_depths(bins).ravel()
    cd = np.ravel(np.asarray(_vg(v, "corticalDepth", base_num), dtype=float))
    eps = np.finfo(float).eps
    return (depths >= cd[0] - eps) & (depths <= cd[-1] + eps)


# ----------------------------------------------------------------------------------------------
# getOverlayBox / corAnalInterp
# ----------------------------------------------------------------------------------------------
def _interp_overlay(data, coords, method, extrap):
    """interp2/interp3 of one scan overlay at 1-based scan coords (N x 3; MATLAB passes
    (c2, c1, c3) so the sample is data(c1, c2, c3))."""
    if _matlab_ndims(data) == 2:
        d2 = np.asarray(data).reshape(np.shape(data)[:2])
        if not np.all(coords[:, 2] == 1):
            from ..core.mlr import mlr
            mlr.disp("(maskOverlay) This is a 2D image, but asked for coordinates have z that is not one")
        return interp2(d2, coords[:, 1], coords[:, 0], method, extrap)
    return interp3(data, coords[:, 1], coords[:, 0], coords[:, 2], method, extrap)


_COMPLEX_FIELD_CACHE = memo.register("render.overlay.complex_field", limit=4)


def _complex_field(v, scan, analysis_num, amp_o, ph_o):
    """``amp * exp(1j*phase)`` over the whole overlay volume, memoised.

    corAnalInterp interpolates the *complex* field, so the product has to be formed before
    sampling -- over every voxel of the scan, not just the displayed pixels. That costs tens to
    hundreds of ms per redraw on a real scan, independently of how much is on screen, and it
    depends only on the stored overlay data. Keyed on the identity of the two stored data cells
    (replacing overlay data builds a new cell, so the key changes); the cache holds references
    to them to keep the ids valid. The amp and ph overlays of a pair share one entry.
    """
    from ..core.viewget_analysis import overlay_data_cell
    cells = (overlay_data_cell(v, amp_o, analysis_num), overlay_data_cell(v, ph_o, analysis_num))
    key = (id(cells[0]), id(cells[1]), int(scan))
    hit = _COMPLEX_FIELD_CACHE.get(key)
    if hit is not None and hit[0] is cells[0] and hit[1] is cells[1]:
        return hit[2]
    amp = _vg(v, "overlayData", scan, amp_o, analysis_num)
    phase = _vg(v, "overlayData", scan, ph_o, analysis_num)
    if is_empty(amp) or is_empty(phase):
        return None
    out = np.asarray(amp) * np.exp(1j * np.asarray(phase))
    if cells[0] is not None and cells[1] is not None:
        _COMPLEX_FIELD_CACHE.put(key, (cells[0], cells[1], out))
    return out


def _cor_anal_interp(v, scan, analysis_num, coords, method, extrap, overlay_list):
    """corAnalInterp: amp/ph overlays are interpolated as amp*exp(i*ph); amp -> abs, ph ->
    angle in [0, 2pi)."""
    from ..core.mlr import mlr
    out = np.zeros((coords.shape[0], len(overlay_list)))
    for k, o in enumerate(overlay_list):
        if not o:
            out[:, k] = np.nan
            continue
        otype = _vg(v, "overlayType", o, analysis_num)
        if otype == "amp":
            if _vg(v, "overlayType", o + 1, analysis_num) != "ph":
                mlr.warn("(corAnalInterp) Could not find phase associated to overlay"
                         f"{_vg(v, 'overlayName', o, analysis_num)}, using non-complex interpolation")
                data = _vg(v, "overlayData", scan, o, analysis_num)
            else:
                data = _complex_field(v, scan, analysis_num, o, o + 1)
        elif otype == "ph":
            if _vg(v, "overlayType", o - 1, analysis_num) != "amp":
                mlr.warn("(corAnalInterp) Could not find amplitude associated to overlay "
                         f"{_vg(v, 'overlayName', o, analysis_num)}, using non-weighted phase interpolation")
                phase = np.asarray(_vg(v, "overlayData", scan, o, analysis_num))
                data = np.exp(1j * phase)
            else:
                data = _complex_field(v, scan, analysis_num, o - 1, o)
        else:
            data = _vg(v, "overlayData", scan, o, analysis_num)
        if not is_empty(data) and coords.shape[0]:
            vals = _interp_overlay(data, coords, method, extrap)
            if otype == "amp":
                vals = np.abs(vals)
            elif otype == "ph":
                ang = np.angle(vals)
                ang[ang < 0] = ang[ang < 0] + 2 * np.pi
                vals = ang
            out[:, k] = np.real(vals) if np.iscomplexobj(vals) else vals
        else:
            out[:, k] = np.nan
    return out


def get_overlay_box(v, scan, box_info, analysis_num, overlay_list):
    """getOverlayBox (subfunction of maskOverlay): resample overlays at the slice's base coords.
    Returns (images (r, c, nDepths, n), coords (r, c, nDepths or 1, 3))."""
    b2o = box_info["base2overlay"]
    ch = box_info["baseCoordsHomogeneous"]
    dims = box_info["baseDims"]            # [rows cols 1]
    method = box_info["interpMethod"]
    extrap = box_info["interpExtrapVal"]
    overlay_list = list(overlay_list)
    unique, inverse = np.unique(np.asarray(overlay_list, dtype=float), return_inverse=True)
    unique = [int(u) for u in unique]
    interp_fn = _vg(v, "overlayInterpFunction", analysis_num)
    coords = None
    n_depths = 1
    if not is_empty(b2o) and ch is not None:
        ch = np.asarray(ch, dtype=float)
        if ch.ndim == 3 and ch.shape[2] > 1:
            sel = _depth_selection(v, box_info["baseNum"], ch.shape[2])
            ch = ch[:, :, sel]
            n_depths = int(sel.sum())
        npix = int(dims[0] * dims[1])
        coords = (np.asarray(b2o, dtype=float) @ ch.reshape(4, npix * n_depths, order="F")).T[:, :3]
    r, c = int(dims[0]), int(dims[1])
    if coords is None:
        # no base->scan transform: MATLAB returns empty overlay images (only the base shows)
        images = np.full((r, c, 1, len(overlay_list)), np.nan)
        return images, None
    if method == "nearest":
        # MATLAB rounds, then interpolates unique rows only and scatters back: same values
        coords = mround(coords)
    if not is_empty(interp_fn) and interp_fn == "corAnalInterp":
        images = _cor_anal_interp(v, scan, analysis_num, coords, method, extrap, unique)
    elif not is_empty(interp_fn):
        raise NotImplementedError(f"(getOverlayBox) overlayInterpFunction {interp_fn} not ported")
    else:
        images = np.zeros((coords.shape[0] if coords is not None else 0, len(unique)))
        for k, o in enumerate(unique):
            data = _vg(v, "overlayData", scan, o, analysis_num) if o else None
            if o and not is_empty(data) and coords is not None:
                vals = _interp_overlay(data, coords, method, extrap)
                images[:, k] = _re(vals)
            else:
                images[:, k] = np.nan
    images = images.reshape(r, c, n_depths, len(unique), order="F")
    coords = coords.reshape(r, c, n_depths, 3, order="F")
    if n_depths > 1:
        coords = coords.mean(axis=2, keepdims=True)
    images = images[:, :, :, inverse]
    return images, coords


# ----------------------------------------------------------------------------------------------
# maskOverlay
# ----------------------------------------------------------------------------------------------
def mask_overlay(v, overlay_list=None, scan_list=None, box_info=None):
    """[maskOverlays overlays overlayCoords] = maskOverlay(view,overlayList,scanList,boxInfo)
    (the boxInfo form: overlays resampled at a slice's base coords). Returns lists (one entry
    per scan) of masks (r,c,d,n bool), overlay values (r,c,d,n) and coords."""
    clip_across = bool(_vg(v, "clipAcrossOverlays"))
    n_in_analysis = int(_vg(v, "numberofOverlays") or 0)
    analysis_num = _vg(v, "currentAnalysis")
    if scan_list is None:
        scan_list = list(range(1, int(_vg(v, "nScans")) + 1))
    if overlay_list is None:
        overlay_list = list(range(1, n_in_analysis + 1))
    overlay_list = [int(o) for o in overlay_list]
    if clip_across:
        to_get = list(range(1, n_in_analysis + 1))
    else:
        to_get = list(overlay_list)
        overlay_list = list(range(1, len(to_get) + 1))
    if box_info is None:
        raise NotImplementedError("(maskOverlay) only the boxInfo (slice) form is ported")
    box_info = dict(box_info)
    if is_empty(box_info.get("interpMethod")):
        box_info["interpMethod"] = _pref("interpMethod") or "linear"
    if box_info.get("interpExtrapVal") is None:
        box_info["interpExtrapVal"] = np.nan
    if is_empty(box_info.get("corticalDepth")) and not is_empty(box_info.get("baseNum")):
        box_info["corticalDepth"] = _vg(v, "corticalDepth", box_info["baseNum"])

    masks_out, data_out, coords_out = [], [], []
    for scan in scan_list:
        data, coords = get_overlay_box(v, scan, box_info, analysis_num, to_get)
        coords_out.append(coords)
        mask = np.ones(data.shape, dtype=bool)
        for k, o in enumerate(to_get):
            d = data[:, :, :, k]
            if d.size and not np.all(np.isnan(d)):
                clip = np.ravel(np.asarray(_vg(v, "overlayClip", o), dtype=float))
                diff = clip[1] - clip[0]
                with np.errstate(invalid="ignore"):
                    if diff > 0:
                        mask[:, :, :, k] = ((d >= clip[0]) & (d <= clip[1])) | np.isnan(d)
                    elif diff < 0:
                        mask[:, :, :, k] = ((d >= clip[0]) | (d <= clip[1])) | np.isnan(d)
                    else:
                        mask[:, :, :, k] = np.isnan(d)
        if clip_across:
            mask = np.repeat(np.all(mask, axis=3, keepdims=True), mask.shape[3], axis=3)
        shape = data.shape[:3] + (len(overlay_list),)
        m_out = np.ones(shape, dtype=bool)
        d_out = np.full(shape, np.nan)
        for j, o in enumerate(overlay_list):
            if o:
                m_out[:, :, :, j] = mask[:, :, :, o - 1]
                d_out[:, :, :, j] = data[:, :, :, o - 1]
        m_out[np.isnan(d_out)] = False
        masks_out.append(m_out)
        data_out.append(d_out)
    return masks_out, data_out, coords_out


# ----------------------------------------------------------------------------------------------
# computeOverlay
# ----------------------------------------------------------------------------------------------
def compute_overlay(v, base2overlay, base_coords_homogeneous, base_dims, alpha=None, base_num=None):
    """overlays = computeOverlay(view,base2overlay,baseCoordsHomogeneous,baseDims,[alpha],[baseNum])"""
    if base_num is None:
        base_num = _vg(v, "curbase")
    cur = _ints(_vg(v, "currentOverlay"))
    n = len(cur)
    analysis_num = _vg(v, "currentAnalysis")
    scan = _vg(v, "curscan")
    dims = [int(x) for x in np.ravel(base_dims)]
    box = {"base2overlay": base2overlay, "baseCoordsHomogeneous": base_coords_homogeneous,
           "baseDims": dims + [1], "baseNum": base_num}
    overlays = MatStruct()
    nscans = _vg(v, "nscans") or 0
    if not (n and not is_empty(scan) and scan and nscans):
        overlays.coords = None
        overlays.overlayIm = None
        overlays.RGB = None
        return overlays

    cur_alpha = [0] * n
    for i, o in enumerate(cur):
        num = _vg(v, "overlayNum", _vg(v, "alphaOverlay", o))
        if not is_empty(num):
            cur_alpha[i] = int(np.ravel(num)[0])
    cur_all = cur + cur_alpha
    ch = np.asarray(base_coords_homogeneous) if base_coords_homogeneous is not None else None
    multi_depth = ch is not None and ch.ndim == 3 and ch.shape[2] > 1
    cor_anal = _vg(v, "overlayInterpFunction", analysis_num) == "corAnalInterp"
    projection = _pref("multiSliceProjectionMethod")
    types, partners = [], []
    if cor_anal and multi_depth and projection == "Average":
        for o in cur_all:
            if o:
                t = _vg(v, "overlayType", o, analysis_num)
                types.append(t)
                partners.append(o + 1 if t == "amp" else (o - 1 if t == "ph" else 0))
            else:
                types.append("none")
                partners.append(0)
        cur_all = cur_all + partners

    masks, images, coords = mask_overlay(v, cur_all, [scan], box)
    overlays.coords = coords[0]      # None when there is no base->scan transform
    masks, images = masks[0], images[0]
    alpha_masks = masks[:, :, :, n:2 * n]
    ov_masks = masks[:, :, :, :n]

    if images.shape[2] > 1:
        ov_masks = np.any(ov_masks, axis=2, keepdims=True)
        alpha_masks = np.any(alpha_masks, axis=2, keepdims=True)
        if projection == "Average":
            if cor_anal:
                partner_imgs = images[:, :, :, 2 * n:4 * n]
                imgs = images[:, :, :, :2 * n].astype(complex)
                for i in range(2 * n):
                    if partners[i]:
                        if types[i] == "amp":
                            imgs[:, :, :, i] = imgs[:, :, :, i] * np.exp(1j * partner_imgs[:, :, :, i])
                        elif types[i] == "ph":
                            imgs[:, :, :, i] = partner_imgs[:, :, :, i] * np.exp(1j * imgs[:, :, :, i])
                    elif types[i] == "ph":
                        imgs[:, :, :, i] = np.exp(1j * imgs[:, :, :, i])
                if not np.any(np.iscomplex(imgs)):
                    imgs = imgs.real
            else:
                imgs = images
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                nan = np.isnan(imgs)
                cnt = np.sum(~nan, axis=2, keepdims=True)
                tot = np.sum(np.where(nan, 0, imgs), axis=2, keepdims=True)
                imgs = tot / cnt                     # nanmean (NaN where all NaN)
            if cor_anal:
                for i in range(n):
                    if types[i] == "amp":
                        imgs[:, :, :, i] = np.abs(imgs[:, :, :, i])
                    elif types[i] == "ph":
                        ang = np.angle(imgs[:, :, :, i])
                        ang[ang < 0] = ang[ang < 0] + 2 * np.pi
                        imgs[:, :, :, i] = ang
            alpha_imgs = imgs[:, :, :, n:2 * n]
            ov_imgs = imgs[:, :, :, :n]
            if np.iscomplexobj(ov_imgs) and not np.any(np.iscomplex(ov_imgs)):
                ov_imgs = ov_imgs.real
        elif projection == "Maximum Intensity Projection":
            alpha_src = images[:, :, :, n:2 * n]
            src = images[:, :, :, :n]
            r, c = src.shape[:2]
            ov_imgs = np.full((r, c, 1, n), np.nan)
            alpha_imgs = np.full((r, c, 1, n), np.nan)
            for i in range(n):
                s = src[:, :, :, i]
                allnan = np.all(np.isnan(s), axis=2)
                idx = np.argmax(np.where(np.isnan(s), -np.inf, s), axis=2)
                idx[allnan] = 0
                mx = np.take_along_axis(s, idx[:, :, None], axis=2)[:, :, 0]
                ov_imgs[:, :, 0, i] = mx
                alpha_imgs[:, :, 0, i] = np.take_along_axis(alpha_src[:, :, :, i], idx[:, :, None], axis=2)[:, :, 0]
        else:
            raise NotImplementedError(f"multiSliceProjectionMethod {projection!r}")
    else:
        alpha_imgs = images[:, :, :, n:2 * n]
        ov_imgs = images[:, :, :, :n]

    overlays.overlayIm = ov_imgs[:, :, 0, :]            # permute(...,[1 2 4 3])
    r, c = ov_imgs.shape[:2]
    overlays.alphaMaps = np.full((r, c, 3, n), np.nan)
    overlays.RGB = np.full((r, c, 3, n), np.nan)
    exponents = [float(x) for x in np.ravel(np.asarray(_vg(v, "alphaOverlayExponent"), dtype=float))]
    overlays.cmap = None      # sized from the first overlay's colormap (MATLAB grows the array)
    overlays.colorRange = np.zeros((n, 2))
    for i in range(n):
        if alpha is None:
            # MATLAB quirk kept: only fetched on the first iteration -> every overlay uses the
            # first overlay's alpha
            alpha = float(np.ravel(_vg(v, "alpha", cur[i]))[0])
        mask_i = ov_masks[:, :, 0, i]
        if not cur_alpha[i]:
            overlays.alphaMaps[:, :, :, i] = (alpha * mask_i)[:, :, None]
        else:
            a_img = alpha_imgs[:, :, 0, i]
            rng = np.ravel(np.asarray(_vg(v, "overlayRange", cur_alpha[i]), dtype=float)).copy()
            if _vg(v, "overlayCtype", cur_alpha[i]) == "setRangeToMax":
                # FIX: computeOverlay.m:168/170 write clip(1) / clip(2) with no variable 'clip'
                # in scope, so MATLAB silently calls the function clip --
                # mrUtilities/ImageProcessing/clip.m, ahead of R2024a's built-in clip(x,lo,hi)
                # when mrTools is added to the front of the path (behind it, clip(1) is an
                # error). Given a scalar and no limits, clip.m takes them from hist(x, 100),
                # whose bins around a constant are centred on the integers: clip(1) is 1 and
                # clip(2) is 2, and MATLAB's alpha range is [max(1, min), min(max, 2)] -- clamped
                # to [1 2] whatever the alpha overlay's values. We use the alpha overlay's clip.
                clip = np.ravel(np.asarray(_vg(v, "overlayClip", cur_alpha[i]), dtype=float))
                vals = _re(a_img[mask_i])
                if vals.size:
                    # MATLAB max/min ignore NaN: fmax/fmin keep the clip if all values are NaN
                    rng[0] = np.fmax(clip[0], np.nanmin(vals) if np.any(~np.isnan(vals)) else np.nan)
                    rng[1] = np.fmin(np.nanmax(vals) if np.any(~np.isnan(vals)) else np.nan, clip[1])
            a = (a_img - rng[0]) / (rng[1] - rng[0])
            e = exponents[i] if i < len(exponents) else 1.0
            if e < 0:
                e = -e
                a = 1 - a
            with np.errstate(invalid="ignore"):
                if float(e).is_integer() or not np.any(_re(a) < 0):
                    a = alpha * np.power(a, e)
                else:
                    # MATLAB: a negative base with a fractional exponent is complex and the
                    # comparisons below use the real part
                    a = alpha * np.power(np.asarray(a, dtype=complex), e)
            a = _re(a).copy() if np.iscomplexobj(a) else a.copy()
            a[np.isnan(a)] = 0
            a[a > alpha] = alpha
            a[a < 0] = 0
            a = a * mask_i
            overlays.alphaMaps[:, :, :, i] = (a * alpha_masks[:, :, 0, i])[:, :, None]

        cm = np.asarray(_vg(v, "overlayCmap", cur[i]), dtype=float)
        if overlays.cmap is None:
            overlays.cmap = np.zeros((cm.shape[0], 3, n))
        overlays.cmap[:, :, i] = cm
        ctype = _vg(v, "overlayCtype", cur[i])
        if _vg(v, "baseType") == 0 and _vg(v, "baseMultiAxis") and ctype == "setRangeToMax":
            ctype = "setRangeToMaxAcrossSlices"
        im_i = overlays.overlayIm[:, :, i]
        if ctype == "normal":
            if _pref("overlayRangeBehaviour") == "New":
                cr = _vg(v, "overlayColorRange", cur[i])
            else:
                cr = _vg(v, "overlayRange", cur[i])
            overlays.colorRange[i, :] = np.ravel(np.asarray(cr, dtype=float))
        elif ctype == "setRangeToMax":
            overlays.colorRange[i, :] = np.ravel(np.asarray(_vg(v, "overlayClip", cur[i]), dtype=float))
            if np.any(mask_i):
                vals = _re(im_i[mask_i])
                overlays.colorRange[i, 0] = max(overlays.colorRange[i, 0], np.nanmin(vals))
                overlays.colorRange[i, 1] = min(np.nanmax(vals), overlays.colorRange[i, 1])
        elif ctype == "setRangeToMaxAroundZero":
            overlays.colorRange[i, :] = np.ravel(np.asarray(_vg(v, "overlayClip", cur[i]), dtype=float))
            if np.any(mask_i):
                # Deviation (docs/differences.md, "Fixed on purpose"): computeOverlay.m takes
                # max(abs(overlayIm(mask))), which indexes the first r*c elements -- overlay 1's
                # values, whichever overlay is being scaled (its setRangeToMax branch uses the
                # overlay's own slab). Use this overlay's values.
                maxval = np.nanmax(np.abs(_re(overlays.overlayIm[:, :, i][mask_i])))
                overlays.colorRange[i, :] = [-maxval, maxval]
        elif ctype in ("setRangeToMaxAcrossSlices", "setRangeToMaxAcrossSlicesAndScans"):
            overlays.colorRange[i, :] = np.ravel(np.asarray(_vg(v, "overlayClip", cur[i]), dtype=float))
            if ctype == "setRangeToMaxAcrossSlices":
                mn = _vg(v, "minOverlaydata", cur[i], analysis_num, scan)
                mx = _vg(v, "maxOverlaydata", cur[i], analysis_num, scan)
            else:
                mn = _vg(v, "minOverlaydata", cur[i], analysis_num)
                mx = _vg(v, "maxOverlaydata", cur[i], analysis_num)
            # FIX: MATLAB compares with colorRange(1)/(2) (linear indexing: overlay 1's row)
            if not is_empty(mn):
                overlays.colorRange[i, 0] = max(float(np.ravel(mn)[0]), overlays.colorRange[i, 0])
            if not is_empty(mx):
                overlays.colorRange[i, 1] = min(float(np.ravel(mx)[0]), overlays.colorRange[i, 1])
        overlays.RGB[:, :, :, i] = rescale2rgb(_re(ov_imgs[:, :, 0, i]), overlays.cmap[:, :, i],
                                               overlays.colorRange[i, :])
    if alpha is None:
        alpha = float(np.ravel(_vg(v, "alpha"))[0])
    overlays.alphaMap = alpha * np.any(overlays.alphaMaps != 0, axis=3)
    return overlays


# ----------------------------------------------------------------------------------------------
# addBaseOverlays
# ----------------------------------------------------------------------------------------------
def add_base_overlays(v, base_num, overlays: MatStruct) -> MatStruct:
    """overlays = addBaseOverlays(v,baseNum,overlays): append the base's own overlay layer
    (constant colour or X x Y x 3 image) with baseOverlayAlpha; blanks the colorbar (cmap [])."""
    from ..core.mlrutil import color2rgb
    base_overlay = _vg(v, "baseOverlay", base_num)
    if is_empty(base_overlay):
        return overlays
    dims = [int(x) for x in np.ravel(_vg(v, "baseDims", base_num))]
    a = _vg(v, "baseOverlayAlpha", base_num)
    if np.size(a) == 1:
        a = np.ones((dims[0], dims[1], 3)) * float(np.ravel(a)[0])
    rgb_layers = overlays.RGB
    k = 0 if is_empty(rgb_layers) else rgb_layers.shape[3]
    if isinstance(base_overlay, str):
        base_overlay = color2rgb(base_overlay)
    bo = np.asarray(base_overlay, dtype=float)
    layer = None
    if bo.size == 3:
        layer = np.broadcast_to(bo.ravel().reshape(1, 1, 3), (dims[0], dims[1], 3)).copy()
    elif bo.shape != (dims[0], dims[1], 3):
        from ..core.mlr import mlr
        mlr.disp("(addBaseOverlays) Expecting baseOverlay to be XxYx3")
    else:
        layer = bo
    def _append(arr, new):
        if is_empty(arr):
            return new[:, :, :, None]
        return np.concatenate([arr, new[:, :, :, None]], axis=3)
    if layer is not None:
        overlays.RGB = _append(rgb_layers, layer)
    overlays.alphaMaps = _append(overlays.get("alphaMaps"), np.asarray(a, dtype=float))
    overlays.cmap = None
    overlays.range = np.array([[0.0, 1.0]])
    return overlays
