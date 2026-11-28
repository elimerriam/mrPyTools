"""ROI display geometry: which image pixels each visible ROI covers and the outline segments
mrLoadRet draws (``displayROIs``, ``getROIBaseCoords``, ``getROIImageCoords`` in
refreshMLRDisplay.m, and ``ROI/xformROIcoords.m``).

``roi_display(v, ...)`` returns a list indexed like MATLAB's ``roi`` cell (entry r-1 for ROI r,
None for ROIs that are not visible). Each entry is a MatStruct with ``roiBaseCoords``,
``x``/``y`` (1-based image row/column of every ROI pixel), ``s``, ``color`` (RGB) and, for 2-D
bases, ``lines`` (MatStruct x, y: 2 x nSegments, axes units: x = column, y = row) or, for
surfaces, ``vertices`` and ``overlayImage`` (nVtx x 3, NaN outside the ROI).
"""

from __future__ import annotations

import numpy as np

from ..core import memo
from ..io.matfile import MatStruct, is_empty
from ..mlab import mround

__all__ = ["xform_roi_coords", "get_roi_base_coords", "get_roi_image_coords", "roi_display",
           "roi_lines", "mr_sub2ind"]


def _vg(v, *a):
    from ..core.view import view_get
    return view_get(v, *a)


# ----------------------------------------------------------------------------------------------
# MATLAB helpers
# ----------------------------------------------------------------------------------------------
def mr_sub2ind(dims, *subs) -> np.ndarray:
    """mrSub2ind: 1-based linear index (column-major); NaN where any subscript is outside
    ``[1, dims]`` or NaN."""
    subs = [np.asarray(s, dtype=float) for s in subs]
    dims = [int(d) for d in np.ravel(dims)[:len(subs)]]
    bad = np.zeros(subs[0].shape, dtype=bool)
    for s, d in zip(subs, dims):
        bad |= np.isnan(s) | (s < 1) | (s > d)
    out = np.full(subs[0].shape, np.nan)
    good = ~bad
    lin = np.zeros(int(good.sum()))
    mult = 1
    for s, d in zip(subs, dims):
        lin = lin + (s[good] - 1) * mult
        mult *= d
    out[good] = lin + 1
    return out


def _ismember_loc(a, b):
    """[tf loc] = ismember(a, b) for numeric vectors: loc = lowest index (1-based) in b, 0 if
    absent; NaN is never a member.

    Vectorised (sort + searchsorted): the obvious Python loop costs ~0.7 s per refresh on a
    140k-vertex surface, which dominated the whole display pipeline."""
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    loc = np.zeros(a.shape, dtype=np.int64)
    if a.size == 0 or b.size == 0:
        return loc > 0, loc
    b_idx = np.flatnonzero(~np.isnan(b))                  # NaN is never a member
    if b_idx.size == 0:
        return loc > 0, loc
    order = b_idx[np.argsort(b[b_idx], kind="stable")]    # stable: equal values keep their order
    values = b[order]
    keep = np.empty(values.shape, dtype=bool)             # first occurrence of each value
    keep[0] = True
    np.not_equal(values[1:], values[:-1], out=keep[1:])
    uniq = values[keep]
    starts = np.flatnonzero(keep)
    first_idx = np.minimum.reduceat(order, starts)        # lowest original index per value
    good = np.flatnonzero(~np.isnan(a))
    if good.size:
        pos = np.searchsorted(uniq, a[good])
        pos_c = np.clip(pos, 0, uniq.size - 1)
        hit = uniq[pos_c] == a[good]
        loc[good[hit]] = first_idx[pos_c[hit]] + 1        # 1-based
    return loc > 0, loc


def _ind2sub(dims, idx):
    idx = np.asarray(idx, dtype=np.int64) - 1
    out = []
    for d in dims[:-1]:
        out.append(idx % d + 1)
        idx = idx // d
    out.append(idx + 1)
    return out


def _colon(a, d, b):
    """MATLAB a:d:b with its symmetric evaluation (first half from a, second half from b)."""
    n = int(np.floor((b - a) / d + 1e-10)) + 1
    if n <= 0:
        return np.zeros(0)
    k = np.arange(n)
    vals = np.where(k < n / 2, a + k * d, b - (n - 1 - k) * d)
    return vals


# ----------------------------------------------------------------------------------------------
# xformROIcoords
# ----------------------------------------------------------------------------------------------
def xform_roi_coords(coords, xform, input_vox, output_vox, samp_rate=None):
    """newcoords = xformROIcoords(coords,xform,inputVoxSize,outputVoxSize,[sampRate]).

    Identity xform and equal voxel sizes: round + unique. Otherwise each ROI voxel is
    supersampled (odd rate >= 4x the size ratio per axis), transformed, rounded, partial volumes
    accumulated, and the ``round(N*vol_in/vol_out)`` best-covered voxels kept (4 x M)."""
    if is_empty(coords):
        return None
    coords = np.asarray(coords, dtype=float)
    xform = np.asarray(xform, dtype=float)
    iv = np.ravel(np.asarray(input_vox, dtype=float))
    ov = np.ravel(np.asarray(output_vox, dtype=float))
    rv = 10000000
    if (np.array_equal(mround(xform * rv) / rv, np.eye(4))
            and np.array_equal(mround(iv * rv) / rv, mround(ov * rv) / rv)):
        c = mround(coords)
        mx = np.nanmax(c)                     # MATLAB max ignores NaN
        lin = mr_sub2ind([mx, mx, mx], c[0], c[1], c[2])
        good = lin[~np.isnan(lin)]
        u = np.unique(good)
        nanpart = lin[np.isnan(lin)]          # MATLAB unique keeps every NaN, at the end
        x, y, z = _ind2sub([int(mx)] * 3, u) if u.size else (np.zeros(0),) * 3
        new = np.vstack([np.concatenate([x, np.full(nanpart.size, np.nan)]),
                         np.concatenate([y, np.full(nanpart.size, np.nan)]),
                         np.concatenate([z, np.full(nanpart.size, np.nan)]),
                         np.ones(u.size + nanpart.size)])
        return new
    if samp_rate is None:
        samp_rate = np.ceil(iv / ov) * 4
        samp_rate = 2 * np.floor(samp_rate / 2) + 1
    samp_rate = np.ravel(samp_rate).astype(float)
    tmp = xform @ coords
    ratio = mround(iv / ov + 1)
    min_pos = np.floor(np.nanmin(tmp[:3], axis=1)) - ratio
    max_pos = np.ceil(np.nanmax(tmp[:3], axis=1)) + ratio
    dims = (max_pos - min_pos + 1).astype(np.int64)
    counts = np.zeros(int(np.prod(dims)), dtype=np.int64)
    offs = [_colon(-.5 + 1 / (2 * s), 1 / s, .5 - 1 / (2 * s)) for s in samp_rate]
    n = coords.shape[1]
    # MATLAB reuses tmpNewCoords: its 4th row is carried from one transform to the next
    row4 = tmp[3].copy()
    for xo in offs[0]:
        for yo in offs[1]:
            for zo in offs[2]:
                t = np.empty_like(coords)
                t[0] = coords[0] + xo
                t[1] = coords[1] + yo
                t[2] = coords[2] + zo
                t[3] = row4
                t = xform @ t
                row4 = t[3].copy()
                sub = mround(t[:3]) - min_pos.reshape(3, 1)
                lin = mr_sub2ind(dims, sub[0], sub[1], sub[2])
                lin = lin[~np.isnan(lin)].astype(np.int64)
                np.add.at(counts, lin - 1, 1)
    # accum = counts * (1/prod(sampRate)) accumulated: a monotonic function of the count, so
    # sorting counts (stably) orders voxels exactly as MATLAB's sort(accum)
    order = np.argsort(counts, kind="stable") + 1
    nonzero = int(np.count_nonzero(counts))
    new_size = int(mround(np.prod(iv) * n / np.prod(ov)))
    new_size = min(nonzero, new_size)
    keep = order[len(order) - new_size:] if new_size > 0 else np.zeros(0, dtype=np.int64)
    if keep.size == 0:
        return None
    x, y, z = _ind2sub([int(d) for d in dims], keep)
    new = np.vstack([x + min_pos[0], y + min_pos[1], z + min_pos[2], np.ones(keep.size)]).astype(float)
    return new


# ----------------------------------------------------------------------------------------------
# getROIBaseCoords / getROIImageCoords
# ----------------------------------------------------------------------------------------------
_ROI_BASE_COORDS_CACHE = memo.register("render.rois.get_roi_base_coords", limit=16)


def get_roi_base_coords(v, base_num, roi_num):
    """getROIBaseCoords: ROI coords in base voxels (rounded, 4 x M), or None.

    Memoised. The result depends on the ROI's coordinates and the base<->ROI transform but not
    on the displayed slice, yet refreshMLRDisplay recomputes it on every redraw; when the ROI
    and base voxels differ, ``xformROIcoords`` supersamples every ROI voxel, which cost ~200 ms
    per slice change on the example session. ``viewGet roiCoords`` returns the stored array
    itself and ROI edits replace that array rather than mutating it, so its identity is a sound
    cache key; the transform and the two voxel sizes are part of the key as well.

    A singular base2roi (a base whose sform is degenerate): MATLAB's ``inv`` prints "Warning:
    Matrix is singular to working precision." and returns Inf, so no ROI voxel lands in the
    base and the ROI shows none; here the same warning (``mlr.disp``, at every redraw, as
    MATLAB's) and None (numpy's inv raised, which stopped the redraw)."""
    base_vox = _vg(v, "baseVoxelSize", base_num)
    roi_coords = _vg(v, "roiCoords", roi_num)
    roi_vox = _vg(v, "roiVoxelSize", roi_num)
    base2roi = _vg(v, "base2roi", roi_num, base_num)
    if is_empty(roi_coords) or is_empty(base2roi):
        return None
    key = (id(roi_coords), np.asarray(base2roi, dtype=float).tobytes(),
           np.asarray(roi_vox, dtype=float).tobytes(), np.asarray(base_vox, dtype=float).tobytes())
    hit = _ROI_BASE_COORDS_CACHE.get(key)
    if hit is not None and hit[0] is roi_coords:
        return hit[1]
    try:
        roi2base = np.linalg.inv(np.asarray(base2roi, dtype=float))
    except np.linalg.LinAlgError:
        from ..core.mlr import mlr
        mlr.disp("Warning: Matrix is singular to working precision.")
        return None
    c = xform_roi_coords(roi_coords, roi2base, roi_vox, base_vox)
    out = None if c is None else mround(c)
    _ROI_BASE_COORDS_CACHE.put(key, (roi_coords, out))
    return out


def get_roi_image_coords(v, roi_base_coords, slice_index, base_num, coords_h, image_dims):
    """[x y s] = getROIImageCoords(...): 1-based image row (x) and column (y) of the base pixels
    holding ROI voxels; ``s`` = through-plane coordinate (volumes only)."""
    from ..core.prefs import get_pref
    if roi_base_coords is None or roi_base_coords.size == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    cm = _vg(v, "baseCoordMap", base_num)
    if isinstance(cm, MatStruct) and "dims" in cm:
        base_dims = [int(d) for d in np.ravel(cm.dims)]
    else:
        base_dims = [int(d) for d in np.ravel(_vg(v, "baseDims"))]
    ch = np.asarray(coords_h, dtype=float)
    image_dims = [int(d) for d in np.ravel(image_dims)]
    rb = np.asarray(roi_base_coords, dtype=float)
    if is_empty(cm):
        inplane = [k for k in (1, 2, 3) if k != slice_index]
        h = ch.reshape(4, -1, order="F")
        dims2 = [base_dims[inplane[0] - 1], base_dims[inplane[1] - 1]]
        base_lin = mr_sub2ind(dims2, h[inplane[0] - 1], h[inplane[1] - 1])
        roi_lin = mr_sub2ind(dims2, rb[inplane[0] - 1], rb[inplane[1] - 1])
        tf, loc = _ismember_loc(roi_lin, base_lin)
        roi_idx = np.nonzero(tf)[0]
        base_idx = loc[roi_idx]
        s = rb[slice_index - 1, roi_idx]
    else:
        npix = image_dims[0] * image_dims[1]
        if ch.ndim == 3 and ch.shape[2] > 1:
            cd = np.ravel(np.asarray(_vg(v, "corticalDepth", base_num), dtype=float))
            bins = int(get_pref("corticalDepthBins"))
            depths = np.arange(bins) / (bins - 1)
            eps = np.finfo(float).eps
            sel = (depths >= cd[0] - eps) & (depths <= cd[-1] + eps)
            nd = int(sel.sum())
            h = ch[:, :, sel].reshape(4, npix * nd, order="F")
        else:
            nd = 1
            h = ch.reshape(4, -1, order="F")
        h = mround(h)
        base_lin = mr_sub2ind(base_dims, h[0], h[1], h[2])
        roi_lin = mr_sub2ind(base_dims, rb[0], rb[1], rb[2])
        tf, _ = _ismember_loc(base_lin, roi_lin)
        if nd > 1:
            ratio = float(get_pref("roiCorticalDepthDisplayRatio"))
            tf = tf.reshape(npix, nd, order="F").sum(axis=1) >= nd * ratio
        base_idx = np.nonzero(tf)[0] + 1
        s = np.zeros(0)
    if base_idx.size == 0:
        return np.zeros(0), np.zeros(0), s
    x, y = _ind2sub(image_dims, base_idx)
    return x.astype(float), y.astype(float), np.asarray(s, dtype=float)


# ----------------------------------------------------------------------------------------------
# outline segments
# ----------------------------------------------------------------------------------------------
def _runs(lines):
    """Split sorted linear edge indices into maximal runs of consecutive values:
    returns (first-of-run, last-of-run) as MATLAB's flip/diff construction does."""
    lines = np.asarray(lines, dtype=float)
    bottom = lines[np.diff(np.concatenate([lines, [np.inf]])) != 1]
    flip = lines[::-1]
    top = flip[np.diff(np.concatenate([flip, [np.inf]])) != -1][::-1]
    return top, bottom


def roi_lines(x, y, image_dims, perimeter: bool) -> MatStruct:
    """The line segments displayROIs draws around ROI pixels (x = rows, y = columns, 1-based).
    ``perimeter``: only the boundary; else every voxel's outline."""
    image_dims = [int(d) for d in np.ravel(image_dims)]
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0 or y.size == 0:
        return MatStruct(x=None, y=None)

    def edges(dims, a, b, a_off, b_off):
        lin = np.sort(mr_sub2ind(dims, np.concatenate([a, a + a_off]), np.concatenate([b, b + b_off])))
        dup = np.concatenate([np.diff(lin) == 0, [False]])
        if perimeter:
            dup2 = dup.copy()
            dup2[np.nonzero(dup)[0] + 1] = True
            dup = dup2
        return lin[~dup]

    fdims = [image_dims[1] + 1, image_dims[0] + 1]          # fliplr(imageDims)+1
    vl = edges(fdims, y, x, 0, 1)                           # sub2ind(..., [y y], [x x+1])
    vt, vb = _runs(vl)
    vty, vtx = _ind2sub(fdims, vt)
    vby, vbx = _ind2sub(fdims, vb)
    hdims = [image_dims[0] + 1, image_dims[1] + 1]
    hl = edges(hdims, x, y, 0, 1)                           # sub2ind(..., [x x], [y y+1])
    hleft, hright = _runs(hl)
    hlx, hly = _ind2sub(hdims, hleft)
    hrx, hry = _ind2sub(hdims, hright)
    lx = np.vstack([np.concatenate([vty - 0.5, hly - 0.5]), np.concatenate([vby + 0.5, hry - 0.5])])
    ly = np.vstack([np.concatenate([vtx - 0.5, hlx - 0.5]), np.concatenate([vbx - 0.5, hrx + 0.5])])
    return MatStruct(x=lx.astype(float), y=ly.astype(float))


def roi_display(v, slice_num, slice_index, base_num, coords_h, image_dims, rotate=0.0) -> list:
    """displayROIs without drawing: per visible ROI, image coords, colour and outline lines
    (2-D bases) or per-vertex colours (surfaces)."""
    from ..core.mlrutil import color2rgb
    from ..core.prefs import get_pref
    n_rois = int(_vg(v, "numberofROIs") or 0)
    rois = [None] * n_rois
    selected = _vg(v, "currentroi")
    order = [int(r) for r in np.ravel(_vg(v, "visibleROIs"))] if not is_empty(_vg(v, "visibleROIs")) else []
    option = _vg(v, "showROIs")
    base_type = int(_vg(v, "baseType", base_num))
    sel_color = get_pref("selectedROIColor")
    if is_empty(sel_color):
        sel_color = [1.0, 1.0, 1.0]
    sel = [int(s) for s in np.ravel(selected)] if not is_empty(selected) else []
    do_perimeter = option in ("all perimeter", "selected perimeter", "group perimeter")
    for r in order:
        roi = MatStruct()
        roi.roiBaseCoords = get_roi_base_coords(v, base_num, r)
        # MATLAB 'if (r == selectedROI)' is true only when every selected ROI equals r
        if sel and all(s == r for s in sel):
            color = _vg(v, "roicolor", r) if (isinstance(sel_color, str) and sel_color == "none") else sel_color
        else:
            color = _vg(v, "roicolor", r)
        x, y, s = get_roi_image_coords(v, roi.roiBaseCoords, slice_index, base_num, coords_h, image_dims)
        roi.x, roi.y, roi.s = x, y, s
        roi.color = np.asarray(color2rgb(color), dtype=float).ravel()
        if base_type == 2:
            vtcs = _vg(v, "baseSurface", base_num).vtcs
            colors = np.full(np.shape(vtcs), np.nan)
            yi = y.astype(np.int64) - 1
            colors[yi, :] = roi.color
            roi.vertices = y
            roi.overlayImage = colors
            rois[r - 1] = roi
            continue
        if base_type == 0:
            keep = s == float(slice_num)
            x, y = x[keep], y[keep]
        roi.lines = roi_lines(x, y, image_dims, do_perimeter)
        rois[r - 1] = roi
    return rois
