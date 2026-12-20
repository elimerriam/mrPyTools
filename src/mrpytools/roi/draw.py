"""``ROI/drawROI.m`` without ``ginput``: the geometry of each drawing tool.

drawROI blocks on mouse input; here the GUI collects the input (see gui/roitools.py) and passes
it in. Image coordinates follow MATLAB axes units: pixel (row r, column c) (1-based) has its
centre at x = c, y = r; ``baseCoords`` = ``cursliceBaseCoords`` (rows x cols x 3) maps displayed
pixels to base voxels, so the new voxels are ``baseCoords(row, col, :)``.
"""

from __future__ import annotations

import numpy as np

from ..core.mlr import mlr
from ..core.view import view_get
from ..io.matfile import is_empty
from ..mlab import mround
from .ops import modify_roi, roi_overlay_mask

__all__ = ["DESCRIPTORS", "find_line_points", "poly_mask", "pixel_mask", "rectangle_coords",
           "polygon_coords", "line_coords", "single_voxel_coords", "contiguous_coords", "draw_roi",
           "held_by_other_rois", "other_rois_mask", "other_rois_coords"]

DESCRIPTORS = ("rectangle", "polygon", "line", "contiguous", "single voxels")


# ----------------------------------------------------------------------------------------------
# primitives
# ----------------------------------------------------------------------------------------------
def _colon1(a, b):
    """MATLAB ``a:b`` (step 1): a, a+1, ... up to b (counted from ``a``, whatever its fraction)."""
    n = int(np.floor(b - a + 1e-10)) + 1
    return a + np.arange(max(n, 0), dtype=float)


def find_line_points(p1, p2):
    """``[x, y] = findLinePoints(p1,p2)``: x,y values along the line between two points.
    Deviation: MATLAB returns nothing for a horizontal/vertical line drawn right-to-left/upwards
    (``x1:x2`` with x1 > x2 is empty); here they are ordered, like the sloped case."""
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    if y2 == y1:
        if x1 == x2:
            raise ValueError("findLinePoints: identical points")
        x = _colon1(min(x1, x2), max(x1, x2))
        y = y1 * np.ones(len(x))
    elif x1 == x2:
        y = _colon1(min(y1, y2), max(y1, y2))
        x = x1 * np.ones(len(y))
    else:
        slope = (y2 - y1) / (x2 - x1)
        b = y1 - slope * x1
        if abs(y2 - y1) > abs(x2 - x1):
            y = _colon1(y1, y2) if y1 < y2 else _colon1(y2, y1)
            x = mround((y - b) / slope)
        else:
            x = _colon1(x1, x2) if x1 < x2 else _colon1(x2, x1)
            y = mround(slope * x + b)
    return x, y


def poly_mask(shape, xi, yi):
    """``roipoly``/``poly2mask``-style mask (rows x cols bool) of the polygon with vertices
    ``x`` = column, ``y`` = row (axes units, pixel centres at integers).

    Scan conversion with the half-open convention measured on MATLAB's poly2mask (phase4_check):
    a pixel centre on the polygon boundary is inside on the bottom/right edges and outside on the
    top/left ones (rows ``ymin < r <= ymax``, columns ``xl < c <= xr``). For vertices that are not
    on pixel centres MATLAB's result differs from this at a few pixels along the edge (centres
    within ~0.06 pixel of an edge, always on its inner side): poly2mask quantises internally.
    """
    xi, yi = np.asarray(xi, float).ravel(), np.asarray(yi, float).ravel()
    nr, nc = shape
    mask = np.zeros(shape, dtype=bool)
    n = xi.size
    if n < 3:
        return mask
    cols = np.arange(1, nc + 1, dtype=float)
    x1, y1 = xi, yi
    x2, y2 = np.roll(xi, -1), np.roll(yi, -1)
    keep = y1 != y2
    x1, y1, x2, y2 = x1[keep], y1[keep], x2[keep], y2[keep]
    lo, hi = np.minimum(y1, y2), np.maximum(y1, y2)
    for r in range(max(1, int(np.floor(yi.min()))), min(nr, int(np.ceil(yi.max()))) + 1):
        sel = (lo < r) & (r <= hi)
        if not sel.any():
            continue
        xs = np.sort(x1[sel] + (r - y1[sel]) * (x2[sel] - x1[sel]) / (y2[sel] - y1[sel]))
        for i in range(0, len(xs) - 1, 2):                      # even-odd fill between crossing pairs
            mask[r - 1, (cols > xs[i]) & (cols <= xs[i + 1])] = True
    return mask


def _homog(base_coords, rows, cols):
    """4 x N from base coords at 1-based (rows, cols)."""
    rows, cols = np.asarray(rows, int).ravel(), np.asarray(cols, int).ravel()
    xyz = base_coords[rows - 1, cols - 1, :3]
    return np.vstack([xyz.T, np.ones(rows.size)])


# ----------------------------------------------------------------------------------------------
# tools -> coords in the base frame (4 x N)
# ----------------------------------------------------------------------------------------------
def _rectangle_block(shape, region):
    """The rows and columns (1-based, inclusive: r1, r2, c1, c2) of the rectangle with the two
    corners ``region``, rounded to pixels -- or None when it is not entirely inside an image of
    ``shape`` (rows, columns)."""
    nr, nc = shape
    p = mround(np.asarray(region, float).reshape(2, 2))
    reg = p[:, ::-1].copy()                            # fliplr: (row, col)
    if reg[:, 0].min() < 1 or reg[:, 0].max() > nr or reg[:, 1].min() < 1 or reg[:, 1].max() > nc:
        return None
    r1, r2 = sorted(reg[:, 0])
    c1, c2 = sorted(reg[:, 1])
    return int(r1), int(r2), int(c1), int(c2)


def rectangle_coords(base_coords, region):
    """``region``: two corner points [(x, y), (x, y)] (x = column, y = row, axes units). Returns
    coords or None when the rectangle is not entirely inside the image (MATLAB warns)."""
    block = _rectangle_block(base_coords.shape[:2], region)
    if block is None:
        mlr.warn("Must choose rect entirely within image boundaries")
        return None
    r1, r2, c1, c2 = block
    block = base_coords[r1 - 1:r2, c1 - 1:c2, :3]
    flat = np.stack([block[:, :, k].ravel(order="F") for k in range(3)], axis=0)
    return np.vstack([flat, np.ones(flat.shape[1])])


def polygon_coords(base_coords, points):
    """``points``: polygon vertices (x = column, y = row). Voxels of the pixels inside."""
    pts = np.asarray(points, float).reshape(-1, 2)
    m = poly_mask(base_coords.shape[:2], pts[:, 0], pts[:, 1])
    idx = np.flatnonzero(m.ravel(order="F"))           # find(polyIm): column-major order
    r, c = np.unravel_index(idx, m.shape, order="F")
    return _homog(base_coords, r + 1, c + 1)


def _line_pixels(shape, points):
    """The pixels (x = column, y = row; 1-based, in the line's order, with its repeats) under the
    polyline through ``points`` that are inside an image of ``shape`` (rows, columns)."""
    pts = np.asarray(points, float).reshape(-1, 2)
    xs, ys = [], []
    for p in range(len(pts) - 1):
        if pts[p, 0] == pts[p + 1, 0] and pts[p, 1] == pts[p + 1, 1]:
            continue                                   # findLinePoints errors on identical points
        x, y = find_line_points(pts[p], pts[p + 1])
        xs.append(x)
        ys.append(y)
    if not xs:
        return np.zeros(0), np.zeros(0)
    x, y = mround(np.concatenate(xs)), mround(np.concatenate(ys))
    nr, nc = shape
    ok = (x >= 1) & (x <= nc) & (y >= 1) & (y <= nr)
    return x[ok], y[ok]


def line_coords(base_coords, points):
    """Voxels under the polyline through ``points`` (x = column, y = row); points outside the image
    are dropped (MATLAB would error)."""
    x, y = _line_pixels(base_coords.shape[:2], points)
    if not x.size:
        return np.zeros((4, 0))
    return _homog(base_coords, y, x)


def _selected_pixels(shape, selected):
    """``selected`` [(x, y)] (column, row) as an n x 2 array of those inside an image of ``shape``."""
    sel = np.asarray(selected, float).reshape(-1, 2)
    nr, nc = shape
    ok = (sel[:, 0] >= 1) & (sel[:, 0] <= nc) & (sel[:, 1] >= 1) & (sel[:, 1] <= nr)
    return sel[ok]


def single_voxel_coords(base_coords, selected):
    """``selected``: [(x, y)] rounded pixel positions (column, row) toggled by the user."""
    sel = _selected_pixels(base_coords.shape[:2], selected)
    if sel.size == 0:
        return np.zeros((4, 0))
    return _homog(base_coords, sel[:, 1], sel[:, 0])


def pixel_mask(shape, descriptor, *, region=None, points=None, selected=None):
    """The pixels of the displayed image (rows x columns, bool) whose voxels :func:`draw_roi`
    takes for this input -- the geometry of rectangle_coords, polygon_coords, line_coords and
    single_voxel_coords, which read the base coordinates of exactly these pixels. For the
    window's picture of an ROI tool's outline before it is accepted (the port's: drawROI shows
    nothing of the kind). An input that takes nothing -- a rectangle not entirely inside the
    image, fewer corners than a polygon or a line needs, a tool that takes no pixels of the
    image ('contiguous') -- gives an empty mask."""
    shape = (int(shape[0]), int(shape[1]))
    mask = np.zeros(shape, dtype=bool)
    if descriptor == "rectangle" and region is not None:
        block = _rectangle_block(shape, region)
        if block is not None:
            r1, r2, c1, c2 = block
            mask[r1 - 1:r2, c1 - 1:c2] = True
    elif descriptor == "polygon" and points is not None:
        pts = np.asarray(points, float).reshape(-1, 2)
        mask = poly_mask(shape, pts[:, 0], pts[:, 1])
    elif descriptor == "line" and points is not None:
        x, y = _line_pixels(shape, points)
        mask[y.astype(np.int64) - 1, x.astype(np.int64) - 1] = True
    elif descriptor == "single voxels" and selected is not None and len(selected):
        sel = _selected_pixels(shape, selected).astype(np.int64)
        mask[sel[:, 1] - 1, sel[:, 0] - 1] = True
    return mask


def _scan_mask(v, scan):
    """Mask of the scan voxels that pass the current overlay(s) clip (+ alpha overlays),
    shape scanDims (the full-volume maskOverlay of drawROI 'contiguous')."""
    dims = [int(d) for d in np.ravel(view_get(v, "scanDims", scan))[:3]]
    i, j, k = np.meshgrid(*[np.arange(1, d + 1, dtype=float) for d in dims], indexing="ij")
    coords = np.vstack([i.ravel(order="F"), j.ravel(order="F"), k.ravel(order="F"), np.ones(i.size)])
    m = roi_overlay_mask(v, coords, scan)
    return m.reshape(dims, order="F")


def _flood(mask, seed):
    """6-connected component of ``mask`` containing ``seed`` (0-based index tuple)."""
    out = np.zeros(mask.shape, dtype=bool)
    stack = [seed]
    out[seed] = True
    shp = mask.shape
    while stack:
        x, y, z = stack.pop()
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            a, b, c = x + dx, y + dy, z + dz
            if 0 <= a < shp[0] and 0 <= b < shp[1] and 0 <= c < shp[2] and mask[a, b, c] and not out[a, b, c]:
                out[a, b, c] = True
                stack.append((a, b, c))
    return out


def _flat_mask_space(v, mask, scan, base_num):
    """getBaseSpaceOverlay for a flat map: the scan-space ``mask`` resampled (nearest) onto the flat
    grid at every cortical depth bin. Returns (mask (rows, cols, bins) with NaN -> 0,
    coords (rows, cols, bins, 3) = the base coordinates of each flat voxel)."""
    from ..core.prefs import get_pref
    from ..mlab import mcolon
    from ..render.imgproc import interp3, mr_im_rotate
    bins = int(get_pref("corticalDepthBins"))
    rotate = float(view_get(v, "rotate") or 0)
    # getBaseSpaceOverlay's depths, 0:1/(depthBins-1):1 with MATLAB's colon (render/basespace.py
    # flat_depths; one bin: 0:Inf:1 = 0)
    depths = mcolon(0, 1 / (bins - 1) if bins != 1 else np.inf, 1)
    cm = view_get(v, "baseCoordMap", base_num, depths)
    if is_empty(cm):
        raise RuntimeError("(drawROI) no coordMap for this flat map")
    c = np.asarray(cm.coords, dtype=float)
    c = c.reshape(c.shape + (1,) * (5 - c.ndim), order="F")
    x0, y0, z0 = (c[:, :, 0, k, :] for k in range(3))                  # permute(...,[1 2 5 3 4])
    if rotate:
        x, y, z = (np.stack([mr_im_rotate(a[:, :, d], rotate, "bilinear", "crop") for d in range(a.shape[2])],
                            axis=2) for a in (x0, y0, z0))
    else:
        x, y, z = x0, y0, z0
    # getNewSpaceOverlay.m:30-31: the xform rounded to the 7th decimal with MATLAB's round (halves
    # away from zero: a translation of 2.5e-7 is 3e-7; numpy's round, here until 2026-12-16, made
    # it 2e-7), as plot/roibaseoverlay.py rounds it
    base2scan = np.asarray(view_get(v, "base2scan", scan, None, base_num), dtype=float)
    xform = mround(base2scan / 1e-7) * 1e-7
    out = np.full(x.shape, np.nan)
    m = np.asarray(mask, dtype=float)
    for d in range(x.shape[2]):
        h = np.vstack([x[:, :, d].ravel(order="F"), y[:, :, d].ravel(order="F"),
                       z[:, :, d].ravel(order="F"), np.ones(x[:, :, d].size)])
        oc = xform @ h
        vals = interp3(m, oc[1], oc[0], oc[2], "nearest", np.nan)      # interp3(V, c(:,:,2), c(:,:,1), c(:,:,3))
        out[:, :, d] = vals.reshape(x.shape[:2], order="F")
    out[np.isnan(out)] = 0
    return out, np.stack([x, y, z], axis=3)


def contiguous_coords(v, base_coords, seed, across_volume=False):
    """'contiguous': voxels connected (6-neighbourhood) to the clicked voxel through voxels that
    pass the current overlay clip; ``across_volume`` (Alt/Cmd held) takes all of them. ``seed`` =
    (row, col) of the clicked pixel. Volumes, and flat maps (the mask is resampled onto the flat
    grid at every cortical depth and connectivity is evaluated there)."""
    base_num = view_get(v, "currentBase")
    base_type = int(view_get(v, "baseType"))
    if base_type > 1:
        raise NotImplementedError("(drawROI) contiguous voxels on surfaces is not implemented")
    nr, nc = base_coords.shape[:2]
    row, col = int(seed[0]), int(seed[1])
    if not (1 <= row <= nr and 1 <= col <= nc):
        return None
    scan = view_get(v, "currentScan")
    mask = _scan_mask(v, scan)
    if base_type == 1:
        mask, mask_coords = _flat_mask_space(v, mask, scan, base_num)
        mask = mask != 0
        depth = np.ravel(np.asarray(view_get(v, "corticalDepth"), dtype=float))
        bx, by = row, col
        bs = max(1, int(mround(np.mean(np.ceil(depth * mask.shape[2])))))
    else:
        bx, by, bs = (int(x) for x in mround(base_coords[row - 1, col - 1, :3]))
        mask_coords = None
        b2s = np.asarray(view_get(v, "base2scan", scan, None, base_num), dtype=float)
        if np.any(np.abs(b2s - np.eye(4)) > 1e-6):
            # not in scan space: resample the mask at the base voxels (nearest; outside = 0)
            mlr.warn("This would be faster and more accurate if the base space was identical to the scan space")
            bd = [int(d) for d in np.ravel(view_get(v, "baseDims", base_num))[:3]]
            i, j, k = np.meshgrid(*[np.arange(1, d + 1, dtype=float) for d in bd], indexing="ij")
            bc = np.vstack([i.ravel(order="F"), j.ravel(order="F"), k.ravel(order="F"), np.ones(i.size)])
            sc = mround(b2s @ bc)[:3].astype(np.int64)
            sd = np.array(mask.shape)[:, None]
            ok = np.all((sc >= 1) & (sc <= sd), axis=0)
            flat = np.zeros(bc.shape[1], dtype=bool)
            flat[ok] = mask[sc[0, ok] - 1, sc[1, ok] - 1, sc[2, ok] - 1]
            mask = flat.reshape(bd, order="F")
    if across_volume:
        sel = mask
    else:
        if not (1 <= bx <= mask.shape[0] and 1 <= by <= mask.shape[1] and 1 <= bs <= mask.shape[2]
                and mask[bx - 1, by - 1, bs - 1]):
            mlr.warn("(contiguousRoi) Please select a non-zero voxel")
            return None
        sel = _flood(mask, (bx - 1, by - 1, bs - 1))
    idx = np.flatnonzero(sel.ravel(order="F"))
    x, y, z = np.unravel_index(idx, sel.shape, order="F")
    if mask_coords is not None:                        # flat map: the voxel coordinates of the grid points
        xyz = mask_coords[x, y, z, :]
        return np.vstack([xyz.T, np.ones(idx.size)])
    return np.vstack([x + 1, y + 1, z + 1, np.ones(idx.size)]).astype(float)


# ----------------------------------------------------------------------------------------------
# the voxels other ROIs hold (the port's: drawing around them)
# ----------------------------------------------------------------------------------------------
def _voxel_keys(xyz):
    """One integer per column of ``xyz`` (3 x N whole numbers within +-2^20): a voxel's name."""
    off, span = 1 << 20, 1 << 21
    a = np.asarray(xyz, dtype=np.int64)[:3] + off
    return (a[0] * span + a[1]) * span + a[2]


def held_by_other_rois(v, coords):
    """For base coordinates ``coords`` (3 x N or 4 x N, in the current base's voxels): True where
    the voxel a coordinate rounds to belongs to **another ROI that is shown** (viewGet
    visibleROIs: all of them, the selected ones or the group, as ROI > Show says; the current
    ROI apart) -- judged in the base's voxels, as the display places the ROIs
    (render/rois.py get_roi_base_coords). Coordinates that are no voxel (NaN: beside a flat
    map) are held by none."""
    from ..render.rois import get_roi_base_coords
    xyz = np.asarray(coords, dtype=float)[:3]
    held = np.zeros(xyz.shape[1], dtype=bool)
    cur = view_get(v, "currentROI")
    cur = set() if is_empty(cur) else {int(r) for r in np.ravel(cur)}
    shown = view_get(v, "visibleROIs")
    others = [] if is_empty(shown) else sorted({int(r) for r in np.ravel(shown)} - cur)
    if not others or not held.size:
        return held
    ok = np.all(np.isfinite(xyz), axis=0) & np.all(np.abs(xyz) < (1 << 20) - 1, axis=0)
    keys = _voxel_keys(mround(xyz[:, ok]))
    base_num = view_get(v, "currentBase")
    theirs = [get_roi_base_coords(v, base_num, r) for r in others]
    theirs = [np.asarray(c, dtype=float)[:3] for c in theirs if c is not None and np.size(c)]
    # (an ROI drawn beyond a flat map's patch has NaN columns: no voxel, as in the query)
    theirs = [_voxel_keys(c[:, np.all(np.abs(c) < (1 << 20) - 1, axis=0)]) for c in theirs]
    if theirs:
        held[ok] = np.isin(keys, np.concatenate(theirs))
    return held


def _other_rois_shown(v):
    """(the current ROI's number, the numbers of the other ROIs shown), or (None, []) unless
    exactly one ROI is the current one."""
    cur = view_get(v, "currentROI")
    if is_empty(cur) or np.size(cur) != 1:
        return None, []
    cur = int(np.ravel(cur)[0])
    shown = view_get(v, "visibleROIs")
    return cur, ([] if is_empty(shown) else sorted({int(r) for r in np.ravel(shown)} - {cur}))


def other_rois_coords(v):
    """The voxels the other ROIs shown hold **on the current ROI's own grid** (3 x M, whole
    numbers), each ROI's coordinates brought over as combineROIs brings its second ROI to its
    first (viewGet roi2roi and the two voxel sizes: render/rois.py xform_roi_coords); None when
    there are none. What ``draw_roi(..., keep_out=True)`` keeps out of the ROI at the end -- so
    that two ROIs on one grid share no voxel whatever base they were drawn on."""
    from ..render.rois import xform_roi_coords
    cur, others = _other_rois_shown(v)
    parts = []
    for r in others:
        c = view_get(v, "roiCoords", r)
        if is_empty(c):
            continue
        c = np.asarray(c, dtype=float)
        if c.shape[0] == 3:
            c = np.vstack([c, np.ones(c.shape[1])])
        x = xform_roi_coords(c, view_get(v, "roi2roi", r, cur), view_get(v, "roiVoxelSize", r),
                             view_get(v, "roiVoxelSize", cur))
        if x is not None and np.size(x):
            parts.append(np.asarray(mround(np.asarray(x, dtype=float)[:3]), dtype=float))
    return np.hstack(parts) if parts else None


def _base_coords_shown(v):
    """cursliceBaseCoords as draw_roi reads it: rows x columns x 3 (a flat map's mean over its
    cortical depths), or None when no 2-D image's coordinates are there."""
    base_coords = view_get(v, "cursliceBaseCoords")
    if is_empty(base_coords):
        return None
    base_coords = np.asarray(base_coords, dtype=float)
    if base_coords.ndim == 4:
        base_coords = base_coords.mean(axis=3)
    return base_coords


def other_rois_mask(v):
    """The pixels of the displayed 2-D image (rows x columns, bool) that ``draw_roi(...,
    keep_out=True)`` leaves out: those whose voxel another shown ROI holds
    (:func:`held_by_other_rois`); None when no 2-D image's coordinates are there."""
    base_coords = _base_coords_shown(v)
    if base_coords is None or base_coords.ndim != 3:
        return None
    rows, cols = base_coords.shape[:2]
    return held_by_other_rois(v, base_coords[:, :, :3].reshape(rows * cols, 3).T).reshape(rows, cols)


# ----------------------------------------------------------------------------------------------
# drawROI
# ----------------------------------------------------------------------------------------------
def draw_roi(v, descriptor="rectangle", sgn=1, *, region=None, points=None, selected=None,
             seed=None, across_volume=False, vertices=None, keep_out=False) -> bool:
    """``drawROI(view, descriptor, sgn)`` with the mouse input given: add (``sgn`` != 0) or remove
    (``sgn`` == 0) voxels to/from the current ROI. Inputs: ``region`` (rectangle: two corners),
    ``points`` (polygon / line vertices), ``selected`` (single voxels), ``seed`` (contiguous:
    (row, col)), all x = column, y = row in axes units; surfaces: ``vertices`` (0-based; the
    boundary vertices in click order, then one inside vertex). ``keep_out`` (the port's; drawROI
    has no such thing): when adding, the voxels another shown ROI holds are left out -- those
    the display shows as theirs on this base (:func:`held_by_other_rois`: what the window's
    tint leaves out), and, on the ROI's own grid, every voxel one of them has
    (:func:`other_rois_coords`) --: neighbouring ROIs drawn with it share a border and no voxel
    of the ROI's grid. Returns True if the ROI was modified."""
    cur = view_get(v, "currentROI")
    if is_empty(cur):
        mlr.warn("(drawROI) No ROI currently selected.")
        return False
    if len(np.ravel(cur)) > 1:
        mlr.warn("(drawROI) This function cannot be used when several ROIs are selected")
        return False
    if descriptor not in DESCRIPTORS:
        raise ValueError(f"Invalid descriptor: {descriptor}")
    base_num = view_get(v, "currentBase")
    if int(view_get(v, "baseType")) == 2:
        if descriptor != "polygon":
            mlr.warn("(drawROI) This ROI drawing function is not implemented for surfaces")
            return False
        from .surface import surface_polygon_coords
        coords = surface_polygon_coords(v, vertices if vertices is not None else [])
        if coords is None:
            return False
        exclude = None
        if keep_out and sgn and np.size(coords):
            coords = np.asarray(coords, dtype=float)
            coords = coords[:, ~held_by_other_rois(v, coords)]
            exclude = other_rois_coords(v)
        modify_roi(v, coords, view_get(v, "base2roi", None, base_num), view_get(v, "baseVoxelSize", base_num), sgn,
                   exclude=exclude)
        return True
    base_coords = _base_coords_shown(v)
    if base_coords is None:
        mlr.warn("Load base anatomy before drawing an ROI")
        return False

    if descriptor == "rectangle":
        coords = rectangle_coords(base_coords, region)
        if coords is None:
            return False
    elif descriptor == "polygon":
        coords = polygon_coords(base_coords, points)
    elif descriptor == "line":
        coords = line_coords(base_coords, points)
    elif descriptor == "single voxels":
        coords = single_voxel_coords(base_coords, selected)
    else:
        coords = contiguous_coords(v, base_coords, seed, across_volume)
        if coords is None:
            return False

    exclude = None
    if keep_out and sgn and np.size(coords):
        coords = np.asarray(coords, dtype=float)
        coords = coords[:, ~held_by_other_rois(v, coords)]
        exclude = other_rois_coords(v)
    base2roi = view_get(v, "base2roi", None, base_num)
    voxel_size = view_get(v, "baseVoxelSize", base_num)
    modify_roi(v, coords, base2roi, voxel_size, sgn, exclude=exclude)
    return True
