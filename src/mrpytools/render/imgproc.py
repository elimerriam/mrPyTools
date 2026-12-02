"""MATLAB image-processing primitives used by the display pipeline, with MATLAB's exact semantics.

All coordinates are MATLAB's: 1-based, ``x`` = column, ``y`` = row (as in ``interp2``/``meshgrid``).
Arrays keep MATLAB index order (``A[r-1, c-1]`` is ``A(r,c)``).
"""

from __future__ import annotations

import numpy as np

from ..core import memo
# MATLAB round and gray(m) live in mlab; re-exported because many modules import them from here.
from ..mlab import gray as matlab_gray
from ..mlab import mround
from .interpn import Gridded, _cmul_real, normalize_method

__all__ = ["mround", "interp2", "interp3", "interp3_prepare", "mr_im_rotate", "conv2_same", "gaussian_kernel_2d",
           "rescale2rgb", "matlab_gray", "strel_disk", "strel_disk_lines", "strel_square",
           "imdilate", "imerode", "imfill_holes", "bwperim"]


# ----------------------------------------------------------------------------------------------
# interp2 on the default grid (x = 1..ncols, y = 1..nrows)
# ----------------------------------------------------------------------------------------------
#: the order in which interp2 / interp3 hand V to griddedInterpolant: x (the columns) first
_GI_ORDER_2D = (1, 0)
_GI_ORDER_3D = (1, 0, 2)


def _nan_queries(out, coords, sizes):
    """MATLAB's rule for NaN query points (measured in R2025b for interp2 / interp3 'cubic' and
    'spline' and for interpn's four methods; interp_check.m part F probes interp2 / interp3
    'nearest' and 'linear' and a NaN beside an outside coordinate): a point with a NaN coordinate
    is NaN -- also when an extrapval is given -- unless another coordinate is outside [1, n],
    which gives the extrapval. ``out`` is filled with the extrapval already; sets the NaN in
    place."""
    nanq = np.zeros(out.shape, dtype=bool)
    outside = np.zeros(out.shape, dtype=bool)
    for c, n in zip(coords, sizes):
        nanq |= np.isnan(c)
        with np.errstate(invalid="ignore"):
            outside |= (c < 1) | (c > n)
    out[nanq & ~outside] = np.nan


def interp2(A, xq, yq, method: str = "linear", extrapval=None, *, matlab=None,
            warn=None) -> np.ndarray:
    """``interp2(1:ncols, 1:nrows, A, xq, yq, method, extrapval)`` for 'nearest', 'linear' (also
    accepts 'bilinear', as mrImRotate passes it), 'cubic' (cubic convolution) and 'spline'
    (not-a-knot; render/interpn.py, which says what is and is not checked against MATLAB).

    Query points outside ``[1, n]`` on either axis get ``extrapval`` (None: MATLAB's default --
    NaN, except 'spline', which extrapolates with the end cubics); a NaN coordinate gives NaN
    (also with an extrapval: MATLAB R2025b's rule, :func:`_nan_queries`). 'nearest'
    picks ``floor(q + 0.5)`` (ties go up). 'linear' is bilinear on the enclosing cell; corners
    whose weight is exactly 0 do not contribute, so a query on a grid node returns that node's
    value and NaN propagates only from contributing neighbours. Both rules were measured in MATLAB
    (validation/phase2_check.m primitives). A 'spline' of an ``A`` that holds a NaN or an Inf is
    this function's 'linear' (NaN outside without an extrapval), with one warning through ``warn``
    (None: ``mlr.warn``) naming what ``A`` holds -- the port's rule (render/interpn.py).
    ``matlab``: MATLAB's NaN rules (render/interpn.py :class:`~.interpn.Gridded`): 'cubic' counts a
    NaN of weight 0, and a 'spline' drops the rows that hold a NaN (griddedInterpolant sees A's
    columns first, rows last -- interp_check.m part F confirms it) and is NaN everywhere inside
    when the rows it keeps hold an Inf.
    """
    A = np.asarray(A)
    xq = np.asarray(xq, dtype=float)
    yq = np.asarray(yq, dtype=float)
    if normalize_method(method) in ("cubic", "spline"):
        return Gridded(A, method, matlab=matlab, gi_order=_GI_ORDER_2D, warn=warn)([yq, xq],
                                                                                  extrapval)
    return _interp2_grid(A, xq, yq, method, extrapval)


def _interp2_grid(A, xq, yq, method, extrapval):
    """interp2's 'nearest' and 'linear' of the array ``A`` at the float arrays ``xq``, ``yq`` --
    also the 'linear' that a 'spline' of data with NaN or Inf is given (render/interpn.py)."""
    nr, nc = A.shape[0], A.shape[1]
    if extrapval is None:
        extrapval = np.nan
    out_dtype = np.result_type(A.dtype, np.float64)
    out = np.full(xq.shape, extrapval, dtype=out_dtype)
    inside = (xq >= 1) & (xq <= nc) & (yq >= 1) & (yq <= nr)
    if not np.all(inside):
        _nan_queries(out, (xq, yq), (nc, nr))
    if not np.any(inside):
        return out
    xi, yi = xq[inside], yq[inside]
    method = method.lower().lstrip("*")
    if method == "nearest":
        c = np.floor(xi + 0.5).astype(np.int64)
        r = np.floor(yi + 0.5).astype(np.int64)
        c = np.clip(c, 1, nc)
        r = np.clip(r, 1, nr)
        out[inside] = A[r - 1, c - 1]
        return out
    if method not in ("linear", "bilinear"):
        raise ValueError(f"interp2 method {method!r}")
    c0 = np.floor(xi).astype(np.int64)
    r0 = np.floor(yi).astype(np.int64)
    if nc > 1:
        c0 = np.clip(c0, 1, nc - 1)
    else:
        c0 = np.ones_like(c0)
    if nr > 1:
        r0 = np.clip(r0, 1, nr - 1)
    else:
        r0 = np.ones_like(r0)
    c1 = np.minimum(c0 + 1, nc)
    r1 = np.minimum(r0 + 1, nr)
    tx = xi - c0
    ty = yi - r0
    a00 = A[r0 - 1, c0 - 1]
    a01 = A[r0 - 1, c1 - 1]
    a10 = A[r1 - 1, c0 - 1]
    a11 = A[r1 - 1, c1 - 1]
    with np.errstate(invalid="ignore"):                  # (an Inf and a -Inf in a cell: NaN)
        top = _term(a00, 1 - tx) + _term(a01, tx)
        bot = _term(a10, 1 - tx) + _term(a11, tx)
        out[inside] = _term(top, 1 - ty) + _term(bot, ty)
    return out


def _term(a, w):
    """a*w, but 0 where the weight is exactly 0 (MATLAB: zero-weight NaN corners don't count).
    Complex ``a``: numpy's product, except that an Inf in one part leaves the other part its
    value (numpy's ``Inf * 0`` would make it NaN; render/interpn.py ``_cmul_real``)."""
    with np.errstate(invalid="ignore"):
        return np.where(w == 0, 0, _cmul_real(a, w) if np.iscomplexobj(a) else a * w)


# ----------------------------------------------------------------------------------------------
# interp3 on the default grid
# ----------------------------------------------------------------------------------------------
def interp3_prepare(V, method: str = "linear", *, matlab=None, warn=None):
    """What :func:`interp3` can be given in place of V when one volume is sampled many times
    (getNewSpaceOverlay's slice loop): for 'cubic' and 'spline' the :class:`~.interpn.Gridded`
    interpolant of V (its edge samples or slopes made once, interp3's semantics -- a 'spline' of
    a V with a NaN or an Inf: V, for interp3's 'linear', the warning said here, once, through
    ``warn``), otherwise V itself."""
    if normalize_method(method) in ("cubic", "spline"):
        return Gridded(V, method, matlab=matlab, gi_order=_GI_ORDER_3D, warn=warn)
    return V


def interp3(V, xq, yq, zq, method: str = "linear", extrapval=None, *, matlab=None,
            warn=None) -> np.ndarray:
    """``interp3(V, xq, yq, zq, method, extrapval)`` on the default grid: x = column (dim 2),
    y = row (dim 1), z = page (dim 3), all 1-based. So ``interp3(V, c2, c1, c3)`` samples
    ``V(c1, c2, c3)``. Points outside ``[1, n]`` on any axis get ``extrapval`` (None: NaN, as
    MATLAB's default -- except 'spline', which extrapolates); a NaN coordinate gives NaN (also
    with an extrapval -- MATLAB R2025b's rule, :func:`_nan_queries`).
    'nearest' picks ``floor(q + 0.5)``; 'linear' is trilinear, zero-weight corners ignored (as
    interp2); 'cubic' is cubic convolution ('linear' when a dimension has two samples) and
    'spline' the not-a-knot spline; complex data allowed (in 'linear' an Inf in one part of a
    sample leaves the other part its value: render/interpn.py, "Complex data"). A 'spline' of a V
    that holds a NaN or an Inf is this function's 'linear' (NaN outside without an extrapval),
    with one warning through ``warn`` (None: ``mlr.warn``) naming what V holds -- the port's rule,
    render/interpn.py. ``matlab``: MATLAB's NaN rules (render/interpn.py): 'cubic' counts a NaN
    of weight 0, a 'spline' drops the slices (dim 3) that hold a NaN and is NaN everywhere inside
    (the kept slices' range) when the slices it keeps hold an Inf. V may be the result of
    :func:`interp3_prepare` (then ``method``, ``matlab`` and ``warn`` are its)."""
    if isinstance(V, Gridded):
        xq = np.asarray(xq, dtype=float)
        return V([np.asarray(yq, dtype=float), xq, np.asarray(zq, dtype=float)], extrapval)
    V = np.asarray(V)
    xq = np.asarray(xq, dtype=float)
    yq = np.asarray(yq, dtype=float)
    zq = np.asarray(zq, dtype=float)
    if normalize_method(method) in ("cubic", "spline"):
        return Gridded(V, method, matlab=matlab, gi_order=_GI_ORDER_3D, warn=warn)([yq, xq, zq],
                                                                                  extrapval)
    return _interp3_grid(V, xq, yq, zq, method, extrapval)


def _interp3_grid(V, xq, yq, zq, method, extrapval):
    """interp3's 'nearest' and 'linear' of the array ``V`` at the float arrays ``xq``, ``yq``,
    ``zq`` -- also the 'linear' that a 'spline' of data with NaN or Inf is given
    (render/interpn.py)."""
    nr, nc, npg = V.shape[0], V.shape[1], V.shape[2]
    if extrapval is None:
        extrapval = np.nan
    out = np.full(xq.shape, extrapval, dtype=np.result_type(V.dtype, np.float64))
    inside = ((xq >= 1) & (xq <= nc) & (yq >= 1) & (yq <= nr) & (zq >= 1) & (zq <= npg))
    if not np.all(inside):
        _nan_queries(out, (xq, yq, zq), (nc, nr, npg))
    if not np.any(inside):
        return out
    x, y, z = xq[inside], yq[inside], zq[inside]
    method = method.lower().lstrip("*")
    if method == "nearest":
        r = np.clip(np.floor(y + 0.5).astype(np.int64), 1, nr)
        c = np.clip(np.floor(x + 0.5).astype(np.int64), 1, nc)
        p = np.clip(np.floor(z + 0.5).astype(np.int64), 1, npg)
        out[inside] = V[r - 1, c - 1, p - 1]
        return out
    if method not in ("linear", "trilinear"):
        raise NotImplementedError(f"interp3 method {method!r}")

    def lower(q, n):
        i = np.floor(q).astype(np.int64)
        return np.clip(i, 1, n - 1) if n > 1 else np.ones_like(i)
    r0, c0, p0 = lower(y, nr), lower(x, nc), lower(z, npg)
    r1, c1, p1 = np.minimum(r0 + 1, nr), np.minimum(c0 + 1, nc), np.minimum(p0 + 1, npg)
    ty, tx, tz = y - r0, x - c0, z - p0
    acc = 0
    with np.errstate(invalid="ignore"):                  # (an Inf and a -Inf in a cell: NaN)
        for rr, wr in ((r0, 1 - ty), (r1, ty)):
            for cc, wc in ((c0, 1 - tx), (c1, tx)):
                for pp, wp in ((p0, 1 - tz), (p1, tz)):
                    acc = acc + _term(V[rr - 1, cc - 1, pp - 1], wr * wc * wp)
    out[inside] = acc
    return out


# ----------------------------------------------------------------------------------------------
# mrImRotate
# ----------------------------------------------------------------------------------------------
_ROTATE_PLAN_CACHE = memo.register("render.imgproc.rotate_plan", limit=4)


def _rotate_plan(shape, rotate: float, bbox: str):
    """Everything in ``mrImRotate`` that depends only on the geometry, computed once.

    A rotated flat map rotates x, y and z at every cortical depth -- 33 calls with an identical
    sample grid -- so the meshgrid, the trigonometry, the loose-bbox crop and (for 'nearest')
    the gather indices are cached on (shape, angle, bbox). Only the gather itself is per array.
    The arithmetic is exactly the arithmetic below, so results are unchanged.
    """
    key = (tuple(int(s) for s in shape), float(rotate), bbox)
    plan = _ROTATE_PLAN_CACHE.get(key)
    if plan is not None:
        return plan
    orig = np.array(shape[:2])
    margin = None
    if bbox == "loose":
        margin = np.ceil((max(orig) * np.sqrt(2) - orig) / 2).astype(np.int64)
        padded_shape = tuple(margin * 2 + orig)
    else:
        padded_shape = tuple(int(s) for s in orig)
    nr, nc = padded_shape
    x1, y1 = np.meshgrid(np.arange(1, nc + 1, dtype=float), np.arange(1, nr + 1, dtype=float))
    x0 = (nc + 1) / 2
    y0 = (nr + 1) / 2
    theta = rotate / 180 * np.pi
    x2 = np.cos(theta) * (x1 - x0) - np.sin(theta) * (y1 - y0) + x0
    y2 = np.sin(theta) * (x1 - x0) + np.cos(theta) * (y1 - y0) + y0
    if bbox == "loose":
        ox = x2 - margin[1]
        oy = y2 - margin[0]
        outside = (ox < 0.5) | (ox > orig[1] + 0.5) | (oy < 0.5) | (oy > orig[0] + 0.5)
        cols = np.any(~outside, axis=0)
        rows = np.any(~outside, axis=1)
        x2 = x2[np.ix_(rows, cols)]
        y2 = y2[np.ix_(rows, cols)]
    # the 'nearest' branch of interp2, minus the gather
    inside = (x2 >= 1) & (x2 <= nc) & (y2 >= 1) & (y2 <= nr)
    flat = None
    if np.any(inside):
        c = np.clip(np.floor(x2[inside] + 0.5).astype(np.int64), 1, nc)
        r = np.clip(np.floor(y2[inside] + 0.5).astype(np.int64), 1, nr)
        flat = (r - 1) * nc + (c - 1)
    plan = {"margin": margin, "padded_shape": padded_shape, "x2": x2, "y2": y2,
            "inside": inside, "flat": flat}
    return _ROTATE_PLAN_CACHE.put(key, plan)


def mr_im_rotate(A, rotate: float, interp_method: str = "nearest", bbox: str = "loose",
                 extrapval: float = 0.0) -> np.ndarray:
    """``mrImRotate(A, rotate, interpMethod, bbox, extrapVal)``: rotate a 2-D array by ``rotate``
    degrees about its centre. ``bbox`` 'loose' (output grows to the rotated bounding box) or
    'crop' (same size). The arithmetic follows the MATLAB code operation by operation, so that
    nearest-neighbour ties at exactly .5 are decided by the same rounding errors (e.g. the
    6e-17 of cos(pi/2)). The geometry is cached by :func:`_rotate_plan`."""
    A = np.asarray(A, dtype=float)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    plan = _rotate_plan(A.shape[:2], rotate, bbox)
    margin = plan["margin"]
    if margin is not None:
        orig = A.shape[:2]
        padded = extrapval * np.ones(plan["padded_shape"])
        padded[margin[0]:margin[0] + orig[0], margin[1]:margin[1] + orig[1]] = A
        A = padded
    if interp_method.lower().lstrip("*") == "nearest":
        out = np.full(plan["x2"].shape, extrapval, dtype=np.result_type(A.dtype, np.float64))
        if plan["flat"] is not None:
            out[plan["inside"]] = A.reshape(-1)[plan["flat"]]
        return out
    return interp2(A, plan["x2"], plan["y2"], interp_method, extrapval)


# ----------------------------------------------------------------------------------------------
# conv2 'same', gaussianKernel2D
# ----------------------------------------------------------------------------------------------
def conv2_same(A, K) -> np.ndarray:
    """MATLAB ``conv2(A, K, 'same')`` (zero padding; the central part of the full convolution,
    starting at offset ``floor(size(K)/2)``)."""
    A = np.asarray(A, dtype=float)
    K = np.asarray(K, dtype=float)
    m, n = A.shape
    km, kn = K.shape
    full = np.zeros((m + km - 1, n + kn - 1))
    for i in range(km):
        for j in range(kn):
            if K[i, j] != 0:
                full[i:i + m, j:j + n] += K[i, j] * A
    r0, c0 = km // 2, kn // 2
    return full[r0:r0 + m, c0:c0 + n]


def gaussian_kernel_2d(fwhm: float) -> np.ndarray:
    """gaussianKernel2D (subfunction of refreshMLRDisplay): normalised (2*ceil(FWHM)+1)^2 kernel."""
    sigma = fwhm / 2.35482
    w = int(np.ceil(fwhm))
    dims = 2 * w + 1
    center = int(np.ceil(dims / 2))
    X, Y = np.meshgrid(np.arange(1, dims + 1), np.arange(1, dims + 1))
    k = np.exp(-((X - center) ** 2 + (Y - center) ** 2) / (2 * sigma ** 2))
    return k / k.sum()


# ----------------------------------------------------------------------------------------------
# rescale2rgb
# ----------------------------------------------------------------------------------------------
def rescale2rgb(image, cmap, clip, gamma: float = 1.0) -> np.ndarray:
    """``rescale2rgb(image, cmap, clip, gamma)``: clip, scale to colormap indices with
    ``round((N-1)*t^gamma)+1`` and look up. NaN -> first colour. ``clip(1)==clip(2)`` returns the
    constant ``clip(2)`` in all channels (not a colour). Output shape ``image.shape + (3,)``."""
    image = np.asarray(image, dtype=float)
    cmap = np.asarray(cmap, dtype=float)
    clip = np.ravel(np.asarray(clip, dtype=float))
    cmin, cmax = clip[0], clip[1]
    if cmax - cmin == 0:
        return cmax * np.ones(image.shape + (3,))
    result = image.copy()
    result[image < cmin] = cmin
    result[image > cmax] = cmax
    t = (result - cmin) / (cmax - cmin)
    with np.errstate(invalid="ignore"):
        scaled = (cmap.shape[0] - 1) * np.power(t, gamma)
    idx = mround(scaled) + 1
    # min(N, max(idx, 1)): MATLAB's max ignores NaN, so NaN -> 1
    idx = np.where(np.isnan(idx), 1, idx)
    idx = np.minimum(cmap.shape[0], np.maximum(idx, 1)).astype(np.int64)
    return cmap[idx - 1]


# ----------------------------------------------------------------------------------------------
# edge (Image Processing Toolbox), default method for binary images used by refreshMLRDisplay
# ----------------------------------------------------------------------------------------------
def edge_sobel(bw) -> np.ndarray:
    """``edge(BW)``: Sobel edge detector with automatic threshold and thinning.

    As measured against MATLAB R2023b (validation/phase5_check.m): gradients with the Sobel masks /8
    (``imfilter(...,'replicate')``), ``b = bx^2 + by^2``, ``cutoff = 4 * mean(b)``; a pixel is an edge
    if ``b > cutoff`` and ``b`` is a local maximum along the dominant gradient direction, where plateaus
    (the two equal pixels either side of a step) are resolved towards the *later* pixel
    (``b >= previous`` and ``b > next``), giving 1-pixel-wide edges. ``b`` is 0 outside the image, so
    the border pixels can be edges. Returns a bool array."""
    a = np.asarray(bw, dtype=float)
    m, n = a.shape
    if m < 2 or n < 2:
        return np.zeros(a.shape, dtype=bool)
    p = np.pad(a, 1, mode="edge")                                   # 'replicate'

    def sh(di, dj):                                                  # p shifted: a[i+di, j+dj]
        return p[1 + di:1 + di + m, 1 + dj:1 + dj + n]
    # correlation with x_mask = [-1 0 1; -2 0 2; -1 0 1]/8 and y_mask = x_mask'
    bx = ((sh(-1, 1) - sh(-1, -1)) + 2 * (sh(0, 1) - sh(0, -1)) + (sh(1, 1) - sh(1, -1))) / 8
    by = ((sh(1, -1) - sh(-1, -1)) + 2 * (sh(1, 0) - sh(-1, 0)) + (sh(1, 1) - sh(-1, 1))) / 8
    b = bx * bx + by * by
    cutoff = 4 * b.sum() / b.size
    bx, by = np.abs(bx), np.abs(by)
    pb = np.pad(b, 1, mode="constant")                              # outside the image: 0
    tol = np.finfo(float).eps * 100
    horiz = (bx >= by - tol) & (b >= pb[1:-1, :-2]) & (b > pb[1:-1, 2:])
    vert = (by >= bx - tol) & (b >= pb[:-2, 1:-1]) & (b > pb[2:, 1:-1])
    return (b > cutoff) & (horiz | vert)


# ----------------------------------------------------------------------------------------------
# binary morphology (Image Processing Toolbox): strel, imdilate, imerode, imfill, bwperim -- what
# mrPrint's smoothed ROI outlines use (plot/mrprint.py roi_perimeter_rgb)
# ----------------------------------------------------------------------------------------------
# A structuring element is given as MATLAB's decomposition (getsequence): a list of components,
# each a k x 2 int array of (row, column) offsets from the origin -- the origin being element
# floor((size(nhood)+1)/2) of the component's neighbourhood. Dilating by the list is dilating by
# each component in turn, which is dilating by their Minkowski sum (getnhood).

def _offsets(nhood) -> np.ndarray:
    """The (row, column) offsets of the true elements of ``nhood`` from its origin,
    ``floor((size(nhood)+1)/2)`` (1-based: MATLAB's strel origin, also for an even size)."""
    nh = np.asarray(nhood, dtype=bool)
    if nh.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    rows, cols = np.nonzero(nh)
    o = (np.array(nh.shape) + 1) // 2 - 1
    return np.column_stack([rows - o[0], cols - o[1]]).astype(np.int64)


def strel_square(width) -> list:
    """``strel('square', W)``: one component, a W x W square whose origin is element
    floor((W+1)/2) -- for an even W the square reaches one pixel further down and right
    (strel('square', 2): offsets 0 and 1). W = 0: an empty element (dilating by it gives
    nothing). A W that is not a whole number >= 0: ValueError, as strel's validation."""
    w = float(width)
    if not np.isfinite(w) or w < 0 or w != np.trunc(w):
        raise ValueError(f"(strel) Expected W to be a nonnegative integer, got {width!r}")
    w = int(w)
    return [_offsets(np.ones((w, w), dtype=bool))]


def _line_offsets(length, degrees) -> np.ndarray:
    """``strel('line', LEN, DEG)`` for DEG 0 (horizontal) or 90 (vertical) -- the only lines
    strel's disk adds: LEN pixels centred on the origin (LEN odd here)."""
    half = int(round((int(length) - 1) / 2))
    t = np.arange(-half, half + 1, dtype=np.int64)
    zero = np.zeros_like(t)
    return np.column_stack([zero, t]) if degrees == 0 else np.column_stack([t, zero])


def strel_disk_lines(radius, n=4) -> list:
    """``getsequence(strel('disk', R, N))``: the components of MATLAB's disk (strel.m
    MakeDiskStrel, N = 4 by default). R < 3 (or N = 0): one component, the Euclidean disk
    ``x^2 + y^2 <= R^2``. Otherwise the radial decomposition into periodic lines (Adams 1993;
    Jones and Soille 1996): N lines along the basis offsets ([1 0; 1 1; 0 1; -1 1] for N = 4),
    each of 2*rp+1 points with ``rp = floor(k / norm(v))``, ``k = 2R / (cot(pi/(2N)) +
    1/sin(pi/(2N)))``; then, since that disk comes out a little small, a horizontal and a
    vertical line of ``len = 2*(R - r - 1) + 1`` pixels when len >= 3 (r: the radius the lines
    reach). strel('disk', 32) is an octagon of radius 31: lines of 25, 19, 25 and 19 points and
    two of 3."""
    r = float(radius)
    if not np.isfinite(r) or r < 0 or r != np.trunc(r):
        raise ValueError(f"(strel) Expected R to be a nonnegative integer, got {radius!r}")
    r = int(r)
    n = int(n)
    if r < 3:
        n = 0
    if n == 0:
        xx, yy = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1))
        return [_offsets(xx ** 2 + yy ** 2 <= r ** 2)]
    basis = {4: [(1, 0), (1, 1), (0, 1), (-1, 1)],
             6: [(1, 0), (1, 2), (2, 1), (0, 1), (-1, 2), (-2, 1)],
             8: [(1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1)]}
    if n not in basis:
        raise ValueError(f"(strel) N must be 0, 4, 6 or 8, got {n}")
    theta = np.pi / (2 * n)
    k = 2 * r / (1.0 / np.tan(theta) + 1.0 / np.sin(theta))
    seq = []
    for vr, vc in basis[n]:
        rp = int(np.floor(k / np.hypot(vr, vc)))
        t = np.arange(-rp, rp + 1, dtype=np.int64)
        seq.append(np.column_stack([t * vr, t * vc]))
    reach = int(sum(np.abs(c[:, 0]).max() for c in seq))   # max(rd) of imdilate(1, se, 'full')
    length = 2 * (r - reach - 1) + 1
    if length >= 3:
        seq.append(_line_offsets(length, 0))
        seq.append(_line_offsets(length, 90))
    return seq


def strel_disk(radius, n=4) -> np.ndarray:
    """``getnhood(strel('disk', R, N))``: the neighbourhood of the whole decomposition
    (:func:`strel_disk_lines`), a (2h+1) x (2h+1) bool array centred on the origin, h the
    radius the components reach together (31 for R = 32: 63 x 63)."""
    seq = strel_disk_lines(radius, n)
    hr, hc = _reach(seq)
    one = np.zeros((2 * hr + 1, 2 * hc + 1), dtype=bool)
    one[hr, hc] = True
    return imdilate(one, seq)


def _reach(seq) -> tuple:
    """``(rows, columns)``: the farthest the components of ``seq`` move a point together, along
    each axis (pixels): the padding a dilation or erosion by them needs."""
    rows = sum(int(np.abs(c[:, 0]).max()) for c in seq if len(c))
    cols = sum(int(np.abs(c[:, 1]).max()) for c in seq if len(c))
    return int(rows), int(cols)


def _dilate_step(a, offsets) -> np.ndarray:
    """One component: ``out(z) = any(a(z - b))`` over its offsets b (false beyond ``a``)."""
    m, n = a.shape
    out = np.zeros_like(a)
    for dr, dc in np.asarray(offsets, dtype=np.int64).reshape(-1, 2):
        r0, r1, c0, c1 = max(0, dr), min(m, m + dr), max(0, dc), min(n, n + dc)
        if r0 < r1 and c0 < c1:
            out[r0:r1, c0:c1] |= a[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
    return out


def _erode_step(a, offsets) -> np.ndarray:
    """One component: ``out(z) = all(a(z + b))`` over its offsets b (true beyond ``a``)."""
    m, n = a.shape
    out = np.ones_like(a)
    for dr, dc in np.asarray(offsets, dtype=np.int64).reshape(-1, 2):
        sr, sc = -dr, -dc
        r0, r1, c0, c1 = max(0, sr), min(m, m + sr), max(0, sc), min(n, n + sc)
        if r0 < r1 and c0 < c1:
            out[r0:r1, c0:c1] &= a[r0 - sr:r1 - sr, c0 - sc:c1 - sc]
    return out


def imdilate(bw, seq) -> np.ndarray:
    """``imdilate(logical(BW), se)`` for a binary image and a structuring element given as its
    components (``strel_*``): pixel z is set when ``z - b`` is set for some offset b of the
    element -- the Minkowski sum, which for an even-sized square reaches down and right --,
    nothing beyond the image (MATLAB pads a binary dilation with 0). The components are
    applied in turn inside an image padded by their total reach, so the result is that of the
    whole neighbourhood, as MATLAB's morphop gives. Returns a bool array."""
    a = np.asarray(bw) != 0
    seq = [np.asarray(c, dtype=np.int64).reshape(-1, 2) for c in seq]
    if any(len(c) == 0 for c in seq):
        return np.zeros(a.shape, dtype=bool)
    pr, pc = _reach(seq)
    x = np.pad(a, ((pr, pr), (pc, pc)), mode="constant", constant_values=False)
    for c in seq:
        x = _dilate_step(x, c)
    return x[pr:pr + a.shape[0], pc:pc + a.shape[1]]


def imerode(bw, seq) -> np.ndarray:
    """``imerode(logical(BW), se)``: pixel z stays set when ``z + b`` is set for every offset b
    of the element, the pixels beyond the image counting as set (MATLAB pads a binary erosion
    with 1); components in turn inside an image padded by their total reach, as
    :func:`imdilate`. Returns a bool array."""
    a = np.asarray(bw) != 0
    seq = [np.asarray(c, dtype=np.int64).reshape(-1, 2) for c in seq]
    if any(len(c) == 0 for c in seq):
        return np.ones(a.shape, dtype=bool)
    pr, pc = _reach(seq)
    x = np.pad(a, ((pr, pr), (pc, pc)), mode="constant", constant_values=True)
    for c in seq:
        x = _erode_step(x, c)
    return x[pr:pr + a.shape[0], pc:pc + a.shape[1]]


def imfill_holes(bw) -> np.ndarray:
    """``imfill(BW, 'holes')`` with its 2-D default connectivity 4: the background pixels that
    cannot be reached from the image's edge through 4-connected background pixels are set. The
    background is labelled by runs, row by row (union-find), so a large image costs a loop
    over its runs, not over its pixels. Returns a bool array."""
    b = np.asarray(bw) != 0
    m, n = b.shape
    if m == 0 or n == 0:
        return b.copy()
    parent: list = []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    border: set = set()
    rows = []                                    # per row: (starts, ends, first run id)
    prev = None
    for r in range(m):
        bg = np.concatenate([[False], ~b[r], [False]]).astype(np.int8)
        d = np.diff(bg)
        starts = np.flatnonzero(d == 1)
        ends = np.flatnonzero(d == -1) - 1
        first = len(parent)
        parent.extend(range(first, first + len(starts)))
        for k in range(len(starts)):
            if r == 0 or r == m - 1 or starts[k] == 0 or ends[k] == n - 1:
                border.add(first + k)
        if prev is not None:                     # runs overlapping in columns: 4-connected
            ps, pe, pfirst = prev
            i = j = 0
            while i < len(starts) and j < len(ps):
                if starts[i] <= pe[j] and ps[j] <= ends[i]:
                    a_, b_ = find(first + i), find(pfirst + j)
                    if a_ != b_:
                        parent[a_] = b_
                if ends[i] < pe[j]:
                    i += 1
                else:
                    j += 1
        rows.append((starts, ends, first))
        prev = (starts, ends, first)
    open_roots = {find(i) for i in border}
    out = b.copy()
    for r, (starts, ends, first) in enumerate(rows):
        for k in range(len(starts)):
            if find(first + k) not in open_roots:
                out[r, starts[k]:ends[k] + 1] = True
    return out


def bwperim(bw) -> np.ndarray:
    """``bwperim(BW)`` with its 2-D default connectivity 4: the set pixels with at least one
    unset pixel among their four neighbours, pixels beyond the image counting as unset (so the
    set pixels on the image's edge are perimeter). Returns a bool array."""
    b = np.asarray(bw) != 0
    p = np.pad(b, 1, mode="constant", constant_values=False)
    inner = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return b & ~inner
