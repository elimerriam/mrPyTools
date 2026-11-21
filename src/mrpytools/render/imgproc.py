"""MATLAB image-processing primitives used by the display pipeline, with MATLAB's exact semantics.

All coordinates are MATLAB's: 1-based, ``x`` = column, ``y`` = row (as in ``interp2``/``meshgrid``).
Arrays keep MATLAB index order (``A[r-1, c-1]`` is ``A(r,c)``).
"""

from __future__ import annotations

import numpy as np

__all__ = ["mround", "interp2", "interp3", "mr_im_rotate", "conv2_same", "gaussian_kernel_2d",
           "rescale2rgb", "matlab_gray"]


def mround(x):
    """MATLAB ``round``: half away from zero (NaN stays NaN)."""
    x = np.asarray(x, dtype=float)
    a = np.abs(x)
    r = np.floor(a)
    # (not floor(a + 0.5): that rounds 0.49999999999999994 up, as MATLAB does not)
    return np.sign(x) * (r + ((a - r) >= 0.5))


def matlab_gray(m: int = 256) -> np.ndarray:
    """MATLAB ``gray(m)``."""
    g = (np.arange(m, dtype=float) / max(m - 1, 1)).reshape(-1, 1)   # (0:m-1)'/max(m-1,1)
    return np.repeat(g, 3, axis=1)


# ----------------------------------------------------------------------------------------------
# interp2 on the default grid (x = 1..ncols, y = 1..nrows)
# ----------------------------------------------------------------------------------------------
def interp2(A, xq, yq, method: str = "linear", extrapval=np.nan) -> np.ndarray:
    """``interp2(1:ncols, 1:nrows, A, xq, yq, method, extrapval)`` for 'nearest' and 'linear'
    (also accepts 'bilinear', as mrImRotate passes it).

    Query points outside ``[1, n]`` on either axis get ``extrapval``. 'nearest' picks
    ``floor(q + 0.5)`` (ties go up). 'linear' is bilinear on the enclosing cell; corners whose
    weight is exactly 0 do not contribute, so a query on a grid node returns that node's value
    and NaN propagates only from contributing neighbours. Both rules were measured in MATLAB
    (validation/phase2_check.m primitives).
    """
    A = np.asarray(A)
    xq = np.asarray(xq, dtype=float)
    yq = np.asarray(yq, dtype=float)
    nr, nc = A.shape[0], A.shape[1]
    out_dtype = np.result_type(A.dtype, np.float64)
    out = np.full(xq.shape, extrapval, dtype=out_dtype)
    inside = (xq >= 1) & (xq <= nc) & (yq >= 1) & (yq <= nr)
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
        raise NotImplementedError(f"interp2 method {method!r}")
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
    top = _term(a00, 1 - tx) + _term(a01, tx)
    bot = _term(a10, 1 - tx) + _term(a11, tx)
    out[inside] = _term(top, 1 - ty) + _term(bot, ty)
    return out


def _term(a, w):
    """a*w, but 0 where the weight is exactly 0 (MATLAB: zero-weight NaN corners don't count)."""
    with np.errstate(invalid="ignore"):
        return np.where(w == 0, 0, a * w)


# ----------------------------------------------------------------------------------------------
# interp3 on the default grid
# ----------------------------------------------------------------------------------------------
def interp3(V, xq, yq, zq, method: str = "linear", extrapval=np.nan) -> np.ndarray:
    """``interp3(V, xq, yq, zq, method, extrapval)`` on the default grid: x = column (dim 2),
    y = row (dim 1), z = page (dim 3), all 1-based. So ``interp3(V, c2, c1, c3)`` samples
    ``V(c1, c2, c3)``. Points outside ``[1, n]`` on any axis get ``extrapval``. 'nearest' picks
    ``floor(q + 0.5)``; 'linear' is trilinear, zero-weight corners ignored (as interp2);
    complex data allowed."""
    V = np.asarray(V)
    xq = np.asarray(xq, dtype=float)
    yq = np.asarray(yq, dtype=float)
    zq = np.asarray(zq, dtype=float)
    nr, nc, npg = V.shape[0], V.shape[1], V.shape[2]
    out = np.full(xq.shape, extrapval, dtype=np.result_type(V.dtype, np.float64))
    inside = ((xq >= 1) & (xq <= nc) & (yq >= 1) & (yq <= nr) & (zq >= 1) & (zq <= npg))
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
    for rr, wr in ((r0, 1 - ty), (r1, ty)):
        for cc, wc in ((c0, 1 - tx), (c1, tx)):
            for pp, wp in ((p0, 1 - tz), (p1, tz)):
                acc = acc + _term(V[rr - 1, cc - 1, pp - 1], wr * wc * wp)
    out[inside] = acc
    return out


# ----------------------------------------------------------------------------------------------
# mrImRotate
# ----------------------------------------------------------------------------------------------
_ROTATE_PLAN_CACHE: dict = {}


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
    if len(_ROTATE_PLAN_CACHE) >= 4:
        _ROTATE_PLAN_CACHE.pop(next(iter(_ROTATE_PLAN_CACHE)))
    _ROTATE_PLAN_CACHE[key] = plan
    return plan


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
