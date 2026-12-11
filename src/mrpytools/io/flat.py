"""Flat patches: a SurfRelax flat .off patch imported as a flat base anatomy (importFlatOFF).

Ports ``File/importFlatOFF.m`` with the part of ``GUI/mrFlatViewer.m`` it relies on (which
surfaces, curvature and anatomy a flat patch is imported with), and the two numerical tools
MATLAB supplies to it:

* ``griddata(x,y,v,xi,yi,'linear')``: linear interpolation in the Delaunay triangulation of the
  flat vertices, NaN outside their convex hull. scipy is not used. :func:`delaunay` is a
  sweep-hull Delaunay triangulation -- the algorithm of mapbox/delaunator: the points are added in
  order of distance from a seed triangle, each joined to the hull edges it can see, and Lawson
  edge flips restore the Delaunay property as it goes -- with orientation and incircle tests that
  fall back to exact rational arithmetic whenever floating point cannot decide their sign.
  :class:`GridInterpolator` finds the triangle under every grid point with exact
  point-in-triangle tests and interpolates with barycentric weights. (Flipping the patch's own
  mesh, which is a valid planar triangulation of a disk, would also reach the Delaunay
  triangulation, but only after filling the pockets between its boundary and the convex hull and
  inserting the patch vertices no triangle uses -- several real patches have one; the sweep needs
  neither and works for any point set.)
* ``blur`` (mrUtilities/ImageProcessing: blurDn then upBlur with the 'binom5' filter) as the
  corrDn/upConv MEX files compute it with 'reflect1' edges, operation for operation, so that it
  is bit-identical to MATLAB's; and :func:`blur_pyrtools`, matlabPyrTools' blur.m, which MATLAB
  runs instead when that toolbox is ahead of mrTools on the path (it normalises the filter, so
  the two-tone flat comes out at a quarter of the level). The owner's MATLAB runs that one, and
  the example session's flats were made with it, so it is the default (the owner's choice,
  2026-11-24) and reproduces them bit for bit; ``blur_toolbox="mrTools"`` selects mrTools' own.

MATLAB's triangulation library is not this one, so interpolated values agree with MATLAB to
rounding (and could differ more where four vertices are exactly cocircular, which makes the
Delaunay triangulation ambiguous); everything else is reproduced exactly (tests/test_flat_import.py
measures both against the example session's MATLAB-made flat bases).

Deviations (docs/differences.md, "Flat patch import"):

* flats made from FreeSurfer surfaces carry the same (1/d - 1)-voxel offset as MATLAB's surface
  import (io/surface.py :func:`freesurfer_offset`), since their 3-D coordinates come from the same
  .off surfaces through world2array. It is corrected the same way, with the same switch:
  ``fix_freesurfer_offset``.
* MATLAB's File > Import flat (importFlatOFF called without params) builds the base from
  mrFlatViewer's surfaces, which mrFlatViewer put in array coordinates with the anatomy's header
  as cbiReadNifti reads it, and keeps that header as the base's: the header's stored pixdim(6:8)
  is then the origin, where makeFlat (importFlatOFF(params)) and importSurfaceOFF use
  mlrImageReadNiftiHeader's copy, whose pixdim(6:8) is 1. For an anatomy storing 0 there -- the
  example subject's does -- MATLAB's menu import puts the flat one voxel per axis below
  the surfaces' place (:func:`header_origin_offset`). Every import here places flats as makeFlat
  does; ``fix_menu_import=False`` reproduces the menu's placement and header, and
  :func:`correct_header_origin` (``mrpytools fix-base-origin``) moves an existing base.
"""

from __future__ import annotations

import glob
import math
import os
from fractions import Fraction

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import fix_bad_chars, get_last_dir, setext, stripext
from ..mlab import mcolon, mround
from .matfile import MatStruct, is_empty
# private helpers of the surface import shared with it: _with_ext = sprintf('%s.ext',stripext(x)),
# _base_field = getBaseField (a field of the base struct in the anatomy's .mat sidecar)
from .surface import (_base_field, _with_ext, freesurfer_offset, is_freesurfer_surfrelax,
                      load_surf_off, load_vff, world2array)

__all__ = ["import_flat_off", "flat_viewer_choices", "flat_viewer_params", "flat_base_name",
           "flat_params_info", "delaunay", "GridInterpolator", "griddata_linear", "blur",
           "blur_pyrtools", "up_blur", "up_sample", "nanmedian", "distortion_values",
           "header_origin_offset", "correct_header_origin", "BASE_VALUES", "DISTORTION_CLIP",
           "UP_SAMPLE_EDGES"]


# ==============================================================================================
# exact-sign geometric predicates
# ==============================================================================================
_EPS = 2.0 ** -53                          # Shewchuk's epsilon (half an ulp of 1)
_CCW_BOUND = (3.0 + 16.0 * _EPS) * _EPS    # orient2d's error bound (ccwerrboundA)
_ICC_BOUND = (10.0 + 96.0 * _EPS) * _EPS   # incircle's error bound (iccerrboundA)


def _orient_exact(ax, ay, bx, by, cx, cy) -> int:
    """The sign of orient2d in rational arithmetic (a double converts to a Fraction exactly)."""
    F = Fraction
    d = (F(ax) - F(cx)) * (F(by) - F(cy)) - (F(ay) - F(cy)) * (F(bx) - F(cx))
    return (d > 0) - (d < 0)


def _orient(ax, ay, bx, by, cx, cy) -> float:
    """Shewchuk's orient2d: positive if a, b, c turn counterclockwise (x right, y up), negative
    if clockwise, 0 if collinear. The sign is exact: floating point where its error bound allows,
    rational arithmetic otherwise."""
    left = (ax - cx) * (by - cy)
    right = (ay - cy) * (bx - cx)
    det = left - right
    if abs(det) > _CCW_BOUND * (abs(left) + abs(right)):
        return det
    return float(_orient_exact(ax, ay, bx, by, cx, cy))


def _incircle_exact(ax, ay, bx, by, cx, cy, px, py) -> int:
    """The sign of Shewchuk's incircle(a, b, c, p) in rational arithmetic."""
    F = Fraction
    adx, ady = F(ax) - F(px), F(ay) - F(py)
    bdx, bdy = F(bx) - F(px), F(by) - F(py)
    cdx, cdy = F(cx) - F(px), F(cy) - F(py)
    d = ((adx * adx + ady * ady) * (bdx * cdy - cdx * bdy)
         + (bdx * bdx + bdy * bdy) * (cdx * ady - adx * cdy)
         + (cdx * cdx + cdy * cdy) * (adx * bdy - bdx * ady))
    return (d > 0) - (d < 0)


# ==============================================================================================
# Delaunay triangulation (sweep hull + Lawson flips; mapbox/delaunator v5 with exact predicates)
# ==============================================================================================
def delaunay(x, y):
    """The Delaunay triangulation of the points ``(x[i], y[i])``.

    Returns ``(tris, skipped)``: an (m, 3) int array of 0-based point indices, every triangle
    clockwise (x right, y up), covering the convex hull of the points; and the indices of points
    left out -- duplicates of a point already in (merge duplicates first, as
    :class:`GridInterpolator` does) and, in principle, a point the sweep found inside the hull
    (never seen; the floating-point distance ordering would have to fail by an ulp). Raises
    ValueError for fewer than three distinct points or when they are all collinear: MATLAB's
    griddata cannot triangulate those either.
    """
    xs = [float(v) for v in np.ravel(np.asarray(x, dtype=float))]
    ys = [float(v) for v in np.ravel(np.asarray(y, dtype=float))]
    n = len(xs)
    if n != len(ys):
        raise ValueError("(delaunay) x and y must have the same length")
    if n < 3:
        raise ValueError("(griddata) At least 3 distinct points are needed to triangulate")
    X = np.asarray(xs)
    Y = np.asarray(ys)
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Y))):
        raise ValueError("(griddata) The sample points must be finite")

    # seed: the point closest to the bounding box centre, its nearest neighbour, and the point
    # making the smallest circumcircle with them (first minimum each time, as delaunator)
    cx = (X.min() + X.max()) / 2
    cy = (Y.min() + Y.max()) / 2
    i0 = int(np.argmin((X - cx) ** 2 + (Y - cy) ** 2))
    d = (X - xs[i0]) ** 2 + (Y - ys[i0]) ** 2
    d[i0] = np.inf
    d[d == 0] = np.inf
    i1 = int(np.argmin(d))
    if not np.isfinite(d[i1]):
        raise ValueError("(griddata) At least 3 distinct points are needed to triangulate")
    dx, dy = xs[i1] - xs[i0], ys[i1] - ys[i0]
    ex, ey = X - xs[i0], Y - ys[i0]
    bl, cl = dx * dx + dy * dy, ex * ex + ey * ey
    den = dx * ey - dy * ex
    with np.errstate(divide="ignore", invalid="ignore"):
        k = 0.5 / den
        rx, ry = (ey * bl - dy * cl) * k, (dx * cl - ex * bl) * k
        r = rx * rx + ry * ry
    r[~np.isfinite(r)] = np.inf
    r[[i0, i1]] = np.inf
    i2 = -1
    for cand in np.argsort(r, kind="stable"):    # normally the first: the smallest circle
        if not np.isfinite(r[cand]):
            break
        if _orient(xs[i0], ys[i0], xs[i1], ys[i1], xs[cand], ys[cand]) != 0:
            i2 = int(cand)
            break
    if i2 < 0:
        raise ValueError("(griddata) The underlying triangulation is empty - the points may be "
                         "collinear")
    # delaunator: "counter-clockwise" in its y-down sense, i.e. clockwise here
    if _orient(xs[i0], ys[i0], xs[i1], ys[i1], xs[i2], ys[i2]) > 0:
        i1, i2 = i2, i1
    ax_, ay_ = xs[i0], ys[i0]
    dx, dy = xs[i1] - ax_, ys[i1] - ay_
    ex, ey = xs[i2] - ax_, ys[i2] - ay_
    bl, cl = dx * dx + dy * dy, ex * ex + ey * ey
    k = 0.5 / (dx * ey - dy * ex)
    ccx = ax_ + (ey * bl - dy * cl) * k
    ccy = ay_ + (dx * cl - ex * bl) * k
    ids = np.argsort((X - ccx) ** 2 + (Y - ccy) ** 2, kind="stable").tolist()

    hash_size = int(math.ceil(math.sqrt(n)))
    max_tri = max(2 * n - 5, 0)
    tri = [0] * (3 * max_tri)
    half = [-1] * (3 * max_tri)
    hull_prev = [0] * n
    hull_next = [0] * n
    hull_tri = [0] * n
    hull_hash = [-1] * hash_size
    tlen = 0
    hull_start = i0

    def hash_key(px, py):
        ddx, ddy = px - ccx, py - ccy
        s = abs(ddx) + abs(ddy)
        p = ddx / s if s > 0 else 0.0
        return int(math.floor((3.0 - p if ddy > 0 else 1.0 + p) / 4.0 * hash_size)) % hash_size

    def link(a, b):
        half[a] = b
        if b != -1:
            half[b] = a

    def add_triangle(j0, j1, j2, a, b, c):
        nonlocal tlen
        t = tlen
        tri[t] = j0
        tri[t + 1] = j1
        tri[t + 2] = j2
        link(t, a)
        link(t + 1, b)
        link(t + 2, c)
        tlen += 3
        return t

    def legalize(a):
        # flip the edge a while the point across it lies inside the circumcircle of a's
        # triangle, then check the two edges that the flip exposed (a stack, not recursion)
        stack = []
        while True:
            b = half[a]
            a0 = a - a % 3
            ar = a0 + (a + 2) % 3
            if b == -1:                          # a convex hull edge
                if not stack:
                    return ar
                a = stack.pop()
                continue
            b0 = b - b % 3
            al = a0 + (a + 1) % 3
            bl_ = b0 + (b + 2) % 3
            p0, pr, pl, p1 = tri[ar], tri[a], tri[al], tri[bl_]
            qx, qy = xs[p1], ys[p1]
            adx, ady = xs[p0] - qx, ys[p0] - qy
            bdx, bdy = xs[pr] - qx, ys[pr] - qy
            cdx, cdy = xs[pl] - qx, ys[pl] - qy
            bdxcdy, cdxbdy = bdx * cdy, cdx * bdy
            cdxady, adxcdy = cdx * ady, adx * cdy
            adxbdy, bdxady = adx * bdy, bdx * ady
            alift = adx * adx + ady * ady
            blift = bdx * bdx + bdy * bdy
            clift = cdx * cdx + cdy * cdy
            det = (alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy)
                   + clift * (adxbdy - bdxady))
            permanent = ((abs(bdxcdy) + abs(cdxbdy)) * alift + (abs(cdxady) + abs(adxcdy)) * blift
                         + (abs(adxbdy) + abs(bdxady)) * clift)
            if abs(det) <= _ICC_BOUND * permanent:
                det = _incircle_exact(xs[p0], ys[p0], xs[pr], ys[pr], xs[pl], ys[pl], qx, qy)
            if det < 0:                          # p1 inside: the edge is illegal, flip it
                tri[a] = p1
                tri[b] = p0
                hbl = half[bl_]
                if hbl == -1:                    # edge swapped on the other side of the hull
                    e = hull_start
                    while True:
                        if hull_tri[e] == bl_:
                            hull_tri[e] = a
                            break
                        e = hull_prev[e]
                        if e == hull_start:
                            break
                link(a, hbl)
                link(b, half[ar])
                link(ar, bl_)
                stack.append(b0 + (b + 1) % 3)
            else:
                if not stack:
                    return ar
                a = stack.pop()

    hull_next[i0] = hull_prev[i2] = i1
    hull_next[i1] = hull_prev[i0] = i2
    hull_next[i2] = hull_prev[i1] = i0
    hull_tri[i0], hull_tri[i1], hull_tri[i2] = 0, 1, 2
    for j in (i0, i1, i2):
        hull_hash[hash_key(xs[j], ys[j])] = j
    add_triangle(i0, i1, i2, -1, -1, -1)

    skipped = []
    xp = yp = 0.0
    tiny = 2.0 ** -52                            # delaunator's EPSILON
    orient = _orient
    for kk, i in enumerate(ids):
        x_, y_ = xs[i], ys[i]
        if kk > 0 and abs(x_ - xp) <= tiny and abs(y_ - yp) <= tiny:
            skipped.append(i)                    # a (near-)duplicate point
            continue
        xp, yp = x_, y_
        if i == i0 or i == i1 or i == i2:
            continue
        # a visible hull edge, starting from the angular hash
        key = hash_key(x_, y_)
        start = 0
        for j in range(hash_size):
            start = hull_hash[(key + j) % hash_size]
            if start != -1 and start != hull_next[start]:
                break
        start = hull_prev[start]
        e = start
        while True:
            q = hull_next[e]
            if orient(x_, y_, xs[e], ys[e], xs[q], ys[q]) > 0:
                break
            e = q
            if e == start:
                e = -1
                break
        if e == -1:
            skipped.append(i)
            continue
        t = add_triangle(e, i, hull_next[e], -1, -1, hull_tri[e])
        hull_tri[i] = legalize(t + 2)
        hull_tri[e] = t
        nn = hull_next[e]                        # walk forward along the hull
        while True:
            q = hull_next[nn]
            if not orient(x_, y_, xs[nn], ys[nn], xs[q], ys[q]) > 0:
                break
            t = add_triangle(nn, i, q, hull_tri[i], -1, hull_tri[nn])
            hull_tri[i] = legalize(t + 2)
            hull_next[nn] = nn                   # removed from the hull
            nn = q
        if e == start:                           # and backward
            while True:
                q = hull_prev[e]
                if not orient(x_, y_, xs[q], ys[q], xs[e], ys[e]) > 0:
                    break
                t = add_triangle(q, i, e, -1, hull_tri[e], hull_tri[q])
                legalize(t + 2)
                hull_tri[q] = t
                hull_next[e] = e
                e = q
        hull_start = hull_prev[i] = e
        hull_next[e] = hull_prev[nn] = i
        hull_next[i] = nn
        hull_hash[hash_key(x_, y_)] = i
        hull_hash[hash_key(xs[e], ys[e])] = e

    tris = np.asarray(tri[:tlen], dtype=np.int64).reshape(-1, 3)
    return tris, np.asarray(skipped, dtype=np.int64)


# ==============================================================================================
# griddata(..., 'linear') on a grid
# ==============================================================================================
def _orient_v(ax, ay, bx, by, qx, qy):
    """orient2d(a, b, q) for arrays, with the sign known where |det| exceeds Shewchuk's bound:
    returns (det, certain)."""
    left = (ax - qx) * (by - qy)
    right = (ay - qy) * (bx - qx)
    det = left - right
    return det, np.abs(det) > _CCW_BOUND * (np.abs(left) + np.abs(right))


def _locate(px, py, tris, xi, yi, chunk=400_000):
    """The triangle under each point of the grid ``xi`` (columns) x ``yi`` (rows) and its
    barycentric weights. Returns ``(tri, w)``: ``tri`` (len(yi)*len(xi),) holds the row of
    ``tris`` or -1 outside every triangle, ``w`` (n, 3) the weights of its three vertices; grid
    point (i, j) -- at (xi[j], yi[i]) -- is entry i*len(xi) + j. A point on an edge or a vertex
    belongs to the triangles that share it (all give the same value up to rounding); the one that
    holds it most deeply is used. Inside/outside is decided exactly."""
    xi = np.ravel(np.asarray(xi, dtype=float))
    yi = np.ravel(np.asarray(yi, dtype=float))
    nc, nr = len(xi), len(yi)
    best_t = np.full(nr * nc, -1, dtype=np.int64)
    best_w = np.zeros((nr * nc, 3))
    best_m = np.full(nr * nc, -np.inf)
    if len(tris) == 0 or nc == 0 or nr == 0:
        return best_t, best_w
    xorder = np.argsort(xi, kind="stable")
    xs_ = xi[xorder]
    yorder = np.argsort(yi, kind="stable")
    ys_ = yi[yorder]
    tx = px[tris]
    ty = py[tris]
    c0 = np.searchsorted(xs_, tx.min(axis=1), "left")
    c1 = np.searchsorted(xs_, tx.max(axis=1), "right")
    r0 = np.searchsorted(ys_, ty.min(axis=1), "left")
    r1 = np.searchsorted(ys_, ty.max(axis=1), "right")
    ncol = np.maximum(c1 - c0, 0)
    nrow = np.maximum(r1 - r0, 0)
    counts = ncol * nrow
    # the triangles' own orientation (all clockwise for delaunay(), but decided here exactly)
    D, sure = _orient_v(tx[:, 0], ty[:, 0], tx[:, 1], ty[:, 1], tx[:, 2], ty[:, 2])
    sD = np.sign(D)
    for t in np.flatnonzero(~sure):
        sD[t] = _orient_exact(tx[t, 0], ty[t, 0], tx[t, 1], ty[t, 1], tx[t, 2], ty[t, 2])

    ends = np.cumsum(counts)
    t_first = 0
    while t_first < len(tris):
        # a block of triangles with about ``chunk`` candidate grid points between them
        base_count = ends[t_first - 1] if t_first else 0
        t_last = int(np.searchsorted(ends, base_count + chunk, "right"))
        t_last = min(max(t_last, t_first + 1), len(tris))
        sel = np.arange(t_first, t_last)
        cnt = counts[sel]
        t_first = t_last
        total = int(cnt.sum())
        if total == 0:
            continue
        t = np.repeat(sel, cnt)
        offs = np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        col = xorder[c0[t] + offs % ncol[t]]
        row = yorder[r0[t] + offs // ncol[t]]
        qx, qy = xi[col], yi[row]
        ax, ay, bx, by, cx, cy = tx[t, 0], ty[t, 0], tx[t, 1], ty[t, 1], tx[t, 2], ty[t, 2]
        o_bc, s_bc = _orient_v(bx, by, cx, cy, qx, qy)    # weight of a
        o_ca, s_ca = _orient_v(cx, cy, ax, ay, qx, qy)    # weight of b
        o_ab, s_ab = _orient_v(ax, ay, bx, by, qx, qy)    # weight of c
        sd = sD[t]
        sign = np.stack([np.where(s_bc, np.sign(o_bc), np.nan),
                         np.where(s_ca, np.sign(o_ca), np.nan),
                         np.where(s_ab, np.sign(o_ab), np.nan)], axis=1) * sd[:, None]
        outside = np.any(sign < 0, axis=1)
        unsure = ~outside & np.any(np.isnan(sign), axis=1)
        for k in np.flatnonzero(unsure):          # on (or within rounding of) an edge's line
            q = (qx[k], qy[k])
            v = [(ax[k], ay[k]), (bx[k], by[k]), (cx[k], cy[k])]
            s = [_orient_exact(*v[1], *v[2], *q), _orient_exact(*v[2], *v[0], *q),
                 _orient_exact(*v[0], *v[1], *q)]
            outside[k] = any(si * sd[k] < 0 for si in s)
        keep = np.flatnonzero(~outside)
        if keep.size == 0:
            continue
        Dk = D[t[keep]]
        w = np.stack([o_bc[keep] / Dk, o_ca[keep] / Dk, o_ab[keep] / Dk], axis=1)
        m = w.min(axis=1)
        g = row[keep] * nc + col[keep]
        # the deepest claim on each grid point, within the block and then against earlier blocks
        order = np.lexsort((-m, g))
        g, m, w, tk = g[order], m[order], w[order], t[keep][order]
        first = np.ones(len(g), dtype=bool)
        first[1:] = g[1:] != g[:-1]
        g, m, w, tk = g[first], m[first], w[first], tk[first]
        better = m > best_m[g]
        g = g[better]
        best_m[g] = m[better]
        best_w[g] = w[better]
        best_t[g] = tk[better]
    return best_t, best_w


class GridInterpolator:
    """``griddata(x,y,v,xi,yi,'linear')`` for any number of ``v`` on one grid: the Delaunay
    triangulation of the points and the triangle under each grid point are found once (here),
    then each set of values is interpolated by calling the object.

    ``xi`` is the row of column positions and ``yi`` the column of row positions, as in MATLAB
    (the grid is ``meshgrid(xi, yi)``), so results are ``len(yi) x len(xi)``: entry (i, j) is
    the value at (xi[j], yi[i]), NaN outside the convex hull of the points. Duplicate points are
    merged and their values averaged, as scatteredInterpolant (which griddata uses) does.
    """

    def __init__(self, x, y, xi, yi):
        x = np.ravel(np.asarray(x, dtype=float))
        y = np.ravel(np.asarray(y, dtype=float))
        if x.shape != y.shape:
            raise ValueError("(griddata) x and y must have the same number of points")
        self.n = len(x)
        self.shape = (len(np.ravel(yi)), len(np.ravel(xi)))
        pts = np.column_stack([x, y])
        uniq, inverse = np.unique(pts, axis=0, return_inverse=True)
        if len(uniq) < len(pts):
            self._inverse = np.ravel(inverse)
            self._counts = np.bincount(self._inverse, minlength=len(uniq)).astype(float)
            px, py = uniq[:, 0].copy(), uniq[:, 1].copy()
        else:
            self._inverse = None
            px, py = x, y
        self.points = np.column_stack([px, py])
        self.tris, self.skipped = delaunay(px, py)
        self.tri, self.w = _locate(px, py, self.tris, xi, yi)
        self.inside = self.tri >= 0

    def __call__(self, v):
        """The interpolated grid for values ``v`` at the points: (n,) gives (rows, cols),
        (n, k) gives (rows, cols, k)."""
        v = np.asarray(v, dtype=float)
        if v.shape[0] != self.n:
            raise ValueError(f"(griddata) {v.shape[0]} values for {self.n} points")
        vv = v.reshape(self.n, -1)
        if self._inverse is not None:              # the mean over each set of duplicates
            sums = np.zeros((len(self._counts), vv.shape[1]))
            np.add.at(sums, self._inverse, vv)
            vv = sums / self._counts[:, None]
        out = np.full((self.shape[0] * self.shape[1], vv.shape[1]), np.nan)
        t = self.tris[self.tri[self.inside]]
        w = self.w[self.inside]
        out[self.inside] = (w[:, 0:1] * vv[t[:, 0]] + w[:, 1:2] * vv[t[:, 1]]
                            + w[:, 2:3] * vv[t[:, 2]])
        if v.ndim == 1:
            return out.reshape(self.shape)
        return out.reshape(self.shape + v.shape[1:])


def griddata_linear(x, y, v, xi, yi):
    """``vq = griddata(x,y,v,xi,yi,'linear')`` with ``xi`` a row and ``yi`` a column (the grid
    ``meshgrid(xi,yi)``); see :class:`GridInterpolator`, which shares one triangulation between
    several ``v``."""
    return GridInterpolator(x, y, xi, yi)(v)


# ==============================================================================================
# blur: blurDn + upBlur with corrDn/upConv's 'reflect1' edges, as the MEX files compute them
# ==============================================================================================
def _binomial_filter(size):
    """binomialFilter(size): binomial coefficients of order size-1, as a list."""
    kernel = [0.5, 0.5]
    for _ in range(size - 2):
        kernel = [(kernel[j] * 0.5 if j < len(kernel) else 0.0)
                  + (kernel[j - 1] * 0.5 if j >= 1 else 0.0) for j in range(len(kernel) + 1)]
    return kernel


def _named_filter(name):
    """namedFilter('binomN'): sqrt(2) * binomialFilter(N) (the only filter blur uses)."""
    if not name.startswith("binom"):
        raise ValueError(f"(namedFilter) filter {name} not ported")
    return [math.sqrt(2.0) * c for c in _binomial_filter(int(name[5:]))]


def _reflect1(filt, pos, expand):
    """edges.c reflect1() for a 1-D filter (``x_dim`` = len(filt), ``y_dim`` = 1, or the
    transpose): the filter folded about the image's edge pixel when it overhangs the edge.
    ``pos`` is the filter's position relative to the edge as convolve.c passes it (negative:
    left/top, positive: right/bottom, 0: inside). Same loops, so the same sums."""
    n = len(filt)
    res = [0.0] * n
    x_base = n - 1 if pos > 0 else 0
    x_over = pos - 1 if pos > 0 else (pos + 1 if pos < 0 else 0)
    if not expand:                                       # REDUCE (corrDn)
        x_res = x_over - x_base
        for x_filt in range(n):
            res[abs(x_base - abs(x_res))] += filt[x_filt]
            x_res += 1
        return res
    mx_pos = n // 2 if pos < 0 else (n - 1) // 2         # EXPAND (upConv)
    x_over = abs(x_over)
    x_res, x_filt = x_base, x_base - x_over
    while x_filt > x_base - n:
        res[abs(x_res)] += filt[abs(x_filt)]
        x_res -= 1
        x_filt -= 1
    if x_over != mx_pos and pos != 0:
        x_res, x_filt = x_base, x_base - 2 * mx_pos + x_over
        while x_filt > x_base - n:
            res[abs(x_res)] += filt[abs(x_filt)]
            x_res -= 1
            x_filt -= 1
    return res


def _edge_plan(n_out_positions, filt, dim, step):
    """convolve.c's left-edge / centre / right-edge split along one axis: for each filter
    position (upper-left corner start-fmid, start-fmid+step, ...) the filter to use and where it
    is applied. ``dim`` is the image's (REDUCE) or result's (EXPAND) length."""
    f = len(filt)
    fmid = f // 2
    ctr_start = 0 if f == 1 else 1
    ctr_stop = dim - (0 if f == 1 else f)
    start, stop = -fmid, dim - fmid
    ctr_stop = min(ctr_stop, stop)
    plan = []
    for p in range(start, stop, step)[:n_out_positions]:
        if p < ctr_start:
            plan.append((0, p - 1))
        elif p < ctr_stop:
            plan.append((p, 0))
        else:
            plan.append((ctr_stop, p - ctr_stop + 1))
    return plan


def _corr_dn(im, filt, axis, step):
    """corrDn(im, filt, 'reflect1', step) for a 1-D filter along ``axis`` (internal_reduce):
    correlation with ``filt`` sampled every ``step`` pixels from the first, the products added in
    filter order from 0.0, as in INPROD."""
    a = np.moveaxis(np.asarray(im, dtype=float), axis, 0)
    n = a.shape[0]
    if len(filt) > n:
        raise ValueError("(corrDn) FILTER dimensions larger than IMAGE dimensions.")
    plan = _edge_plan((n + step - 1) // step, filt, n, step)
    out = np.empty((len(plan),) + a.shape[1:])
    for k, (corner, pos) in enumerate(plan):
        temp = filt if pos == 0 else _reflect1(filt, pos, False)
        acc = np.zeros(a.shape[1:])
        for j, c in enumerate(temp):
            acc = acc + a[corner + j] * c
        out[k] = acc
    return np.moveaxis(out, 0, axis)


def _up_conv(im, filt, axis, step, stop=None, edges="reflect1"):
    """upConv(im, filt, edges, step, [1 1], stop) for a 1-D filter along ``axis``
    (internal_expand): each input pixel, placed every ``step`` pixels of the result, adds
    ``value * filt`` around it, in input order, as in INPROD2. The result is ``stop`` long
    (default ``step`` times the input, upConv's default). ``edges``: 'reflect1' or 'zero'
    (edges.c's zero(): the filter's part beyond the edge dropped -- upSample's)."""
    a = np.moveaxis(np.asarray(im, dtype=float), axis, 0)
    m = a.shape[0]
    r = step * m if stop is None else int(stop)
    if (r + step - 1) // step != m:
        raise ValueError("(upConv) Image sizes and upsampling args are incompatible!")
    if len(filt) > r:
        raise ValueError("(upConv) FILTER dimensions larger than RESULT dimensions.")
    if edges not in ("reflect1", "zero"):
        raise ValueError(f"(upConv) edges {edges!r} not ported (reflect1, zero)")
    plan = _edge_plan(m, filt, r, step)
    out = np.zeros((r,) + a.shape[1:])
    for k, (corner, pos) in enumerate(plan):
        if pos == 0:
            temp = filt
        elif edges == "zero":
            temp = _zero_edges(filt, pos)
        else:
            temp = _reflect1(filt, pos, True)
        val = a[k]
        for j, c in enumerate(temp):
            out[corner + j] += val * c
    return np.moveaxis(out, 0, axis)


def _zero_edges(filt, pos):
    """edges.c zero() for a 1-D filter: the filter moved by its overhang (``pos`` as convolve.c
    passes it), the coefficients that fall outside it dropped -- zeros outside the image."""
    n = len(filt)
    res = [0.0] * n
    start = pos - 1 if pos > 0 else (pos + 1 if pos < 0 else 0)
    for x_filt in range(n):
        x_res = x_filt + start
        if 0 <= x_res < n:
            res[x_res] = filt[x_filt]
    return res


def up_blur(im, levels=1, filt="binom5"):
    """``res = upBlur(im, levels, filt)`` (mrTools' and matlabPyrTools' upBlur.m, the same
    code): upsample by 2 and blur with the 1-D filter ('binom5': sqrt(2) times the binomial
    coefficients) along dim 1, then dim 2 -- upConv with 'reflect1' edges -- ``levels`` times;
    a vector along its length. As the MEX computes it (:func:`_up_conv`); upConv.m, which a
    MATLAB without the compiled upConv runs (Apple Silicon), gives the same numbers to rounding
    (its rconv2 reflects the zero-stuffed image about its edge pixels)."""
    if isinstance(filt, str):
        filt = _named_filter(filt)
    filt = [float(c) for c in np.ravel(filt)]
    im = np.asarray(im, dtype=float)
    if im.ndim != 2:
        raise ValueError("(upBlur) a 2-D image or a vector is needed")
    for _ in range(int(levels)):
        if 1 in im.shape:
            im = _up_conv(im, filt, 1 if im.shape[0] == 1 else 0, 2)
        else:
            im = _up_conv(_up_conv(im, filt, 0, 2), filt, 1, 2)
    return im


#: the edges upSample's upConv computes with: its M-file's, 'reflect1' (upSample asks for 'zero',
#: which only the compiled upConv has -- mrTools and matlabPyrTools ship none for Apple Silicon,
#: so the owner's MATLAB, MACA64, runs upConv.m, which warns 'Using REFLECT1 edge-handling')
UP_SAMPLE_EDGES = "reflect1"


def up_sample(im, levels, *, edges=UP_SAMPLE_EDGES):
    """``out = upSample(im, nLevels)`` (mrTools' mrUtilities/ImageProcessing/upSample.m, which
    matlabPyrTools does not have): upsample by 2 and blur with [.125 .5 .75 .5 .125] (sqrt(2)
    times namedFilter('binom5')) along dim 1, then dim 2, ``levels`` times. mrPrint enlarges its
    image with it.

    upSample asks upConv for zeros beyond the edges ('zero'), which only upConv's MEX file can
    do; its M-file (upConv.m, mrTools' and matlabPyrTools': "THIS CODE IS NOT ACTUALLY USED!
    (MEX FILE IS CALLED INSTEAD)") zero-stuffs the image and convolves it with rconv2, which
    reflects about the edge pixels whatever ``edges`` says -- 'reflect1', the same numbers as
    the MEX's 'reflect1' (upBlur's). Neither toolbox has a compiled upConv for Apple Silicon
    (MACA64, the owner's MATLAB), so MATLAB there runs the M-file: ``edges='reflect1'`` (the
    default) is what it computes; ``edges='zero'`` is the MEX's (an Intel or Linux MATLAB with
    the compiled upConv), where the image darkens towards its edges. Both with the MEX's
    arithmetic (:func:`_up_conv`)."""
    lv = float(levels)
    if lv != np.trunc(lv):
        raise ValueError("nLevels must be an integer!!!")
    if edges not in ("reflect1", "zero"):
        raise ValueError(f"(upSample) edges must be 'reflect1' (upConv.m) or 'zero' (the MEX), "
                         f"not {edges!r}")
    filt = [math.sqrt(2.0) * c for c in _named_filter("binom5")]
    im = np.asarray(im, dtype=float)
    if im.ndim != 2:
        raise ValueError("(upSample) a 2-D image or a vector is needed")
    for _ in range(int(lv)):
        if 1 in im.shape:
            im = _up_conv(im, filt, 1 if im.shape[0] == 1 else 0, 2, edges=edges)
        else:
            im = _up_conv(_up_conv(im, filt, 0, 2, edges=edges), filt, 1, 2, edges=edges)
    return im


def blur(im, levels=1, filt="binom5"):
    """``result = blur(im,[levels],[filt])`` -- mrTools' mrUtilities/ImageProcessing/blur.m:
    blur and subsample by 2 (blurDn), then upsample and blur (upBlur), and crop to the input's
    size. With 'binom5' (sum sqrt(2)) the mean level is kept.

    corrDn/upConv are the MEX versions' arithmetic with 'reflect1' edges (convolve.c, edges.c),
    so the result is bit-identical to MATLAB's for a NaN-free image (importFlatOFF blurs a
    two-valued image). A 2-D image is filtered along MATLAB's dim 1 first, then dim 2; a vector
    along its length. See :func:`blur_pyrtools` for the blur.m of matlabPyrTools."""
    if isinstance(filt, str):
        filt = _named_filter(filt)
    filt = [float(c) for c in np.ravel(filt)]
    im = np.asarray(im, dtype=float)
    if im.ndim != 2:
        raise ValueError("(blur) a 2-D image or a vector is needed")

    def dn(x):
        if 1 in x.shape:                                 # a vector: along its length
            return _corr_dn(x, filt, 1 if x.shape[0] == 1 else 0, 2)
        return _corr_dn(_corr_dn(x, filt, 0, 2), filt, 1, 2)

    def up(x):
        if 1 in x.shape:
            return _up_conv(x, filt, 1 if x.shape[0] == 1 else 0, 2)
        return _up_conv(_up_conv(x, filt, 0, 2), filt, 1, 2)

    tmp = im
    for _ in range(int(levels)):
        tmp = dn(tmp)
    for _ in range(int(levels)):
        tmp = up(tmp)
    return tmp[:im.shape[0], :im.shape[1]]


def blur_pyrtools(im, levels=1, filt="binom5"):
    """``res = blur(im,[levels],[filt])`` -- matlabPyrTools' blur.m (Simoncelli, 3/04), which
    shadows mrTools' when matlabPyrTools comes first on the MATLAB path. Differences from
    :func:`blur`: the filter is normalised to sum 1 (so each upsampling halves the mean level: a
    quarter of mrTools' result overall), the upsampling goes along dim 2 first, and each upConv
    stops at the input's size instead of cropping afterwards (which changes the last rows and
    columns of an odd-sized image). Same MEX arithmetic."""
    if isinstance(filt, str):
        filt = _named_filter(filt)
    filt = [float(c) for c in np.ravel(filt)]
    s = 0.0
    for c in filt:                                       # sum(filt(:))
        s += c
    filt = [c / s for c in filt]
    im = np.asarray(im, dtype=float)
    if im.ndim != 2:
        raise ValueError("(blur) a 2-D image or a vector is needed")
    if int(levels) <= 0:
        return im
    if 1 in im.shape:
        axis = 1 if im.shape[0] == 1 else 0
        out = blur_pyrtools(_corr_dn(im, filt, axis, 2), int(levels) - 1, filt)
        return _up_conv(out, filt, axis, 2, im.shape[axis])
    tmp = _corr_dn(_corr_dn(im, filt, 0, 2), filt, 1, 2)
    out = blur_pyrtools(tmp, int(levels) - 1, filt)
    res = _up_conv(out, filt, 1, 2, im.shape[1])         # [size(out,1), size(im,2)]
    return _up_conv(res, filt, 0, 2, im.shape[0])        # size(im)


def nanmedian(x):
    """``nanmedian(x(:))``: the median of the non-NaN values (NaN if there are none). An even
    count gives the mean of the middle two as MATLAB's median computes it (``a + (b-a)/2``, or
    ``(a+b)/2`` when their signs differ or one is infinite)."""
    v = np.sort(np.ravel(np.asarray(x, dtype=float)))
    v = v[~np.isnan(v)]
    n = len(v)
    if n == 0:
        return float("nan")
    if n % 2:
        return float(v[n // 2])
    a, b = float(v[n // 2 - 1]), float(v[n // 2])
    if np.sign(a) != np.sign(b) or math.isinf(a) or math.isinf(b):
        return (a + b) / 2
    return a + (b - a) / 2


# ==============================================================================================
# mrFlatViewer: the files a flat patch is imported with
# ==============================================================================================
def _flag(v) -> bool:
    if v is None or (isinstance(v, np.ndarray) and v.size == 0):
        return False
    if isinstance(v, str):
        return v not in ("", "0")
    return bool(np.ravel(np.asarray(v, dtype=float))[0])


def _stripext_delim(name, delimiter):
    """stripext(name, delimiter): everything before the last ``delimiter`` (unchanged if absent
    or only in a directory part)."""
    k = name.rfind(delimiter)
    if k < 0:
        return name
    sep = name.rfind(os.sep)
    return name[:k] if sep < 0 or k > sep else name


def _n_vtcs(path, name):
    hdr = load_surf_off(os.path.join(path, name), load_only_header=True) \
        if os.path.isfile(os.path.join(path, name)) else None
    return None if hdr is None else int(np.ravel(hdr.Nvtcs)[0])


def _vff_size(path, name):
    if not os.path.isfile(os.path.join(path, name)):
        return None
    _, hdr = load_vff(os.path.join(path, name), load_only_header=True)
    if hdr is None or "size" not in hdr:
        return None
    return int(np.ravel(hdr["size"])[2])                 # curvhdr.size(3)


def _anatomy_ok(path, name):
    from .mlrimage import read_nifti_header
    p = os.path.join(path, name)
    return os.path.isfile(p) and read_nifti_header(p) is not None


def flat_viewer_choices(flat_file):
    """What mrFlatViewer offers for the flat patch ``flat_file`` (its initHandler, without the
    viewer): a dict of the directory ``path``, the flat's ``flatFileName``, its parent surface's
    vertex count ``nParent``, and lists -- default first -- of ``innerCoordsFileName``,
    ``outerCoordsFileName``, ``curvFileName`` and ``anatFileName``. Returns None if the file is
    not a flat patch (no #PATCH header).

    As mrFlatViewer: inner = the patch's parent surface, then the surfaces with its stem (the
    name before 'WM') that have no 'GM', 'patch' or 'flat' (unless 'inflate') in their name;
    outer = '<stem>GM.off', then the surfaces with the stem and no 'WM'; curvature =
    '<inner>_Curv.vff' or '<stem>Curv.vff', then any .vff; surfaces and curvature must have the
    parent's vertex count. Anatomies: every .hdr/.nii beside the patch and one directory up (as
    '../name'), readable ones only, in mrFlatViewer's order -- the list is built with the ones
    from '..' on top and then reversed, so the default is the last local one. A list is empty
    where mrFlatViewer would ask the user to find the file.

    Deviations, none of which changes a default: candidates are checked against the right list
    (MATLAB's outer loop tests the inner list) and listed once; the curvature default is the
    first matching file (MATLAB re-reads the first guess for every candidate); anatomies are
    validated by their header rather than by loading the volume.
    """
    flat_file = os.fspath(flat_file)
    if os.path.isfile(_with_ext(flat_file, ".off")):
        flat_file = _with_ext(flat_file, ".off")
    path, name = os.path.split(os.path.abspath(flat_file))
    if not os.path.isfile(flat_file):
        return None
    flat = load_surf_off(flat_file, load_only_header=True)
    if flat is None or "parentSurfaceName" not in flat:
        mlr.disp(f"(mrFlatViewer) {stripext(name)} is not a flat file")
        return None
    parent = get_last_dir(str(flat.parentSurfaceName))
    n_parent = int(np.ravel(flat.nParent)[0])
    offs = sorted(f for f in os.listdir(path) if f.lower().endswith(".off"))

    def stem_of(surface):
        return _stripext_delim(stripext(surface), "WM")

    def with_stem(stem):
        pattern = os.path.join(glob.escape(path), glob.escape(stem) + "*.off")
        return sorted(os.path.basename(f) for f in glob.glob(pattern))

    def flat_like(f):
        low = f.lower()
        return ("flat" in low and "inflate" not in low) or "patch" in low

    inner = [parent] if parent in offs and _n_vtcs(path, parent) == n_parent else []
    stem = stem_of(parent)
    for f in with_stem(stem):
        if f not in inner and "GM" not in f and not flat_like(f) and _n_vtcs(path, f) == n_parent:
            inner.append(f)
    outer = []
    if inner:
        stem = stem_of(inner[0])
        gm = f"{stem}GM.off"
        if os.path.isfile(os.path.join(path, gm)) and _n_vtcs(path, gm) == n_parent:
            outer.append(gm)
        for f in with_stem(stem):
            if f not in outer and "WM" not in f and not flat_like(f) \
                    and _n_vtcs(path, f) == n_parent:
                outer.append(f)
    curv = []
    if inner:
        for guess in (stripext(inner[0]) + "_Curv.vff", stem_of(inner[0]) + "Curv.vff"):
            if os.path.isfile(os.path.join(path, guess)):
                if _vff_size(path, guess) == n_parent:
                    curv.append(guess)
                break
        for f in sorted(f for f in os.listdir(path) if f.lower().endswith(".vff")):
            if f not in curv and _vff_size(path, f) == n_parent:
                curv.append(f)
    up = os.path.dirname(path)
    local = [f for ext in (".hdr", ".nii") for f in sorted(os.listdir(path))
             if f.lower().endswith(ext)]
    anat = list(local)
    for ext in (".hdr", ".nii"):
        for f in sorted(os.listdir(up)) if os.path.isdir(up) else []:
            if f.lower().endswith(ext):
                rel = os.path.join("..", f)
                anat = [rel] + [a for a in anat if a != rel]       # putOnTopOfList
    anat = [a for a in anat if _anatomy_ok(path, a)][::-1]
    return {"path": path, "flatFileName": name, "nParent": n_parent,
            "innerCoordsFileName": inner, "outerCoordsFileName": outer,
            "curvFileName": curv, "anatFileName": anat}


def flat_viewer_params(flat_file):
    """The params mrFlatViewer returns for ``flat_file`` when its dialog is accepted as it opens:
    a :class:`MatStruct` with ``path``, ``flatFileName``, ``innerCoordsFileName``,
    ``outerCoordsFileName``, ``curvFileName`` and ``anatFileName`` (the first of each of
    :func:`flat_viewer_choices`' lists). Returns None, after saying why, if the file is not a flat
    patch or a file is missing (mrFlatViewer would ask the user for it)."""
    c = flat_viewer_choices(flat_file)
    if c is None:
        if not os.path.isfile(_with_ext(os.fspath(flat_file), ".off")) and \
                not os.path.isfile(os.fspath(flat_file)):
            mlr.disp(f"(mrFlatViewer) Could not find flat file {flat_file}")
        return None
    what = {"innerCoordsFileName": "inner surface (the patch's parent, "
                                   f"{c['nParent']} vertices)",
            "outerCoordsFileName": "outer (gray matter) surface",
            "curvFileName": "matching .vff curvature file",
            "anatFileName": "3D anatomy (.hdr/.nii)"}
    for field, text in what.items():
        if not c[field]:
            mlr.warn(f"(mrFlatViewer) Could not find a {text} for {c['flatFileName']} in "
                     f"{c['path']}")
            return None
    return MatStruct(path=c["path"], flatFileName=c["flatFileName"],
                     innerCoordsFileName=c["innerCoordsFileName"][0],
                     outerCoordsFileName=c["outerCoordsFileName"][0],
                     curvFileName=c["curvFileName"][0], anatFileName=c["anatFileName"][0])


# ==============================================================================================
# importFlatOFF
# ==============================================================================================
def flat_base_name(flat_file_name) -> str:
    """mrFlatViewer + importFlatOFF's default base name for a flat file:
    ``stripext(getLastDir(setext(fixBadChars(stripext(name)),'off')))``."""
    return stripext(get_last_dir(setext(fix_bad_chars(stripext(str(flat_file_name))), "off")))


#: importFlatOFF's baseValues, plus the flattening's distortion (flatmesh/distortion.py)
BASE_VALUES = ["curvature", "thickness", "areal distortion", "angular distortion"]
#: the display range of the distortion maps (log2): half to double the area; up to a 2:1 stretch
DISTORTION_CLIP = {"areal distortion": (-1.0, 1.0), "angular distortion": (0.0, 1.0)}


def flat_params_info(flat_base_name_default):
    """importFlatOFF's 'Flat patch parameters' dialog (paramsInfo)."""
    return [["baseValues", list(BASE_VALUES),
             "What values to use for the flat patch base amplitudes: curvature, thickness, or "
             "the flattening's areal distortion (log2 of flat/3-D area, shown from -1, half, "
             "black, to +1, double, white) or angular distortion (log2 of the largest/smallest "
             "stretch, 0 black to 1 white); the distortion maps are never thresholded"],
            ["threshold", 1, "type=checkbox", "Whether or not to threshold the flat patch"],
            ["flipFlag", 0, "type=checkbox",
             "Some patches come out flipped.  Use this option to correct this problem"],
            ["flatRes", 2, "incdec=[-1 1]",
             "Factor by which the resolution of the flat patch is increased"],
            ["flatBaseName", flat_base_name_default, "Name of the flat base anatomy"]]


def distortion_values(flat_vtcs, flat_tris, locs_inner, locs_outer, voxel_size, which):
    """Per-vertex distortion of a flat patch (flatmesh/distortion.py) against its mid-depth
    surface, the surface makeFlat flattens: ``which`` 'areal distortion' (log2 of the vertex's
    flat/3-D area, normalised to the patch) or 'angular distortion' (log2 of the largest/smallest
    stretch, area-weighted over its triangles). ``flat_tris`` 1-based (load_surf_off's), in any
    winding; ``locs_*`` the patch vertices in array coordinates. Vertices in no triangle take the
    value of the nearest one that is; values beyond +-8 (a vertex whose triangles all turned over)
    are clipped."""
    from ..flatmesh.distortion import compute_distortion
    from ..flatmesh.patch import orient_faces
    pix = np.ravel(np.asarray(voxel_size, dtype=float))[:3]
    mid = (np.asarray(locs_inner, dtype=float) + np.asarray(locs_outer, dtype=float)) / 2 * pix
    faces = np.asarray(flat_tris, dtype=np.int64) - 1
    faces, _ = orient_faces(faces)
    xy = np.asarray(flat_vtcs, dtype=float)[:, :2]
    d = compute_distortion(mid, faces, xy)
    values = np.array(d.areal if which == "areal distortion" else d.angular, dtype=float)
    values = np.clip(values, -8.0, 8.0)
    bad = ~np.isfinite(values)
    if bad.any() and (~bad).any():
        good = np.flatnonzero(~bad)
        for k in np.flatnonzero(bad):
            values[k] = values[good[np.argmin(np.sum((xy[good] - xy[k]) ** 2, axis=1))]]
    return values


def _anat_path(path, anat_file_name):
    """The anatomy file of params.anatFileName. MATLAB uses a name with a directory part as it is,
    i.e. relative to the current directory; mrFlatViewer offers anatomies one directory up as
    '../name' relative to the flat's directory, so a relative name is taken there (else
    importFlatOFF's loadAnat fails, and MATLAB then errors on b.vol2mag)."""
    a = str(anat_file_name)
    return a if os.path.isabs(a) else os.path.join(str(path), a)


def header_origin_offset(hdr) -> np.ndarray:
    """``(1 - pixdim(6:8)) ./ pixdim(2:4)``: how many voxels (x, y, z) below mrTools' placement
    surfaces land when xformSurfaceWorld2Array puts them in array coordinates with the header
    ``hdr`` -- its array2world has the origin ``-pixdim(6:8) - 1`` -- instead of with
    mlrImageReadNiftiHeader's copy of it, whose pixdim(6:8) is 1: the header importSurfaceOFF,
    makeFlat and mrPyTools make bases with, and the placement that puts FreeSurfer's surfaces
    where FreeSurfer has them (the example subject: the white/grey boundary is twice as sharp
    along lh.white there as one voxel lower). Zeros for a header storing 1 there, or none (None,
    no or a short pixdim, voxel sizes that are not positive).

    A base keeps the header its coordinates were made with (importFlatOFF: ``base.hdr =
    flat.hdr``; importSurfaceOFF: ``base.hdr`` itself), so for a base's ``hdr`` this is how far
    its coordinates lie below mrTools' placement: one voxel per axis for a flat that MATLAB's File
    > Import flat made over the example subject's anatomy, whose header stores 0 (cbiReadNifti's
    raw pixdim, which mrFlatViewer reads), and zeros for every base importSurfaceOFF, makeFlat or
    mrPyTools made."""
    if hdr is None or is_empty(hdr) or not isinstance(hdr, (MatStruct, dict)) or "pixdim" not in hdr:
        return np.zeros(3)
    pd = np.ravel(np.asarray(hdr["pixdim"], dtype=float))
    if pd.size < 8:
        return np.zeros(3)
    d, p = pd[1:4], pd[5:8]
    if not (np.all(np.isfinite(d)) and np.all(d > 0) and np.all(np.isfinite(p))):
        return np.zeros(3)
    return (1.0 - p) / d


def _origin_note(offset) -> str:
    return "[%s]" % " ".join("%g" % float(x) for x in np.ravel(offset))


def import_flat_off(flat_file=None, *, fix_freesurfer_offset=None, blur_toolbox="matlabPyrTools",
                    fix_menu_import=True, disp=None, warn=None):
    """``base = importFlatOFF(flatFile)``: a flat base anatomy from a flat .off patch.

    ``flat_file`` is

    * None: choose the patch with a file dialog (``mlr.ui.get_file``), then as for a path;
    * a path to a flat patch: its surfaces, curvature and anatomy are the ones mrFlatViewer
      would offer first (:func:`flat_viewer_params`), and the flat patch parameters come from
      importFlatOFF's dialog (``mlr.ui.params_dialog``; without a GUI its defaults: curvature,
      thresholded, not flipped, flatRes 2);
    * params (a :class:`MatStruct` or dict, as makeFlat passes): ``path``, ``flatFileName``,
      ``innerCoordsFileName``, ``outerCoordsFileName``, ``curvFileName``, ``anatFileName`` and
      any of ``threshold``, ``flatRes``, ``baseValues``, ``flipFlag`` -- with at least one of the
      first three no dialog opens and nothing touches the view, mlr.ui or Qt, so the call can run
      in a background compute stage (pass ``disp``/``warn``, e.g. a job's messages, to keep its
      messages off mlr). Extensions: ``flatBaseName`` names the base (MATLAB always uses the
      flat's file name here) and ``fixFreeSurferOffset`` stands in for the keyword when that is
      None.

    Returns the base -- ``hdr`` (the anatomy's), ``name``, ``vol2mag``/``vol2tal`` (from the
    anatomy's .mat), ``permutationMatrix``, ``coordMap`` (file names, the 3-D inner/outer
    coordinates of each flat pixel as ``rows x cols x 1 x 3`` arrays, ``dims``), ``data`` (the
    blurred two-tone curvature, or the curvature/thickness map), ``range``, ``clip``, ``type`` 1
    -- or None if cancelled or a file is missing (after saying why).

    Deviations (docs/differences.md, "Flat patch import"): MATLAB's FreeSurfer surface offset is
    removed as by io.surface.import_surface_off -- ``fix_freesurfer_offset`` None (default)
    corrects flats whose surfaces are in a FreeSurfer subject's surfRelax directory, True always,
    False reproduces MATLAB; a corrected base records the voxels subtracted in
    ``coordMap.offsetCorrection``.

    ``fix_menu_import`` (default True): the surfaces are put in array coordinates with
    mlrImageReadNiftiHeader's header (pixdim(6:8) = 1), as makeFlat's importFlatOFF(params) and
    importSurfaceOFF put them, and that header is the base's. False reproduces MATLAB's File >
    Import flat (importFlatOFF without params, which takes mrFlatViewer's surfaces and header):
    the anatomy's header as cbiReadNifti reads it, whose stored pixdim(6:8) is then the origin --
    :func:`header_origin_offset` voxels lower on each axis (one for the example subject, whose
    header stores 0; none for a header storing 1) -- and that header, raw pixdim(5:8) included,
    is the base's. makeFlat's own call (params) is MATLAB's with the default.

    ``blur_toolbox``: which MATLAB ``blur`` makes the two-tone image. "matlabPyrTools"
    (default) is matlabPyrTools' blur.m (:func:`blur_pyrtools`), which MATLAB runs when that
    toolbox comes first on the path, as on the owner's machine: values 0.0625 to 0.1875, so new
    flats are as dark as the ones MATLAB made there (bit-identical to the example session's).
    "mrTools" is mrTools' own blur.m, the one importFlatOFF ships with: four times brighter
    (about 0.25 and 0.75 in the [0 1] range). Chosen by the owner, 2026-11-24.
    """
    from ..core.xforms import get_permutation_matrix
    from . import nifti
    from .mlrimage import read_nifti_header

    disp = mlr.disp if disp is None else disp
    warn = mlr.warn if warn is None else warn
    blurs = {"mrtools": blur, "matlabpyrtools": blur_pyrtools}
    if str(blur_toolbox).lower() not in blurs:
        raise ValueError(f"(importFlatOFF) blur_toolbox must be 'mrTools' or 'matlabPyrTools', "
                         f"not {blur_toolbox!r}")
    blur_fn = blurs[str(blur_toolbox).lower()]

    if flat_file is None:
        from ..core.prefs import get_pref
        flat_file = mlr.ui.get_file("Choose flat OFF file",
                                    get_pref("volumeDirectory") or os.getcwd(), "*.off")
        if not flat_file:
            return None
        if isinstance(flat_file, (list, tuple)):
            flat_file = flat_file[0]
    if isinstance(flat_file, (str, os.PathLike)):
        flat_file = os.fspath(flat_file)
        if not os.path.isfile(flat_file):
            disp(f"(importFlatOFF) {flat_file} does not exist")
            return None
        params = flat_viewer_params(flat_file)
        if params is None:
            return None
    elif isinstance(flat_file, (MatStruct, dict)):
        params = flat_file if isinstance(flat_file, MatStruct) else MatStruct(flat_file)
    else:
        raise TypeError(f"(importFlatOFF) expected a file name or params, got {type(flat_file)}")

    path = str(params.path)
    flat_name = str(params.flatFileName)
    if not os.path.isfile(os.path.join(path, flat_name)):
        raise FileNotFoundError(f"(importFlatOFF) Could not find flat file: {flat_name}")

    # the flat patch parameters, from a dialog unless they were passed in (makeFlat)
    if not any(f in params for f in ("threshold", "flatRes", "baseValues")):
        default_name = flat_base_name(flat_name)
        answer = mlr.ui.params_dialog("Flat patch parameters", flat_params_info(default_name))
        if answer is None:
            return None
        flat_params = {"baseValues": str(answer.get("baseValues", "curvature")),
                       "threshold": answer.get("threshold", 1),
                       "flipFlag": answer.get("flipFlag", 0),
                       "flatRes": answer.get("flatRes", 2),
                       "flatBaseName": str(answer.get("flatBaseName", default_name))}
    else:
        flat_params = {"baseValues": str(params.get("baseValues", "curvature")),
                       "threshold": params.get("threshold", 1),
                       "flatRes": params.get("flatRes", 2),
                       "flipFlag": params.get("flipFlag", 0),
                       "flatBaseName": str(params.flatBaseName) if "flatBaseName" in params
                       and not is_empty(params.flatBaseName)
                       else stripext(get_last_dir(flat_name))}
    flat_res = float(np.ravel(np.asarray(flat_params["flatRes"], dtype=float))[0])
    base_values = flat_params["baseValues"]
    if base_values not in BASE_VALUES:
        raise ValueError(f"(importFlatOFF) unknown baseValues {base_values!r}")

    # the files
    files = {"innerCoordsFileName": str(params.innerCoordsFileName),
             "outerCoordsFileName": str(params.outerCoordsFileName),
             "curvFileName": str(params.curvFileName)}
    for field, name in files.items():
        if not os.path.isfile(os.path.join(path, name)):
            warn(f"(importFlatOFF) Could not find {field} {os.path.join(path, name)}")
            return None
    anat_file = _anat_path(path, params.anatFileName)
    if not os.path.isfile(anat_file):
        warn(f"(importFlatOFF) Could not find the anatomy {anat_file}")
        return None
    flat = load_surf_off(os.path.join(path, flat_name))
    if flat is None or "patch2parent" not in flat:
        warn(f"(importFlatOFF) {flat_name} is not a flat patch (no #PATCH header)")
        return None
    inner = load_surf_off(os.path.join(path, files["innerCoordsFileName"]))
    outer = load_surf_off(os.path.join(path, files["outerCoordsFileName"]))
    curv, _ = load_vff(os.path.join(path, files["curvFileName"]))
    hdr = read_nifti_header(anat_file)
    if hdr is None:
        warn(f"(importFlatOFF) Could not read the anatomy header {anat_file}")
        return None
    if not fix_menu_import:
        # MATLAB's File > Import flat: mrFlatViewer's surfaces, in array coordinates of the header
        # cbiReadNifti returns (mlrImageReadNifti), and that header as the base's
        hdr = nifti.read_header(anat_file)
        menu = header_origin_offset(hdr)
        if np.any(np.abs(menu) > 1e-9):
            disp("(importFlatOFF) The anatomy's header stores pixdim(6:8) = %s: placing the "
                 "surfaces with it as MATLAB's File > Import flat does, %s voxels below makeFlat's "
                 "placement (fix_menu_import=True corrects it)"
                 % (_origin_note(np.ravel(hdr.pixdim)[5:8]), _origin_note(menu)))

    # world -> array (xformSurfaceWorld2Array), less MATLAB's FreeSurfer offset if it applies
    if fix_freesurfer_offset is None and "fixFreeSurferOffset" in params \
            and not is_empty(params.fixFreeSurferOffset):
        fix_freesurfer_offset = _flag(params.fixFreeSurferOffset)
    fix = is_freesurfer_surfrelax(path) if fix_freesurfer_offset is None \
        else bool(fix_freesurfer_offset)
    offset = freesurfer_offset(hdr) if fix else np.zeros(3)
    corrected = bool(np.any(np.abs(offset) > 1e-9))
    xform = world2array(hdr)
    if corrected:
        xform[:3, 3] -= offset
        disp("(importFlatOFF) FreeSurfer surfaces in a [%g %g %g] mm anatomy: removing MATLAB's "
             "offset of [%0.4f %0.4f %0.4f] voxels (fix_freesurfer_offset=False reproduces "
             "MATLAB)" % (*np.ravel(hdr.pixdim)[1:4], *offset))

    def to_array(surf):
        # the arithmetic of io.surface.xform_surface_world2array, which would also talk to mlr
        disp("(xformSurfaceWorld2Array) Shifting surface %s coordinates by [%0.1f %0.1f %0.1f]"
             % (surf.get("filename"), xform[0, 3], xform[1, 3], xform[2, 3]))
        vtcs = np.asarray(surf.vtcs, dtype=float)
        homogeneous = np.concatenate([vtcs, np.ones((vtcs.shape[0], 1))], axis=1)
        return (xform @ homogeneous.T)[:3].T

    inner_vtcs = to_array(inner)
    outer_vtcs = to_array(outer)
    curv = np.ravel(np.asarray(curv, dtype=float))
    which = np.asarray(np.ravel(np.asarray(flat.patch2parent)[:, 1]), dtype=np.int64) - 1
    if which.size < 3:
        warn(f"(importFlatOFF) {flat_name} has {which.size} vertices: nothing to interpolate")
        return None
    sizes = {files["innerCoordsFileName"]: len(inner_vtcs),
             files["outerCoordsFileName"]: len(outer_vtcs), files["curvFileName"]: len(curv)}
    short = {k: n for k, n in sizes.items() if n <= int(which.max())}
    if which.min() < 0 or short:
        # MATLAB stops with an index error
        warn(f"(importFlatOFF) {flat_name} indexes vertices up to {int(which.max()) + 1} of its "
             "parent surface, but " + ", ".join(f"{k} has {n}" for k, n in short.items()))
        return None
    locs_inner = inner_vtcs[which]
    locs_outer = outer_vtcs[which]
    curvature = curv[which]

    # this X-Y swapping only changes the orientation of the image
    v = np.asarray(flat.vtcs, dtype=float)
    locs = np.column_stack([v[:, 1], v[:, 0], v[:, 2]])
    min_locs = locs.min(axis=0)
    locs[:, 0] = locs[:, 0] - min_locs[0] + 1
    locs[:, 1] = locs[:, 1] - min_locs[1] + 1
    im_size = mround(locs.max(axis=0))
    if _flag(flat_params["flipFlag"]):
        disp("(importFlatOFF) flipFlag was set to 1, so X-Y flipping flat patch")
        x, y = locs[:, 1], locs[:, 0]
    else:
        x, y = locs[:, 0], locs[:, 1]
    xi = mcolon(1, 1 / flat_res, float(im_size[0])).ravel()
    yi = mcolon(1, 1 / flat_res, float(im_size[1])).ravel()[::-1]   # "why is this flip required"

    grid = GridInterpolator(x, y, xi, yi)
    if grid.skipped.size:                                 # never seen (see delaunay)
        warn(f"(importFlatOFF) {grid.skipped.size} flat vertices could not be triangulated and "
             "are not used")
    if base_values == "curvature":
        fmap = grid(curvature)
    elif base_values == "thickness":
        # thickness: the distance between corresponding inner and outer vertices, in mm
        pix = np.ravel(np.asarray(hdr.pixdim, dtype=float))[1:4]
        fmap = grid(np.sqrt(np.sum(((locs_inner - locs_outer) * pix) ** 2, axis=1)))
    else:
        # the flattening's distortion, interpolated as the curvature is (not in MATLAB)
        fmap = grid(distortion_values(flat.vtcs, flat.tris, locs_inner, locs_outer,
                                      np.ravel(np.asarray(hdr.pixdim, dtype=float))[1:4],
                                      base_values))
    coords_inner = grid(locs_inner)                       # rows x cols x 3
    coords_outer = grid(locs_outer)

    # mask out out-of-brain coords. MATLAB quirk kept: A(isnan(map)) = 0 with a 2-D mask on the
    # rows x cols x 3 array zeroes only its first (x) plane; the next step zeroes every non-finite
    # value anyway, so this matters only for a NaN curvature value inside the patch
    nan_map = np.isnan(fmap)
    for c in (coords_inner, coords_outer):
        c[..., 0][nan_map] = 0
        c[~np.isfinite(c)] = 0

    # (MATLAB also blurs the map into flat.blurMap, which nothing uses)
    threshold_map = (fmap > nanmedian(fmap)) * 0.5 + 0.25
    threshold_map = blur_fn(threshold_map)
    threshold_map[nan_map] = np.nan

    # vol2mag/vol2tal from the anatomy's .mat (MATLAB loads the anatomy into a temporary view)
    anat_mat = _with_ext(anat_file, ".mat")
    if not _flag(hdr.get("sform_code", 0)):
        warn("(loadAnat) No base coordinate frame in the volume header. (i.e. sform is not set). "
             "To fix this, run mrAlign and do an alignment or Set Base Coordinate Frame. If this "
             "anatomy was taken in the same session, then overlay alignment will use the qform "
             "and should look fine.")

    base = MatStruct()
    base.hdr = hdr
    base.name = flat_params["flatBaseName"]
    base.vol2mag = _base_field(anat_mat, "vol2mag")
    base.vol2tal = _base_field(anat_mat, "vol2tal")
    base.permutationMatrix = get_permutation_matrix(hdr)[0]
    cm = MatStruct()
    cm.path = path
    cm.flatFileName = flat_name
    cm.innerCoordsFileName = files["innerCoordsFileName"]
    cm.outerCoordsFileName = files["outerCoordsFileName"]
    cm.curvFileName = files["curvFileName"]
    cm.anatFileName = str(params.anatFileName)
    base.coordMap = cm
    if base_values in DISTORTION_CLIP:
        # a distortion map is shown as it is, on a fixed scale (so that flats made by different
        # methods compare), the range widened to include that scale
        lo, hi = DISTORTION_CLIP[base_values]
        base.data = fmap
        finite = fmap[~np.isnan(fmap)]
        dlo, dhi = (float(finite.min()), float(finite.max())) if finite.size else (lo, hi)
        base.range = np.array([[min(dlo, lo), max(dhi, hi)]])
        base.clip = np.array([[lo, hi]])
    elif _flag(flat_params["threshold"]):
        base.data = threshold_map
        base.range = np.array([[0.0, 1.0]])
        base.clip = np.array([[0.0, 1.0]])
    else:
        if base_values == "curvature":
            fmap = np.where(fmap > 1, 1.0, np.where(fmap < -1, -1.0, fmap))
            fmap = 32 * (fmap + 1)                        # "JB: why multiply by 32 ?"
        base.data = fmap
        finite = fmap[~np.isnan(fmap)]
        lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (np.nan, np.nan)
        base.range = np.array([[lo, hi]])
        base.clip = np.array([[lo, hi]])
    rows, cols = fmap.shape
    cm.coords = coords_inner.reshape(rows, cols, 1, 3)
    cm.innerCoords = cm.coords
    cm.outerCoords = coords_outer.reshape(rows, cols, 1, 3)
    dim = np.ravel(np.asarray(hdr.dim, dtype=float))
    cm.dims = dim[[1, 2, 3]].reshape(1, 3)                # hdr.dim([2 3 4])' (not [3 2 4])
    if corrected:
        cm.offsetCorrection = np.asarray(offset, dtype=float).reshape(1, 3)
    base.type = 1.0
    return base


# ==============================================================================================
# bases made with an anatomy header storing pixdim(6:8) other than 1 (MATLAB's File > Import flat)
# ==============================================================================================
_ORIGIN_FIELDS = ("innerCoords", "outerCoords", "coords", "innerVtcs", "outerVtcs")


def correct_header_origin(base, hdr=None):
    """A copy of a flat (or surface) base whose coordinates were made with an anatomy header
    storing pixdim(6:8) other than 1, moved to where makeFlat, importSurfaceOFF and mrPyTools put
    the same surfaces (mlrImageReadNiftiHeader's header: pixdim(6:8) = 1). MATLAB's File > Import
    flat makes such bases: importFlatOFF without params takes mrFlatViewer's surfaces, which
    mrFlatViewer put in array coordinates with cbiReadNifti's header, and keeps that header as
    the base's (:func:`header_origin_offset`: one voxel per axis for the example subject's
    anatomy).

    ``hdr``: the base's header (default ``base.hdr``; for a saved base, whose .mat holds no
    header, the header of its .hdr/.nii file). The coordinates in coordMap's ``innerCoords``,
    ``outerCoords``, ``coords`` (and a surface base's ``innerVtcs``/``outerVtcs``) move up by
    ``(1 - pixdim(6:8))/pixdim(2:4)`` voxels -- a flat's pixels outside the patch, which hold 0,
    stay 0 -- ``base.hdr`` (when the base holds one) gets pixdim(6:8) = 1, so that the base
    describes itself as mrTools' bases do, and ``coordMap.originCorrection`` adds up the voxels
    moved (MATLAB's isbase keeps the field). Returns ``(corrected_base, offset)``. Raises
    ValueError for a base without a coordMap or whose header stores 1 already. The input is not
    modified."""
    cm = base.get("coordMap") if "coordMap" in base else None
    if cm is None or is_empty(cm):
        raise ValueError("(correct_header_origin) not a flat or surface base: no coordMap")
    if hdr is None:
        hdr = base.get("hdr") if "hdr" in base else None
    if hdr is None or is_empty(hdr) or "pixdim" not in hdr:
        raise ValueError("(correct_header_origin) the base's header is needed (pass hdr: its "
                         ".hdr/.nii file's)")
    offset = header_origin_offset(hdr)
    if not np.any(np.abs(offset) > 1e-9):
        raise ValueError("(correct_header_origin) the base's header stores pixdim(6:8) = %s: its "
                         "coordinates are already where makeFlat and importSurfaceOFF put them"
                         % _origin_note(np.ravel(np.asarray(hdr["pixdim"], dtype=float))[5:8]))
    btype = float(np.ravel(base.get("type"))[0]) if not is_empty(base.get("type")) else 1.0
    out = base.copy(deep=False)
    new_cm = cm.copy(deep=False)
    moved = {}
    for field in _ORIGIN_FIELDS:
        if field not in new_cm or is_empty(new_cm[field]):
            continue
        src = new_cm[field]
        if id(src) in moved:                           # (coords is innerCoords: keep them one)
            new_cm[field] = moved[id(src)]
            continue
        a = np.asarray(src, dtype=float)
        if a.shape[-1] != 3:
            continue
        # a new array (the input stays as it was); a flat's pixels outside the patch hold
        # (0, 0, 0) and stay so (MATLAB zeroes them after interpolating)
        new = np.where(a != 0, a + offset, a) if btype == 1 else a + offset
        moved[id(src)] = new
        new_cm[field] = new
    prev = np.ravel(np.asarray(cm.originCorrection, dtype=float)) \
        if "originCorrection" in cm and not is_empty(cm.originCorrection) else np.zeros(3)
    new_cm.originCorrection = (prev + offset).reshape(1, 3)
    out.coordMap = new_cm
    if "hdr" in base and isinstance(base.get("hdr"), MatStruct):
        h = base.hdr.copy(deep=False)
        pd = np.array(h.pixdim, dtype=float).reshape(-1, 1)
        pd[5:8, 0] = 1.0
        h.pixdim = pd
        out.hdr = h
    return out, offset
